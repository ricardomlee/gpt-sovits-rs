//! Text splitting policies for inference.

use crate::Language;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SplitMethod {
    #[default]
    Sentence,
    Cut5,
}

impl SplitMethod {
    pub fn parse(value: &str) -> Option<Self> {
        match value.to_ascii_lowercase().as_str() {
            "sentence" => Some(Self::Sentence),
            "cut5" => Some(Self::Cut5),
            _ => None,
        }
    }
}

/// Split only at sentence-ending punctuation for stable production inference.
pub fn split_sentences(text: &str, min_chars: usize) -> Vec<String> {
    split_sentences_for_language(text, min_chars, Language::Chinese)
}

pub fn split_sentences_for_language(
    text: &str,
    min_chars: usize,
    language: Language,
) -> Vec<String> {
    split_text(text, min_chars, language, SplitMethod::Sentence)
}

/// Split using Python GPT-SoVITS `cut5`, including commas and semicolons.
pub fn split_cut5_for_language(text: &str, min_chars: usize, language: Language) -> Vec<String> {
    split_text(text, min_chars, language, SplitMethod::Cut5)
}

pub(super) fn split_text(
    text: &str,
    min_chars: usize,
    language: Language,
    method: SplitMethod,
) -> Vec<String> {
    const SENTENCE_DELIMITERS: &[char] = &['.', '?', '!', '。', '？', '！', '…', '\n'];
    const SENTENCE_SOFT_DELIMITERS: &[char] = &[',', ';', ':', '、', '，', '；', '：'];
    const CUT5_DELIMITERS: &[char] = &[
        ',', '.', ';', '?', '!', '、', '，', '。', '？', '！', '；', '：', ':', '…', '\n',
    ];
    let delimiters = match method {
        SplitMethod::Sentence => SENTENCE_DELIMITERS,
        SplitMethod::Cut5 => CUT5_DELIMITERS,
    };

    let normalized = match method {
        SplitMethod::Sentence => text.to_string(),
        SplitMethod::Cut5 => text.replace("……", "。").replace("——", "，"),
    };
    let split_lang = effective_split_language(&normalized, language);
    let chars: Vec<char> = normalized.chars().collect();
    let mut sentences: Vec<String> = Vec::new();
    let mut current = String::new();
    let mut pending_boundary = false;
    let soft_split_chars = soft_split_chars(split_lang);
    let hard_split_chars = hard_split_chars(split_lang);

    for (index, &ch) in chars.iter().enumerate() {
        current.push(ch);

        if pending_boundary {
            if chars
                .get(index + 1)
                .is_some_and(|next| is_closing_punctuation(*next))
            {
                continue;
            }
            pending_boundary = false;
            flush_chunk(&mut current, &mut sentences);
            continue;
        }

        let protected_punct = is_protected_punctuation(&chars, index);
        let current_chars = current.chars().count();
        let sentence_boundary = delimiters.contains(&ch) && !protected_punct;
        let soft_boundary = method == SplitMethod::Sentence
            && SENTENCE_SOFT_DELIMITERS.contains(&ch)
            && !protected_punct
            && current_chars >= soft_split_chars;
        // Keep an immediately following sentence stop with this chunk rather
        // than dropping it later as a punctuation-only fragment.
        let hard_boundary = method == SplitMethod::Sentence
            && current_chars >= hard_split_chars
            && !chars
                .get(index + 1)
                .is_some_and(|next| delimiters.contains(next));

        // On hard wrap, move trailing inline pinyin annotations (`字[xing2]`),
        // structured numeric literals, or ASCII words intact to the next chunk.
        if hard_boundary
            && !sentence_boundary
            && !soft_boundary
            && let Some(split_byte) = hard_wrap_pullback_start(&current, &chars, index)
        {
            let tail = current.split_off(split_byte);
            flush_chunk(&mut current, &mut sentences);
            current = tail;
            continue;
        }

        if (sentence_boundary || soft_boundary || hard_boundary) && !current.trim().is_empty() {
            if (sentence_boundary || soft_boundary)
                && ch != '\n'
                && chars
                    .get(index + 1)
                    .is_some_and(|next| is_closing_punctuation(*next))
            {
                pending_boundary = true;
                continue;
            }
            flush_chunk(&mut current, &mut sentences);
        }
    }
    let mut tail = current.trim().to_string();
    if tail.chars().any(char::is_alphanumeric) {
        if !ends_with_terminal_delimiter(&tail, delimiters) {
            tail.push(if split_lang == Language::English {
                '.'
            } else {
                '。'
            });
        }
        sentences.push(tail);
    }

    let mut merged: Vec<String> = Vec::new();
    let mut acc = String::new();
    for s in sentences {
        push_merged_chunk(&mut acc, &s);
        if acc.chars().count() >= min_chars {
            merged.push(acc.trim().to_string());
            acc.clear();
        }
    }
    if !acc.trim().is_empty() {
        let acc_trimmed = acc.trim();
        if let Some(last) = merged.last_mut() {
            let extra_space = usize::from(
                last.chars()
                    .last()
                    .zip(acc_trimmed.chars().next())
                    .is_some_and(|(prev, next)| needs_inter_chunk_space(prev, next)),
            );
            let merged_chars = last.chars().count() + extra_space + acc_trimmed.chars().count();
            if merged_chars <= hard_split_chars {
                push_merged_chunk(last, acc_trimmed);
            } else {
                merged.push(acc_trimmed.to_string());
            }
        } else {
            merged.push(acc_trimmed.to_string());
        }
    }

    merged
}

fn flush_chunk(current: &mut String, sentences: &mut Vec<String>) {
    let trimmed = current.trim();
    if trimmed.chars().any(char::is_alphanumeric) {
        sentences.push(trimmed.to_string());
    }
    current.clear();
}

fn ends_with_terminal_delimiter(text: &str, delimiters: &[char]) -> bool {
    let mut iter = text.chars().rev().peekable();
    while iter.peek().is_some_and(|ch| is_closing_punctuation(*ch)) {
        iter.next();
    }
    iter.next().is_some_and(|ch| delimiters.contains(&ch))
}

fn effective_split_language(text: &str, language: Language) -> Language {
    if language == Language::Auto
        && !text.chars().any(is_cjk)
        && text.chars().any(|ch| ch.is_ascii_alphabetic())
    {
        Language::English
    } else {
        language
    }
}

fn is_cjk(ch: char) -> bool {
    matches!(
        ch as u32,
        0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF | 0x20000..=0x2A6DF
    )
}

fn is_decimal_digit(ch: char) -> bool {
    ch.is_ascii_digit() || matches!(ch, '０'..='９')
}

fn is_closing_punctuation(ch: char) -> bool {
    matches!(
        ch,
        '”' | '’' | '」' | '』' | '》' | '】' | '）' | ')' | ']' | '"'
    )
}

fn is_protected_punctuation(chars: &[char], index: usize) -> bool {
    let ch = chars[index];
    // Decimal points, dotted versions (1.4.0), and IPv4 segments.
    if matches!(ch, '.' | '．')
        && index > 0
        && index + 1 < chars.len()
        && is_decimal_digit(chars[index - 1])
        && is_decimal_digit(chars[index + 1])
    {
        return true;
    }
    // Clock times (19:30, 09:05:08, 14：30) and numeric ratios.
    if matches!(ch, ':' | '：')
        && index > 0
        && index + 1 < chars.len()
        && is_decimal_digit(chars[index - 1])
        && is_decimal_digit(chars[index + 1])
    {
        return true;
    }
    // Thousands-grouped numbers (1,234 / ¥1,299.00).
    if matches!(ch, ',' | '，') && is_thousands_comma(chars, index) {
        return true;
    }
    // Abbreviations such as a.m., p.m., e.g., i.e., Mr., Dr., Prof., vs., etc., 等., 例.
    if ch == '.' && is_abbreviation_dot(chars, index) {
        return true;
    }
    false
}

fn is_thousands_comma(chars: &[char], index: usize) -> bool {
    index > 0
        && is_decimal_digit(chars[index - 1])
        && index + 3 < chars.len()
        && is_decimal_digit(chars[index + 1])
        && is_decimal_digit(chars[index + 2])
        && is_decimal_digit(chars[index + 3])
        && !chars.get(index + 4).is_some_and(|ch| is_decimal_digit(*ch))
}

fn is_abbreviation_dot(chars: &[char], index: usize) -> bool {
    // First dot of two-letter dotted abbreviations: a.m., p.m., e.g., i.e.
    if index >= 1
        && index + 2 < chars.len()
        && chars[index + 2] == '.'
        && (index == 1 || !chars[index - 2].is_ascii_alphabetic())
    {
        let pair = (
            chars[index - 1].to_ascii_lowercase(),
            chars[index + 1].to_ascii_lowercase(),
        );
        if matches!(pair, ('a', 'm') | ('p', 'm') | ('e', 'g') | ('i', 'e')) {
            return true;
        }
    }

    // Second dot of a.m. / p.m. / e.g. / i.e.
    if index >= 3
        && chars[index - 2] == '.'
        && (index == 3 || !chars[index - 4].is_ascii_alphabetic())
    {
        let pair = (
            chars[index - 3].to_ascii_lowercase(),
            chars[index - 1].to_ascii_lowercase(),
        );
        if matches!(pair, ('e', 'g') | ('i', 'e')) {
            return has_following_non_newline(chars, index);
        }
        if matches!(pair, ('a', 'm') | ('p', 'm')) {
            return continues_same_sentence(chars, index);
        }
    }

    // Chinese abbreviations normalized by TextNormalizer (等., 例.).
    if index >= 1
        && matches!(chars[index - 1], '等' | '例')
        && has_following_non_newline(chars, index)
    {
        return true;
    }

    // English title / common abbreviations (Mr., Mrs., Ms., Dr., Prof., Sr., Jr., St., vs., etc.).
    let mut word_start = index;
    while word_start > 0 && chars[word_start - 1].is_ascii_alphabetic() {
        word_start -= 1;
    }
    if word_start == index || (word_start > 0 && chars[word_start - 1] == '.') {
        return false;
    }
    let word: String = chars[word_start..index]
        .iter()
        .map(char::to_ascii_lowercase)
        .collect();
    match word.as_str() {
        "mr" | "mrs" | "ms" | "dr" | "prof" | "sr" | "jr" | "st" | "vs" => {
            has_following_non_newline(chars, index)
        }
        "etc" => continues_same_sentence(chars, index),
        _ => false,
    }
}

fn has_following_non_newline(chars: &[char], index: usize) -> bool {
    let mut next = index + 1;
    while let Some(&ch) = chars.get(next) {
        if ch == '\n' {
            return false;
        }
        if !ch.is_whitespace() {
            return true;
        }
        next += 1;
    }
    false
}

/// True when the text after an abbreviation dot (e.g. `a.m.`, `etc.`) continues
/// the same sentence rather than starting a new capitalized sentence.
fn continues_same_sentence(chars: &[char], index: usize) -> bool {
    let Some(&immediate) = chars.get(index + 1) else {
        return false;
    };
    if matches!(
        immediate,
        ',' | ';' | ':' | '，' | '；' | '：' | ')' | ']' | '）'
    ) {
        return true;
    }
    if !immediate.is_whitespace() || immediate == '\n' {
        return false;
    }
    let mut next = index + 1;
    while let Some(&ch) = chars.get(next) {
        if ch == '\n' {
            return false;
        }
        if !ch.is_whitespace() {
            return ch.is_ascii_lowercase() || is_cjk(ch);
        }
        next += 1;
    }
    false
}

fn hard_wrap_pullback_start(current: &str, chars: &[char], index: usize) -> Option<usize> {
    // 1. Protect inline pinyin annotations (`字[xing2]`) from splitting before or inside `[...]`.
    if chars.get(index + 1) == Some(&'[') && has_closing_pinyin_bracket(chars, index + 2) {
        let (last_start, _) = current.char_indices().next_back()?;
        return (last_start > 0).then_some(last_start);
    }
    if let Some(open_byte) = current.rfind('[')
        && current[open_byte..].find(']').is_none()
        && has_closing_pinyin_bracket(chars, index + 1)
    {
        // Include the immediately preceding annotated character with `[...]`.
        let split_byte = current[..open_byte]
            .char_indices()
            .next_back()
            .map_or(open_byte, |(pos, _)| pos);
        return (split_byte > 0).then_some(split_byte);
    }

    // 2. Protect structured tokens (numbers, dates, times, currency, temperatures,
    // versions, phones) and ASCII words from splitting mid-token.
    let ch = chars[index];
    if ch.is_whitespace() && !is_number_unit_space(chars, index) {
        return None;
    }
    let next_continues = match chars.get(index + 1).copied() {
        Some(next) if is_atomic_token_char(next) => true,
        Some(' ') => is_number_unit_space(chars, index + 1),
        _ => false,
    };
    if !next_continues {
        return None;
    }

    let positions: Vec<(usize, char)> = current.char_indices().collect();
    let mut pos = positions.len();
    while pos > 0 {
        let prev_ch = positions[pos - 1].1;
        if is_atomic_token_char(prev_ch) || is_currency_prefix(prev_ch) {
            pos -= 1;
            continue;
        }
        // Keep `"50 %"` / `"26 °C"` numeric-unit spacing intact.
        if prev_ch == ' '
            && pos >= 2
            && is_decimal_digit(positions[pos - 2].1)
            && positions
                .get(pos)
                .map(|(_, c)| *c)
                .or_else(|| chars.get(index + 1).copied())
                .is_some_and(is_spaced_unit_char)
        {
            pos -= 1;
            continue;
        }
        break;
    }
    if pos == positions.len() {
        return None;
    }
    let start_byte = positions[pos].0;
    (start_byte > 0).then_some(start_byte)
}

fn has_closing_pinyin_bracket(chars: &[char], start: usize) -> bool {
    let limit = (start + 16).min(chars.len());
    for &ch in &chars[start..limit] {
        if ch == ']' {
            return true;
        }
        if !ch.is_ascii_alphanumeric() {
            return false;
        }
    }
    false
}

fn is_spaced_unit_char(ch: char) -> bool {
    matches!(ch, '%' | '％' | '°' | '℃' | '℉')
}

fn is_number_unit_space(chars: &[char], space_index: usize) -> bool {
    space_index > 0
        && chars.get(space_index) == Some(&' ')
        && is_decimal_digit(chars[space_index - 1])
        && chars
            .get(space_index + 1)
            .copied()
            .is_some_and(is_spaced_unit_char)
}

fn is_currency_prefix(ch: char) -> bool {
    matches!(ch, '¥' | '￥' | '$' | '€' | '£')
}

fn is_atomic_token_char(ch: char) -> bool {
    is_decimal_digit(ch)
        || ch.is_ascii_alphabetic()
        || matches!(
            ch,
            '.' | '．'
                | ':'
                | '：'
                | '/'
                | ','
                | '，'
                | '+'
                | '＋'
                | '-'
                | '－'
                | '−'
                | '%'
                | '％'
                | '°'
                | '℃'
                | '℉'
                | '\''
                | '_'
        )
}

fn push_merged_chunk(dst: &mut String, piece: &str) {
    let piece = piece.trim();
    if piece.is_empty() {
        return;
    }
    if let (Some(prev), Some(next)) = (dst.chars().last(), piece.chars().next())
        && needs_inter_chunk_space(prev, next)
    {
        dst.push(' ');
    }
    dst.push_str(piece);
}

fn needs_inter_chunk_space(prev: char, next: char) -> bool {
    let prev_ascii_end = prev.is_ascii_alphanumeric()
        || matches!(
            prev,
            '.' | '!' | '?' | ',' | ';' | ':' | ')' | ']' | '"' | '\''
        );
    let next_ascii_start =
        next.is_ascii_alphanumeric() || matches!(next, '(' | '[' | '"' | '\'' | '$' | '€' | '£');
    prev_ascii_end && next_ascii_start
}

fn soft_split_chars(language: Language) -> usize {
    match language {
        Language::English => 80,
        Language::Chinese
        | Language::Japanese
        | Language::Korean
        | Language::Cantonese
        | Language::Auto => 32,
    }
}

fn hard_split_chars(language: Language) -> usize {
    match language {
        Language::English => 140,
        Language::Chinese
        | Language::Japanese
        | Language::Korean
        | Language::Cantonese
        | Language::Auto => 60,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cut5_keeps_decimal_numbers_together() {
        let chunks = split_cut5_for_language("value is 3.14, then stop", 1, Language::English);

        assert_eq!(chunks, vec!["value is 3.14,", "then stop."]);
    }

    #[test]
    fn sentence_and_cut5_keep_fullwidth_decimals_together() {
        for method in [SplitMethod::Sentence, SplitMethod::Cut5] {
            let chunks = split_text("数值３.１４。误差0.05%。", 1, Language::Chinese, method);
            assert_eq!(chunks, vec!["数值３.１４。", "误差0.05%。"]);
        }
    }

    #[test]
    fn hard_wrap_keeps_numeric_literals_together() {
        for number in [
            "50%",
            "50 %",
            "3.140",
            "-3.5",
            "+12.5%",
            "５０％",
            "３.１４",
        ] {
            for prefix_len in 55..60 {
                let prefix = "字".repeat(prefix_len);
                let text = format!("{prefix}{number}。下一句话。");
                let chunks = split_sentences_for_language(&text, 1, Language::Chinese);
                assert!(
                    chunks.iter().any(|chunk| chunk.contains(number)),
                    "{chunks:?}"
                );
                assert!(
                    chunks.iter().all(|chunk| chunk.chars().count() <= 61),
                    "{number} at {prefix_len}: {chunks:?}"
                );
                assert_eq!(chunks.concat(), text);
            }
        }
    }

    #[test]
    fn hard_wrap_still_bounds_an_overlong_numeric_chunk() {
        let text = "5".repeat(150);
        let chunks = split_sentences_for_language(&text, 1, Language::Chinese);
        assert!(chunks.iter().all(|chunk| chunk.chars().count() <= 60));
        assert_eq!(chunks.concat(), format!("{text}。"));
    }

    #[test]
    fn sentence_split_adds_language_appropriate_tail_punctuation() {
        assert_eq!(
            split_sentences_for_language("hello world", 1, Language::English),
            vec!["hello world."]
        );
        assert_eq!(
            split_sentences_for_language("hello world", 1, Language::Chinese),
            vec!["hello world。"]
        );
        assert_eq!(
            split_sentences_for_language("hello world", 1, Language::Auto),
            vec!["hello world."]
        );
        assert_eq!(
            split_sentences_for_language("你好世界", 1, Language::Auto),
            vec!["你好世界。"]
        );
    }

    #[test]
    fn sentence_split_breaks_long_chinese_comma_clauses() {
        let text = "这是一个很长的中文段落，它中间只有逗号和顿号，却没有句号，所以不能整段送进模型，否则长文本合成时容易吞字或者变成哼唱。";

        let chunks = split_sentences_for_language(text, 12, Language::Chinese);

        assert!(chunks.len() > 1);
        assert!(chunks.iter().all(|chunk| chunk.chars().count() <= 80));
        assert_eq!(chunks.concat(), text);
    }

    #[test]
    fn sentence_split_hard_wraps_long_text_without_punctuation() {
        let text = "这是一段完全没有任何标点符号的长文本它需要被安全切开否则会作为一个过长片段进入模型导致生成结果不稳定而且在真实的长段语音合成请求中这类输入并不少见";

        let chunks = split_sentences_for_language(text, 12, Language::Chinese);

        assert!(chunks.len() > 1);
        assert!(chunks.iter().all(|chunk| chunk.chars().count() <= 61));
        assert_eq!(chunks.concat(), format!("{text}。"));
    }

    #[test]
    fn keeps_clock_times_and_thousands_commas_intact() {
        for method in [SplitMethod::Sentence, SplitMethod::Cut5] {
            let chunks = split_text(
                "今天下午19:30准时开始，预计观众1,234人，预算¥12,500.00，提醒时间14：30。",
                1,
                Language::Chinese,
                method,
            );
            assert!(chunks.iter().any(|c| c.contains("19:30")), "{chunks:?}");
            assert!(chunks.iter().any(|c| c.contains("1,234")), "{chunks:?}");
            assert!(
                chunks.iter().any(|c| c.contains("¥12,500.00")),
                "{chunks:?}"
            );
            assert!(chunks.iter().any(|c| c.contains("14：30")), "{chunks:?}");
        }

        // Long Chinese clause crossing the 32-char soft limit right at a time/thousands separator.
        let long_clause = "这是一段超过三十二个字的中文介绍并且正好在后面出现会议时间19:30以及总人数1,234人，请大家准时参加。";
        let chunks = split_sentences_for_language(long_clause, 1, Language::Chinese);
        assert!(chunks.iter().any(|c| c.contains("19:30")), "{chunks:?}");
        assert!(chunks.iter().any(|c| c.contains("1,234")), "{chunks:?}");

        // Non-thousands lists like 1,2,3 still split normally under cut5.
        let list_chunks = split_cut5_for_language("选项1,2,3", 1, Language::Chinese);
        assert_eq!(list_chunks, vec!["选项1,", "2,", "3。"]);
    }

    #[test]
    fn drops_stray_duplicate_punctuation_after_chinese_stops() {
        let chunks = split_sentences_for_language("你好！. 今天天气不错。.", 1, Language::Chinese);
        assert_eq!(chunks, vec!["你好！", "今天天气不错。"]);
    }

    #[test]
    fn keeps_abbreviations_and_merges_english_sentences_with_space() {
        let chunks = split_sentences_for_language(
            "Meet Dr. Smith at 9:30 a.m. in room 4. Then call Mr. Lee.",
            1,
            Language::English,
        );
        assert_eq!(
            chunks,
            vec![
                "Meet Dr. Smith at 9:30 a.m. in room 4.",
                "Then call Mr. Lee."
            ]
        );

        let with_comma = split_sentences_for_language(
            "At 9:30 a.m., we depart. Arrive at 5:00 p.m. The bus waits.",
            1,
            Language::English,
        );
        assert_eq!(
            with_comma,
            vec![
                "At 9:30 a.m., we depart.",
                "Arrive at 5:00 p.m.",
                "The bus waits."
            ]
        );

        // Short English sentences merged under min_chars must keep inter-sentence spacing.
        let merged = split_sentences_for_language("Hi. How are you?", 12, Language::English);
        assert_eq!(merged, vec!["Hi. How are you?"]);
    }

    #[test]
    fn keeps_closing_quotes_attached_to_their_sentence() {
        let chunks = split_sentences_for_language(
            "他说：“今天天气不错。”然后转身走了。",
            1,
            Language::Chinese,
        );
        assert_eq!(chunks, vec!["他说：“今天天气不错。”", "然后转身走了。"]);

        let en = split_sentences_for_language("\"Hello!\" She smiled.", 1, Language::English);
        assert_eq!(en, vec!["\"Hello!\"", "She smiled."]);
    }

    #[test]
    fn auto_language_uses_english_limits_for_pure_english_text() {
        let text = "This is a clean eighty five character English sentence without internal commas or pauses.";
        let chunks = split_sentences_for_language(text, 12, Language::Auto);
        assert_eq!(chunks, vec![text]);
    }

    #[test]
    fn hard_wrap_keeps_inline_pinyin_structured_tokens_and_english_words_intact() {
        for token in [
            "行[xing2]",
            "2026-12-06",
            "19:30",
            "¥1,299.50",
            "26°C",
            "v1.4.0",
            "400-800-1234",
            "configuration",
        ] {
            for prefix_len in 52..60 {
                let prefix = "字".repeat(prefix_len);
                let text = format!("{prefix}{token}。下一句话。");
                let chunks = split_sentences_for_language(&text, 1, Language::Chinese);
                assert!(
                    chunks.iter().any(|chunk| chunk.contains(token)),
                    "token {token} was split at prefix_len={prefix_len}: {chunks:?}"
                );
                assert_eq!(chunks.concat(), text);
            }
        }
    }
}
