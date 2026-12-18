//! Text Frontend Module
//!
//! Handles text normalization, language detection, and grapheme-to-phoneme conversion

pub mod g2p;
pub mod lang_detect;
pub mod normalizer;
mod polyphone;
pub mod symbols;
pub mod tone_sandhi;

pub use g2p::G2PConverter;
pub use lang_detect::LanguageDetector;
pub use normalizer::TextNormalizer;
pub use symbols::SymbolTable;

use crate::{Language, Result};
use g2p::{PinyinOverride, parse_pinyin_override};
use std::borrow::Cow;

#[derive(Debug, Clone)]
struct RawPinyinOverride {
    clean_index: usize,
    ch: char,
    pinyin: PinyinOverride,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ModelSegment {
    /// Phoneme-bearing Chinese characters and punctuation aligned 1-to-1 with `word2ph`.
    Chinese {
        text: String,
        word2ph: Vec<usize>,
        phone_len: usize,
    },
    /// English phonemes conditioned on zero BERT input (leaving `bert_proj.bias`).
    English { phone_len: usize },
}

pub(crate) struct ModelText {
    pub(crate) phones: Vec<usize>,
    pub(crate) word2ph: Vec<usize>,
    pub(crate) normalized: String,
    pub(crate) language: Language,
    pub(crate) segments: Vec<ModelSegment>,
}

/// Text frontend processor
#[derive(Debug)]
pub struct TextFrontend {
    normalizer: TextNormalizer,
    language_detector: LanguageDetector,
    g2p_converter: G2PConverter,
    symbol_table: SymbolTable,
}

impl TextFrontend {
    /// Create a new text frontend processor
    pub fn new() -> Result<Self> {
        Ok(Self {
            normalizer: TextNormalizer::new(),
            language_detector: LanguageDetector::new()?,
            g2p_converter: G2PConverter::new()?,
            symbol_table: SymbolTable::new(),
        })
    }

    /// Process text and return phoneme sequence
    pub fn process(&self, text: &str, language: Language) -> Result<Vec<usize>> {
        let (normalized, detected_lang, pinyin_overrides) =
            self.normalize_for_model(text, language)?;

        let phonemes = if detected_lang == Language::Chinese && !pinyin_overrides.is_empty() {
            self.g2p_converter
                .convert_chinese_with_word2ph_and_overrides(&normalized, &pinyin_overrides)?
                .0
        } else {
            self.g2p_converter.convert(&normalized, detected_lang)?
        };
        let ids = self.symbol_table.encode(&phonemes)?;

        Ok(ids)
    }

    /// Process text and return (phoneme_ids, word2ph) for proper BERT alignment.
    ///
    /// `word2ph[i]` = number of phonemes for BERT content token i.
    /// Chinese provides these counts; English returns an empty map and uses zero BERT input in synthesis.
    pub fn process_with_word2ph(
        &self,
        text: &str,
        language: Language,
    ) -> Result<(Vec<usize>, Vec<usize>)> {
        let (ids, word2ph, _) = self.process_with_word2ph_and_text(text, language)?;
        Ok((ids, word2ph))
    }

    /// Process text for inference and return the exact normalized text used by G2P.
    ///
    /// When the Chinese encoder is used, it must consume this same text to match word2ph.
    pub fn process_with_word2ph_and_text(
        &self,
        text: &str,
        language: Language,
    ) -> Result<(Vec<usize>, Vec<usize>, String)> {
        let t = self.model_text(text, language, false)?;
        Ok((t.phones, t.word2ph, t.normalized))
    }

    pub(crate) fn prepare_sentence(&self, text: &str, language: Language) -> Result<ModelText> {
        self.model_text(text, language, true)
    }

    fn model_text(
        &self,
        text: &str,
        language: Language,
        finish_sentence: bool,
    ) -> Result<ModelText> {
        let (mut normalized, detected_lang, pinyin_overrides) =
            self.normalize_for_model(text, language)?;
        let (mut phonemes, word2ph, mut segments) = match detected_lang {
            Language::Chinese => {
                let g2p = self
                    .g2p_converter
                    .convert_chinese_with_segments_and_overrides(&normalized, &pinyin_overrides)?;
                (g2p.phonemes, g2p.word2ph, g2p.segments)
            }
            _ => (
                self.g2p_converter.convert(&normalized, detected_lang)?,
                Vec::new(),
                Vec::new(),
            ),
        };
        if finish_sentence
            && detected_lang == Language::English
            && !phonemes.is_empty()
            && !phonemes.ends_with(['.', ',', '!', '?', '…', '-'])
        {
            phonemes.push_str(" .");
            normalized.push('.');
        }
        let phones = self.symbol_table.encode(&phonemes)?;
        if detected_lang == Language::English && !phones.is_empty() {
            segments.push(ModelSegment::English {
                phone_len: phones.len(),
            });
        }
        Ok(ModelText {
            phones,
            word2ph,
            normalized,
            language: detected_lang,
            segments,
        })
    }

    /// Get phoneme string from text
    pub fn get_phonemes(&self, text: &str, language: Language) -> Result<String> {
        let (normalized, lang, pinyin_overrides) = self.normalize_for_model(text, language)?;
        if lang == Language::Chinese && !pinyin_overrides.is_empty() {
            Ok(self
                .g2p_converter
                .convert_chinese_with_word2ph_and_overrides(&normalized, &pinyin_overrides)?
                .0)
        } else {
            self.g2p_converter.convert(&normalized, lang)
        }
    }

    fn normalize_for_model(
        &self,
        text: &str,
        language: Language,
    ) -> Result<(String, Language, Vec<Option<PinyinOverride>>)> {
        language.validate_synthesis()?;
        let (clean_text, raw_overrides) = parse_pinyin_overrides(text)?;
        let lang = if language == Language::Auto {
            // Numeric literals and punctuation do not identify a language. Detect
            // the source script before expansion; number-only input defaults to Chinese.
            let script: String = clean_text.chars().filter(|ch| ch.is_alphabetic()).collect();
            // Chinese G2P preserves ASCII words; English G2P can discard Han characters.
            if script.chars().any(is_cjk)
                && script
                    .chars()
                    .all(|ch| is_cjk(ch) || ch.is_ascii_alphabetic())
            {
                Language::Chinese
            } else {
                self.language_detector.detect(&script)?
            }
        } else {
            language
        };
        lang.validate_synthesis()?;
        let mut normalized = self.normalizer.normalize_mapped(&clean_text, lang);
        let (normalized, pinyin_overrides) = if lang == Language::Chinese {
            normalized.normalize_chinese_model_text();
            let (normalized, source_indices) = normalized.into_parts();
            let overrides = remap_pinyin_overrides(&source_indices, &raw_overrides)?;
            (normalized, overrides)
        } else {
            (normalized.into_parts().0, Vec::new())
        };
        Ok((normalized, lang, pinyin_overrides))
    }
}

fn parse_pinyin_overrides(text: &str) -> Result<(Cow<'_, str>, Vec<RawPinyinOverride>)> {
    if !text.contains('[') {
        return Ok((Cow::Borrowed(text), Vec::new()));
    }
    let chars: Vec<char> = text.chars().collect();
    let mut clean = String::new();
    let mut overrides = Vec::new();
    let mut clean_index = 0usize;
    let mut i = 0usize;

    while i < chars.len() {
        let ch = chars[i];
        clean.push(ch);
        if i + 1 < chars.len()
            && chars[i + 1] == '['
            && let Some(close_offset) = chars[i + 2..]
                .iter()
                .position(|candidate| *candidate == ']')
        {
            let close = i + 2 + close_offset;
            let marker: String = chars[i + 2..close].iter().collect();
            if is_pinyin_annotation_candidate(&marker) {
                if !is_cjk(ch) {
                    return Err(crate::Error::TextError(format!(
                        "pinyin annotation [{marker}] must follow a Chinese character"
                    )));
                }
                overrides.push(RawPinyinOverride {
                    clean_index,
                    ch,
                    pinyin: parse_pinyin_override(&marker)?,
                });
                i = close + 1;
                clean_index += 1;
                continue;
            }
        }
        clean_index += 1;
        i += 1;
    }

    Ok((Cow::Owned(clean), overrides))
}

fn is_pinyin_annotation_candidate(marker: &str) -> bool {
    marker.chars().last().is_some_and(|ch| ch.is_ascii_digit())
}

fn is_cjk(ch: char) -> bool {
    matches!(ch, '\u{4E00}'..='\u{9FFF}')
}

fn remap_pinyin_overrides(
    source_indices: &[Option<usize>],
    raw_overrides: &[RawPinyinOverride],
) -> Result<Vec<Option<PinyinOverride>>> {
    if raw_overrides.is_empty() {
        return Ok(Vec::new());
    }

    let mut overrides = vec![None; source_indices.len()];

    for raw in raw_overrides {
        let normalized_index = source_indices
            .iter()
            .position(|source| *source == Some(raw.clean_index))
            .ok_or_else(|| {
                crate::Error::TextError(format!(
                    "could not map pinyin annotation for '{}' after text normalization",
                    raw.ch
                ))
            })?;
        overrides[normalized_index] = Some(raw.pinyin.clone());
    }

    Ok(overrides)
}

impl Default for TextFrontend {
    fn default() -> Self {
        Self::new().expect("Failed to initialize TextFrontend")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contextual_polyphones_keep_sandhi_and_word2ph_alignment() -> Result<()> {
        let frontend = TextFrontend::new()?;
        let symbols = SymbolTable::new();
        let mut mismatches = Vec::new();
        for (text, word, ch, expected) in [
            ("请到银行办理业务。", "银行", '行', "h ang2"),
            ("这个行业的同行很多。", "行业", '行', "h ang2"),
            ("这个行业的同行很多。", "同行", '行', "h ang2"),
            ("加上一行代码再出发。", "一行", '行', "h ang2"),
            ("一行人正在行走。", "一行人", '行', "x ing2"),
            ("他的行为很奇怪。", "行为", '行', "x ing2"),
            ("程序需要重新启动。", "重新", '重', "ch ong2"),
            ("请重复这个重要的数值。", "重复", '重', "ch ong2"),
            ("这个重量很重要。", "重量", '重', "zh ong4"),
            ("这个重量很重要。", "重要", '重', "zh ong4"),
            ("等孩子长大以后。", "长大", '长', "zh ang3"),
            ("成长过程中要多读书。", "成长", '长', "zh ang3"),
            ("院长量了桌子的长度。", "院长", '长', "zh ang3"),
            ("院长量了桌子的长度。", "长度", '长', "ch ang2"),
            ("比较两段线的长短。", "长短", '长', "ch ang2"),
            ("带上乐器参加音乐会。", "乐器", '乐', "y ve4"),
            ("带上乐器参加音乐会。", "音乐", '乐', "y ve4"),
            ("她生性乐观，祝她快乐。", "乐观", '乐', "l e4"),
            ("她生性乐观，祝她快乐。", "快乐", '乐', "l e4"),
            ("快着火了，别着急。", "着火", '着', "zh ao2"),
            ("快着火了，别着急。", "着急", '着', "zh ao2"),
            ("飞机准备着陆。", "着陆", '着', "zh uo2"),
            ("他的穿着很讲究。", "穿着", '着', "zh uo2"),
            ("走着走着，他看着前方笑了。", "走着", '着', "zh e5"),
            ("走着走着，他看着前方笑了。", "看着", '着', "zh e5"),
            ("请归还图书并偿还债务。", "归还", '还', "h uan2"),
            ("请归还图书并偿还债务。", "偿还", '还', "h uan2"),
            ("还有几个，还是等等吧。", "还有", '还', "h ai2"),
            ("还有几个，还是等等吧。", "还是", '还', "h ai2"),
            ("这件事需要处理。", "处理", '处', "ch u2"),
            ("两个人相处愉快。", "相处", '处', "ch u3"),
            ("他到处寻找住处。", "到处", '处', "ch u4"),
            ("他到处寻找住处。", "住处", '处', "ch u4"),
            ("头发太长了，去理发吧。", "头发", '发', "f a5"),
            ("头发太长了，去理发吧。", "理发", '发', "f a4"),
            ("我们出发后又有新发现。", "出发", '发', "f a1"),
            ("我们出发后又有新发现。", "发现", '发', "f a1"),
            ("用数字来解释数学。", "数字", '数', "sh u4"),
            ("用数字来解释数学。", "数学", '数', "sh u4"),
            ("星星太多，数不清。", "数不清", '数', "sh u3"),
            ("你再数一数有几个。", "数一数", '数', "sh u3"),
            ("读音需要调整声调。", "调整", '调', "t iao2"),
            ("读音需要调整声调。", "声调", '调', "d iao4"),
            ("子弹和炸弹都在仓库里。", "子弹", '弹', "d an4"),
            ("子弹和炸弹都在仓库里。", "炸弹", '弹', "d an4"),
            ("弹琴时手指要保持弹性。", "弹琴", '弹', "t an2"),
            ("弹琴时手指要保持弹性。", "弹性", '弹', "t an2"),
            ("队长率领大家提高效率。", "率领", '率', "sh uai4"),
            ("队长率领大家提高效率。", "效率", '率', "l v4"),
            ("这个结果出现的概率很低。", "概率", '率', "l v4"),
            ("我读了他的自传和传记。", "自传", '传', "zh uan4"),
            ("我读了他的自传和传记。", "传记", '传', "zh uan4"),
            ("用传统方法传递消息。", "传统", '传', "ch uan2"),
            ("用传统方法传递消息。", "传递", '传', "ch uan2"),
            ("他们宣布投降。", "投降", '降', "x iang2"),
            ("明天降温，气温继续下降。", "降温", '降', "j iang4"),
            ("明天降温，气温继续下降。", "下降", '降', "j iang4"),
            ("睡觉前不用再补午觉。", "睡觉", '觉', "j iao4"),
            ("睡觉前不用再补午觉。", "午觉", '觉', "j iao4"),
            ("我觉得你的感觉很对。", "觉得", '觉', "j ve2"),
            ("我觉得你的感觉很对。", "感觉", '觉', "j ve2"),
            ("那位少年问旁边的少女。", "少年", '少', "sh ao4"),
            ("那位少年问旁边的少女。", "少女", '少', "sh ao4"),
            ("应该减少多少。", "多少", '少', "sh ao5"),
            ("应该减少多少。", "减少", '少', "sh ao3"),
        ] {
            let (ids, word2ph, normalized) =
                frontend.process_with_word2ph_and_text(text, Language::Chinese)?;
            assert_eq!(word2ph.len(), normalized.chars().count(), "{text}");
            assert_eq!(word2ph.iter().sum::<usize>(), ids.len(), "{text}");
            let start = normalized.find(word).unwrap();
            let index =
                normalized[..start].chars().count() + word.chars().position(|c| c == ch).unwrap();
            let begin: usize = word2ph[..index].iter().sum();
            let phones: Vec<_> = ids[begin..begin + word2ph[index]]
                .iter()
                .map(|&id| symbols.get_symbol(id).unwrap())
                .collect();
            let actual = phones.join(" ");
            if actual != expected {
                mismatches.push(format!(
                    "{word} in {text} expected {expected}, got {actual}"
                ));
            }
        }
        assert!(mismatches.is_empty(), "{}", mismatches.join("\n"));
        Ok(())
    }

    #[test]
    fn inline_reading_wins_over_the_lexicon_in_mixed_text() -> Result<()> {
        let frontend = TextFrontend::new()?;
        for text in ["API 2.5 重新开始，头发[fa4]。", "完成长度比对。", "🙂"] {
            let (ids, word2ph, normalized) =
                frontend.process_with_word2ph_and_text(text, Language::Chinese)?;
            assert_eq!(word2ph.len(), normalized.chars().count(), "{text}");
            assert_eq!(word2ph.iter().sum::<usize>(), ids.len(), "{text}");
        }
        let phones = frontend.get_phonemes("头发[fa4]到银行[xing2]。", Language::Chinese)?;
        assert!(
            phones.contains("f a4") && phones.contains("x ing2"),
            "{phones}"
        );
        assert!(
            frontend
                .get_phonemes("完成长度", Language::Chinese)?
                .contains("ch ang2")
        );
        Ok(())
    }

    #[test]
    fn english_inference_keeps_pauses_and_terminates_unpunctuated_transcripts() -> Result<()> {
        let f = TextFrontend::new()?;
        let raw = f.process("Wait", Language::English)?;
        for language in [Language::English, Language::Auto] {
            let t = f.prepare_sentence("Wait", language)?;
            assert_eq!(t.language, Language::English);
            assert_eq!(
                t.phones,
                [raw.as_slice(), &[f.symbol_table.get_id(".").unwrap()]].concat()
            );
            assert_eq!(f.prepare_sentence("Wait.", language)?.phones, t.phones);
            assert_eq!(
                f.prepare_sentence("Wait!", language)?.phones,
                f.process("Wait!", language)?
            );
        }
        assert!(f.prepare_sentence("", Language::English)?.phones.is_empty());
        assert_eq!(
            f.prepare_sentence("你好", Language::Auto)?.phones,
            f.process("你好", Language::Chinese)?
        );
        Ok(())
    }

    #[test]
    fn english_numbers_reach_phonemes_as_english_words() {
        let frontend = TextFrontend::new().unwrap();
        for (input, spoken) in [
            ("Pay 123 dollars", "Pay one hundred twenty three dollars"),
            ("Value 3.14", "Value three point one four"),
            ("Progress 12.5%", "Progress twelve point five percent"),
            ("Code 007", "Code zero zero seven"),
        ] {
            let (ids, _, normalized) = frontend
                .process_with_word2ph_and_text(input, Language::Auto)
                .unwrap();
            assert_eq!(normalized, spoken, "{input}");
            assert_eq!(
                frontend.process(input, Language::English).unwrap(),
                frontend.process(spoken, Language::English).unwrap(),
                "{input}"
            );
            assert_eq!(ids, frontend.process(spoken, Language::English).unwrap());
            assert_eq!(
                frontend.get_phonemes(input, Language::English).unwrap(),
                frontend.get_phonemes(spoken, Language::English).unwrap(),
                "{input}"
            );
        }
    }

    #[test]
    fn auto_keeps_chinese_phones_even_when_english_is_the_majority() {
        let frontend = TextFrontend::new().unwrap();
        for text in [
            "API可用。",
            "HTTP API已就绪。",
            "GPU CPU都正常。",
            "Rust API能用吗？",
            "HTTP API访问银行[hang2]。",
        ] {
            let automatic = frontend
                .process_with_word2ph_and_text(text, Language::Auto)
                .unwrap();
            let expected = frontend
                .process_with_word2ph_and_text(text, Language::Chinese)
                .unwrap();
            assert_eq!(
                automatic, expected,
                "{text}: auto must keep both scripts' phonemes"
            );
            assert_eq!(automatic.1.iter().sum::<usize>(), automatic.0.len());
            assert!(!automatic.1.is_empty());
            for (ch, count) in automatic.2.chars().zip(&automatic.1) {
                if is_cjk(ch) {
                    assert!(*count > 0, "{text}: missing phones for {ch}");
                }
            }
        }
    }

    #[test]
    fn mixed_auto_routing_preserves_explicit_languages() {
        let frontend = TextFrontend::new().unwrap();
        for (text, language) in [
            ("The API is ready.", Language::English),
            ("服务已经就绪。", Language::Chinese),
        ] {
            assert_eq!(
                frontend
                    .process_with_word2ph_and_text(text, Language::Auto)
                    .unwrap(),
                frontend
                    .process_with_word2ph_and_text(text, language)
                    .unwrap(),
                "{text}"
            );
        }
        let text = "HTTP API已就绪。";
        let explicit = frontend
            .process_with_word2ph_and_text(text, Language::English)
            .unwrap();
        assert!(explicit.1.is_empty());
        assert_ne!(
            explicit,
            frontend
                .process_with_word2ph_and_text(text, Language::Auto)
                .unwrap()
        );
    }

    #[test]
    fn rejects_unsupported_explicit_and_detected_languages() {
        let frontend = TextFrontend::new().unwrap();
        for (text, language, code) in [
            ("APIこんにちは", Language::Auto, "ja"),
            ("API안녕하세요", Language::Auto, "ko"),
            ("こんにちは", Language::Japanese, "ja"),
            ("안녕하세요", Language::Korean, "ko"),
            ("你好", Language::Cantonese, "yue"),
        ] {
            let error = frontend
                .process_with_word2ph_and_text(text, language)
                .unwrap_err();
            assert!(matches!(error, crate::Error::TextError(message)
                if message.contains(code) && message.contains("auto (zh/en)")));
        }
    }

    #[test]
    fn test_chinese_alignment_uses_normalized_punctuation() {
        let frontend = TextFrontend::new().unwrap();
        let text = "中道崩殂，今天下三分。";
        let (ids, word2ph, normalized) = frontend
            .process_with_word2ph_and_text(text, Language::Chinese)
            .unwrap();

        assert_eq!(normalized, "中道崩殂,今天下三分.");
        assert_eq!(word2ph.len(), normalized.chars().count());
        assert_eq!(word2ph[4], 1);
        assert_eq!(word2ph.last(), Some(&1));
        assert_eq!(word2ph.iter().sum::<usize>(), ids.len());
    }

    #[test]
    fn pinyin_annotations_override_chinese_g2p_and_are_removed_from_model_text() {
        let frontend = TextFrontend::new().unwrap();

        let phones = frontend
            .get_phonemes("好[hao4]学", Language::Chinese)
            .unwrap();
        let (ids, word2ph, normalized) = frontend
            .process_with_word2ph_and_text("好[hao4]学", Language::Chinese)
            .unwrap();

        assert_eq!(normalized, "好学");
        assert!(phones.starts_with("h ao4"), "{phones}");
        assert_eq!(word2ph.len(), normalized.chars().count());
        assert_eq!(word2ph.iter().sum::<usize>(), ids.len());
    }

    #[test]
    fn pinyin_annotations_support_vowel_v_and_light_tone() {
        let frontend = TextFrontend::new().unwrap();

        let phones = frontend
            .get_phonemes("女[nv3]的[de5]", Language::Chinese)
            .unwrap();

        assert!(phones.contains("n v3"), "{phones}");
        assert!(phones.contains("d e5"), "{phones}");
    }

    #[test]
    fn pinyin_annotations_reject_invalid_tones() {
        let frontend = TextFrontend::new().unwrap();

        let err = frontend
            .get_phonemes("好[hao9]", Language::Chinese)
            .unwrap_err()
            .to_string();

        assert!(err.contains("unsupported tone"));
    }

    #[test]
    fn numeric_expansion_keeps_annotations_on_original_characters() {
        let frontend = TextFrontend::new().unwrap();
        for (input, expected, annotated_index, tone) in [
            ("1一[yi1]", "一一", 1, 1),
            ("50%分[fen4]成", "百分之五十分成", 5, 4),
            ("0.5点[dian3]", "零点五点", 3, 3),
            ("100百[bai2]", "一百百", 2, 2),
        ] {
            let (normalized, _, overrides) = frontend
                .normalize_for_model(input, Language::Chinese)
                .unwrap();
            assert_eq!(normalized, expected, "{input}");
            assert_eq!(overrides.iter().flatten().count(), 1, "{input}");
            assert_eq!(overrides[annotated_index].as_ref().unwrap().tone, tone);
        }
    }

    #[test]
    fn numeric_expansion_preserves_bert_phone_alignment() {
        let frontend = TextFrontend::new().unwrap();
        let (ids, word2ph, normalized) = frontend
            .process_with_word2ph_and_text("50%分[fen4]成，数值3.14。", Language::Chinese)
            .unwrap();
        assert_eq!(normalized, "百分之五十分成,数值三点一四.");
        assert_eq!(word2ph.len(), normalized.chars().count());
        assert_eq!(word2ph.iter().sum::<usize>(), ids.len());
        assert!(word2ph.iter().all(|count| *count > 0));
    }

    #[test]
    fn annotation_positions_survive_whitespace_abbreviations_and_replacements() {
        let frontend = TextFrontend::new().unwrap();
        let (normalized, _, overrides) = frontend
            .normalize_for_model(
                "  嗯[en2]... Mr. 好[hao4]  50%分[fen4] 等[deng3]. 等[deng4]。",
                Language::Chinese,
            )
            .unwrap();
        assert_eq!(normalized, "恩… Mister  好 百分之五十分 等等 等.");
        let annotated: Vec<_> = normalized
            .chars()
            .zip(overrides)
            .filter_map(|(ch, pinyin)| pinyin.map(|p| (ch, p.base, p.tone)))
            .collect();
        assert_eq!(
            annotated,
            vec![
                ('恩', "en".into(), 2),
                ('好', "hao".into(), 4),
                ('分', "fen".into(), 4),
                ('等', "deng".into(), 3),
                ('等', "deng".into(), 4),
            ]
        );
    }

    #[test]
    fn numeric_annotations_reach_the_intended_phoneme_span() {
        let frontend = TextFrontend::new().unwrap();
        let (ids, word2ph, _) = frontend
            .process_with_word2ph_and_text("50%分[fen4]成", Language::Chinese)
            .unwrap();
        let start = word2ph[..5].iter().sum::<usize>();
        let expected = frontend.process("分[fen4]", Language::Chinese).unwrap();
        assert_eq!(&ids[start..start + word2ph[5]], &expected);
        let end_of_first_fen = word2ph[..2].iter().sum::<usize>();
        let expected = frontend.process("分[fen1]", Language::Chinese).unwrap();
        assert_eq!(&ids[word2ph[0]..end_of_first_fen], &expected);
    }

    #[test]
    fn everyday_normalization_preserves_word2ph_and_pinyin_annotations() {
        let frontend = TextFrontend::new().unwrap();
        let (ids, word2ph, normalized) = frontend
            .process_with_word2ph_and_text(
                "2026-12-06 19:30在银行[hang2]转账¥99.50，升级到v1.4.0，室温26°C。",
                Language::Chinese,
            )
            .unwrap();
        assert_eq!(
            normalized,
            "二零二六年十二月六日 十九点三十分在银行转账九十九点五元,升级到v一点四点零,室温二十六摄氏度."
        );
        assert_eq!(word2ph.iter().sum::<usize>(), ids.len());

        let (en_ids, _, en_norm) = frontend
            .process_with_word2ph_and_text(
                "On 2026-12-06 at 9:30 AM, pay $12.50 at 26°C.",
                Language::English,
            )
            .unwrap();
        assert!(!en_ids.is_empty());
        assert!(en_norm.contains("December sixth twenty twenty six"));
        assert!(en_norm.contains("nine thirty a m"));
        assert!(en_norm.contains("twelve dollars and fifty cents"));
        assert!(en_norm.contains("twenty six degrees Celsius"));
    }

    #[test]
    fn language_is_resolved_before_number_expansion() {
        let frontend = TextFrontend::new().unwrap();
        for (input, requested, expected_lang, expected) in [
            ("50%", Language::English, Language::English, "fifty percent"),
            (
                "value 3.14",
                Language::Auto,
                Language::English,
                "value three point one four",
            ),
            (
                "音量50%",
                Language::Auto,
                Language::Chinese,
                "音量百分之五十",
            ),
            ("50%", Language::Auto, Language::Chinese, "百分之五十"),
        ] {
            let (normalized, lang, _) = frontend.normalize_for_model(input, requested).unwrap();
            assert_eq!(lang, expected_lang, "{input}");
            assert_eq!(normalized, expected, "{input}");
        }
    }

    #[test]
    fn prepare_sentence_splits_mixed_text_into_exact_chinese_and_english_segments() -> Result<()> {
        let frontend = TextFrontend::new()?;
        let en_len = |s| frontend.process(s, Language::English).unwrap().len();

        let mixed = frontend.prepare_sentence(
            "今天我们用Python和Rust写一个Hello World程序。",
            Language::Auto,
        )?;
        assert_eq!(
            mixed.segments,
            vec![
                ModelSegment::Chinese {
                    text: "今天我们用".into(),
                    word2ph: vec![2, 2, 2, 2, 2],
                    phone_len: 10,
                },
                ModelSegment::English {
                    phone_len: en_len("Python"),
                },
                ModelSegment::Chinese {
                    text: "和".into(),
                    word2ph: vec![2],
                    phone_len: 2,
                },
                ModelSegment::English {
                    phone_len: en_len("Rust"),
                },
                ModelSegment::Chinese {
                    text: "写一个".into(),
                    word2ph: vec![2, 2, 2],
                    phone_len: 6,
                },
                ModelSegment::English {
                    phone_len: en_len("Hello World"),
                },
                ModelSegment::Chinese {
                    text: "程序.".into(),
                    word2ph: vec![2, 2, 1],
                    phone_len: 5,
                },
            ]
        );
        assert_eq!(
            mixed.segments,
            frontend
                .prepare_sentence(
                    "今天我们用Python和Rust写一个Hello World程序。",
                    Language::Chinese,
                )?
                .segments
        );

        let contractions = frontend.get_phonemes(
            "这个model的performance非常好，I don't think it's slow。",
            Language::Auto,
        )?;
        assert!(contractions.contains("D OW1 N T"), "{contractions}");
        assert!(contractions.contains("IH1 T S"), "{contractions}");
        assert!(
            frontend
                .get_phonemes("我说don’t worry。", Language::Auto)?
                .contains("D OW1 N T")
        );
        let hyphenated = frontend.get_phonemes("这叫state-of-the-art模型。", Language::Auto)?;
        assert!(
            hyphenated.contains(&frontend.get_phonemes("state of the art", Language::English)?),
            "{hyphenated}"
        );
        assert!(!hyphenated.contains(" - "), "{hyphenated}");

        let annotated =
            frontend.prepare_sentence("API 2.5 重新开始，头发[fa4]。", Language::Auto)?;
        assert_eq!(
            annotated.segments,
            vec![
                ModelSegment::English {
                    phone_len: en_len("API"),
                },
                ModelSegment::Chinese {
                    text: "二点五重新开始,头发.".into(),
                    word2ph: vec![2, 2, 2, 2, 2, 2, 2, 1, 2, 2, 1],
                    phone_len: 20,
                },
            ]
        );
        assert!(
            frontend
                .get_phonemes("API 2.5 重新开始，头发[fa4]。", Language::Auto)?
                .contains("f a4")
        );

        let spaced_zh = frontend.prepare_sentence("2026年，你好 \"世界\"！", Language::Chinese)?;
        assert_eq!(
            spaced_zh.segments,
            vec![ModelSegment::Chinese {
                text: "二零二六年,你好世界!".into(),
                word2ph: vec![2, 2, 2, 2, 2, 1, 2, 2, 2, 2, 1],
                phone_len: 20,
            }]
        );

        let ascii_as_zh = frontend.prepare_sentence("Hello world.", Language::Chinese)?;
        assert_eq!(
            ascii_as_zh.segments,
            vec![ModelSegment::English {
                phone_len: en_len("Hello world."),
            }]
        );

        let emoji_only = frontend.prepare_sentence("🙂", Language::Chinese)?;
        assert!(emoji_only.phones.is_empty());
        assert!(emoji_only.segments.is_empty());

        for sample in [
            "今天我们用Python和Rust写一个Hello World程序。",
            "这个model的performance非常好，I don't think it's slow。",
            "HTTP API 已经就绪，请把音量调到50%。",
            "API 2.5 重新开始，头发[fa4]。",
            "2026年，你好 \"世界\"！",
            "升级到v1.4.0，支持AI、iOS和macOS。",
            "Hello world.",
        ] {
            let prepared = frontend.prepare_sentence(sample, Language::Auto)?;
            let total: usize = prepared
                .segments
                .iter()
                .map(|seg| match seg {
                    ModelSegment::Chinese {
                        text,
                        word2ph,
                        phone_len,
                    } => {
                        assert_eq!(word2ph.len(), text.chars().count(), "{sample}: {text}");
                        assert!(word2ph.iter().all(|&c| c > 0), "{sample}: {text}");
                        assert_eq!(word2ph.iter().sum::<usize>(), *phone_len, "{sample}");
                        *phone_len
                    }
                    ModelSegment::English { phone_len } => {
                        assert!(*phone_len > 0, "{sample}");
                        *phone_len
                    }
                })
                .sum();
            assert_eq!(total, prepared.phones.len(), "{sample}");
        }
        Ok(())
    }
}
