//! Chinese readings for numbers, dates, times, currency, temperatures, versions, and phones.

const DIGITS: [char; 10] = ['零', '一', '二', '三', '四', '五', '六', '七', '八', '九'];

fn digit(ch: char) -> char {
    DIGITS[(ch as u8 - b'0') as usize]
}

fn digits_str(chars: &[char]) -> String {
    chars.iter().copied().map(digit).collect()
}

fn parse_u32(chars: &[char]) -> Option<u32> {
    if chars.is_empty() || chars.len() > 9 {
        return None;
    }
    let mut val = 0u32;
    for &ch in chars {
        if !ch.is_ascii_digit() {
            return None;
        }
        val = val * 10 + (ch as u8 - b'0') as u32;
    }
    Some(val)
}

fn cardinal_u32(value: u32) -> String {
    let chars: Vec<char> = value.to_string().chars().collect();
    cardinal(&chars)
}

fn is_left_numeric_boundary(chars: &[char], start: usize) -> bool {
    start == 0
        || !chars[start - 1].is_ascii_alphanumeric()
            && !matches!(chars[start - 1], '.' | '+' | '-' | '%' | '/' | ':' | '：')
}

/// Returns the end character index and spoken form of a structured numeric token.
pub(super) fn expand_at(chars: &[char], start: usize) -> Option<(usize, String)> {
    if let Some(res) = expand_currency(chars, start) {
        return Some(res);
    }
    if let Some(res) = expand_prefixed_version(chars, start) {
        return Some(res);
    }
    if let Some(res) = expand_iso_date(chars, start) {
        return Some(res);
    }
    if let Some(res) = expand_clock_time(chars, start) {
        return Some(res);
    }
    if let Some(res) = expand_dashed_phone(chars, start) {
        return Some(res);
    }

    let sign = matches!(chars[start], '+' | '-')
        && chars.get(start + 1).is_some_and(char::is_ascii_digit)
        && (start == 0
            || !chars[start - 1].is_ascii_alphanumeric()
                && !matches!(chars[start - 1], '.' | '+' | '-' | '%'));
    let number_start = start + usize::from(sign);
    if !chars.get(number_start).is_some_and(char::is_ascii_digit) {
        return None;
    }

    let (integer, mut end, has_thousands) = read_integer_with_thousands(chars, number_start);
    let mut parts: Vec<Vec<char>> = vec![integer];
    while chars.get(end) == Some(&'.') && chars.get(end + 1).is_some_and(char::is_ascii_digit) {
        let fraction_start = end + 1;
        end = fraction_start;
        while chars.get(end).is_some_and(char::is_ascii_digit) {
            end += 1;
        }
        parts.push(chars[fraction_start..end].to_vec());
    }

    // Dotted versions and IPv4 addresses are not decimal values.
    if parts.len() > 2 {
        let mut spoken = if sign {
            chars[start].to_string()
        } else {
            String::new()
        };
        spoken.push_str(
            &parts
                .iter()
                .map(|part| legacy_integer(part))
                .collect::<Vec<_>>()
                .join("."),
        );
        return Some((end, spoken));
    }

    // Check trailing temperature unit (°C / ℃ / °F / ℉).
    if let Some((temp_end, unit)) = match_temperature_unit(chars, end) {
        let mut spoken = String::new();
        if sign {
            spoken.push(if chars[start] == '-' { '负' } else { '正' });
        }
        spoken.push_str(&cardinal(&parts[0]));
        if let Some(fraction) = parts.get(1) {
            spoken.push('点');
            spoken.extend(fraction.iter().copied().map(digit));
        }
        spoken.push_str(unit);
        return Some((temp_end, spoken));
    }

    let mut percent_index = end;
    while chars
        .get(percent_index)
        .is_some_and(|ch| ch.is_whitespace())
    {
        percent_index += 1;
    }
    let percent = chars.get(percent_index) == Some(&'%');
    let mut spoken = String::new();
    if percent {
        spoken.push_str("百分之");
        end = percent_index + 1;
    }
    if sign {
        spoken.push(if chars[start] == '-' { '负' } else { '正' });
    }
    spoken.push_str(&if percent || parts.len() == 2 || has_thousands {
        cardinal(&parts[0])
    } else {
        legacy_integer(&parts[0])
    });
    if let Some(fraction) = parts.get(1) {
        spoken.push('点');
        spoken.extend(fraction.iter().copied().map(digit));
    }
    Some((end, spoken))
}

fn read_integer_with_thousands(chars: &[char], start: usize) -> (Vec<char>, usize, bool) {
    let mut end = start;
    while chars.get(end).is_some_and(char::is_ascii_digit) {
        end += 1;
    }
    let mut integer = chars[start..end].to_vec();
    let mut has_thousands = false;
    if integer.len() <= 3 && (integer.len() == 1 || integer[0] != '0') {
        while matches!(chars.get(end), Some(',' | '，')) {
            let group_start = end + 1;
            let mut group_end = group_start;
            while chars.get(group_end).is_some_and(char::is_ascii_digit) {
                group_end += 1;
            }
            if group_end - group_start != 3 {
                break;
            }
            integer.extend_from_slice(&chars[group_start..group_end]);
            end = group_end;
            has_thousands = true;
        }
    }
    (integer, end, has_thousands)
}

fn match_temperature_unit(chars: &[char], start: usize) -> Option<(usize, &'static str)> {
    let mut idx = start;
    while chars.get(idx).is_some_and(|ch| ch.is_whitespace()) {
        idx += 1;
    }
    match chars.get(idx) {
        Some('℃') => Some((idx + 1, "摄氏度")),
        Some('℉') => Some((idx + 1, "华氏度")),
        Some('°') => match chars.get(idx + 1) {
            Some('C' | 'c') if !chars.get(idx + 2).is_some_and(char::is_ascii_alphanumeric) => {
                Some((idx + 2, "摄氏度"))
            }
            Some('F' | 'f') if !chars.get(idx + 2).is_some_and(char::is_ascii_alphanumeric) => {
                Some((idx + 2, "华氏度"))
            }
            _ => None,
        },
        _ => None,
    }
}

fn expand_currency(chars: &[char], start: usize) -> Option<(usize, String)> {
    let unit = match chars[start] {
        '¥' | '￥' => "元",
        '$' => "美元",
        '€' => "欧元",
        '£' => "英镑",
        _ => return None,
    };
    if !chars.get(start + 1).is_some_and(char::is_ascii_digit) {
        return None;
    }
    let (integer, mut end, _) = read_integer_with_thousands(chars, start + 1);
    let mut fraction: Option<&[char]> = None;
    if chars.get(end) == Some(&'.') && chars.get(end + 1).is_some_and(char::is_ascii_digit) {
        let frac_start = end + 1;
        let mut frac_end = frac_start;
        while chars.get(frac_end).is_some_and(char::is_ascii_digit) {
            frac_end += 1;
        }
        // Reject dotted version-like sequences like `$1.2.3`.
        if chars.get(frac_end) == Some(&'.')
            && chars.get(frac_end + 1).is_some_and(char::is_ascii_digit)
        {
            return None;
        }
        fraction = Some(&chars[frac_start..frac_end]);
        end = frac_end;
    }

    let mut spoken = cardinal(&integer);
    if let Some(frac) = fraction {
        // Trim trailing zeros for natural currency reading (e.g. ¥99.50 -> 九十九点五元, ¥99.00 -> 九十九元).
        let trimmed_len = frac
            .iter()
            .rposition(|&c| c != '0')
            .map_or(0, |pos| pos + 1);
        if trimmed_len > 0 {
            spoken.push('点');
            spoken.extend(frac[..trimmed_len].iter().copied().map(digit));
        }
    }
    if let Some(&scale @ ('万' | '亿')) = chars.get(end) {
        spoken.push(scale);
        end += 1;
    }
    spoken.push_str(unit);
    Some((end, spoken))
}

fn expand_prefixed_version(chars: &[char], start: usize) -> Option<(usize, String)> {
    if !matches!(chars[start], 'v' | 'V') {
        return None;
    }
    if start > 0 && (chars[start - 1].is_ascii_alphanumeric() || chars[start - 1] == '_') {
        return None;
    }
    if !chars.get(start + 1).is_some_and(char::is_ascii_digit) {
        return None;
    }
    let mut end = start + 1;
    let mut parts: Vec<&[char]> = Vec::new();
    loop {
        let seg_start = end;
        while chars.get(end).is_some_and(char::is_ascii_digit) {
            end += 1;
        }
        if end == seg_start {
            return None;
        }
        parts.push(&chars[seg_start..end]);
        if chars.get(end) == Some(&'.') && chars.get(end + 1).is_some_and(char::is_ascii_digit) {
            end += 1;
        } else {
            break;
        }
    }
    if parts.len() < 2 {
        return None;
    }
    let mut spoken = String::new();
    spoken.push(chars[start]);
    for (idx, part) in parts.iter().enumerate() {
        if idx > 0 {
            spoken.push('点');
        }
        spoken.push_str(&legacy_integer(part));
    }
    Some((end, spoken))
}

fn expand_iso_date(chars: &[char], start: usize) -> Option<(usize, String)> {
    if !is_left_numeric_boundary(chars, start) {
        return None;
    }
    // YYYY (4 digits) + sep ('-' or '/') + MM (1-2 digits) + sep + DD (1-2 digits)
    let year_slice = chars.get(start..start + 4)?;
    if !year_slice.iter().all(char::is_ascii_digit) {
        return None;
    }
    let year = parse_u32(year_slice)?;
    if !(1000..=2999).contains(&year) {
        return None;
    }
    let sep = *chars.get(start + 4)?;
    if !matches!(sep, '-' | '/') {
        return None;
    }

    let mut idx = start + 5;
    let m_start = idx;
    while chars.get(idx).is_some_and(char::is_ascii_digit) && idx - m_start < 2 {
        idx += 1;
    }
    let month = parse_u32(&chars[m_start..idx])?;
    if !(1..=12).contains(&month) || chars.get(idx) != Some(&sep) {
        return None;
    }
    idx += 1;

    let d_start = idx;
    while chars.get(idx).is_some_and(char::is_ascii_digit) && idx - d_start < 2 {
        idx += 1;
    }
    let day = parse_u32(&chars[d_start..idx])?;
    if !(1..=31).contains(&day) {
        return None;
    }
    if chars
        .get(idx)
        .is_some_and(|ch| ch.is_ascii_digit() || matches!(ch, '.' | '-' | '/'))
    {
        return None;
    }

    let spoken = format!(
        "{}年{}月{}日",
        digits_str(year_slice),
        cardinal_u32(month),
        cardinal_u32(day)
    );
    Some((idx, spoken))
}

fn expand_clock_time(chars: &[char], start: usize) -> Option<(usize, String)> {
    if !is_left_numeric_boundary(chars, start) {
        return None;
    }
    let mut idx = start;
    while chars.get(idx).is_some_and(char::is_ascii_digit) && idx - start < 2 {
        idx += 1;
    }
    let hour = parse_u32(&chars[start..idx])?;
    if hour > 23 || !matches!(chars.get(idx), Some(':' | '：')) {
        return None;
    }
    idx += 1;

    let m_slice = chars.get(idx..idx + 2)?;
    if !m_slice.iter().all(char::is_ascii_digit) {
        return None;
    }
    let minute = parse_u32(m_slice)?;
    if minute > 59 {
        return None;
    }
    idx += 2;
    if chars.get(idx).is_some_and(char::is_ascii_digit) {
        return None;
    }

    let mut second = None;
    if matches!(chars.get(idx), Some(':' | '：')) {
        let s_slice = chars.get(idx + 1..idx + 3)?;
        if !s_slice.iter().all(char::is_ascii_digit) {
            return None;
        }
        let sec = parse_u32(s_slice)?;
        if sec > 59 {
            return None;
        }
        idx += 3;
        second = Some(sec);
    }

    if chars
        .get(idx)
        .is_some_and(|ch| ch.is_ascii_digit() || matches!(ch, ':' | '：' | '.'))
    {
        return None;
    }

    let mut spoken = format!("{}点", cardinal_u32(hour));
    match second {
        None | Some(0) => {
            if minute > 0 {
                if minute < 10 {
                    spoken.push('零');
                }
                spoken.push_str(&cardinal_u32(minute));
                spoken.push('分');
            }
        }
        Some(sec) => {
            if minute == 0 {
                spoken.push_str("零分");
            } else {
                if minute < 10 {
                    spoken.push('零');
                }
                spoken.push_str(&cardinal_u32(minute));
                spoken.push('分');
            }
            if sec < 10 {
                spoken.push('零');
            }
            spoken.push_str(&cardinal_u32(sec));
            spoken.push('秒');
        }
    }
    Some((idx, spoken))
}

fn expand_dashed_phone(chars: &[char], start: usize) -> Option<(usize, String)> {
    if !is_left_numeric_boundary(chars, start)
        || !chars.get(start).is_some_and(char::is_ascii_digit)
    {
        return None;
    }
    let mut idx = start;
    let mut segments: Vec<&[char]> = Vec::new();
    let mut total_digits = 0usize;
    loop {
        let seg_start = idx;
        while chars.get(idx).is_some_and(char::is_ascii_digit) {
            idx += 1;
        }
        let seg_len = idx - seg_start;
        if seg_len == 0 {
            return None;
        }
        segments.push(&chars[seg_start..idx]);
        total_digits += seg_len;
        if chars.get(idx) == Some(&'-') && chars.get(idx + 1).is_some_and(char::is_ascii_digit) {
            idx += 1;
        } else {
            break;
        }
    }
    if segments.len() < 2 || total_digits < 7 {
        return None;
    }
    if chars
        .get(idx)
        .is_some_and(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '.' | '-' | '/'))
    {
        return None;
    }
    let spoken = segments
        .into_iter()
        .map(digits_str)
        .collect::<Vec<_>>()
        .join(" ");
    Some((idx, spoken))
}

/// Keep existing standalone integer readings; dates and phone numbers need context.
fn legacy_integer(digits: &[char]) -> String {
    if digits.len() > 1 && digits[0] == '0' {
        return digits.iter().copied().map(digit).collect();
    }
    if digits.len() <= 2 || digits == ['1', '0', '0'] || digits == ['1', '0', '0', '0'] {
        return cardinal(digits);
    }
    digits
        .iter()
        .map(|ch| digit(*ch).to_string())
        .collect::<Vec<_>>()
        .join(" ")
}

fn cardinal(digits: &[char]) -> String {
    const GROUP_UNITS: [&str; 4] = ["", "万", "亿", "万亿"];
    if digits.len() > 16 || digits.len() > 1 && digits[0] == '0' {
        return digits.iter().copied().map(digit).collect();
    }
    let groups: Vec<&[char]> = digits.rchunks(4).collect();
    let mut result = String::new();
    let mut skipped_group = false;
    for (index, group) in groups.iter().enumerate().rev() {
        let value = group
            .iter()
            .fold(0u16, |value, ch| value * 10 + (*ch as u8 - b'0') as u16);
        if value == 0 {
            skipped_group = true;
            continue;
        }
        if !result.is_empty() && (skipped_group || value < 1000) {
            result.push('零');
        }
        let mut pending_zero = false;
        for (i, ch) in group.iter().enumerate() {
            let power = group.len() - i - 1;
            if *ch == '0' {
                pending_zero = true;
                continue;
            }
            if pending_zero && !result.is_empty() && !result.ends_with('零') {
                result.push('零');
            }
            if !(result.is_empty() && power == 1 && *ch == '1') {
                result.push(digit(*ch));
            }
            result.push_str(["", "十", "百", "千"][power]);
            pending_zero = false;
        }
        result.push_str(GROUP_UNITS[index]);
        skipped_group = false;
    }
    if result.is_empty() {
        result.push('零');
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cardinal_place_values_and_zeros() {
        for (input, expected) in [
            ("0", "零"),
            ("10", "十"),
            ("11", "十一"),
            ("20", "二十"),
            ("101", "一百零一"),
            ("110", "一百一十"),
            ("1000", "一千"),
            ("1001", "一千零一"),
            ("1010", "一千零一十"),
            ("10000", "一万"),
            ("10001", "一万零一"),
            ("10010", "一万零一十"),
            ("10100", "一万零一百"),
            ("11000", "一万一千"),
            ("100000", "十万"),
            ("100000001", "一亿零一"),
            ("100010001", "一亿零一万零一"),
            ("100100001", "一亿零一十万零一"),
            ("1000000000000", "一万亿"),
            ("1000000000001", "一万亿零一"),
            ("00", "零零"),
            ("01", "零一"),
        ] {
            assert_eq!(
                cardinal(&input.chars().collect::<Vec<_>>()),
                expected,
                "{input}"
            );
        }
    }

    #[test]
    fn very_large_values_do_not_overflow() {
        let input = "9".repeat(100);
        assert_eq!(
            cardinal(&input.chars().collect::<Vec<_>>()),
            "九".repeat(100)
        );
    }
}
