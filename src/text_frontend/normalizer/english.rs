//! English readings for numbers, ISO dates, clock times, currency, and temperatures.

const MONTHS: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];

const SMALL: [&str; 20] = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
];

fn identifier(ch: char) -> bool {
    ch.is_ascii_alphanumeric() || ch == '_'
}

fn digits(chars: &[char]) -> String {
    chars
        .iter()
        .map(|ch| SMALL[(*ch as u8 - b'0') as usize])
        .collect::<Vec<_>>()
        .join(" ")
}

fn cardinal(chars: &[char]) -> String {
    const SCALES: [&str; 5] = ["", "thousand", "million", "billion", "trillion"];
    const TENS: [&str; 10] = [
        "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
    ];
    if chars.len() > 15 || chars.len() > 1 && chars[0] == '0' {
        return digits(chars);
    }
    let groups: Vec<_> = chars.rchunks(3).collect();
    let mut words = Vec::new();
    for (index, group) in groups.iter().enumerate().rev() {
        let value = group
            .iter()
            .fold(0usize, |n, ch| n * 10 + (*ch as u8 - b'0') as usize);
        if value == 0 {
            continue;
        }
        if value >= 100 {
            words.extend([SMALL[value / 100], "hundred"]);
        }
        let remainder = value % 100;
        if remainder >= 20 {
            words.push(TENS[remainder / 10]);
        }
        let units = if remainder >= 20 {
            remainder % 10
        } else {
            remainder
        };
        if units != 0 {
            words.push(SMALL[units]);
        }
        if index != 0 {
            words.push(SCALES[index]);
        }
    }
    if words.is_empty() {
        words.push("zero");
    }
    words.join(" ")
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

fn ordinal_word_from_cardinal(mut spoken: String) -> String {
    let last = spoken
        .rsplit_once(' ')
        .map_or(0, |(prefix, _)| prefix.len() + 1);
    let ordinal_word = match &spoken[last..] {
        "one" => "first".to_string(),
        "two" => "second".to_string(),
        "three" => "third".to_string(),
        "five" => "fifth".to_string(),
        "eight" => "eighth".to_string(),
        "nine" => "ninth".to_string(),
        "twelve" => "twelfth".to_string(),
        word if word.ends_with('y') => format!("{}ieth", &word[..word.len() - 1]),
        word => format!("{word}th"),
    };
    spoken.replace_range(last.., &ordinal_word);
    spoken
}

fn english_year(year: u32) -> String {
    if (2000..=2009).contains(&year) {
        return cardinal_u32(year);
    }
    let hi = year / 100;
    let lo = year % 100;
    if lo == 0 {
        format!("{} hundred", cardinal_u32(hi))
    } else if lo < 10 {
        format!("{} oh {}", cardinal_u32(hi), SMALL[lo as usize])
    } else {
        format!("{} {}", cardinal_u32(hi), cardinal_u32(lo))
    }
}

fn read_integer_with_thousands(chars: &[char], start: usize) -> (Vec<char>, usize) {
    let mut end = start;
    while chars.get(end).is_some_and(char::is_ascii_digit) {
        end += 1;
    }
    let mut integer = chars[start..end].to_vec();
    if integer.len() <= 3 {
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
        }
    }
    (integer, end)
}

fn expand_currency(chars: &[char], start: usize) -> Option<(usize, String)> {
    let (singular, plural, sub_singular, sub_plural) = match chars[start] {
        '$' => ("dollar", "dollars", Some("cent"), Some("cents")),
        '€' => ("euro", "euros", Some("cent"), Some("cents")),
        '£' => ("pound", "pounds", Some("penny"), Some("pence")),
        '¥' | '￥' => ("yuan", "yuan", None, None),
        _ => return None,
    };
    if start > 0 && identifier(chars[start - 1]) {
        return None;
    }
    if !chars.get(start + 1).is_some_and(char::is_ascii_digit) {
        return None;
    }
    let (integer, mut end) = read_integer_with_thousands(chars, start + 1);
    let mut fraction: Option<&[char]> = None;
    if chars.get(end) == Some(&'.') && chars.get(end + 1).is_some_and(char::is_ascii_digit) {
        let frac_start = end + 1;
        let mut frac_end = frac_start;
        while chars.get(frac_end).is_some_and(char::is_ascii_digit) {
            frac_end += 1;
        }
        if chars.get(frac_end) == Some(&'.')
            && chars.get(frac_end + 1).is_some_and(char::is_ascii_digit)
        {
            return None;
        }
        fraction = Some(&chars[frac_start..frac_end]);
        end = frac_end;
    }

    let is_one = integer == ['1'];
    let is_zero = integer.iter().all(|&c| c == '0');
    let major_unit = if is_one { singular } else { plural };

    let spoken = match (fraction, sub_singular, sub_plural) {
        (None, _, _) => format!("{} {major_unit}", cardinal(&integer)),
        (Some(frac), Some(sub_s), Some(sub_p)) if frac.len() == 2 => {
            let cents = parse_u32(frac)?;
            if cents == 0 {
                format!("{} {major_unit}", cardinal(&integer))
            } else {
                let sub_unit = if cents == 1 { sub_s } else { sub_p };
                if is_zero {
                    format!("{} {sub_unit}", cardinal_u32(cents))
                } else {
                    format!(
                        "{} {major_unit} and {} {sub_unit}",
                        cardinal(&integer),
                        cardinal_u32(cents)
                    )
                }
            }
        }
        (Some(frac), _, _) => {
            let trimmed_len = frac
                .iter()
                .rposition(|&c| c != '0')
                .map_or(0, |pos| pos + 1);
            if trimmed_len == 0 {
                format!("{} {major_unit}", cardinal(&integer))
            } else {
                format!(
                    "{} point {} {plural}",
                    cardinal(&integer),
                    digits(&frac[..trimmed_len])
                )
            }
        }
    };
    Some((end, spoken))
}

fn expand_iso_date(chars: &[char], start: usize) -> Option<(usize, String)> {
    if start > 0 && (identifier(chars[start - 1]) || matches!(chars[start - 1], '.' | '-' | '/')) {
        return None;
    }
    let year_slice = chars.get(start..start + 4)?;
    if !year_slice.iter().all(char::is_ascii_digit) {
        return None;
    }
    let year = parse_u32(year_slice)?;
    if !(1000..=2999).contains(&year) || chars.get(start + 4) != Some(&'-') {
        return None;
    }
    let mut idx = start + 5;
    let m_start = idx;
    while chars.get(idx).is_some_and(char::is_ascii_digit) && idx - m_start < 2 {
        idx += 1;
    }
    let month = parse_u32(&chars[m_start..idx])?;
    if !(1..=12).contains(&month) || chars.get(idx) != Some(&'-') {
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
        .is_some_and(|ch| identifier(*ch) || matches!(ch, '.' | '-' | '/'))
    {
        return None;
    }
    let spoken = format!(
        "{} {} {}",
        MONTHS[(month - 1) as usize],
        ordinal_word_from_cardinal(cardinal_u32(day)),
        english_year(year)
    );
    Some((idx, spoken))
}

fn match_meridiem(chars: &[char], start: usize) -> Option<(usize, &'static str)> {
    let mut idx = start;
    while chars.get(idx).is_some_and(|ch| ch.is_whitespace()) {
        idx += 1;
    }
    let first = chars.get(idx)?.to_ascii_lowercase();
    if !matches!(first, 'a' | 'p') {
        return None;
    }
    let label = if first == 'a' { "a m" } else { "p m" };
    // Match `am`/`pm` or `a.m.`/`p.m.`
    if chars
        .get(idx + 1)
        .is_some_and(|c| c.eq_ignore_ascii_case(&'m'))
        && !chars.get(idx + 2).is_some_and(|c| identifier(*c))
    {
        return Some((idx + 2, label));
    }
    if chars.get(idx + 1) == Some(&'.')
        && chars
            .get(idx + 2)
            .is_some_and(|c| c.eq_ignore_ascii_case(&'m'))
        && chars.get(idx + 3) == Some(&'.')
        && !chars.get(idx + 4).is_some_and(|c| identifier(*c))
    {
        return Some((idx + 4, label));
    }
    None
}

fn expand_clock_time(chars: &[char], start: usize) -> Option<(usize, String)> {
    if start > 0
        && (identifier(chars[start - 1]) || matches!(chars[start - 1], '.' | ':' | '：' | '-'))
    {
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

    let meridiem = if let Some((m_end, label)) = match_meridiem(chars, idx) {
        idx = m_end;
        Some(label)
    } else {
        None
    };

    let mut parts = vec![cardinal_u32(hour)];
    match (minute, second, meridiem) {
        (0, None | Some(0), None) => parts.push("o'clock".to_string()),
        (0, None | Some(0), Some(m)) => parts.push(m.to_string()),
        (0, Some(sec), m) => {
            let sec_unit = if sec == 1 { "second" } else { "seconds" };
            parts.push(format!("oh zero and {} {sec_unit}", cardinal_u32(sec)));
            if let Some(m) = m {
                parts.push(m.to_string());
            }
        }
        (min, sec, m) => {
            if min < 10 {
                parts.push(format!("oh {}", SMALL[min as usize]));
            } else {
                parts.push(cardinal_u32(min));
            }
            if let Some(sec) = sec
                && sec > 0
            {
                let sec_unit = if sec == 1 { "second" } else { "seconds" };
                parts.push(format!("and {} {sec_unit}", cardinal_u32(sec)));
            }
            if let Some(m) = m {
                parts.push(m.to_string());
            }
        }
    }
    Some((idx, parts.join(" ")))
}

fn match_temperature_unit(
    chars: &[char],
    start: usize,
    is_one: bool,
) -> Option<(usize, &'static str)> {
    let mut idx = start;
    while chars.get(idx).is_some_and(|ch| ch.is_whitespace()) {
        idx += 1;
    }
    let degree_c = if is_one {
        " degree Celsius"
    } else {
        " degrees Celsius"
    };
    let degree_f = if is_one {
        " degree Fahrenheit"
    } else {
        " degrees Fahrenheit"
    };
    match chars.get(idx) {
        Some('℃') => Some((idx + 1, degree_c)),
        Some('℉') => Some((idx + 1, degree_f)),
        Some('°') => match chars.get(idx + 1) {
            Some('C' | 'c') if !chars.get(idx + 2).is_some_and(|c| identifier(*c)) => {
                Some((idx + 2, degree_c))
            }
            Some('F' | 'f') if !chars.get(idx + 2).is_some_and(|c| identifier(*c)) => {
                Some((idx + 2, degree_f))
            }
            _ => None,
        },
        _ => None,
    }
}

pub(super) fn expand_at(chars: &[char], start: usize) -> Option<(usize, String)> {
    if let Some(res) = expand_currency(chars, start) {
        return Some(res);
    }
    if let Some(res) = expand_iso_date(chars, start) {
        return Some(res);
    }
    if let Some(res) = expand_clock_time(chars, start) {
        return Some(res);
    }

    let standalone = start == 0
        || !identifier(chars[start - 1]) && !matches!(chars[start - 1], '.' | '+' | '-' | '%');
    let sign = standalone && matches!(chars[start], '+' | '-');
    let number_start = start + usize::from(sign);
    let leading_point = standalone && chars.get(number_start) == Some(&'.');
    let first_digit = number_start + usize::from(leading_point);
    if !chars.get(first_digit).is_some_and(char::is_ascii_digit) {
        return None;
    }
    let mut end = first_digit;
    while chars.get(end).is_some_and(char::is_ascii_digit) {
        end += 1;
    }
    let mut integer = chars[first_digit..end].to_vec();
    if !leading_point && integer.len() <= 3 {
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
        }
    }
    let mut fractions = Vec::new();
    if leading_point {
        fractions.push(&chars[first_digit..end]);
        integer = vec!['0'];
    }
    while chars.get(end) == Some(&'.') && chars.get(end + 1).is_some_and(char::is_ascii_digit) {
        let fraction_start = end + 1;
        end = fraction_start;
        while chars.get(end).is_some_and(char::is_ascii_digit) {
            end += 1;
        }
        fractions.push(&chars[fraction_start..end]);
    }

    let suffix = match integer.last() {
        _ if integer.len() > 1 && integer[integer.len() - 2] == '1' => ['t', 'h'],
        Some('1') => ['s', 't'],
        Some('2') => ['n', 'd'],
        Some('3') => ['r', 'd'],
        _ => ['t', 'h'],
    };
    let ordinal = !sign
        && fractions.is_empty()
        && standalone
        && integer.len() <= 15
        && (integer.len() == 1 || integer[0] != '0')
        && chars
            .get(end..end + 2)
            .is_some_and(|chars| chars.iter().map(char::to_ascii_lowercase).eq(suffix))
        && !chars.get(end + 2).is_some_and(|ch| identifier(*ch));
    if ordinal {
        end += 2;
    }
    let as_digits = !ordinal
        && (start > 0 && identifier(chars[start - 1])
            || chars.get(end).is_some_and(|ch| identifier(*ch))
            || fractions.len() > 1);
    let mut spoken = if as_digits {
        digits(&integer)
    } else {
        cardinal(&integer)
    };
    if ordinal {
        spoken = ordinal_word_from_cardinal(spoken);
    }
    for fraction in &fractions {
        spoken.push_str(" point ");
        spoken.push_str(&digits(fraction));
    }
    if sign {
        spoken.insert_str(
            0,
            if chars[start] == '-' {
                "minus "
            } else {
                "plus "
            },
        );
    }
    let mut percent_index = end;
    while chars
        .get(percent_index)
        .is_some_and(|ch| ch.is_whitespace())
    {
        percent_index += 1;
    }
    if chars.get(percent_index) == Some(&'%') {
        spoken.push_str(" percent");
        end = percent_index + 1;
    } else if !ordinal && fractions.len() <= 1 {
        let is_one = !sign && fractions.is_empty() && integer == ['1'];
        if let Some((temp_end, unit)) = match_temperature_unit(chars, end, is_one) {
            spoken.push_str(unit);
            end = temp_end;
        }
    }
    Some((end, spoken))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Language, text_frontend::TextNormalizer};

    #[test]
    fn english_numeric_readings_and_boundaries() {
        for (input, expected) in [
            ("0 19 20 101", "zero nineteen twenty one hundred one"),
            ("1,234", "one thousand two hundred thirty four"),
            ("1000000000001", "one trillion one"),
            ("3.140", "three point one four zero"),
            ("-0.05%", "minus zero point zero five percent"),
            ("＋１２．５ ％", "plus twelve point five percent"),
            (".5 -.05", "zero point five minus zero point zero five"),
            ("007", "zero zero seven"),
            ("v12", "v one two"),
            ("id_12x", "id_ one two x"),
            ("v1.2.3", "v one point two point three"),
            ("127.0.0.1", "one two seven point zero point zero point one"),
            ("21st 12th 100th", "twenty first twelfth one hundredth"),
            ("21ST 12TH", "twenty first twelfth"),
            ("11th 13th 20th", "eleventh thirteenth twentieth"),
            ("code:12,next:34", "code: twelve ，next: thirty four"),
            ("3. Next", "three . Next"),
            ("3-5", "three - five"),
            ("1,2,3", "one ， two ， three"),
            ("1,000,001", "one million one"),
            ("+ - .", "+ - ."),
        ] {
            assert_eq!(
                TextNormalizer::new()
                    .normalize_mapped(input, Language::English)
                    .into_parts()
                    .0,
                expected,
                "{input}"
            );
        }
    }

    #[test]
    fn everyday_english_dates_times_currency_and_temperatures() {
        for (input, expected) in [
            ("2026-12-06", "December sixth twenty twenty six"),
            ("2000-01-01", "January first two thousand"),
            ("2005-07-04", "July fourth two thousand five"),
            ("1905-03-15", "March fifteenth nineteen oh five"),
            ("09:00", "nine o'clock"),
            ("19:30", "nineteen thirty"),
            ("08:05", "eight oh five"),
            ("9:00 AM", "nine a m"),
            ("9:05 p.m.", "nine oh five p m"),
            ("14:30:45", "fourteen thirty and forty five seconds"),
            ("$1", "one dollar"),
            ("$12.50", "twelve dollars and fifty cents"),
            ("$0.99", "ninety nine cents"),
            (
                "$1,234.01",
                "one thousand two hundred thirty four dollars and one cent",
            ),
            ("€20", "twenty euros"),
            ("£3.25", "three pounds and twenty five pence"),
            ("¥100", "one hundred yuan"),
            ("26°C", "twenty six degrees Celsius"),
            ("1°C", "one degree Celsius"),
            ("-3.5℃", "minus three point five degrees Celsius"),
            ("72°F", "seventy two degrees Fahrenheit"),
        ] {
            assert_eq!(
                TextNormalizer::new()
                    .normalize_mapped(input, Language::English)
                    .into_parts()
                    .0,
                expected,
                "{input}"
            );
        }
    }

    #[test]
    fn very_large_values_do_not_overflow() {
        let chars = "9".repeat(100).chars().collect::<Vec<_>>();
        assert_eq!(cardinal(&chars), vec!["nine"; 100].join(" "));
    }
}
