//! Grapheme-to-Phoneme Converter
//!
//! For Chinese: converts characters to initials + finals with tones,
//! matching GPT-SoVITS Python text frontend (symbols_v2 format).

use super::{ModelSegment, normalizer::TextNormalizer, polyphone, tone_sandhi::ToneSandhi};
use crate::{Error, Language, Result};
use jieba_rs::Jieba;
use pinyin::ToPinyin;
use std::collections::HashMap;
use std::sync::LazyLock;

#[derive(Debug)]
pub(crate) struct ChineseG2p {
    pub(crate) phonemes: String,
    pub(crate) word2ph: Vec<usize>,
    pub(crate) segments: Vec<ModelSegment>,
}

struct ScriptRun<'a> {
    is_english: bool,
    text: &'a str,
    char_start: usize,
    char_end: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PinyinOverride {
    pub(crate) base: String,
    pub(crate) tone: u32,
}

pub(crate) fn parse_pinyin_override(value: &str) -> Result<PinyinOverride> {
    let value = value.trim();
    let Some(tone_char) = value.chars().last() else {
        return Err(Error::TextError("empty pinyin annotation".to_string()));
    };
    let Some(tone) = tone_char.to_digit(10) else {
        return Err(Error::TextError(format!(
            "pinyin annotation '{value}' must end with tone 1-5"
        )));
    };
    if !(1..=5).contains(&tone) {
        return Err(Error::TextError(format!(
            "pinyin annotation '{value}' uses unsupported tone {tone}; expected 1-5"
        )));
    }

    let base = value[..value.len() - tone_char.len_utf8()]
        .to_ascii_lowercase()
        .replace("u:", "v")
        .replace('ü', "v");
    if base.is_empty() || !base.chars().all(|ch| ch.is_ascii_lowercase() || ch == 'v') {
        return Err(Error::TextError(format!(
            "invalid pinyin annotation '{value}'"
        )));
    }

    Ok(PinyinOverride { base, tone })
}

/// Mapping from pinyin base (without tone) to (initial, final) pairs.
/// Matches Python's `text.chinese2.pinyin_to_symbol_map`.
fn pinyin_split() -> HashMap<&'static str, (&'static str, &'static str)> {
    let mut map = HashMap::new();
    // Vowel-initial syllables retain the trained AA/EE/OO onset symbols.
    map.insert("a", ("AA", "a"));
    map.insert("ai", ("AA", "ai"));
    map.insert("an", ("AA", "an"));
    map.insert("ang", ("AA", "ang"));
    map.insert("ao", ("AA", "ao"));
    map.insert("e", ("EE", "e"));
    map.insert("ei", ("EE", "ei"));
    map.insert("en", ("EE", "en"));
    map.insert("eng", ("EE", "eng"));
    map.insert("er", ("EE", "er"));
    map.insert("o", ("OO", "o"));
    map.insert("ou", ("OO", "ou"));
    // b
    map.insert("ba", ("b", "a"));
    map.insert("bai", ("b", "ai"));
    map.insert("ban", ("b", "an"));
    map.insert("bang", ("b", "ang"));
    map.insert("bao", ("b", "ao"));
    map.insert("bei", ("b", "ei"));
    map.insert("ben", ("b", "en"));
    map.insert("beng", ("b", "eng"));
    map.insert("bi", ("b", "i"));
    map.insert("bian", ("b", "ian"));
    map.insert("biao", ("b", "iao"));
    map.insert("bie", ("b", "ie"));
    map.insert("bin", ("b", "in"));
    map.insert("bing", ("b", "ing"));
    map.insert("bo", ("b", "o"));
    map.insert("bu", ("b", "u"));
    // c
    map.insert("ca", ("c", "a"));
    map.insert("cai", ("c", "ai"));
    map.insert("can", ("c", "an"));
    map.insert("cang", ("c", "ang"));
    map.insert("cao", ("c", "ao"));
    map.insert("ce", ("c", "e"));
    map.insert("cei", ("c", "ei"));
    map.insert("cen", ("c", "en"));
    map.insert("ceng", ("c", "eng"));
    map.insert("ci", ("c", "i0"));
    map.insert("cong", ("c", "ong"));
    map.insert("cou", ("c", "ou"));
    map.insert("cu", ("c", "u"));
    map.insert("cuan", ("c", "uan"));
    map.insert("cui", ("c", "ui"));
    map.insert("cun", ("c", "un"));
    map.insert("cuo", ("c", "uo"));
    // d
    map.insert("da", ("d", "a"));
    map.insert("dai", ("d", "ai"));
    map.insert("dan", ("d", "an"));
    map.insert("dang", ("d", "ang"));
    map.insert("dao", ("d", "ao"));
    map.insert("de", ("d", "e"));
    map.insert("dei", ("d", "ei"));
    map.insert("den", ("d", "en"));
    map.insert("deng", ("d", "eng"));
    map.insert("di", ("d", "i"));
    map.insert("dia", ("d", "ia"));
    map.insert("dian", ("d", "ian"));
    map.insert("diao", ("d", "iao"));
    map.insert("die", ("d", "ie"));
    map.insert("ding", ("d", "ing"));
    map.insert("diu", ("d", "iu"));
    map.insert("dong", ("d", "ong"));
    map.insert("dou", ("d", "ou"));
    map.insert("du", ("d", "u"));
    map.insert("duan", ("d", "uan"));
    map.insert("dui", ("d", "ui"));
    map.insert("dun", ("d", "un"));
    map.insert("duo", ("d", "uo"));
    // f
    map.insert("fa", ("f", "a"));
    map.insert("fan", ("f", "an"));
    map.insert("fang", ("f", "ang"));
    map.insert("fei", ("f", "ei"));
    map.insert("fen", ("f", "en"));
    map.insert("feng", ("f", "eng"));
    map.insert("fo", ("f", "o"));
    map.insert("fou", ("f", "ou"));
    map.insert("fu", ("f", "u"));
    // g
    map.insert("ga", ("g", "a"));
    map.insert("gai", ("g", "ai"));
    map.insert("gan", ("g", "an"));
    map.insert("gang", ("g", "ang"));
    map.insert("gao", ("g", "ao"));
    map.insert("ge", ("g", "e"));
    map.insert("gei", ("g", "ei"));
    map.insert("gen", ("g", "en"));
    map.insert("geng", ("g", "eng"));
    map.insert("gong", ("g", "ong"));
    map.insert("gou", ("g", "ou"));
    map.insert("gu", ("g", "u"));
    map.insert("gua", ("g", "ua"));
    map.insert("guai", ("g", "uai"));
    map.insert("guan", ("g", "uan"));
    map.insert("guang", ("g", "uang"));
    map.insert("gui", ("g", "ui"));
    map.insert("gun", ("g", "un"));
    map.insert("guo", ("g", "uo"));
    // h
    map.insert("ha", ("h", "a"));
    map.insert("hai", ("h", "ai"));
    map.insert("han", ("h", "an"));
    map.insert("hang", ("h", "ang"));
    map.insert("hao", ("h", "ao"));
    map.insert("he", ("h", "e"));
    map.insert("hei", ("h", "ei"));
    map.insert("hen", ("h", "en"));
    map.insert("heng", ("h", "eng"));
    map.insert("hong", ("h", "ong"));
    map.insert("hou", ("h", "ou"));
    map.insert("hu", ("h", "u"));
    map.insert("hua", ("h", "ua"));
    map.insert("huai", ("h", "uai"));
    map.insert("huan", ("h", "uan"));
    map.insert("huang", ("h", "uang"));
    map.insert("hui", ("h", "ui"));
    map.insert("hun", ("h", "un"));
    map.insert("huo", ("h", "uo"));
    // j
    map.insert("ji", ("j", "i"));
    map.insert("jia", ("j", "ia"));
    map.insert("jian", ("j", "ian"));
    map.insert("jiang", ("j", "iang"));
    map.insert("jiao", ("j", "iao"));
    map.insert("jie", ("j", "ie"));
    map.insert("jin", ("j", "in"));
    map.insert("jing", ("j", "ing"));
    map.insert("jiong", ("j", "iong"));
    map.insert("jiu", ("j", "iu"));
    map.insert("ju", ("j", "v"));
    map.insert("juan", ("j", "van"));
    map.insert("jue", ("j", "ve"));
    map.insert("jun", ("j", "vn"));
    // k
    map.insert("ka", ("k", "a"));
    map.insert("kai", ("k", "ai"));
    map.insert("kan", ("k", "an"));
    map.insert("kang", ("k", "ang"));
    map.insert("kao", ("k", "ao"));
    map.insert("ke", ("k", "e"));
    map.insert("kei", ("k", "ei"));
    map.insert("ken", ("k", "en"));
    map.insert("keng", ("k", "eng"));
    map.insert("kong", ("k", "ong"));
    map.insert("kou", ("k", "ou"));
    map.insert("ku", ("k", "u"));
    map.insert("kua", ("k", "ua"));
    map.insert("kuai", ("k", "uai"));
    map.insert("kuan", ("k", "uan"));
    map.insert("kuang", ("k", "uang"));
    map.insert("kui", ("k", "ui"));
    map.insert("kun", ("k", "un"));
    map.insert("kuo", ("k", "uo"));
    // l
    map.insert("la", ("l", "a"));
    map.insert("lai", ("l", "ai"));
    map.insert("lan", ("l", "an"));
    map.insert("lang", ("l", "ang"));
    map.insert("lao", ("l", "ao"));
    map.insert("le", ("l", "e"));
    map.insert("lei", ("l", "ei"));
    map.insert("leng", ("l", "eng"));
    map.insert("li", ("l", "i"));
    map.insert("lia", ("l", "ia"));
    map.insert("lian", ("l", "ian"));
    map.insert("liang", ("l", "iang"));
    map.insert("liao", ("l", "iao"));
    map.insert("lie", ("l", "ie"));
    map.insert("lin", ("l", "in"));
    map.insert("ling", ("l", "ing"));
    map.insert("liu", ("l", "iu"));
    map.insert("long", ("l", "ong"));
    map.insert("lou", ("l", "ou"));
    map.insert("lu", ("l", "u"));
    map.insert("lv", ("l", "v"));
    map.insert("luan", ("l", "uan"));
    map.insert("lve", ("l", "ve"));
    map.insert("lue", ("l", "ve"));
    map.insert("lun", ("l", "un"));
    map.insert("luo", ("l", "uo"));
    // m
    map.insert("ma", ("m", "a"));
    map.insert("mai", ("m", "ai"));
    map.insert("man", ("m", "an"));
    map.insert("mang", ("m", "ang"));
    map.insert("mao", ("m", "ao"));
    map.insert("me", ("m", "e"));
    map.insert("mei", ("m", "ei"));
    map.insert("men", ("m", "en"));
    map.insert("meng", ("m", "eng"));
    map.insert("mi", ("m", "i"));
    map.insert("mian", ("m", "ian"));
    map.insert("miao", ("m", "iao"));
    map.insert("mie", ("m", "ie"));
    map.insert("min", ("m", "in"));
    map.insert("ming", ("m", "ing"));
    map.insert("miu", ("m", "iu"));
    map.insert("mo", ("m", "o"));
    map.insert("mou", ("m", "ou"));
    map.insert("mu", ("m", "u"));
    // n
    map.insert("na", ("n", "a"));
    map.insert("nai", ("n", "ai"));
    map.insert("nan", ("n", "an"));
    map.insert("nang", ("n", "ang"));
    map.insert("nao", ("n", "ao"));
    map.insert("ne", ("n", "e"));
    map.insert("nei", ("n", "ei"));
    map.insert("nen", ("n", "en"));
    map.insert("neng", ("n", "eng"));
    map.insert("ni", ("n", "i"));
    map.insert("nian", ("n", "ian"));
    map.insert("niang", ("n", "iang"));
    map.insert("niao", ("n", "iao"));
    map.insert("nie", ("n", "ie"));
    map.insert("nin", ("n", "in"));
    map.insert("ning", ("n", "ing"));
    map.insert("niu", ("n", "iu"));
    map.insert("nong", ("n", "ong"));
    map.insert("nou", ("n", "ou"));
    map.insert("nu", ("n", "u"));
    map.insert("nv", ("n", "v"));
    map.insert("nuan", ("n", "uan"));
    map.insert("nve", ("n", "ve"));
    map.insert("nue", ("n", "ve"));
    map.insert("nun", ("n", "un"));
    map.insert("nuo", ("n", "uo"));
    // p
    map.insert("pa", ("p", "a"));
    map.insert("pai", ("p", "ai"));
    map.insert("pan", ("p", "an"));
    map.insert("pang", ("p", "ang"));
    map.insert("pao", ("p", "ao"));
    map.insert("pei", ("p", "ei"));
    map.insert("pen", ("p", "en"));
    map.insert("peng", ("p", "eng"));
    map.insert("pi", ("p", "i"));
    map.insert("pian", ("p", "ian"));
    map.insert("piao", ("p", "iao"));
    map.insert("pie", ("p", "ie"));
    map.insert("pin", ("p", "in"));
    map.insert("ping", ("p", "ing"));
    map.insert("po", ("p", "o"));
    map.insert("pou", ("p", "ou"));
    map.insert("pu", ("p", "u"));
    // q
    map.insert("qi", ("q", "i"));
    map.insert("qia", ("q", "ia"));
    map.insert("qian", ("q", "ian"));
    map.insert("qiang", ("q", "iang"));
    map.insert("qiao", ("q", "iao"));
    map.insert("qie", ("q", "ie"));
    map.insert("qin", ("q", "in"));
    map.insert("qing", ("q", "ing"));
    map.insert("qiong", ("q", "iong"));
    map.insert("qiu", ("q", "iu"));
    map.insert("qu", ("q", "v"));
    map.insert("quan", ("q", "van"));
    map.insert("que", ("q", "ve"));
    map.insert("qun", ("q", "vn"));
    // r
    map.insert("ran", ("r", "an"));
    map.insert("rang", ("r", "ang"));
    map.insert("rao", ("r", "ao"));
    map.insert("re", ("r", "e"));
    map.insert("ren", ("r", "en"));
    map.insert("reng", ("r", "eng"));
    map.insert("ri", ("r", "ir"));
    map.insert("rong", ("r", "ong"));
    map.insert("rou", ("r", "ou"));
    map.insert("ru", ("r", "u"));
    map.insert("ruan", ("r", "uan"));
    map.insert("rui", ("r", "ui"));
    map.insert("run", ("r", "un"));
    map.insert("ruo", ("r", "uo"));
    // s
    map.insert("sa", ("s", "a"));
    map.insert("sai", ("s", "ai"));
    map.insert("san", ("s", "an"));
    map.insert("sang", ("s", "ang"));
    map.insert("sao", ("s", "ao"));
    map.insert("se", ("s", "e"));
    map.insert("sei", ("s", "e"));
    map.insert("sen", ("s", "en"));
    map.insert("seng", ("s", "eng"));
    map.insert("si", ("s", "i0"));
    map.insert("song", ("s", "ong"));
    map.insert("sou", ("s", "ou"));
    map.insert("su", ("s", "u"));
    map.insert("suan", ("s", "uan"));
    map.insert("sui", ("s", "ui"));
    map.insert("sun", ("s", "un"));
    map.insert("suo", ("s", "uo"));
    // t
    map.insert("ta", ("t", "a"));
    map.insert("tai", ("t", "ai"));
    map.insert("tan", ("t", "an"));
    map.insert("tang", ("t", "ang"));
    map.insert("tao", ("t", "ao"));
    map.insert("te", ("t", "e"));
    map.insert("tei", ("t", "ei"));
    map.insert("teng", ("t", "eng"));
    map.insert("ti", ("t", "i"));
    map.insert("tian", ("t", "ian"));
    map.insert("tiao", ("t", "iao"));
    map.insert("tie", ("t", "ie"));
    map.insert("ting", ("t", "ing"));
    map.insert("tong", ("t", "ong"));
    map.insert("tou", ("t", "ou"));
    map.insert("tu", ("t", "u"));
    map.insert("tuan", ("t", "uan"));
    map.insert("tui", ("t", "ui"));
    map.insert("tun", ("t", "un"));
    map.insert("tuo", ("t", "uo"));
    // w
    map.insert("wa", ("w", "a"));
    map.insert("wai", ("w", "ai"));
    map.insert("wan", ("w", "an"));
    map.insert("wang", ("w", "ang"));
    map.insert("wei", ("w", "ei"));
    map.insert("wen", ("w", "en"));
    map.insert("weng", ("w", "eng"));
    map.insert("wo", ("w", "o"));
    map.insert("wu", ("w", "u"));
    // x
    map.insert("xi", ("x", "i"));
    map.insert("xia", ("x", "ia"));
    map.insert("xian", ("x", "ian"));
    map.insert("xiang", ("x", "iang"));
    map.insert("xiao", ("x", "iao"));
    map.insert("xie", ("x", "ie"));
    map.insert("xin", ("x", "in"));
    map.insert("xing", ("x", "ing"));
    map.insert("xiong", ("x", "iong"));
    map.insert("xiu", ("x", "iu"));
    map.insert("xu", ("x", "v"));
    map.insert("xuan", ("x", "van"));
    map.insert("xue", ("x", "ve"));
    map.insert("xun", ("x", "vn"));
    // y
    map.insert("ya", ("y", "a"));
    map.insert("yan", ("y", "En"));
    map.insert("yang", ("y", "ang"));
    map.insert("yao", ("y", "ao"));
    map.insert("ye", ("y", "E"));
    map.insert("yi", ("y", "i"));
    map.insert("yin", ("y", "in"));
    map.insert("ying", ("y", "ing"));
    map.insert("yong", ("y", "ong"));
    map.insert("you", ("y", "ou"));
    map.insert("yu", ("y", "v"));
    map.insert("yuan", ("y", "van"));
    map.insert("yue", ("y", "ve"));
    map.insert("yun", ("y", "vn"));
    // z
    map.insert("za", ("z", "a"));
    map.insert("zai", ("z", "ai"));
    map.insert("zan", ("z", "an"));
    map.insert("zang", ("z", "ang"));
    map.insert("zao", ("z", "ao"));
    map.insert("ze", ("z", "e"));
    map.insert("zei", ("z", "ei"));
    map.insert("zen", ("z", "en"));
    map.insert("zeng", ("z", "eng"));
    map.insert("zi", ("z", "i0"));
    map.insert("zong", ("z", "ong"));
    map.insert("zou", ("z", "ou"));
    map.insert("zu", ("z", "u"));
    map.insert("zuan", ("z", "uan"));
    map.insert("zui", ("z", "ui"));
    map.insert("zun", ("z", "un"));
    map.insert("zuo", ("z", "uo"));
    // zh
    map.insert("zha", ("zh", "a"));
    map.insert("zhai", ("zh", "ai"));
    map.insert("zhan", ("zh", "an"));
    map.insert("zhang", ("zh", "ang"));
    map.insert("zhao", ("zh", "ao"));
    map.insert("zhe", ("zh", "e"));
    map.insert("zhei", ("zh", "ei"));
    map.insert("zhen", ("zh", "en"));
    map.insert("zheng", ("zh", "eng"));
    map.insert("zhi", ("zh", "ir"));
    map.insert("zhong", ("zh", "ong"));
    map.insert("zhou", ("zh", "ou"));
    map.insert("zhu", ("zh", "u"));
    map.insert("zhua", ("zh", "ua"));
    map.insert("zhuai", ("zh", "uai"));
    map.insert("zhuan", ("zh", "uan"));
    map.insert("zhuang", ("zh", "uang"));
    map.insert("zhui", ("zh", "ui"));
    map.insert("zhun", ("zh", "un"));
    map.insert("zhuo", ("zh", "uo"));
    // ch
    map.insert("cha", ("ch", "a"));
    map.insert("chai", ("ch", "ai"));
    map.insert("chan", ("ch", "an"));
    map.insert("chang", ("ch", "ang"));
    map.insert("chao", ("ch", "ao"));
    map.insert("che", ("ch", "e"));
    map.insert("chen", ("ch", "en"));
    map.insert("cheng", ("ch", "eng"));
    map.insert("chi", ("ch", "ir"));
    map.insert("chong", ("ch", "ong"));
    map.insert("chou", ("ch", "ou"));
    map.insert("chu", ("ch", "u"));
    map.insert("chua", ("ch", "ua"));
    map.insert("chuai", ("ch", "uai"));
    map.insert("chuan", ("ch", "uan"));
    map.insert("chuang", ("ch", "uang"));
    map.insert("chui", ("ch", "ui"));
    map.insert("chun", ("ch", "un"));
    map.insert("chuo", ("ch", "uo"));
    // sh
    map.insert("sha", ("sh", "a"));
    map.insert("shai", ("sh", "ai"));
    map.insert("shan", ("sh", "an"));
    map.insert("shang", ("sh", "ang"));
    map.insert("shao", ("sh", "ao"));
    map.insert("she", ("sh", "e"));
    map.insert("shei", ("sh", "ei"));
    map.insert("shen", ("sh", "en"));
    map.insert("sheng", ("sh", "eng"));
    map.insert("shi", ("sh", "ir"));
    map.insert("shou", ("sh", "ou"));
    map.insert("shu", ("sh", "u"));
    map.insert("shua", ("sh", "ua"));
    map.insert("shuai", ("sh", "uai"));
    map.insert("shuan", ("sh", "uan"));
    map.insert("shuang", ("sh", "uang"));
    map.insert("shui", ("sh", "ui"));
    map.insert("shun", ("sh", "un"));
    map.insert("shuo", ("sh", "uo"));

    map
}

/// CMUdict data embedded at compile time (123 K entries, ARPABET format).
const CMUDICT_TXT: &str = include_str!("cmudict.txt");

/// G2P Converter for multiple languages
pub struct G2PConverter {
    pinyin_map: HashMap<&'static str, (&'static str, &'static str)>,
    jieba: &'static Jieba,
    tone_sandhi: ToneSandhi,
    /// CMU Pronouncing Dictionary: UPPERCASE_WORD → space-separated ARPABET phonemes
    cmudict: &'static HashMap<&'static str, &'static str>,
}

impl std::fmt::Debug for G2PConverter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("G2PConverter")
            .field("cmudict_entries", &self.cmudict.len())
            .finish()
    }
}

impl G2PConverter {
    pub fn new() -> Result<Self> {
        // Immutable dictionaries are shared across voices and remain resident until exit.
        static JIEBA: LazyLock<Jieba> = LazyLock::new(Jieba::new);
        static CMUDICT: LazyLock<HashMap<&'static str, &'static str>> =
            LazyLock::new(G2PConverter::load_cmudict);
        Ok(Self {
            pinyin_map: pinyin_split(),
            jieba: &JIEBA,
            tone_sandhi: ToneSandhi::new(),
            cmudict: &CMUDICT,
        })
    }

    fn load_cmudict() -> HashMap<&'static str, &'static str> {
        let mut map = HashMap::with_capacity(125_000);
        for line in CMUDICT_TXT.lines() {
            if let Some((word, phones)) = line.split_once('\t') {
                map.insert(word, phones);
            }
        }
        // Match upstream GPT-SoVITS text/english.py: drop acronyms that CMUdict
        // pronounces as single words so they spell letter-by-letter, and apply
        // text/engdict-hot.rep overrides.
        for acronym in ["AE", "AI", "AR", "IOS", "HUD", "OS"] {
            map.remove(acronym);
        }
        map.insert("CHATGPT", "CH AE1 T JH IY1 P IY1 T IY1");
        map.insert("JSON", "JH EY1 S AH0 N");
        map.insert("CONDA", "K AA1 N D AH0");
        map
    }

    /// Look up a word in CMUdict, trying common normalizations.
    /// Returns space-separated ARPABET phonemes, or None if not found.
    fn cmudict_lookup(&self, word: &str) -> Option<&str> {
        let upper = word.to_uppercase();
        // Direct lookup
        if let Some(ph) = self.cmudict.get(upper.as_str()) {
            return Some(ph);
        }
        // Strip trailing punctuation
        let stripped = upper.trim_end_matches(|c: char| !c.is_alphabetic());
        if stripped != upper
            && let Some(ph) = self.cmudict.get(stripped)
        {
            return Some(ph);
        }
        None
    }

    /// Spell out an unknown word letter-by-letter using ARPABET.
    /// Each letter maps to its English name pronunciation.
    fn spell_arpabet(word: &str) -> String {
        const LETTER_PHONES: [(&str, &str); 26] = [
            ("A", "EY1"),
            ("B", "B IY1"),
            ("C", "S IY1"),
            ("D", "D IY1"),
            ("E", "IY1"),
            ("F", "EH1 F"),
            ("G", "JH IY1"),
            ("H", "EY1 CH"),
            ("I", "AY1"),
            ("J", "JH EY1"),
            ("K", "K EY1"),
            ("L", "EH1 L"),
            ("M", "EH1 M"),
            ("N", "EH1 N"),
            ("O", "OW1"),
            ("P", "P IY1"),
            ("Q", "K Y UW1"),
            ("R", "AA1 R"),
            ("S", "EH1 S"),
            ("T", "T IY1"),
            ("U", "Y UW1"),
            ("V", "V IY1"),
            ("W", "D AH1 B AH0 L Y UW1"),
            ("X", "EH1 K S"),
            ("Y", "W AY1"),
            ("Z", "Z IY1"),
        ];
        word.to_ascii_uppercase()
            .chars()
            .filter_map(|c| {
                if !c.is_ascii_uppercase() {
                    return None;
                }
                let idx = (c as u8 - b'A') as usize;
                LETTER_PHONES.get(idx).map(|(_, ph)| *ph)
            })
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// Convert Chinese text to phonemes with per-character phoneme counts (word2ph).
    ///
    /// Uses jieba word segmentation + full ToneSandhi rules (不/一/轻声/三声连读),
    /// matching the Python GPT-SoVITS text frontend.
    ///
    /// Returns `(phoneme_string, word2ph)` where `word2ph[i]` = number of phonemes for BERT
    /// content token i (after CLS/SEP removal). Includes ALL characters; supported
    /// punctuation produces one phone, while spaces and unsupported characters produce zero.
    pub fn convert_chinese_with_word2ph(&self, text: &str) -> Result<(String, Vec<usize>)> {
        self.convert_chinese_with_word2ph_and_overrides(text, &[])
    }

    pub(crate) fn convert_chinese_with_word2ph_and_overrides(
        &self,
        text: &str,
        overrides: &[Option<PinyinOverride>],
    ) -> Result<(String, Vec<usize>)> {
        let result = self.convert_chinese_with_segments_and_overrides(text, overrides)?;
        Ok((result.phonemes, result.word2ph))
    }

    pub(crate) fn convert_chinese_with_segments_and_overrides(
        &self,
        text: &str,
        overrides: &[Option<PinyinOverride>],
    ) -> Result<ChineseG2p> {
        let total_chars = text.chars().count();
        if !overrides.is_empty() && overrides.len() != total_chars {
            return Err(Error::TextError(format!(
                "pinyin override count {} does not match text character count {}",
                overrides.len(),
                total_chars
            )));
        }

        let runs = split_script_runs(text, overrides);
        let mut phonemes: Vec<String> = Vec::new();
        let mut word2ph: Vec<usize> = Vec::with_capacity(total_chars);
        let mut segments: Vec<ModelSegment> = Vec::with_capacity(runs.len());

        for run in runs {
            let n_chars = run.char_end - run.char_start;
            if run.is_english {
                let eng_ph_str = self.convert_english(run.text)?;
                let before = phonemes.len();
                phonemes.extend(
                    eng_ph_str
                        .split_whitespace()
                        .filter(|s| !s.is_empty())
                        .map(str::to_string),
                );
                let n_ph = phonemes.len() - before;
                distribute_word2ph(&mut word2ph, n_chars, n_ph);
                if n_ph > 0 {
                    push_model_segment(&mut segments, ModelSegment::English { phone_len: n_ph });
                }
            } else {
                let run_overrides = if overrides.is_empty() {
                    &[][..]
                } else {
                    &overrides[run.char_start..run.char_end]
                };
                if let Some(seg) =
                    self.convert_chinese_run(run.text, run_overrides, &mut phonemes, &mut word2ph)?
                {
                    push_model_segment(&mut segments, seg);
                }
            }
        }

        Ok(ChineseG2p {
            phonemes: phonemes.join(" "),
            word2ph,
            segments,
        })
    }

    fn convert_chinese_run(
        &self,
        text: &str,
        overrides: &[Option<PinyinOverride>],
        phonemes: &mut Vec<String>,
        word2ph: &mut Vec<usize>,
    ) -> Result<Option<ModelSegment>> {
        let tags = self.jieba.tag(text, true);
        let contextual = polyphone::contextual_readings(text, &tags);
        let syllables: Vec<_> = text
            .chars()
            .enumerate()
            .map(|(index, ch)| {
                contextual.get(index).copied().flatten().or_else(|| {
                    let spelling = ch.to_pinyin()?.with_tone_num_end();
                    let (base, tone) = match spelling.as_bytes().last()? {
                        last @ b'1'..=b'5' => {
                            (&spelling[..spelling.len() - 1], u32::from(last - b'0'))
                        }
                        _ => (spelling, 5),
                    };
                    Some((
                        match base {
                            "lü" => "lv",
                            "lüe" => "lve",
                            "nü" => "nv",
                            "nüe" => "nve",
                            other => other,
                        },
                        tone,
                    ))
                })
            })
            .collect();
        let lexical_tones: Vec<_> = syllables
            .iter()
            .map(|reading| reading.map_or(0, |(_, tone)| tone))
            .collect();
        let seg: Vec<(String, String)> = tags
            .iter()
            .map(|t| (t.word.to_string(), t.tag.to_string()))
            .collect();
        let merged = self.tone_sandhi.pre_merge_with_tones(seg, &lexical_tones);

        let mut seg_text = String::with_capacity(text.len());
        let mut seg_word2ph: Vec<usize> = Vec::new();
        let mut seg_phone_len = 0usize;
        let mut char_index = 0usize;

        for (word, pos) in &merged {
            let word_chars: Vec<char> = word.chars().collect();
            let override_at = |index| overrides.get(index).and_then(Option::as_ref);
            let mut tones: Vec<u32> = (char_index..char_index + word_chars.len())
                .map(|index| override_at(index).map_or(lexical_tones[index], |pinyin| pinyin.tone))
                .collect();
            self.tone_sandhi
                .modified_tone(word, pos, &mut tones, self.jieba);

            for (local_index, &ch) in word_chars.iter().enumerate() {
                let index = char_index + local_index;
                let explicit = override_at(index);
                let reading = explicit
                    .map(|pinyin| (pinyin.base.as_str(), pinyin.tone))
                    .or_else(|| syllables[index].map(|(base, _)| (base, tones[local_index])));
                let before = phonemes.len();
                if let Some((base, tone)) = reading {
                    if let Some(&(initial, final_base)) = self.pinyin_map.get(base) {
                        if !initial.is_empty() {
                            phonemes.push(initial.to_string());
                        }
                        phonemes.push(format!("{final_base}{tone}"));
                    } else if explicit.is_some() {
                        return Err(Error::TextError(format!(
                            "unsupported pinyin annotation '{base}{tone}'"
                        )));
                    }
                } else if let Some(phone) = punctuation_phone(ch) {
                    phonemes.push(phone.to_string());
                }
                let count = phonemes.len() - before;
                word2ph.push(count);
                if count > 0 {
                    seg_text.push(ch);
                    seg_word2ph.push(count);
                    seg_phone_len += count;
                }
            }
            char_index += word_chars.len();
        }

        Ok((seg_phone_len > 0).then_some(ModelSegment::Chinese {
            text: seg_text,
            word2ph: seg_word2ph,
            phone_len: seg_phone_len,
        }))
    }

    /// Convert text to phonemes
    pub fn convert(&self, text: &str, language: Language) -> Result<String> {
        match language {
            Language::Chinese => self.convert_chinese(text),
            Language::English => self.convert_english(text),
            Language::Auto => self.convert_auto(text),
            _ => Err(Language::unsupported_synthesis(language.code())),
        }
    }

    fn convert_chinese(&self, text: &str) -> Result<String> {
        let (phonemes, _) = self.convert_chinese_with_word2ph(text)?;
        Ok(phonemes)
    }

    /// Convert English text to ARPABET phonemes via CMUdict lookup.
    /// Words not found in CMUdict are spelled letter-by-letter.
    fn convert_english(&self, text: &str) -> Result<String> {
        let normalized = text
            .chars()
            .any(|ch| ch.is_ascii_digit() || matches!(ch, '０'..='９'))
            .then(|| {
                TextNormalizer::new()
                    .normalize_mapped(text, Language::English)
                    .into_parts()
                    .0
            });
        let text = normalized.as_deref().unwrap_or(text);
        let mut phonemes = Vec::new();
        let mut word = String::new();
        let mut has_word = false;
        let mut after_pause = false;
        for ch in text.chars().chain(std::iter::once(' ')) {
            if ch.is_alphabetic() || matches!(ch, '\'' | '’' | '-') {
                word.push(if ch == '’' { '\'' } else { ch });
                continue;
            }
            if !word.is_empty() {
                let phones = self.english_word_to_phonemes(word.trim_matches('\''));
                if !phones.is_empty() {
                    phonemes.push(phones);
                    has_word = true;
                    after_pause = false;
                }
                word.clear();
            }
            let pause = match ch {
                ',' | ';' | ':' | '，' | '；' | '：' => ",",
                '.' | '。' => ".",
                '?' | '？' => "?",
                '!' | '！' => "!",
                '…' => "…",
                '—' => "-",
                _ => continue,
            };
            if !after_pause {
                phonemes.push(pause.to_string());
                after_pause = true;
            }
        }
        Ok(if has_word {
            phonemes.join(" ")
        } else {
            String::new()
        })
    }

    /// Convert one English word to space-separated ARPABET phonemes.
    ///
    /// Strategy (in order):
    /// 1. Standalone uppercase `"A"` -> `"EY1"` (matching upstream `text/english.py`)
    /// 2. CMUdict lookup (covers ~124K words + upstream acronym/hot-dict fixes)
    /// 3. Hyphen-split parts individually (e.g. `"state-of-the-art"`, `"OpenAI-compatible"`)
    /// 4. Possessive `'s` suffix with English voicing (`S` / `AH0 Z` / `Z`)
    /// 5. CamelCase / PascalCase split for OOV identifiers (e.g. `"OpenAI"`, `"macOS"`)
    /// 6. Spell letter-by-letter as fallback for abbreviations / proper nouns
    fn english_word_to_phonemes(&self, word: &str) -> String {
        // Strip surrounding punctuation for lookup, but remember to not lose it
        let alpha_word: String = word
            .chars()
            .filter(|c| c.is_alphabetic() || matches!(*c, '\'' | '-'))
            .collect();
        if alpha_word.is_empty() {
            return String::new();
        }
        if alpha_word == "A" {
            return "EY1".to_string();
        }

        // Direct CMUdict lookup
        if let Some(phones) = self.cmudict_lookup(&alpha_word) {
            return phones.to_string();
        }

        // Hyphenated compound: convert each part recursively
        if alpha_word.contains('-') {
            let parts: Vec<String> = alpha_word
                .split('-')
                .filter(|part| !part.is_empty())
                .map(|part| self.english_word_to_phonemes(part.trim_matches('\'')))
                .filter(|phones| !phones.is_empty())
                .collect();
            return parts.join(" ");
        }

        // Possessive 's for OOV bases (direct lookup already covers dictionary entries like IT'S)
        if let Some(base) = alpha_word
            .strip_suffix("'s")
            .or_else(|| alpha_word.strip_suffix("'S"))
            && base.chars().any(|c| c.is_ascii_alphabetic())
        {
            let mut base_phones = self.english_word_to_phonemes(base);
            if let Some(last) = base_phones.split_whitespace().last() {
                let suffix = match last {
                    "P" | "T" | "K" | "F" | "TH" | "HH" => " S",
                    "S" | "Z" | "SH" | "ZH" | "CH" | "JH" => " AH0 Z",
                    _ => " Z",
                };
                base_phones.push_str(suffix);
                return base_phones;
            }
        }

        // CamelCase / PascalCase compound split (e.g. OpenAI, macOS, FastAPI, TypeScript)
        let camel_parts = split_camel_case(&alpha_word);
        if camel_parts.len() > 1 {
            let parts: Vec<String> = camel_parts
                .into_iter()
                .map(|part| self.english_word_to_phonemes(part))
                .filter(|phones| !phones.is_empty())
                .collect();
            if !parts.is_empty() {
                return parts.join(" ");
            }
        }

        // OOV fallback: spell letter-by-letter
        Self::spell_arpabet(&alpha_word)
    }

    /// Auto-detect language and convert
    fn convert_auto(&self, text: &str) -> Result<String> {
        let mut chinese_count = 0;
        let mut english_count = 0;
        let mut japanese_count = 0;
        let mut korean_count = 0;

        for c in text.chars() {
            match c {
                '\u{4E00}'..='\u{9FFF}' => chinese_count += 1,
                'a'..='z' | 'A'..='Z' => english_count += 1,
                '\u{3040}'..='\u{309F}' | '\u{30A0}'..='\u{30FF}' => japanese_count += 1,
                '\u{1100}'..='\u{11FF}' | '\u{AC00}'..='\u{D7A3}' => korean_count += 1,
                _ => {}
            }
        }

        let lang = if chinese_count >= japanese_count
            && chinese_count >= korean_count
            && chinese_count >= english_count
        {
            Language::Chinese
        } else if japanese_count >= korean_count && japanese_count >= english_count {
            Language::Japanese
        } else if korean_count >= english_count {
            Language::Korean
        } else {
            Language::English
        };

        self.convert(text, lang)
    }
}

fn split_script_runs<'a>(
    text: &'a str,
    overrides: &[Option<PinyinOverride>],
) -> Vec<ScriptRun<'a>> {
    let mut runs = Vec::new();
    let mut current_lang: Option<bool> = None;
    let mut run_byte_start = 0usize;
    let mut run_char_start = 0usize;
    let mut total_chars = 0usize;

    for (char_idx, (byte_idx, ch)) in text.char_indices().enumerate() {
        total_chars = char_idx + 1;
        let strong = if ch.is_ascii_alphabetic() {
            Some(true)
        } else if (!ch.is_ascii() && ch.to_pinyin().is_some())
            || overrides.get(char_idx).and_then(Option::as_ref).is_some()
        {
            Some(false)
        } else {
            None
        };

        if let Some(lang) = strong {
            match current_lang {
                None => current_lang = Some(lang),
                Some(prev) if prev != lang => {
                    runs.push(ScriptRun {
                        is_english: prev,
                        text: &text[run_byte_start..byte_idx],
                        char_start: run_char_start,
                        char_end: char_idx,
                    });
                    run_byte_start = byte_idx;
                    run_char_start = char_idx;
                    current_lang = Some(lang);
                }
                Some(_) => {}
            }
        }
    }

    if run_byte_start < text.len() {
        runs.push(ScriptRun {
            is_english: current_lang.unwrap_or(false),
            text: &text[run_byte_start..],
            char_start: run_char_start,
            char_end: total_chars,
        });
    }
    runs
}

fn distribute_word2ph(word2ph: &mut Vec<usize>, n_chars: usize, n_ph: usize) {
    if n_chars == 0 {
        return;
    }
    if n_ph == 0 {
        word2ph.extend(std::iter::repeat_n(0, n_chars));
        return;
    }
    let per_char = n_ph / n_chars;
    let remainder = n_ph % n_chars;
    for i in 0..n_chars {
        word2ph.push(per_char + usize::from(i < remainder));
    }
}

fn push_model_segment(segments: &mut Vec<ModelSegment>, segment: ModelSegment) {
    match (segments.last_mut(), segment) {
        (Some(ModelSegment::English { phone_len: prev }), ModelSegment::English { phone_len }) => {
            *prev += phone_len;
        }
        (
            Some(ModelSegment::Chinese {
                text: prev_text,
                word2ph: prev_word2ph,
                phone_len: prev_len,
            }),
            ModelSegment::Chinese {
                text,
                word2ph,
                phone_len,
            },
        ) => {
            prev_text.push_str(&text);
            prev_word2ph.extend(word2ph);
            *prev_len += phone_len;
        }
        (_, segment) => segments.push(segment),
    }
}

fn split_camel_case(word: &str) -> Vec<&str> {
    let bytes = word.as_bytes();
    if bytes.len() < 2 || !word.is_ascii() {
        return vec![word];
    }
    let mut parts = Vec::new();
    let mut start = 0usize;
    for i in 1..bytes.len() {
        let prev = bytes[i - 1];
        let curr = bytes[i];
        let next = bytes.get(i + 1).copied();
        let split = (prev.is_ascii_lowercase() && curr.is_ascii_uppercase())
            || (prev.is_ascii_uppercase()
                && curr.is_ascii_uppercase()
                && next.is_some_and(|b| b.is_ascii_lowercase()));
        if split {
            parts.push(&word[start..i]);
            start = i;
        }
    }
    parts.push(&word[start..]);
    parts
}

fn punctuation_phone(c: char) -> Option<&'static str> {
    match c {
        '!' => Some("!"),
        ',' => Some(","),
        '-' => Some("-"),
        '.' => Some("."),
        '?' => Some("?"),
        '…' => Some("…"),
        _ => None,
    }
}

impl Default for G2PConverter {
    fn default() -> Self {
        Self::new().unwrap()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn polyphone_lexicon_uses_trained_symbols() {
        let map = pinyin_split();
        let symbols = super::super::SymbolTable::new();
        let mut readings = std::collections::HashSet::new();
        let mut phrases = std::collections::HashSet::new();
        for &(ch, (base, tone), words) in polyphone::READINGS {
            assert!((1..=5).contains(&tone), "{base}{tone}");
            let (initial, final_base) = map[base];
            assert!(
                initial.is_empty() || symbols.get_id(initial).is_some(),
                "{base}"
            );
            for surface_tone in 1..=5 {
                assert!(
                    symbols
                        .get_id(&format!("{final_base}{surface_tone}"))
                        .is_some(),
                    "{base}"
                );
            }
            for word in words.split_whitespace() {
                assert!(word.contains(ch), "{word} has no {ch}");
                assert!(
                    readings.insert((word, ch)),
                    "duplicate reading for {ch} in {word}"
                );
                phrases.insert(word);
            }
        }
        assert!((200..=500).contains(&phrases.len()));
    }

    #[test]
    fn concurrent_converters_share_read_only_dictionaries() {
        use std::sync::Barrier;

        let barrier = Barrier::new(4);
        let converters = std::thread::scope(|scope| {
            let threads: Vec<_> = (0..4)
                .map(|_| {
                    scope.spawn(|| {
                        barrier.wait();
                        G2PConverter::new().unwrap()
                    })
                })
                .collect();
            threads
                .into_iter()
                .map(|thread| thread.join().unwrap())
                .collect::<Vec<_>>()
        });
        let first = &converters[0];
        for converter in &converters {
            assert!(std::ptr::eq(first.jieba, converter.jieba));
            assert!(std::ptr::eq(
                first.cmudict.get("HELLO").unwrap(),
                converter.cmudict.get("HELLO").unwrap()
            ));
            assert_eq!(
                converter.convert("你好", Language::Chinese).unwrap(),
                "n i2 h ao3"
            );
            assert_eq!(
                converter.cmudict_lookup("Hello"),
                first.cmudict_lookup("HELLO")
            );
        }
    }

    #[test]
    fn chinese_phones_match_upstream_opencpop() {
        let converter = G2PConverter::new().unwrap();
        let symbols = crate::text_frontend::symbols::SymbolTable::new();
        // GPT-SoVITS bf81cdb, text/opencpop-strict.txt: preserve the trained phone vocabulary.
        let cases = [
            ("a", "AA a"),
            ("ai", "AA ai"),
            ("an", "AA an"),
            ("ang", "AA ang"),
            ("ao", "AA ao"),
            ("e", "EE e"),
            ("ei", "EE ei"),
            ("en", "EE en"),
            ("eng", "EE eng"),
            ("er", "EE er"),
            ("o", "OO o"),
            ("ou", "OO ou"),
            ("bei", "b ei"),
            ("cei", "c ei"),
            ("ci", "c i0"),
            ("dei", "d ei"),
            ("fei", "f ei"),
            ("gei", "g ei"),
            ("hei", "h ei"),
            ("kei", "k ei"),
            ("lei", "l ei"),
            ("mei", "m ei"),
            ("nei", "n ei"),
            ("pei", "p ei"),
            ("si", "s i0"),
            ("tei", "t ei"),
            ("wei", "w ei"),
            ("yan", "y En"),
            ("ye", "y E"),
            ("zei", "z ei"),
            ("zi", "z i0"),
            ("zhei", "zh ei"),
            ("shei", "sh ei"),
        ];
        for (base, phones) in cases {
            for tone in 1..=5 {
                let overrides = [Some(PinyinOverride {
                    base: base.into(),
                    tone,
                })];
                let (actual, word2ph) = converter
                    .convert_chinese_with_word2ph_and_overrides("字", &overrides)
                    .unwrap();
                let expected = format!("{phones}{tone}");
                assert_eq!(actual, expected, "{base}{tone}");
                let expected_ids: Vec<_> = expected
                    .split_whitespace()
                    .map(|phone| symbols.get_id(phone).unwrap())
                    .collect();
                assert_eq!(symbols.encode(&actual).unwrap(), expected_ids);
                assert_eq!(word2ph, vec![expected_ids.len()]);
            }
        }
        assert_eq!(
            converter.convert("陪你", Language::Chinese).unwrap(),
            "p ei2 n i3"
        );
    }

    #[test]
    fn test_g2p_chinese_initials_finals() {
        let converter = G2PConverter::new().unwrap();
        let result = converter.convert("你好", Language::Chinese).unwrap();
        // Tone sandhi: 你(3) + 好(3) → ni2 hao3
        assert!(result.contains("n "), "should have initial 'n'");
        assert!(result.contains("ao"), "should have final 'ao'");
        // Tone sandhi: ni3 + hao3 → ni2 + hao3
        assert_eq!(result, "n i2 h ao3", "third-tone sandhi should apply");
    }

    #[test]
    fn test_g2p_english() {
        let converter = G2PConverter::new().unwrap();
        let result = converter.convert("Hello", Language::English);
        assert!(result.is_ok());
    }

    #[test]
    fn direct_english_g2p_preserves_numbers() {
        let converter = G2PConverter::new().unwrap();
        for (input, spoken) in [
            ("123", "one hundred twenty three"),
            ("12.5%", "twelve point five percent"),
            ("v12", "v one two"),
            ("１２", "twelve"),
        ] {
            assert_eq!(
                converter.convert(input, Language::English).unwrap(),
                converter.convert(spoken, Language::English).unwrap(),
                "{input}"
            );
        }
    }

    #[test]
    fn english_preserves_model_punctuation_between_words() {
        let converter = G2PConverter::new().unwrap();
        let phones = |s| converter.convert(s, Language::English).unwrap();
        let (a, b) = (phones("hello"), phones("world"));
        assert_eq!(phones("Hello,world!"), format!("{a} , {b} !"));
        assert_eq!(phones("Hello: world?"), format!("{a} , {b} ?"));
        assert_eq!(phones("Hello… world."), format!("{a} … {b} ."));
        assert_eq!(phones("Hello!!!"), format!("{a} !"));
        assert_eq!(phones("don’t"), phones("don't"));
        assert!(phones("...?!").is_empty());
    }

    #[test]
    fn english_hyphenated_words_use_word_pronunciations() {
        let converter = G2PConverter::new().unwrap();
        for (input, spoken) in [
            ("twenty-one", "twenty one"),
            ("state-of-the-art", "state of the art"),
            ("hello-XYZ", "hello XYZ"),
            ("--hello--", "hello"),
        ] {
            assert_eq!(
                converter.convert(input, Language::English).unwrap(),
                converter.convert(spoken, Language::English).unwrap(),
                "{input}"
            );
        }
    }

    #[test]
    fn test_chinese_punctuation_produces_phones() {
        let converter = G2PConverter::new().unwrap();
        let text = "中道崩殂,今天下三分.";
        let (phones, word2ph) = converter.convert_chinese_with_word2ph(text).unwrap();
        let phone_count = phones.split_whitespace().count();

        assert_eq!(word2ph.len(), text.chars().count());
        assert_eq!(word2ph[4], 1, "comma should produce one phone");
        assert_eq!(word2ph.last(), Some(&1), "period should produce one phone");
        assert_eq!(word2ph.iter().sum::<usize>(), phone_count);
        assert!(phones.split_whitespace().any(|phone| phone == ","));
        assert!(phones.split_whitespace().any(|phone| phone == "."));
    }

    #[test]
    fn rejects_unsupported_explicit_and_detected_languages() {
        let converter = G2PConverter::new().unwrap();
        for (text, language, code) in [
            ("こんにちは", Language::Japanese, "ja"),
            ("안녕하세요", Language::Korean, "ko"),
            ("你好", Language::Cantonese, "yue"),
            ("こんにちは", Language::Auto, "ja"),
            ("안녕하세요", Language::Auto, "ko"),
        ] {
            let error = converter.convert(text, language).unwrap_err();
            assert!(matches!(error, Error::TextError(message)
                if message.contains(code) && message.contains("auto (zh/en)")));
        }
    }

    #[test]
    fn test_bu_sandhi() {
        let converter = G2PConverter::new().unwrap();
        // 不怕: 不(4th-tone follows) → tone 2
        let result = converter.convert("不怕", Language::Chinese).unwrap();
        // 不 is bu4 normally; before 怕(pa4) → bu2. 怕 stays pa4.
        assert!(
            result.contains("u2"),
            "不 before 4th tone should become tone 2: got {}",
            result
        );
    }

    #[test]
    fn test_yi_sandhi() {
        let converter = G2PConverter::new().unwrap();
        // 一天: 一 before non-4th-tone → tone 4
        let result = converter.convert("一天", Language::Chinese).unwrap();
        assert!(
            result.contains("i4"),
            "一 before non-4th-tone should become tone 4: got {}",
            result
        );

        // 一段: 一 before 4th tone → tone 2
        let result2 = converter.convert("一段", Language::Chinese).unwrap();
        assert!(
            result2.contains("i2"),
            "一 before 4th-tone should become tone 2: got {}",
            result2
        );
    }

    #[test]
    fn test_neural_sandhi_word() {
        let converter = G2PConverter::new().unwrap();
        // 知识: in must_neural_tone_words → last char → tone 5
        let (phones, _) = converter.convert_chinese_with_word2ph("知识").unwrap();
        assert!(
            phones.contains("ir5"),
            "知识 last char should be tone 5: got {}",
            phones
        );
    }

    #[test]
    fn test_three_sandhi_three_char() {
        let converter = G2PConverter::new().unwrap();
        // 所有人: 所有(tone3+tone3) / 人(tone2) — sub1 all-tone-3 len==2 → first char → tone 2
        // 所=suo3, 有=you3, 人=ren2 — not all tone 3, else branch
        // split "所有人" → ["所有","人"] (2+1), t1=[3,3], t2=[2]
        // t1_all3=true, len==2 → tones[0]=2
        let (phones, _) = converter.convert_chinese_with_word2ph("所有人").unwrap();
        // 所 should be tone 2
        assert!(
            phones.contains("uo2"),
            "所 should change to tone 2 in 所有人: got {}",
            phones
        );
    }

    #[test]
    fn english_acronyms_hot_dict_possessives_and_camel_case() {
        let converter = G2PConverter::new().unwrap();
        let symbols = super::super::SymbolTable::new();
        for (word, expected) in [
            ("AI", "EY1 AY1"),
            ("AE", "EY1 IY1"),
            ("AR", "EY1 AA1 R"),
            ("iOS", "AY1 OW1 EH1 S"),
            ("OS", "OW1 EH1 S"),
            ("HUD", "EY1 CH Y UW1 D IY1"),
            ("A", "EY1"),
            ("a", "AH0"),
            ("ChatGPT", "CH AE1 T JH IY1 P IY1 T IY1"),
            ("JSON", "JH EY1 S AH0 N"),
            ("Conda", "K AA1 N D AH0"),
            ("OpenAI", "OW1 P AH0 N EY1 AY1"),
            ("macOS", "M AE1 K OW1 EH1 S"),
            ("FastAPI", "F AE1 S T EY1 P IY1 AY1"),
            ("TypeScript", "T AY1 P S K R IH1 P T"),
            ("OpenAI's", "OW1 P AH0 N EY1 AY1 Z"),
            ("Rust's", "R AH1 S T S"),
            ("it's", "IH1 T S"),
            ("don't", "D OW1 N T"),
        ] {
            let actual = converter.convert(word, Language::English).unwrap();
            assert_eq!(actual, expected, "{word}");
            for phone in actual.split_whitespace() {
                assert!(symbols.get_id(phone).is_some(), "{word}: {phone}");
            }
        }
        assert_eq!(
            converter.convert("HTTPSServer", Language::English).unwrap(),
            converter
                .convert("HTTPS Server", Language::English)
                .unwrap()
        );
        assert_eq!(
            converter
                .convert("OpenAI-compatible", Language::English)
                .unwrap(),
            converter
                .convert("OpenAI compatible", Language::English)
                .unwrap()
        );
        assert!(
            converter
                .convert("VITS's", Language::English)
                .unwrap()
                .ends_with("S AH0 Z")
        );
        assert!(
            converter
                .convert("Ł", Language::English)
                .unwrap()
                .is_empty()
        );
    }
}
