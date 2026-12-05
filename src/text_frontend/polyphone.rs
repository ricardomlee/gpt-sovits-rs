//! Contextual readings for frequent Mandarin polyphones.

use jieba_rs::Tag;
use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

pub(super) type Syllable = (&'static str, u32);

// Entries give the lexical tone. ToneSandhi applies reductions and changes in context.
pub(super) const READINGS: &[(char, Syllable, &str)] = &[
    (
        '行',
        ("hang", 2),
        "银行 行业 同行 一行 一行字 一行代码 行列 行家 行当 行李 内行 外行 行长",
    ),
    (
        '行',
        ("xing", 2),
        "行走 行为 行程 行动 进行 运行 执行 可行 旅行 游行 行进 步行 发行 一行人 与你同行 结伴同行 代表团一行",
    ),
    (
        '重',
        ("chong", 2),
        "重新 重复 重来 重启 重试 重播 重写 重做 重建 重逢 重叠 重返",
    ),
    (
        '重',
        ("zhong", 4),
        "重量 重要 重视 严重 沉重 重量级 重点 重心 重任 重担 贵重 郑重",
    ),
    (
        '长',
        ("zhang", 3),
        "长大 成长 院长 生长 长成 长高 家长 校长 市长 县长 局长 科长 行长 成长率",
    ),
    (
        '长',
        ("chang", 2),
        "长度 长短 长处 长度单位 长期 长久 长远 长城 长江 长河 特长 擅长",
    ),
    (
        '乐',
        ("yue", 4),
        "音乐 乐器 乐谱 乐章 乐团 乐队 乐曲 器乐 交响乐 管弦乐 配乐 声乐",
    ),
    (
        '乐',
        ("le", 4),
        "快乐 欢乐 乐观 乐意 乐趣 乐事 娱乐 乐园 乐于 取乐 玩乐 喜乐",
    ),
    (
        '着',
        ("zhao", 2),
        "着火 着急 别着急 不着急 干着急 着凉 着迷 着魔 睡着 找着 点着 烧着 着慌 着道",
    ),
    (
        '着',
        ("zhuo", 2),
        "着陆 穿着 衣着 着手 着眼 着重 着力 着装 着落 着色 着墨 着笔",
    ),
    (
        '着',
        ("zhe", 5),
        "看着 走着 听着 站着 坐着 躺着 等着 拿着 抱着 带着 笑着 哭着",
    ),
    (
        '还',
        ("huan", 2),
        "归还 偿还 退还 还钱 还款 还书 还债 还贷 奉还 交还 返还 还原",
    ),
    (
        '还',
        ("hai", 2),
        "还有 还是 还能 还会 还要 还好 还行 还没 还需 还不 还可以",
    ),
    (
        '处',
        ("chu", 3),
        "处理 相处 处置 处分 处事 处境 处于 处罚 处决 处死 处方 处女",
    ),
    (
        '处',
        ("chu", 4),
        "到处 住处 四处 远处 近处 深处 高处 低处 好处 益处 坏处 妙处 长处",
    ),
    (
        '发',
        ("fa", 4),
        "头发 理发 发型 发丝 发梢 白发 毛发 美发 烫发 染发 发夹 发饰",
    ),
    (
        '发',
        ("fa", 1),
        "发现 出发 发生 发展 发出 发送 发声 发布 发音 发行 发放 发芽",
    ),
    (
        '数',
        ("shu", 4),
        "数字 数学 数据 不计其数 数目 数量 数值 数字化 函数 分数 小数 整数",
    ),
    (
        '数',
        ("shu", 3),
        "数不清 数一数 数落 数钱 数到 数得清 数一遍 倒数第一",
    ),
    (
        '调',
        ("tiao", 2),
        "调整 调节 调试 调教 调味 调速 调温 调理 调解 协调 调和 调停",
    ),
    (
        '调',
        ("diao", 4),
        "声调 音调 调查 调研 调动 调度 调任 调回 调出 调入 调档 调用",
    ),
    (
        '弹',
        ("dan", 4),
        "子弹 炸弹 导弹 炮弹 弹药 手榴弹 弹头 弹壳 弹丸 弹片 弹道 弹匣",
    ),
    (
        '弹',
        ("tan", 2),
        "弹琴 弹性 弹奏 弹簧 弹起 反弹 回弹 弹跳 弹力 弹弓 弹射 弹钢琴",
    ),
    (
        '率',
        ("lv", 4),
        "效率 提高效率 工作效率 学习效率 生产效率 概率 频率 比率 汇率 利率 税率 费率 速率 心率 功率 发病率 成长率",
    ),
    (
        '率',
        ("shuai", 4),
        "率领 率先 率队 率性 率直 率真 轻率 草率 坦率 直率",
    ),
    ('传', ("zhuan", 4), "自传 传记 列传 小传 别传 传记文学"),
    (
        '传',
        ("chuan", 2),
        "传统 传递 传播 传说 传来 传达 传真 传染 传送 传输 传承 传闻",
    ),
    (
        '降',
        ("xiang", 2),
        "投降 归降 降服 招降 劝降 受降 降龙 降妖 投降书",
    ),
    (
        '降',
        ("jiang", 4),
        "下降 降温 降低 降价 降幅 降水 降雨 降雪 降落 降落伞 升降 降级",
    ),
    ('觉', ("jiao", 4), "睡觉 午觉 懒觉 一觉 补觉 睡大觉 睡懒觉"),
    (
        '觉',
        ("jue", 2),
        "觉得 感觉 觉察 察觉 觉醒 自觉 知觉 直觉 错觉 幻觉 视觉 听觉",
    ),
    (
        '少',
        ("shao", 4),
        "少年 少女 少男 少年宫 年少 少年人 少儿 少将 少校 少尉 少爷 少壮",
    ),
    (
        '少',
        ("shao", 3),
        "多少 减少 少数 少量 很少 较少 更少 至少 最少 缺少 稀少 少许",
    ),
    (
        '分',
        ("fen", 4),
        "利益分成 成分 部分 本分 身分 分量 分内 分外",
    ),
    ('藏', ("zang", 4), "西藏 藏族 藏语 藏文 宝藏 矿藏 藏区"),
    ('藏', ("cang", 2), "隐藏 收藏 储藏 珍藏 躲藏 藏书 藏身"),
    ('露', ("lou", 4), "露脸 露面 露馅 露一手 露马脚"),
    (
        '露',
        ("lu", 4),
        "露水 露珠 露天 暴露 揭露 裸露 披露 流露 露营",
    ),
    ('得', ("dei", 3), "我得 你得 他得 咱得 还得 非得 总得 都得"),
    ('薄', ("bo", 4), "薄荷 薄荷糖"),
    ('薄', ("bao", 2), "薄片 薄纸 薄饼 薄纱"),
    ('薄', ("bo", 2), "薄弱 单薄 淡薄 稀薄 薄利 刻薄 鄙薄"),
    ('会', ("kuai", 4), "会计 会计师 会计学"),
    ('便', ("pian", 2), "便宜 便宜货 大腹便便"),
    ('系', ("ji", 4), "系鞋带 系上 系扣 系安全带"),
    ('似', ("shi", 4), "似的"),
];

struct Lexicon {
    words: HashMap<&'static str, Vec<Option<Syllable>>>,
    starts: HashSet<char>,
    max_word_bytes: usize,
}

static LEXICON: LazyLock<Lexicon> = LazyLock::new(|| {
    let mut words = HashMap::new();
    let mut starts = HashSet::new();
    let mut max_word_bytes = 0;
    for &(character, reading, phrases) in READINGS {
        for phrase in phrases.split_whitespace() {
            starts.insert(phrase.chars().next().unwrap());
            max_word_bytes = max_word_bytes.max(phrase.len());
            let syllables = words
                .entry(phrase)
                .or_insert_with(|| vec![None; phrase.chars().count()]);
            for (index, ch) in phrase.chars().enumerate() {
                if ch == character {
                    syllables[index] = Some(reading);
                }
            }
        }
    }
    Lexicon {
        words,
        starts,
        max_word_bytes,
    }
});

/// Match Jieba words and phrases made from them. A known prefix also covers a
/// longer compound in one tag, such as 重新 inside 重新启动.
pub(super) fn contextual_readings(text: &str, tags: &[Tag<'_>]) -> Vec<Option<Syllable>> {
    let lexicon = &*LEXICON;
    let mut readings = Vec::new();
    let (mut byte_offset, mut char_offset) = (0, 0);
    let mut through = 0;
    for (index, tag) in tags.iter().enumerate() {
        if index >= through
            && tag
                .word
                .chars()
                .next()
                .is_some_and(|ch| lexicon.starts.contains(&ch))
        {
            let mut bytes = 0;
            let mut longest = None;
            for (end, next) in tags[index..].iter().enumerate() {
                bytes += next.word.len();
                if bytes > lexicon.max_word_bytes {
                    break;
                }
                let word = &text[byte_offset..byte_offset + bytes];
                if let Some(syllables) = lexicon.words.get(word) {
                    longest = Some((index + end + 1, syllables));
                }
            }
            if longest.is_none() {
                longest = tag.word.char_indices().rev().find_map(|(end, _)| {
                    lexicon
                        .words
                        .get(&tag.word[..end])
                        .map(|readings| (index + 1, readings))
                });
            }
            if let Some((end, syllables)) = longest {
                if readings.is_empty() {
                    readings.resize(text.chars().count(), None);
                }
                readings[char_offset..char_offset + syllables.len()].copy_from_slice(syllables);
                through = end;
            }
        }
        byte_offset += tag.word.len();
        char_offset += tag.word.chars().count();
    }
    readings
}
