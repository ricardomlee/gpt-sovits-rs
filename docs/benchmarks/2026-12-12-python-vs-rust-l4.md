# 2026-12-12 同机横向基准：`gpt-sovits-rs v1.4.0` vs 上游 Python `api_v2.py`（NVIDIA L4）

<p align="center">
  <img src="../../assets/benchmark-l4-zh.webp" alt="GPT-SoVITS-RS v1.4.0 与上游 Python api_v2.py 同机实测对比（NVIDIA L4）" width="880">
</p>

本报告记录 `gpt-sovits-rs v1.4.0`（纯 Rust，F32 + 持久化 CUDA Graph `--mode auto`）与上游 Python `GPT-SoVITS`（`api_v2.py`，默认开启 `is_half=True` FP16）在**同一台 GPU、同一套 SHA-256 校验 v2 权重、同一段 4.98 s 中文参考录音**下的严格单服务隔离对照结果。

## 1. 软硬件与评测条件

| 项目 | 配置详情 |
| --- | --- |
| **GPU / 驱动 / CUDA** | `NVIDIA L4`（23,034 MiB VRAM，Ada Lovelace `sm_89`，空卡基线 `0 MiB`），Driver `580.82.07`，CUDA `13.0` |
| **操作系统** | Ubuntu `24.04.5 LTS`（Google Colab L4） |
| **同源权重** | 公开 GPT-SoVITS v2 预训练权重：`s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt` + `s2G2333k.pth` ⇄ `gpt-model.safetensors` + `sovits-model.safetensors`，配套 `chinese-roberta-wwm-ext-large`、`chinese-hubert-base`、`sv` |
| **参考音频与参数** | 4.98 s 44.1 kHz 单声道中文参考录音（`lang=zh`）；`top_k=15`、`top_p=1.0`、`temperature=1.0`、`repetition_penalty=1.35`、`split_method=cut5`、`seed=42` |
| **评测轮次与隔离** | 6 组语料（5 条完整 WAV + 1 条三句流式 WAV），每组 `warmup=2` + `repeats=5`（共 30 次计入统计）；Rust（`9880`）与 Python（`9882`）严格分开启动，切换前确认显存归 `0 MiB` |
| **`gpt-sovits-rs` 配置** | `v1.4.0`，**F32**，`--device cuda --mode auto`（持久化 CUDA Graph），`CUDA_COMPUTE_CAP=89` |
| **上游 Python `api_v2.py` 配置** | `RVC-Boss/GPT-SoVITS` commit `6d51ffc`，Python `3.13.18`，PyTorch `2.14.1+cu130`，**`is_half=True`（FP16）**，`torch.compile=False` |

> **公平性注记**：
> 1. Python 侧在正式冷启动计时前先执行一次预缓存，排除 `G2PWModel` / `fast_langdetect` 首次在线下载耗时；Rust 侧同步补测了同等 OS 页缓存条件下的进程冷启动，并同时记录首次冷盘 + CUDA JIT 耗时。
> 2. 流式 WAV 响应头的 `data_size` 字段为流式占位值（`0xFFFFFFFF` 或 `0`），本报告按实际写入的 PCM 字节数除以 `32000 * 2` 计算真实音频时长与 RTF。

## 2. 总览对比

| 指标 | 上游 Python `api_v2.py` (FP16) | `gpt-sovits-rs v1.4.0` (F32 CUDA Graph) | 对比 / 加速比 |
| --- | ---: | ---: | ---: |
| **原生包 / 本地运行环境体积** | `venv` **9.3 GiB**（含文本前端共 **10.5 GiB**，不含模型） | 原生发布包 **9–15 MiB**（CUDA 二进制 `33–35 MiB`） | **> 300x 缩减** |
| **Docker 镜像体积**（本地 `docker images` 实测） | 通常 **10–15 GB** | CPU：**220 MB** / CUDA：**1.35–1.36 GB** | **~8–10x 缩减** |
| **冷启动 → 服务就绪**（同页缓存） | `11.21 s`（`/openapi.json` 200） | **`2.06 s`**（`/health` 200；冷盘首次 `13.88 s`） | **`5.44x` 更快** |
| **冷启动 → 首句 WAV**（同页缓存） | `20.83 s` | **`2.33 s`**（冷盘首次含 JIT `20.04 s`） | **`8.94x` 更快** |
| **30 次热推理累计（6 组 × 5）** | `35.37 s`（生成 `125.40 s` 音频） | **`11.02 s`**（生成 `107.00 s` 音频） | **`3.21x` 更快** |
| **总体 RTF** | `0.2821`（3.54x 实时） | **`0.1030`**（**9.71x 实时**） | **`2.74x` 更低** |
| **整卡显存（空卡 `0 MiB` 起算）** | 常驻 `1762 MiB` / 峰值 **`1838 MiB`**（`1.79 GiB`，FP16） | 常驻 `2734 MiB` / 峰值 **`2958 MiB`**（`2.89 GiB`，F32） | `+1120 MiB`（F32 vs FP16） |

> **关于显存与精度**：上游 Python 默认启用 `is_half=True`（FP16），显存峰值比 F32 省约 `1.1 GiB`；`gpt-sovits-rs` 基于 [FP16 / BF16 混合精度实验](../experiments/mixed-precision.md) 的受控结论保持全链路 **F32**，在全 F32 精度下依然取得 **2.40x–6.61x** 的端到端延迟领先，且推理期间显存增量仅 `+224 MiB`。

## 3. 逐条语料中位数与 RTF 明细

| 语料 ID | 模式 | 文本 | Python 中位数 | Python 首 PCM | Python 时长 / RTF | Rust 中位数 | Rust 首 PCM | Rust 时长 / RTF | 端到端加速比 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `short_hao` | full | 好。 | `646.6 ms` | `646.5 ms` | `0.94 s` / `0.6867` | **`98.5 ms`** | **`98.4 ms`** | `0.72 s` / **`0.1368`** | **`6.56x`** |
| `short_ack` | full | 收到。 | `655.0 ms` | `654.8 ms` | `1.26 s` / `0.5204` | **`99.2 ms`** | **`98.8 ms`** | `0.72 s` / **`0.1376`** | **`6.61x`** |
| `zh_greeting` | full | 面包刚出炉，坐下来一起吃早餐吧。 | `1034.2 ms` | `1033.9 ms` | `3.56 s` / `0.2916` | **`319.7 ms`** | **`319.4 ms`** | `3.12 s` / **`0.1025`** | **`3.23x`** |
| `zh_mixed` | full | HTTP API 已经就绪，请把音量调到50%，10分钟后再提醒我。 | `1949.5 ms` | `1948.7 ms` | `8.86 s` / `0.2210` | **`813.9 ms`** | **`813.2 ms`** | `8.16 s` / **`0.0998`** | **`2.40x`** |
| `en_river` | full | The rain has stopped. We can walk home by the river. | `1092.2 ms` | `1091.9 ms` | `3.72 s` / `0.2924` | **`302.1 ms`** | **`301.8 ms`** | `2.92 s` / **`0.1035`** | **`3.62x`** |
| `zh_stream` | stream | 第一句话已经说完了。现在开始播放第二句话。最后请确认声音是否完整。 | `1678.9 ms` | `355.5 ms` | `6.74 s` / `0.2506` | **`571.5 ms`** | **`338.6 ms`** | `5.76 s` / **`0.0990`** | **`2.94x`** |

## 4. 波形信号完整性与时长差异说明

对本次保存的全部 60 段计入统计的 WAV（Python 30 段 + Rust 30 段）进行了逐文件信号与静音边界核验（10 ms 帧 RMS，静音阈值 `-40 dBFS`）：

- **确定性与信号检查**：两组全部 `30/30` 段 WAV 在 `seed=42` 下 5 次复测均**逐字节一致**，削波 `0/30`，静音/非有限值 `0/30`。
- **为何 Rust 累计时长（`107.00 s`）比 Python（`125.40 s`）短约 15%**：上游 Python `api_v2.py` 默认 `fragment_interval=0.3 s`，在每段末尾追加约 `0.32–0.49 s` 尾部静音与较长句间停顿；`gpt-sovits-rs` 默认句间间隔 `0.12 s`，尾段静音约 `0.08–0.21 s`。去除首尾静音后，核心有效语段时长高度接近：

| 语料 ID | Python 有效语段 / 尾静音 | Rust 有效语段 / 尾静音 | 离线 Whisper-small 核验备注 |
| --- | ---: | ---: | --- |
| `short_hao` | `0.51 s` / `0.38 s` | `0.52 s` / `0.09 s` | 有效语段基本一致（`0.51` vs `0.52 s`） |
| `short_ack` | `0.78 s` / `0.43 s` | `0.54 s` / `0.12 s` | Rust 5/5 准确识别为“收到” |
| `zh_greeting` | `3.01 s` / `0.49 s` | `3.00 s` / `0.08 s` | 有效语段几乎完全一致（`3.01` vs `3.00 s`） |
| `zh_mixed` | `8.47 s` / `0.38 s` | `8.05 s` / `0.08 s` | 有效发声时长 Rust `6.68 s` vs Python `6.17 s`（注：本次均固定传 `lang=zh`，混读建议生产环境传 `auto`） |
| `en_river` | `3.15 s` / `0.43 s` | `2.70 s` / `0.12 s` | 两组 5/5 均完整逐词匹配目标英文句 |
| `zh_stream` | `6.40 s` / `0.32 s` | `5.52 s` / `0.21 s` | 两组 5/5 均完整输出全部 3 个分句 |

> **与上游的关系**：上游 [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) 提供完整的少样本微调训练生态、新版本架构演进及更省显存的 FP16 推理；`gpt-sovits-rs` 定位于面向已有 v2 / v2Pro 音色的零 Python 轻量推理运行时，二者互补分工。
