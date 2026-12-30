# 模型与音色准备指南

GPT-SoVITS-RS 的模型转换器（`gpt-sovits-convert`）完全由 Rust 编写，无需安装 Python 或 PyTorch。本指南帮你把 v2、v2Pro、v2ProPlus、v3、v4 和 v5 权重转换成可直接推理的 `safetensors` 目录结构。

## 先选你的起点

| 手头现状 | 推荐路径 | 空间与内存建议 |
| --- | --- | --- |
| **没有任何模型，想先试听** | [准备公开 v2 演示模型](#准备公开-v2-演示模型)（或用 [Docker 首次运行](FIRST_RUN.zh-CN.md)） | 自动校验约 1.1 GB 下载并转换；预留 6 GiB 磁盘、4 GiB 内存 |
| **有官方 v2 权重** | [手动转换官方四个组件](#准备官方-v2-模型) | 源文件 + 转换结果约 3 GiB；建议预留 6 GiB 磁盘、4 GiB 内存 |
| **要直接下载并试用指定版本** | [一键准备指定模型](#一键准备指定模型) | 每个版本用独立目录，可复用下载缓存 |
| **有 v3、v4 或 v5 权重** | [转换基模或合并 LoRA](#准备-v3-到-v5-模型) | 复用 BERT 和 HuBERT。含声码器的 SoVITS 文件约 1.5 至 1.9 GiB |
| **有自己训练的 v2 / v2Pro 权重** | [接入自训练音色](#自训练音色模型)（复用共享 BERT 和 HuBERT） | 额外转换该音色的 GPT、SoVITS 及可选的 v2Pro SV 向量 |

下表列出默认演示使用的四个组件和 v2Pro 可选的 SV 模型。

| 组件 | 常见来源 | 转换后目标路径 |
| --- | --- | --- |
| GPT v2 / v2Pro | `lj1995/GPT-SoVITS` 或自训练 `.ckpt` | `models/gpt-model.safetensors` |
| SoVITS v2 / v2Pro | `lj1995/GPT-SoVITS` 或自训练 `.pth` | `models/sovits-model.safetensors` |
| Chinese RoBERTa large | 上游 GPT-SoVITS 预训练目录 | `models/bert/bert.safetensors` + `tokenizer.json` |
| Chinese HuBERT base | 上游 GPT-SoVITS 预训练目录 | `models/hubert/hubert.safetensors` |
| ERes2NetV2 SV（v2Pro 可选） | 上游 `pretrained_eres2netv2w24s4ep4.ckpt` | `models/sv/sv.safetensors` |

---

## 准备公开 v2 演示模型

跨平台演示数据（`demo-data/models/` 与 `demo-data/voices/`）一次准备即可在 Windows、Linux、macOS 与 CPU/CUDA 之间直接复用。

| 平台 / 方式 | 一键准备命令 | 验证合成 |
| --- | --- | --- |
| **Windows x64 (CPU / CUDA)** | `.\prepare-models.cmd` | `.\demo-cpu.cmd` 或 `.\demo-cuda.cmd` |
| **Linux x86_64 / macOS** | `./prepare-models.sh` | 执行下方原生命令行示例 |
| **Docker (Linux x86_64)** | 见 [Docker 首次运行](FIRST_RUN.zh-CN.md) | 发送 HTTP 请求 |

```bash
./gpt-sovits --device cpu --models-dir demo-data/models --voices-dir demo-data/voices \
  --voice demo --text 'The rain has stopped. We can walk home by the river.' --output first.wav
```

常用准备选项：
- **优先使用魔搭镜像（国内推荐）**：追加 `--modelscope`（例如 `./prepare-models.sh --modelscope` 或 `.\prepare-models.cmd --modelscope`），与 Hugging Face 校验完全相同的 SHA-256。
- **断点续传**：下载中断后重新运行即可，已通过校验的源文件会被自动复用。
- **离线准备**：提前将 [`models.toml`](../examples/first-run/models.toml) 中列出的原始文件放到某目录，执行：
  ```bash
  ./prepare-models.sh --source-dir "/path/to/verified-source"
  ```
- **源码构建调用**：直接使用 `gpt-sovits-convert prepare-demo --output-dir <dir>`（可用 `--manifest` 指定自定义镜像清单）。

> [!NOTE]
> 已下载的旧版独立示例模型包也可继续使用，直接将 `--models-dir` 与 `--voices-dir` 指向解压目录即可。

---

## 获取转换器

- **直接下载**：[GitHub Release 压缩包](https://github.com/ricardomlee/gpt-sovits-rs/releases/latest)内置 `gpt-sovits-convert`（解压目录内运行时命令前加 `./`）。
- **源码构建**：见 [开发与构建指南](DEVELOPMENT.md#build-from-source)。
- **仅使用 Docker**：见下方 [Docker 镜像内转换](#docker-转换)。

---

## 准备官方 v2 模型

从 [lj1995/GPT-SoVITS](https://huggingface.co/lj1995/GPT-SoVITS/tree/main) 或本地上游安装目录获取以下 5 个文件：

```text
gsv-v2final-pretrained/s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt
gsv-v2final-pretrained/s2G2333k.pth
chinese-roberta-wwm-ext-large/pytorch_model.bin
chinese-roberta-wwm-ext-large/tokenizer.json
chinese-hubert-base/pytorch_model.bin
```

依次转换为 `safetensors`（`tokenizer.json` 直接复制即可）：

```bash
mkdir -p models/bert models/hubert

gpt-sovits-convert gpt \
  /path/to/gsv-v2final-pretrained/s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt \
  models/gpt-model.safetensors

gpt-sovits-convert sovits \
  /path/to/gsv-v2final-pretrained/s2G2333k.pth \
  models/sovits-model.safetensors

gpt-sovits-convert bert \
  /path/to/chinese-roberta-wwm-ext-large/pytorch_model.bin \
  models/bert/bert.safetensors

cp /path/to/chinese-roberta-wwm-ext-large/tokenizer.json models/bert/tokenizer.json

gpt-sovits-convert hubert \
  /path/to/chinese-hubert-base/pytorch_model.bin \
  models/hubert/hubert.safetensors
```

## 一键准备指定模型

需要 `curl`、同一套发布包内的两个程序，以及可写的空闲磁盘。使用 `gpt-sovits-convert prepare-demo --help` 确认包含 `--model`。旧包请升级或[从源码构建](DEVELOPMENT.md#build-from-source)。下面从解压目录执行。Windows 请把命令开头的 `./` 改为 `.\`，程序名加上 `.exe`。

1. 选择一个模型。支持 `v2`（默认）、`v2pro`、`v2proplus`、`v3`、`v4`、`v5dev` 和 `v5turbo`。低延迟可先试 v2ProPlus，48 kHz 可先试 v5 Turbo。可先[同句试听](https://tts.ricli.tech/#compare)或看[实测结果](benchmarks/2026-12-24-models.md)。首次准备 v3 到 v5 建议预留 10 GiB 磁盘。
2. 把以下命令中的 `v5turbo` 换成所选模型。每个模型使用新的输出目录。

```bash
./gpt-sovits-convert prepare-demo --model v5turbo --output-dir demo-v5turbo
./gpt-sovits --models-dir demo-v5turbo/models --voices-dir demo-v5turbo/voices --voice demo --doctor
./gpt-sovits --models-dir demo-v5turbo/models --voices-dir demo-v5turbo/voices --voice demo --device cpu --seed 42 --text "The rain has stopped. We can walk home by the river." --output v5turbo.wav
```

3. 检查诊断中的版本及采样率，试听 WAV 确认两句都读完了。v2 系列为 32 kHz，v3 为 24 kHz，v4 和 v5 为 48 kHz。CUDA 构建可替换为 `--device cuda`。CPU 上的 32 步采样会明显慢一些。

转换器复用同级 `.gpt-sovits-demo-source` 下载缓存。重新执行相同命令会复用准备好的目录。版本不匹配或文件不全时，请换用新目录。v2 沿用原先的六个文件和配置。其余版本使用 `s1v3.ckpt`，Pro 系列另备 SV 模型，v3 到 v5 自动配对声码器。所有下载都校验 SHA-256。可用 `--modelscope` 优先尝试镜像，缺失或校验失败时回退到主源。

离线时，先在联网机器上准备相同版本，复制原始缓存目录，再加 `--source-dir /path/to/cache`。每个输出目录的 `download-sources.toml` 列出所需原件。自定义 `--manifest` 只能替换所选版本的下载 URL。程序旁边的 `models.toml` 仅用于默认 v2。

新演示使用公开的英文参考录音，固定 `top_k=1` 并设 `min_sentence_chars=1`。自定义音色优先选择与目标文本同语种的参考录音，从常规采样 `--top-k 15` 开始。需要复现时可加 `--seed 11`。如果两句之间出现长时间无声，可试 `--split-sentences --min-sentence-chars 1`。遇到 token 达上限时，检查转写和尾句。单纯延长上限可能只会增加停顿或重复，参见[中文数字的连续重复实例](benchmarks/2026-12-25-dit.md#复查中文数字和长停顿)。

## 准备 v3 到 v5 模型

使用包含这些模型支持的源码构建两个程序，参见[构建指南](DEVELOPMENT.md#build-from-source)。以下示例假设二进制已加入 PATH，使用已有的 `demo-data` 目录，其中有公开演示音色、BERT、分词器和 **HuBERT**。没有这些文件时，先[准备公开演示](#准备公开-v2-演示模型)。自定义音色需要一段 3 到 10 秒的 WAV 和对应逐字稿。

1. 从[上游权重目录](https://huggingface.co/lj1995/GPT-SoVITS/tree/main)取 `s1v3.ckpt`，再按表选择一组 SoVITS 和声码器。保留上游相对路径，v3 的 [BigVGAN](https://huggingface.co/nvidia/bigvgan_v2_24khz_100band_256x/tree/main) 还可以直接放在 `s2Gv3.pth` 旁边。

| 版本 | SoVITS | 声码器 | 输出 | 采样步数（默认 / 快速） |
| --- | --- | --- | --- | --- |
| v5 Turbo | `gsv-v5-pretrained/s2Gv5turbo.pth` | `gsv-v5-pretrained/vocoder.pth` | 48 kHz | 4 / 4 |
| v5 Dev | `gsv-v5-pretrained/s2Gv5dev.pth` | 同上 | 48 kHz | 32 / 8，均保留 CFG 1.30 |
| v4 | `gsv-v4-pretrained/s2Gv4.pth` | `gsv-v4-pretrained/vocoder.pth` | 48 kHz | 32 / 16 |
| v3 | `s2Gv3.pth` | `models--nvidia--bigvgan_v2_24khz_100band_256x/bigvgan_generator.pt` | 24 kHz | 32 / 8 |

默认使用原模型的采样步数。需要降低等待时间时，可给本地合成命令加 `--fast`，在网页工作台的高级参数里勾选“快速采样”，在 [内置 MCP 工具](../plugin/README.md)里传 `fast: true`，或在 [HTTP 合成请求](API.md)里传 `"fast": true`。快速档不改变语速或采样率，音色和清晰度可能变化。v2 系列忽略这个开关。参见 [v3、v4 和 v5 Dev 的两档对照](benchmarks/2026-12-25-dit.md)。

v5 Turbo 的两档都采样 4 步。快速档会单独计算参考音，后续合成复用各层的注意力键和值。首次建缓存可能延迟出声，适合同一音色连续合成。每个模型最多保留一个音色的缓存，约占用 344 MiB，换音色后首次使用快速档会重建。参见 [v5 Turbo 实测](benchmarks/2026-12-25-turbo-reference.md)。

2. 把 `PRE` 换成原始权重根目录。示例新建一个 v5 Turbo 音色。切换版本时同步替换 `NAME` 和 `S2`。已有同名音色时，请选择新名字。

```bash
PRE=/path/to/GPT_SoVITS/pretrained_models
DATA=demo-data
NAME=v5turbo
S2=gsv-v5-pretrained/s2Gv5turbo.pth
gpt-sovits-convert prepare-voice --data-dir "$DATA" --voice "$NAME" \
  --gpt "$PRE/s1v3.ckpt" --sovits "$PRE/$S2" \
  --reference-audio "$DATA/voices/demo/ref.wav" --language auto --prompt-language en \
  --reference-text 'Printing, in the only sense with which we are at present concerned, differs from most if not from all the arts and crafts represented in the Exhibition'
```

3. 验证版本、采样率和实际合成。可将 `--device cpu` 改为 `--device cuda`。CPU 上的 32 步合成耗时较长。

```bash
gpt-sovits --models-dir "$DATA/models" --voices-dir "$DATA/voices" --voice "$NAME" --doctor
gpt-sovits --models-dir "$DATA/models" --voices-dir "$DATA/voices" --voice "$NAME" \
  --device cpu --top-k 1 --seed 42 --text 'The rain has stopped.' --output "$NAME.wav"
```

`--doctor` 应显示版本和表中的输出采样率，随后应能播放生成的 WAV。HTTP 服务使用同样的模型目录与音色目录，在请求中传入对应的 `voice` 即可。

### 权重配对与微调

- 转换器根据 SHA-256 识别官方基模，自动查找并校验声码器。v4 和 v5 的 `vocoder.pth` 同名，不能混用。目录不同可显式传入 `--vocoder /path/to/file`。每份 SoVITS 输出包含自己的声码器，可随音色独立切换。旧转换器产生的缺少声码器的文件需要从原始权重重新转换。
- 已有音色时，使用 `gpt-sovits-convert gpt` 和 `gpt-sovits-convert sovits` 分别转换。在 `voice.json` 里填写相对模型目录的 `gpt_model` 和 `sovits_model`，删除 `sv_embedding` 和 `bigvgan_model`。v3 到 v5 均需要 HuBERT 和参考逐字稿。
- 上游训练导出的 LoRA 需要同版本官方基模。把 `--sovits` 指向微调文件，再传 `--base-sovits "$PRE/$S2"`。同时使用配套的 GPT 权重。只支持上游版本头与默认 PEFT 适配器格式，按训练器的 `lora_alpha = rank` 合并。完整微调权重若无法自动识别，需指定 `--sovits-version v3|v4|v5dev|v5turbo` 中的一项。Dev 和 Turbo 的张量形状相同，须按训练版本选择。
- 单独转换也使用相同选项。下面的例子会把 LoRA 合并进基模，再写出一个可直接加载的 F32 文件。

```bash
gpt-sovits-convert sovits /path/to/trained-lora.pth models/my-voice/sovits.safetensors \
  --base-sovits "$PRE/$S2"
```

## Docker 转换

不安装本地二进制时，可直接调用 Docker 镜像内的转换器（宿主机源目录只读挂载至 `/source`，目标目录挂载至 `/models`）：

```bash
mkdir -p models
docker run --rm \
  -v "$PWD/models:/models" \
  -v "/path/to/source-models:/source:ro" \
  --entrypoint gpt-sovits-convert \
  ghcr.io/ricardomlee/gpt-sovits-rs:latest \
  sovits /source/gsv-v2final-pretrained/s2G2333k.pth /models/sovits-model.safetensors
```

---

## 自训练音色模型

如果你用上游 GPT-SoVITS 微调了自己的 v2 或 v2Pro 音色，可以复用同一套 BERT 与 HuBERT，只转换该音色专属的 GPT `.ckpt` 与 SoVITS `.pth`。

准备材料：
- 配对的 GPT `.ckpt` 和 SoVITS `.pth`（须为兼容的 v2 或 v2Pro 架构；**不要配置 BigVGAN**，内置解码器已直接支持）。
- 一段 3–10 秒的清晰参考 WAV 及其准确逐字稿（可从训练 `.list` 中取第一列路径与最后一列文本）。
- 共享的 `models/bert/` 与 `models/hubert/`。

### v2Pro SV

如果是 **v2Pro** 音色，现在支持**两种完全零 Python 的 SV 向量获取方式**（纯 v2 不需要 SV；v2Pro 缺少 SV 且未加载 SV 模型时会回退到零向量，可能导致音色偏移）：

1. **推荐：纯 Rust 直接从任意参考录音实时/离线提取（ERes2NetV2）**
   一次性将上游预训练的 `pretrained_eres2netv2w24s4ep4.ckpt` 转为 `models/sv/sv.safetensors`：

   ```bash
   gpt-sovits-convert sv-model \
     /path/to/pretrained_eres2netv2w24s4ep4.ckpt \
     models/sv/sv.safetensors
   ```

   放置到 `models/sv/sv.safetensors` 后（或通过 `--sv-model` 指定）：
   - **运行时自动提取**：CLI 与 HTTP 服务在遇到未配置 `sv_embedding` 的 v2Pro 音色或临时 `refer_wav_path` 时，会自动用 Rust 版 ERes2NetV2 实时提取 `[1, 20480]` SV 向量并缓存。
   - **离线单独提取**（可选，免去运行时首次提取）：
     ```bash
     gpt-sovits-convert extract-sv \
       --sv-model models/sv/sv.safetensors \
       --audio voices/my-voice/ref.wav \
       --output voices/my-voice/ref_sv.safetensors
     ```

2. **兼容旧方式：转换训练产出的 `.pt` 向量**
   如果手头已有训练目录 `logs/<训练任务>/7-sv_cn/` 下的 `line.wav.pt`，也可以直接转换：

   ```bash
   gpt-sovits-convert sv /path/to/line.wav.pt voices/my-voice/ref_sv.safetensors
   ```

### 一键生成音色目录

内置的 `gpt-sovits-convert prepare-voice` 支持 Windows、macOS 与 Linux，一步完成权重转换、参考录音复制与 `voice.json` 生成（不依赖 Bash 或 `jq`，不会覆盖已有目录，中途失败自动回滚）：

```bash
DATA_DIR="$HOME/tts"
gpt-sovits-convert prepare-voice \
  --data-dir "$DATA_DIR" \
  --voice my-voice \
  --gpt /path/to/my-voice.ckpt \
  --sovits /path/to/my-voice.pth \
  --reference-audio /path/to/line.wav \
  --language zh \
  --reference-text '参考录音的逐字稿'
```

- 如果 `$DATA_DIR/models/sv/sv.safetensors` 已就位（或额外传入 `--sv-model <PATH>`），且转换出的 SoVITS 为 **v2Pro** 权重，`prepare-voice` 会自动从 `--reference-audio` 提取 `ref_sv.safetensors` 并写入 `voice.json`。
- 如果希望沿用上游训练产出的 `.pt` 向量，可显式传入 `--sv-embedding /path/to/line.wav.pt`。
- 纯 v2 音色省略 `--sv-embedding` 即可；跨语种参考可额外传 `--prompt-language`。Linux / macOS 亦继续保留旧版脚本 [`examples/trained-voice/prepare.sh`](../examples/trained-voice/prepare.sh)。

### 检查并启动服务

传入 `--voice my-voice` 后，服务会自动使用该音色绑定的权重，无需额外准备根目录的默认 `gpt-model.safetensors` / `sovits-model.safetensors`：

```bash
cd "$DATA_DIR"
gpt-sovits --device cpu --models-dir models --voices-dir voices --doctor --voice my-voice
gpt-sovits --device cpu --models-dir models --voices-dir voices --http --port 9880 --voice my-voice
```

之后可参考 [生产部署指南](DEPLOYMENT.md#4-验证服务) 验证出声，或按 [Agent 语音接入规范](../agents/VOICE_API_PLAYBOOK.zh-CN.md#3-hermes-接入配置) 接入 Hermes。

---

## 验证转换结果

转换完成后建议跑一遍检查并试听：

```bash
gpt-sovits --inspect models/gpt-model.safetensors
gpt-sovits --inspect models/sovits-model.safetensors
gpt-sovits --doctor --models-dir models --voices-dir voices --voice my-voice
gpt-sovits --models-dir models --voices-dir voices --voice my-voice \
  --text '你好，这是一次语音测试。' --output test.wav
```

首次加载会自动校验 SoVITS Flow 与 WaveNet 层组的完整性；若源权重损坏或层索引缺失，报错会直接指出缺失前缀。

## 许可证提示

项目源码使用 MIT License。转换为 `safetensors` 不会改变上游模型或自训练权重原有的许可协议与授权范围，对外分发产品前请独立核对模型许可。
