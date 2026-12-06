# 模型与音色准备指南

GPT-SoVITS-RS 的模型转换器（`gpt-sovits-convert`）完全由 Rust 编写，无需安装 Python 或 PyTorch。本指南帮你把官方 v2 或自训练的 v2 / v2Pro 权重转换成可直接推理的 `safetensors` 目录结构。

## 先选你的起点

| 手头现状 | 推荐路径 | 空间与内存建议 |
| --- | --- | --- |
| **没有任何模型，想先试听** | [准备公开 v2 演示模型](#准备公开-v2-演示模型)（或用 [Docker 首次运行](FIRST_RUN.zh-CN.md)） | 自动校验约 1.1 GB 下载并转换；预留 6 GiB 磁盘、4 GiB 内存 |
| **有官方 v2 权重** | [手动转换官方四个组件](#准备官方-v2-模型) | 源文件 + 转换结果约 3 GiB；建议预留 6 GiB 磁盘、4 GiB 内存 |
| **有自己训练的 v2 / v2Pro 权重** | [接入自训练音色](#自训练音色模型)（复用共享 BERT 和 HuBERT） | 额外转换该音色的 GPT、SoVITS 及可选的 v2Pro SV 向量 |

推理默认需要四个核心文件：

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
> 旧版 `v1.3.5` 的独立模型归档（`gpt-sovits-1.3.5-demo-v2-models.zip`）解压后同样兼容当前版本，直接将 `--models-dir` 与 `--voices-dir` 指向解压目录即可。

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
