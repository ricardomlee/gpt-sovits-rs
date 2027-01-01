# GPT-SoVITS-RS

[English](README.md) | **简体中文** | [在线展示与试听（`tts.ricli.tech`）](https://tts.ricli.tech/)

<p align="center">
  <a href="https://tts.ricli.tech/">
    <img src="assets/gpt-sovits-rs-hero.webp" alt="GPT-SoVITS-RS — 纯 Rust 本地神经语音合成引擎" width="880">
  </a>
</p>

**纯 Rust 编写的本地声音克隆与语音合成引擎。**
只需一段 3–10 秒的清晰录音和对应逐字稿，就能用这个音色朗读新的中文、英文或中英混读文本。项目基于 [Candle](https://github.com/huggingface/candle)，**权重转换与推理全程不依赖 Python**。

- **GPU 极速、CPU 便携**：持久化 CUDA Graph 解码（RTX 4060 Ti 短句中位数约 88 ms）、Linux 静态 MKL、原生 macOS / Windows 发行包，以及实验性的 WebAssembly 浏览器引擎。
- **开箱即用的 HTTP 语音服务**：支持完整 WAV（`POST /tts`）、边合成边播的流式 WAV（`/tts/stream`）、批量 NDJSON（`/tts/batch`），以及兼容 OpenAI 的 `/v1/audio/speech`（原生编码 WAV、PCM、MP3、Ogg/Opus）。
- **零 Python 权重转换**支持 v2 系列及 [v3、v4、v5 Turbo 和 v5 Dev](docs/MODELS.md#准备-v3-到-v5-模型)，可直接合并上游 LoRA。

---

## 先听效果

[同一句话切换五款模型试听](https://tts.ricli.tech/#compare) · [RTX 4060 Ti 延迟、显存与语音质量实测](docs/benchmarks/2026-12-24-models.md)

需要快速响应可先试 v2ProPlus，想听 48 kHz 可先试 v5 Turbo。用 `gpt-sovits-convert prepare-demo --model v5turbo --output-dir demo-v5turbo` [一键准备指定模型](docs/MODELS.md#一键准备指定模型)。不传 `--model` 仍会准备 v2。

默认保留原音质。需要降低延迟时，在合成命令中加 `--fast` 或在 HTTP 请求里传 `"fast": true`。快速档会[减少 v3、v4 和 v5 Dev 的采样步数](docs/benchmarks/2026-12-25-dit.md)，或[复用 v5 Turbo 的参考音计算结果](docs/benchmarks/2026-12-25-turbo-reference.md)，音色可能变化。

以下均为未后期处理的 32 kHz 单声道 CPU 合成结果，可[在网页直接试听](https://tts.ricli.tech/#samples)或查看[样本来源与复现参数](examples/samples/README.md)：

| 音色 | 朗读文本 | 音频 |
| --- | --- | --- |
| Sun（私人 `v2Pro + SV`） | 面包刚出炉，坐下来一起吃早餐吧。 | [播放 WAV](examples/samples/sun-greeting.wav) |
| Sun（私人 `v2Pro + SV`） | 雨停了，河边的路灯亮了。我们慢慢走回家吧。 | [播放 WAV](examples/samples/sun-zh.wav) |
| 公开英文示例（`v2`） | *The rain has stopped. We can walk home by the river.* | [播放 WAV](examples/samples/local-assistant-en.wav) |

---

## 推理性能参考（与上游 Python `api_v2.py` 同机对照）

<p align="center">
  <a href="docs/benchmarks/2026-12-13-pr96-low-vram-l4.md">
    <img src="assets/benchmark-l4-pr96-zh.webp" alt="GPT-SoVITS-RS (PR #96) 与上游 Python api_v2.py 同机实测对比（NVIDIA L4）" width="880">
  </a>
</p>

同一台 **NVIDIA L4（24 GiB，Ada Lovelace `sm_89`）**、同一套 SHA-256 校验的 GPT-SoVITS v2 公开权重与 4.98 s 中文参考音频实测（`gpt-sovits-rs` PR #96 `d0ba833`，`sm_80` PTX，**F32** GPT 持久化 CUDA Graph 与 SoVITS + CUDA BF16 BERT + CPU HuBERT/SV；对比上游 Python `api_v2.py` commit `6d51ffc`，PyTorch `2.14.1+cu130`，**`is_half=True` FP16**，`torch.compile=False`；完整逐条数据、显存拆解与波形核验见 [2026-12-13 L4 低显存同机对照报告](docs/benchmarks/2026-12-13-pr96-low-vram-l4.md)）：

| 维度 | 上游 Python `api_v2.py` (FP16) | `gpt-sovits-rs`（纯 Rust） |
| --- | ---: | ---: |
| **运行依赖** | Python + PyTorch + CUDA | **零 Python**（权重转换与推理均无需 Python） |
| **安装包 / 镜像体积** | `venv` **9.3 GiB**（含文本前端 **10.5 GiB**，不含模型） | **9–15 MiB 原生包**（Docker CPU `220 MB` / CUDA `1.36 GB`） |
| **冷启动到首句 WAV**（同页缓存） | `20.77 s`（`11.21 s` 就绪） | **`3.75 s`**（`2.06 s` 就绪，**5.5x 更快**） |
| **极短句热推理中位数（“好。” / “收到。”）** | `643.9 ms` / `655.6 ms` | **`96.0 ms` / `96.5 ms`**（**6.7x–6.8x 更快**；RTX 4060 Ti 实测 `88.3 ms`） |
| **整批热推理（30 次，6 组语料 × 5）** | `35.12 s`（RTF `0.280`） | **`10.87 s`**（**RTF `0.102`**，**3.23x 更快**） |
| **峰值显存（空卡 `0 MiB` 起算）** | `1.79 GiB`（峰值 `1838 MiB` / 常驻 `1762 MiB`） | **`1.80 GiB`**（峰值 `1844 MiB` / 常驻 **`1652 MiB`** / 加载 **`1422 MiB`** 零尖峰） |
| **开箱接入** | 自定义接口 | **兼容 OpenAI `/v1/audio/speech` + 内置 Web 工作台** |

> 在上游 [GPT-SoVITS](https://github.com/bilibili/GPT-SoVITS) 训练音色后，可使用本项目在本机推理。CLI 和 HTTP 服务按转换后的权重自动选择声学模型，v2 系列输出 32 kHz，v3 输出 24 kHz，v4 和 v5 输出 48 kHz。

---

## 从哪里开始

| 你想做什么 | 最快路径 |
| --- | --- |
| **打开浏览器听效果或体验合成** | 访问 [tts.ricli.tech](https://tts.ricli.tech/) 试听样本，或带上[准备好的模型文件](experiments/wasm-sovits/README.md#prepare-a-voice)进入本地 [WebAssembly 语音实验](https://tts.ricli.tech/lab/)。 |
| **在 Linux / macOS 本机生成 WAV** | 直接看下方[原生命令行](#原生命令行)。 |
| **在 Windows 运行（CPU 或 RTX 40 系 CUDA）** | 阅读 [Windows x64 使用指南](docs/WINDOWS.md)。 |
| **部署常驻 HTTP 语音服务** | 直接看下方[Docker 服务](#docker-服务)，或查阅[生产部署指南](docs/DEPLOYMENT.md)。 |
| **接入 AI 助手（Hermes / MCP / 脚本）** | 看下方[接入应用](#接入应用)或直接交由助手阅读 [Agent 语音接入规范](agents/VOICE_API_PLAYBOOK.zh-CN.md)。 |

---

## 原生命令行

从 [GitHub Releases（最新版）](https://github.com/ricardomlee/gpt-sovits-rs/releases/latest)下载对应平台压缩包（Linux x86_64 CPU，或含 Metal 的 Apple 芯片 Mac）；Windows 用户请看 [Windows 压缩包指南](docs/WINDOWS.md)。解压后请保留程序旁边的动态库文件。

Apple 芯片 Mac 用户请先将 `linux-x86_64` 换成 `macos-aarch64`。可用同一发布页中的 `SHA256SUMS` 校验压缩包。下方命令用 `curl` 下载，不会被 Gatekeeper 拦截。程序未经 Apple 公证，用浏览器下载的压缩包首次启动会被拦截。校验通过后执行 `xattr -dr com.apple.quarantine <解压目录>`，或改为从源码构建。

```bash
releases=https://github.com/ricardomlee/gpt-sovits-rs/releases
url=$(curl -fsSL -o /dev/null -w '%{url_effective}' "$releases/latest")
tag=${url##*/}
pkg="gpt-sovits-${tag#v}-linux-x86_64"
curl -fLO "$releases/download/$tag/$pkg.tar.gz"
tar -xzf "$pkg.tar.gz"
"./$pkg/gpt-sovits" --version
```

准备好 `models/` 和 `voices/` 后（见[模型与音色准备指南](docs/MODELS.md)），一条命令生成 WAV：

```bash
data="$HOME/gpt-sovits-demo"
"./$pkg/gpt-sovits" --models-dir "$data/models" --voices-dir "$data/voices" \
  --voice demo --seed 42 \
  --text "The rain has stopped. We can walk home by the river." \
  --output first.wav
```

---

## Docker 服务

Linux x86_64 提供一键公开 CPU 示例：自动下载并校验约 1.1 GB 的[公开 v2 权重](examples/first-run/models.toml)、转为 `safetensors` 并在本机 **`9881`** 端口启动服务（生产 Compose 默认端口为 **`9880`**）。需要 Docker Engine（含 Compose v2）、Git、Bash、`curl`、6 GiB 可用磁盘和 4 GiB 内存。

```bash
git clone https://github.com/ricardomlee/gpt-sovits-rs.git
cd gpt-sovits-rs
bash examples/first-run/prepare.sh "$HOME/gpt-sovits-demo"
cd "$HOME/gpt-sovits-demo"
docker compose up -d --wait --wait-timeout 900

export TTS_URL="http://127.0.0.1:${DEMO_PORT:-9881}"
curl --fail-with-body --max-time 300 "$TTS_URL/tts" \
  -H 'Content-Type: application/json' \
  --data-binary @request.json \
  --output first.wav
```

> [!TIP]
> 下载中断后重新运行 `prepare.sh` 会自动复用已校验的文件。测试完执行 `docker compose down` 即可停服，模型会留在本地目录中。

---

## 接入应用

确认服务地址（正式部署默认 `9880`，首次体验示例为 `9881`），查看音色并发送请求：

```bash
TTS_URL=${TTS_URL:-http://127.0.0.1:9880}
curl -fsS "$TTS_URL/voices"
curl --fail-with-body --max-time 300 "$TTS_URL/tts" \
  -H 'Content-Type: application/json' \
  -d '{"voice":"demo","text":"The backup is complete."}' \
  --output reply.wav
```

- **内置本地 Web 工作台**：浏览器直接打开 `$TTS_URL/`（零外部 CDN，支持选音色、预热、试听 WAV/流式/MP3/Opus、波形与 RTF 指标及一键复制接入代码）
- **流式 WAV**：`POST /tts/stream`
- **兼容 OpenAI 语音接口**（`wav`、`pcm`、`mp3`、`opus`）：`POST /v1/audio/speech`（Hermes 或 OpenAI SDK 将 Base URL 设为 `$TTS_URL/v1`）
- **通用 Agent Skill（`SKILL.md`）**：[`skills/gpt-sovits-tts/SKILL.md`](skills/gpt-sovits-tts/SKILL.md)（直接复制到 Claude Code、Codex、Cursor、OpenClaw、Antigravity 的 skills 目录，无需额外运行时）

---

## 支持范围

| 维度 | 当前支持 |
| --- | --- |
| **音色模型** | GPT-SoVITS v2、v2Pro、v2ProPlus、v3、v4、v5 Dev 和 v5 Turbo，采用 F32 推理。需要 3–10 秒清晰参考录音及逐字稿；v2Pro 支持预计算 SV 向量或纯 Rust ERes2NetV2 从参考录音实时/离线提取。 |
| **语言与读音** | 中文（`zh`）、英文（`en`）与中英混读（`auto`），内置中文多音字词表并支持 `字[pinyin+声调]` 行内注音。 |
| **运行平台** | **Linux x86_64**：CPU（MKL）发行包 / Docker、通用 CUDA Docker（`latest-cuda`，通过 `sm_80` PTX 覆盖 RTX 30–50 / A100–H100；Turing `sm_75` 可源码构建并设 `GPT_SOVITS_BERT_F32=1`）。**Windows x64**：CPU ZIP 与通用 CUDA ZIP（`windows-x64-cuda.zip`，覆盖 RTX 30–50）。**macOS**：Apple 芯片发行包（`macos-aarch64`，含 Metal / `--device mps`；`--device auto` 优先 MPS）。Intel Mac 可源码构建。**Linux ARM64**：源码构建。 |
| **访问安全** | 支持通过环境变量 `GPT_SOVITS_API_KEY` 开启可选 Bearer 鉴权（进入推理队列前校验 `Authorization: Bearer <key>`，兼容 OpenAI SDK `api_key`；`/health` 保持匿名供健康检查）。默认仅监听 `127.0.0.1`，公网部署请放在回环或 Docker 私网并由反向代理负责 HTTPS 与限流。 |

---

## 文档导航

仓库文档按读者严格区分：

### 给人看的文档（`docs/`）
- **快速上手**：[文档总索引](docs/README.md) · [Docker 首次运行](docs/FIRST_RUN.zh-CN.md) · [Windows 指南](docs/WINDOWS.md) · [模型与音色准备](docs/MODELS.md)
- **部署与接口**：[生产部署指南](docs/DEPLOYMENT.md) · [API 参考（CLI / Rust / HTTP）](docs/API.md) · [Agent Skill](skills/gpt-sovits-tts/SKILL.md)
- **原理与性能**：[架构与推理导读](docs/ARCHITECTURE.md) · [性能与基准测试](docs/PERFORMANCE.md) · [源码构建与贡献](docs/DEVELOPMENT.md)

### 给 AI Agent 看的文档（`agents/`）
- **开发 / 审查 / 发布 Agent**：从 [`AGENTS.md`](AGENTS.md) 进入 → [`agents/CONVENTIONS.md`](agents/CONVENTIONS.md)、[`agents/ARCHITECTURE.md`](agents/ARCHITECTURE.md)、[`agents/RELEASE_RUNBOOK.md`](agents/RELEASE_RUNBOOK.md)。
- **接入语音服务的 AI 助手（Hermes / 工具调用）**：[`agents/VOICE_API_PLAYBOOK.zh-CN.md`](agents/VOICE_API_PLAYBOOK.zh-CN.md) · [English](agents/VOICE_API_PLAYBOOK.md)。

遇到卡点？欢迎提交[首次试用反馈](https://github.com/ricardomlee/gpt-sovits-rs/issues/new?template=first-run.yml)（请勿上传私人模型、录音或密钥）。

---

## 许可与致谢

源码采用 [MIT 许可证](LICENSE)，打包音频库许可声明见 [THIRD_PARTY.md](THIRD_PARTY.md)。模型权重沿用各自发布者的许可协议，请确保对参考录音拥有合法使用权（公开样本来源见 [samples/README.md](examples/samples/README.md)）。项目基于 [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) 与 [Candle](https://github.com/huggingface/candle)，音色训练请使用上游 GPT-SoVITS。
