# 生产部署指南

本指南帮助你在本地主机或服务器上长期运行 GPT-SoVITS-RS 语音服务（Compose 默认监听 **`127.0.0.1:9880`**；[首次体验示例](FIRST_RUN.zh-CN.md)使用 **`9881`**）。

> [!TIP]
> 已经有运行中的服务、只想让 AI 助手接入？直接看 [`agents/VOICE_API_PLAYBOOK.zh-CN.md`](../agents/VOICE_API_PLAYBOOK.zh-CN.md)。

## 1. 按硬件选择部署方式

先在目标主机运行 `uname -sm`；如果有 NVIDIA 显卡，再查看计算能力（Compute Capability，WSL2 同样适用）：

```bash
PATH="$PATH:/usr/lib/wsl/lib" nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader
```

| 硬件与系统 | 推荐方案 |
| --- | --- |
| **Linux x86_64（CPU）** | [Docker CPU 镜像](#cpu) 或 [原生 Linux 二进制包](#二进制包)（均静态链接 MKL） |
| **Linux / WSL2 x86_64（NVIDIA GPU）** | [Docker CUDA 镜像](#cuda)：统一使用 `latest-cuda`（或固定 `<版本>-cuda`），覆盖 RTX 30 / 40 / 50 及 A100 / L4 / H100 |
| **Windows x64（CPU / NVIDIA GPU）** | [Windows CPU / 通用 CUDA 压缩包](WINDOWS.md) |
| **macOS（Apple 芯片）** | [原生二进制包](#二进制包)（`macos-aarch64`，含 Metal；`--device auto` 优先 MPS，可用 `--device cpu`。Intel Mac 请[从源码构建](DEVELOPMENT.md#build-from-source)） |
| **Linux ARM64（含 ARM NAS）** | [从源码构建](DEVELOPMENT.md#build-from-source) |

CUDA 镜像与 Windows CUDA 包统一以 `CUDA_COMPUTE_CAP=80` 编译前向兼容 PTX（含 BERT BF16 原生内核），通过 NVIDIA 驱动 JIT 覆盖所有 Ampere 及更新架构（Compute Capability ≥ `8.0`：RTX 30 / 40 / 50、A100 / L4 / H100 / B200），首次运行会有约 1 秒 JIT 预热并自动缓存在驱动中。`latest-cuda-sm80` / `sm86` / `sm89` / `sm90` 标签指向同一镜像摘要；如需在 Turing 显卡（RTX 20 / T4，`sm_75`）运行，请按下方自建 `CUDA_COMPUTE_CAP=75` 镜像并在运行时设置 `GPT_SOVITS_BERT_F32=1`。

---

## 2. 准备目录、环境变量与音色

先按 [模型与音色指南](MODELS.md) 转换权重并组织好目录结构：

```text
models/   转换后的 safetensors 权重与 BERT tokenizer
voices/   各音色的 voice.json、参考录音与可选 SV 向量
outputs/  可选：测试输出与报告
```

使用 Docker Compose 时，在仓库根目录初始化 `.env`（已有部署请保留原文件）：

```bash
cp .env.example .env
```

在 `.env` 中设置宿主机端口和镜像标签（生产部署建议固定为 [Releases](https://github.com/ricardomlee/gpt-sovits-rs/releases/latest) 中的具体版本号，便于精确回滚）：

```env
GPT_SOVITS_PORT=127.0.0.1:9880
GPT_SOVITS_IMAGE_TAG=latest
```

配置路径的解析规则一览：

| 配置项 | 路径相对位置 | 示例 |
| --- | --- | --- |
| `MODELS_DIR`、`VOICES_DIR`、`OUTPUTS_DIR` | 宿主机目录（挂载到容器内） | `/home/me/tts/models` |
| `GPT_MODEL`、`SOVITS_MODEL`、`BERT_MODEL`、`HUBERT_MODEL` | 容器内默认模型路径 | `/app/models/gpt-model.safetensors` |
| `voice.json` 中的 `reference_audio`、`sv_embedding` | 相对于该音色目录 `voices/<name>/` | `ref.wav`、`ref_sv.safetensors` |
| `voice.json` 中的 `gpt_model`、`sovits_model` | 相对于模型根目录（容器内 `/app/models`） | `my-voice/gpt.safetensors` |

### 添加音色

在 `voices/` 下新建目录 `my-voice/`，放入一段拥有使用权的 3–10 秒清晰录音 `ref.wav`，并写入 `voices/my-voice/voice.json`。通用 v2 模型可直接复用已加载权重，**新增音色无需重启服务**。

想快速测试中文音色，可复制仓库的[公开中文样本](../examples/samples/local-assistant-zh.wav)作为 `ref.wav`，配合：

```json
{
  "reference_audio": "ref.wav",
  "reference_text": "雨停了，河边的路灯亮了。我们慢慢走回家吧。",
  "language": "zh",
  "prompt_language": "zh"
}
```

- `language` 指定待朗读目标文本语言（`zh` / `en` / `auto`）。
- `prompt_language` 指定参考录音的逐字稿语言，与目标语言相互独立。
- 如果是 **v2Pro** 微调音色，既可以在 `voice.json` 中指向预计算的 `"sv_embedding": "ref_sv.safetensors"`，也可以把转换后的 `models/sv/sv.safetensors` 放入模型目录由服务按需自动提取（见 [v2Pro SV](MODELS.md#v2pro-sv)）。

---

## 3. 启动服务

> [!NOTE]
> `compose.cpu.yml` 与 `compose.cuda.yml` 共用容器名 `gpt-sovits-rs`，同一主机按需选择其中一种。

### CPU

`linux/amd64` 镜像内建静态链接 MKL，适合无独显服务器或本机：

```bash
docker compose -f compose.cpu.yml pull
docker compose -f compose.cpu.yml up -d --wait --wait-timeout 900
docker compose -f compose.cpu.yml ps
```

### CUDA

确认宿主机已安装 NVIDIA 驱动与 NVIDIA Container Toolkit，在 `.env` 中设置 `CUDA_IMAGE_TAG=latest-cuda`（或固定具体版本如 `<版本>-cuda`），确认容器能识别显卡后启动：

```bash
docker compose -f compose.cuda.yml pull
docker compose -f compose.cuda.yml run --rm --pull never --no-deps --entrypoint nvidia-smi gpt-sovits -L
docker compose -f compose.cuda.yml up -d --wait --wait-timeout 900
```

**可选：本地自定义 `CUDA_COMPUTE_CAP` 自建镜像**（默认已为 `80`；可按本机架构如 `89` 或老卡 `75` 覆盖）：

```bash
docker build -f Dockerfile.cuda \
  --build-arg CUDA_COMPUTE_CAP=89 \
  -t ghcr.io/ricardomlee/gpt-sovits-rs:local-cuda-sm89 .
CUDA_IMAGE_TAG=local-cuda-sm89 docker compose -f compose.cuda.yml \
  up -d --pull never --wait --wait-timeout 900
```

长期使用时将该本地标签写入 `.env` 的 `CUDA_IMAGE_TAG`，启动时保留 `--pull never` 即可跳过远端拉取。

<a name="binary"></a>

### 二进制包

从 [GitHub Releases](https://github.com/ricardomlee/gpt-sovits-rs/releases/latest) 下载对应平台压缩包及 `SHA256SUMS`。Linux / macOS 包均内置 `gpt-sovits`、`gpt-sovits-convert` 及所需音频动态库（编解码许可见 [THIRD_PARTY.md](../THIRD_PARTY.md)）。

Linux x86_64 启动示例（仅需系统基础库 `libstdc++6` 和 `libgomp1`，无需 Python 或 Rust）：

```bash
archive=$(awk '/-linux-x86_64[.]tar[.]gz$/ { print $2 }' SHA256SUMS)
sha256sum --check SHA256SUMS --ignore-missing && tar -xzf "$archive"
cd "${archive%.tar.gz}"
./gpt-sovits-convert --version
./gpt-sovits --models-dir /path/to/models --voices-dir /path/to/voices --http --port 9880
```

macOS 使用 `shasum -a 256` 校验下载，解压后**保留程序旁边的 `.dylib`**，在同目录运行相同启动命令即可。用浏览器下载的包首次启动会被 Gatekeeper 拦截，校验通过后执行 `xattr -dr com.apple.quarantine <解压目录>` 即可。Windows 原生包步骤见 [Windows 指南](WINDOWS.md)。

---

## 4. 验证服务

```bash
TTS_URL=${TTS_URL:-http://127.0.0.1:9880}
curl -fsS --max-time 5 "$TTS_URL/voices"
curl --fail-with-body --max-time 300 "$TTS_URL/tts" \
  -H 'Content-Type: application/json' \
  -d '{"voice":"my-voice","text":"你好，今天有什么安排？"}' \
  --output my-voice.wav
```

试听 `my-voice.wav` 确认发音与内容完整。也可以直接在浏览器打开 `http://127.0.0.1:9880/` 使用内置的零外链本地 Web 工作台试听音色、查看服务状态并复制接入代码。

---

## 5. 多音色与资源配置

### 音色目录

每个音色放在 `voices/<name>/voice.json`，可以按需绑定独立微调权重，让**同一个服务同时提供多个自定义音色**，调用方依然只需传 `voice` 与 `text`：

```json
{
  "reference_audio": "ref.wav",
  "reference_text": "参考音频对应的文字",
  "sv_embedding": "ref_sv.safetensors",
  "gpt_model": "my-voice/gpt.safetensors",
  "sovits_model": "my-voice/sovits.safetensors",
  "language": "zh",
  "split_sentences": true
}
```

服务运行时默认共享一套 BERT / HuBERT，并按有界 LRU 缓存不同音色的 GPT / SoVITS 管线：

| 环境变量（Compose `.env`） | 默认值 | 说明 |
| --- | --- | --- |
| `MAX_CACHED_PIPELINES` | `2` | 最多常驻内存/显存的 GPT+SoVITS 组合数；小显存主机建议设为 `1` |
| `PRELOAD_VOICES` | 空 | 启动时自动预热的音色列表（逗号分隔），建议不超过 `MAX_CACHED_PIPELINES` |
| `GPT_SOVITS_API_KEY` | 空 | 可选部署级 Bearer API Key；非空时除 `/health` 与 `/` 外全部业务接口校验 `Authorization: Bearer <key>`，缺失或错误直接返回 `401` |
| `MAX_TEXT_CHARS` | `10000` | 单次合成请求的最大 Unicode 字符数 |
| `MAX_BATCH_ITEMS` | `64` | `/tts/batch` 单次最大条目数 |
| `QUEUE_TIMEOUT_SECS` | `120` | 等待串行推理槽的最长排队秒数，超时返回 `503` |

也可以在启动后按需手动预热指定音色：

```bash
curl --fail-with-body http://127.0.0.1:9880/warmup \
  -H 'Content-Type: application/json' \
  -d '{"voice":"demo"}'
```

---

## 6. 网络安全、升级与回滚

### 监听地址与鉴权
- **独立二进制**默认仅绑定 `127.0.0.1`；局域网访问请显式设置 `--host 0.0.0.0` 或 `GPT_SOVITS_HOST=0.0.0.0`（支持不带方括号的 IPv6，如 `--host ::`）。
- **Docker Compose** 容器内监听 `0.0.0.0`，宿主机端口默认仅映射到 `127.0.0.1:9880`；如需开放局域网，可改为 `GPT_SOVITS_PORT=192.168.1.10:9880`。
- **可选 API Key 鉴权（`GPT_SOVITS_API_KEY`）**：在 `.env` 或启动环境中设置 `GPT_SOVITS_API_KEY` 后，所有业务接口（`/status`、`/voices`、`/warmup`、`/tts*`、`/v1/audio/speech`）都会在进入推理队列前校验 `Authorization: Bearer <key>`，缺失或错误返回 `401`，并可直接复用 OpenAI SDK / Hermes 的 `api_key` 参数。`/health` 保持匿名供 Docker 健康检查使用；内置 Web 工作台提供仅存页面内存的临时 Key 输入框（刷新页面后清除）。
- **公网部署分工**：公网访问仍应由反向代理负责 HTTPS 终止与限流，后端端口保持在回环地址或 Docker 私网内，不直接暴露给公网。
- 请求直接传入的 `refer_wav_path` / `sv_embedding` 默认限制在 `VOICES_DIR` 目录内，日常调用推荐只传 `voice` + `text`。

### 升级与回滚

修改 `.env` 中的镜像标签（升级设为新版本号，回滚改回旧版本号），然后拉取并等待健康检查通过：

```bash
docker compose -f compose.cuda.yml pull
docker compose -f compose.cuda.yml up -d --wait --wait-timeout 180
curl --fail http://localhost:9880/status
```

*(CPU 部署将 `compose.cuda.yml` 换为 `compose.cpu.yml`。宿主机挂载的 `models/`、`voices/` 与 `outputs/` 不会被容器重建覆盖。)*

服务收到 `SIGTERM` / `Ctrl+C` 时会立即拒绝新排队请求（返回 `503`）并给在途推理留出 **30 秒**优雅收尾窗口（Compose 的 `stop_grace_period` 为 **45 秒**）。

---

## 7. 排障速查

```bash
docker compose -f compose.cpu.yml ps
docker compose -f compose.cpu.yml logs --tail=100 gpt-sovits
```

| 报错 / 现象 | 常见原因与排查 |
| --- | --- |
| `models/... not found` | 宿主机 `MODELS_DIR` 未正确挂载，或 `.env` 中的文件名与实际权重不符 |
| `/voices` 返回空列表 | `VOICES_DIR` 路径错误，或缺少 `voices/<name>/voice.json` |
| `reference audio does not exist` | `voice.json` 中的 `reference_audio` 应相对该音色目录（例如 `ref.wav`） |
| 预热失败导致容器无法就绪 | `PRELOAD_VOICES` 中包含无效或缺失文件的音色（配置错误会阻断健康检查） |
| CPU 响应较慢 | 先用短句验证；长文建议改用 `/tts/stream` 并开启分句 |
