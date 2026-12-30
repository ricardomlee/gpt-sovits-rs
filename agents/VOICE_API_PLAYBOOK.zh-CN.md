# 语音 API 接入规范（面向 AI Agent）

[English](VOICE_API_PLAYBOOK.md) | **简体中文**

本规范面向接入运行中 GPT-SoVITS-RS 服务的 AI 助手、Hermes、MCP 服务与自动化脚本。
服务部署、模型转换与完整接口定义见 [`docs/DEPLOYMENT.md`](../docs/DEPLOYMENT.md) 和 [`docs/API.md`](../docs/API.md)。

## 1. 服务发现与预检

在 Agent 实际运行的网络环境中执行（容器内的 `127.0.0.1` 指向容器自身）。
默认端口：正式部署 **`9880`**，Docker 首次体验示例 **`9881`**。

```bash
TTS_URL=${TTS_URL:-http://127.0.0.1:9880}
curl -fsS --max-time 5 "$TTS_URL/health"
curl -fsS --max-time 5 "$TTS_URL/voices"
```

如需确认版本和采样率，使用 `GET /voices?models=true`，用音色 ID 查询 `models`。缺项表示未知。请求合成时仍传 `voices` 中的原始 ID。

- 返回 `OK` 且 `{"voices":[...]}` 包含目标音色时直接复用。
- 接入前先用目标音色的语言合成一句短文验证音频完整：

```bash
curl --fail-with-body --max-time 300 "$TTS_URL/tts" \
  -H 'Content-Type: application/json' \
  -d '{"voice":"demo","text":"Your local voice service is ready."}' \
  --output reply.wav
```

## 2. 接口选择矩阵

| 使用场景 | 接口 | 请求体 | 返回格式 |
| --- | --- | --- | --- |
| 自定义工具 / 逐句播放队列 | `POST /tts` | `{"voice":"...","text":"..."}` | 完整 24/32/48 kHz 单声道 PCM16 WAV |
| OpenAI 兼容语音客户端（Hermes、Cherry Studio、Open WebUI、SillyTavern 等） | `POST /v1/audio/speech` | `{"model":"tts-1","voice":"...","input":"...","response_format":"mp3"}` | `wav`、`pcm`、`mp3`（64 kbps）或 `opus`（Ogg/Opus 48 kHz） |
| 已有整段文本、需要更快首音 | `POST /tts/stream` | `{"voice":"...","text":"..."}` | 持续输出的未知长度 24/32/48 kHz WAV 流 |
| 离线批量合成 | `POST /tts/batch` | `{"voice":"...","texts":["..."]}` | NDJSON（每行一项，含 `wav_base64` 或 `error`） |
| 带终端的 Coding Agent（Claude Code、Codex、Cursor、OpenClaw、Antigravity） | [`SKILL.md`](../skills/gpt-sovits-tts/SKILL.md) + `POST /tts` | 将 `skills/gpt-sovits-tts/` 复制到 Agent 的 skills 目录 | 通过 HTTP 生成 WAV/MP3/Opus 并按需本机播放 |

说明：
- `/v1/audio/speech` 由 `voice` 决定模型权重；`model` 和 `instructions` 仅为兼容字段，当前忽略。Cherry Studio、Open WebUI、SillyTavern 等带播放器的客户端只需填 Base URL `${TTS_URL}/v1`、Model `tts-1`、Voice（来自 `/voices`）与 Key `local`（或 `GPT_SOVITS_API_KEY`）即可自动出声。
- 日常调用建议只传 `voice` + `text`（或 `input`），把分句、语速和采样参数统一留在服务端的 `voices/<name>/voice.json`。
- v3、v4、v5 需要低延迟时可在合成请求里加 `"fast": true`。快速档可能改变音色，默认关闭。批量请求内所有条目共用一个档位。v2 系列忽略这个开关。v5 Turbo 保留 4 步，只缓存最近一次使用快速档的参考音计算结果。换音色后首次使用快速档要预留建缓存的时间。

## 3. Hermes 接入配置

按 Hermes [`0a62610`](https://github.com/NousResearch/hermes-agent/blob/0a62610f10cc34d696b2239b2c69fa1ba0f1ca63/tools/tts_tool.py) 核对。将 `demo` 替换为刚验证通过的音色名：

```bash
hermes config set tts.openai.base_url "${TTS_URL:?}/v1"
hermes config set tts.openai.api_key local
hermes config set tts.openai.model tts-1
hermes config set tts.openai.voice demo
hermes config set tts.use_gateway false
hermes config set tts.provider openai
```

如需在收到语音消息时自动语音回复：

```bash
hermes config set voice.auto_tts true
```

要点：
- 若服务端配置了 `GPT_SOVITS_API_KEY`，将 `tts.openai.api_key` 设为相同密钥即可自动通过 `Authorization: Bearer <key>` 校验；未开启鉴权时保留 `local` 满足 OpenAI SDK 校验。公网部署请由反向代理负责 HTTPS 与限流，后端端口保持在回环或 Docker 私网。
- `use_gateway false` 确保请求直连本机地址。
- Hermes 默认请求 MP3，Telegram 等平台会请求 Opus；服务端原生编码，无需额外安装 FFmpeg。
- Hermes 每次调用都会读取最新配置；运行中的网关可在会话中用 `/voice on` 开启自动语音。

## 4. 流式 LLM 逐句合成与打断协议

面对流式输出的 LLM，按完整短句切分后逐句提交 `POST /tts`，边播边合成下一句：

```mermaid
sequenceDiagram
    participant LLM as LLM 流式输出
    participant Agent as Agent 队列
    participant TTS as TTS 服务
    participant Player as 播放器
    LLM->>Agent: 完整短句 1
    Agent->>TTS: POST /tts
    TTS-->>Agent: WAV 1
    Agent->>Player: 播放 WAV 1
    LLM->>Agent: 完整短句 2
    Agent->>TTS: POST /tts
    TTS-->>Agent: WAV 2
    Agent->>Player: WAV 1 播完后播放 WAV 2
```

队列规范：
- **流水线重叠**：播放第 `N` 句时即可提交第 `N+1` 句；服务端通过单一推理槽串行处理并排队。
- **队列限长与打断**：本地控制最大待发句数；用户打断时立即停播、丢弃队列中的旧句并主动断开/中止正在进行的 HTTP 请求（`/tts`、`/tts/stream`、`/tts/batch`、`/v1/audio/speech`）。客户端断开连接会触发协作式取消，服务端会在下一个 GPT 解码步或阶段边界中止当前推理并尽快释放推理槽位（仅首次冷加载模型权重会执行至完成）。
- **切分边界**：保持数字、小数、版本号和 `字[pinyin+tone]` 标注完整，避免发出只有一两个字的碎片。
- **何时用 `/tts/stream`**：仅在已拿到整段完整文本、且播放端支持解码未知长度 WAV 流时使用。

## 5. 错误处理、超时与重试契约

| 响应 / 异常 | 含义 | Agent 处理方式 |
| --- | --- | --- |
| `HTTP 400` | 空文本、未知音色、不支持的语言（仅 `zh`/`en`/`auto`）、参数越界或参考文件缺失 | **不要盲目重试**；修正请求体或音色配置 |
| `HTTP 401` | 服务端已启用 `GPT_SOVITS_API_KEY` 且 `Authorization: Bearer <key>` 缺失或错误 | **不要重试**；配置与服务端一致的 Bearer Key / OpenAI `api_key` |
| `HTTP 503` | 排队超过 `--queue-timeout-secs`（默认 `120s`）或服务正在优雅退出（`STOPPING`） | 仅对仍有效的回复做有上限的退避重试 |
| `HTTP 500` | 缓冲推理或音频编码失败 | 记录日志并检查服务端；避免对同一失败文本死循环重试 |
| `HTTP 200` 后流提前断开 | 流式推理中途报错或 worker 异常中止传输 | 立即停止播放；`200` 响应头不代表音频完整 |
| `/tts/batch` 返回 `HTTP 200` | NDJSON 逐行返回结果（无顶层 `success` 字段） | 逐行检查 `.error == null` 再解码 `.wav_base64` |

客户端超时应覆盖排队 + 首次加载模型 + 合成耗时（建议 `120`–`300s`）。重试时注意去重，避免重复播放用户已听过的句子。

## 6. 多音字注音、数字展开与跨语种参考

### 中文行内注音
仅在有歧义的汉字后追加 `字[pinyin+声调]`（声调 `1`–`4`，`5` 为轻声）：

```text
这个人很好[hao4]学，银行的行[hang2]长正在重[chong2]新安排会议。
```

方括号内容在 BERT/G2P 对齐前移除，只锁定紧邻其前汉字的读音。

### 自动数字展开

| 输入 | 自动展开读法 |
| --- | --- |
| 中文 `50%`、`3.140`、`-3.5` | 百分之五十、三点一四零、负三点五 |
| 英文 `123`、`12.5%`、`21st` | one hundred twenty three、twelve point five percent、twenty first |
| 英文 `007`、`v12` | zero zero seven、v one two |

- 纯数字在 `text_language: "auto"` 下默认读中文；需要英文读法请显式传 `text_language: "en"`。
- **语境类数字由 Agent 预展开**：日期、时间、金额、电话号码请先改写成期望朗读的文字（例如“二零二六年十月二十五日”“下午三点半”“一百二十三元”）。
- **跨语种参考**：用 `prompt_language` 独立指定参考录音语言（或写入 `voice.json` 固定），这样请求体保持最简 `voice` + `text`。

## 7. 排障

- 调整参数前先保留失败请求的 JSON 与对应 WAV，定位具体问题句。
- 本机排查漏读或切分异常时，可临时开启分段日志（**含文本内容，生产环境保持关闭**）：

```bash
GPT_SOVITS_LOG_CHUNK_TEXT=1 ./gpt-sovits --http --port 9880 --voice demo
```

- 需要新建部署或添加音色？见 [`docs/DEPLOYMENT.md`](../docs/DEPLOYMENT.md) 和 [`docs/MODELS.md`](../docs/MODELS.md)。
