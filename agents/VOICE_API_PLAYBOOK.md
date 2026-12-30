# Voice API Integration Playbook (for AI Agents)

**English** | [简体中文](VOICE_API_PLAYBOOK.zh-CN.md)

Operational spec for AI assistants, Hermes, MCP servers, and tool-calling agents integrating with a running GPT-SoVITS-RS HTTP service.
For human setup, model conversion, and server deployment, see [`docs/DEPLOYMENT.md`](../docs/DEPLOYMENT.md) and [`docs/API.md`](../docs/API.md).

## 1. Service Discovery & Preflight

Run from the agent's network context (inside a container, `127.0.0.1` refers to the container itself).
Standard ports: **`9880`** (production deployment), **`9881`** (first-run Docker demo).

```bash
TTS_URL=${TTS_URL:-http://127.0.0.1:9880}
curl -fsS --max-time 5 "$TTS_URL/health"
curl -fsS --max-time 5 "$TTS_URL/voices"
```

To see the model and native rate before synthesis, request `GET /voices?models=true`. Look up the ID in `models`. Treat a missing entry as unknown and keep sending the original ID from `voices`.

- Expect `OK` and `{"voices":[...]}`. Reuse the running service if healthy.
- Validate one short utterance in the target voice's language before wiring into production:

```bash
curl --fail-with-body --max-time 300 "$TTS_URL/tts" \
  -H 'Content-Type: application/json' \
  -d '{"voice":"demo","text":"Your local voice service is ready."}' \
  --output reply.wav
```

## 2. Endpoint Decision Table

| Use Case | Endpoint | Payload | Output |
| --- | --- | --- | --- |
| Direct tool call / sentence queue | `POST /tts` | `{"voice":"...","text":"..."}` | Complete 24/32/48 kHz mono PCM16 WAV |
| OpenAI-compatible voice clients (Hermes, Cherry Studio, Open WebUI, SillyTavern, SDKs) | `POST /v1/audio/speech` | `{"model":"tts-1","voice":"...","input":"...","response_format":"mp3"}` | `wav`, `pcm`, `mp3` (64 kbps), or `opus` (Ogg/Opus 48 kHz) |
| Long finished text, low time-to-first-audio | `POST /tts/stream` | `{"voice":"...","text":"..."}` | Chunked unknown-length 24/32/48 kHz WAV stream |
| Multi-item offline batch | `POST /tts/batch` | `{"voice":"...","texts":["..."]}` | NDJSON (one line per item, `wav_base64` or `error`) |
| Shell-capable coding agents (Claude Code, Codex, Cursor, OpenClaw, Antigravity) | [`SKILL.md`](../skills/gpt-sovits-tts/SKILL.md) + `POST /tts` | Copy `skills/gpt-sovits-tts/` into agent skills dir | Complete WAV / MP3 / Opus via HTTP + host audio playback |

Notes:
- On `/v1/audio/speech`, `voice` selects the model pair; `model` and `instructions` are accepted for compatibility and ignored. For OpenAI-compatible GUI clients (Cherry Studio, Open WebUI, SillyTavern), set Base URL to `${TTS_URL}/v1`, Model to `tts-1`, Voice to an ID from `/voices`, and API Key to `local` (or `GPT_SOVITS_API_KEY`).
- Prefer passing only `voice` + `text` (or `input`) and storing splitting/speed/sampling defaults in server-side `voices/<name>/voice.json`.
- For lower latency on v3, v4 or v5, send `"fast": true` in the synthesis request. This may change timbre. Omit the flag for standard quality. A batch shares one setting. v2 models ignore the flag. v5 Turbo keeps all four steps and caches the last fast voice’s reference attention. Allow extra time for the first fast request after switching voices.

## 3. Hermes Configuration

Verified against Hermes [`0a62610`](https://github.com/NousResearch/hermes-agent/blob/0a62610f10cc34d696b2239b2c69fa1ba0f1ca63/tools/tts_tool.py). Replace `demo` with a verified voice from `/voices`:

```bash
hermes config set tts.openai.base_url "${TTS_URL:?}/v1"
hermes config set tts.openai.api_key local
hermes config set tts.openai.model tts-1
hermes config set tts.openai.voice demo
hermes config set tts.use_gateway false
hermes config set tts.provider openai
```

Optional — auto-reply with voice when receiving voice input:

```bash
hermes config set voice.auto_tts true
```

Operational notes:
- Set `tts.openai.api_key` to your server's `GPT_SOVITS_API_KEY` when authentication is enabled (otherwise `local` satisfies the OpenAI SDK check). Keep the backend on loopback or a private Docker network and terminate HTTPS/rate limiting at a reverse proxy for public deployments.
- `use_gateway false` routes directly to the local base URL.
- Hermes requests MP3 by default and Opus for voice platforms such as Telegram; GPT-SoVITS-RS encodes both natively with no external FFmpeg required.
- Hermes reloads TTS config per call; active gateways can also toggle auto-voice via `/voice on`.

## 4. Streaming LLM Output: Sentence Queue & Interruption

When consuming a streaming LLM, buffer tokens into complete sentences and pipeline `POST /tts` against playback:

```mermaid
sequenceDiagram
    participant LLM as LLM Stream
    participant Agent as Agent Queue
    participant TTS as TTS Service
    participant Player as Audio Player
    LLM->>Agent: Complete sentence 1
    Agent->>TTS: POST /tts
    TTS-->>Agent: WAV 1
    Agent->>Player: Play WAV 1
    LLM->>Agent: Complete sentence 2
    Agent->>TTS: POST /tts
    TTS-->>Agent: WAV 2
    Agent->>Player: Play WAV 2 after WAV 1
```

Queue rules:
- **Overlap safely**: Request sentence `N+1` while playing sentence `N`. The server serializes inference through one slot and queues waiters.
- **Bound queue depth & barge-in**: Cap pending local requests; on user interruption, stop playback, drop queued sentences, and abort/close the in-flight HTTP request (`/tts`, `/tts/stream`, `/tts/batch`, or `/v1/audio/speech`). Disconnecting triggers cooperative cancellation at the next GPT token step or stage boundary and releases the server's inference slot immediately (only cold model loading finishes uninterrupted).
- **Preserve atomic tokens**: Never split inside numbers, decimals, version numbers, or `字[pinyin+tone]` annotations, and avoid submitting 1–2 character fragments.
- **When to use `/tts/stream` instead**: Only when the full text is already available and the player can decode an unknown-length streamed WAV incrementally.

## 5. HTTP Error, Timeout & Retry Contract

| Response / Condition | Meaning | Agent Action |
| --- | --- | --- |
| `HTTP 400` | Invalid text, unknown voice, unsupported language (`zh`/`en`/`auto` only), out-of-range param, or missing ref files | Do **not** retry blindly; fix payload or voice config |
| `HTTP 401` | Server `GPT_SOVITS_API_KEY` is enabled and `Authorization: Bearer <key>` is missing or mismatched | Do **not** retry; configure matching Bearer key / OpenAI `api_key` |
| `HTTP 503` | Queue wait exceeded `--queue-timeout-secs` (default `120s`) or server is shutting down (`STOPPING`) | Backoff retry with cap only if the reply is still relevant |
| `HTTP 500` | Buffered inference or encoder failure | Log error & inspect server logs; avoid hot-looping identical failing text |
| Stream cut after `HTTP 200` | Mid-stream synthesis error or worker panic aborted transport | Stop playback immediately; `200` headers do not guarantee complete audio |
| `/tts/batch` `HTTP 200` | Per-item results in NDJSON (no top-level `success` field) | Inspect every line: check `.error == null` before decoding `.wav_base64` |

Set client timeouts high enough to cover queueing + cold model load + synthesis (e.g. `120`–`300s`). Avoid re-playing chunks the user already heard if retrying.

## 6. Pronunciation, Numbers & Cross-Language Rules

### Mandarin Polyphone Annotations
Add inline pinyin **only** on ambiguous characters using `字[pinyin+tone]` (tones `1`–`4`, `5` for neutral):

```text
这个人很好[hao4]学，银行的行[hang2]长正在重[chong2]新安排会议。
```

Bracketed tags are stripped prior to BERT/G2P alignment and pin the preceding character's pronunciation.

### Automatic Number Expansion

| Input | Expanded Spoken Form |
| --- | --- |
| Chinese `50%`, `3.140`, `-3.5` | 百分之五十, 三点一四零, 负三点五 |
| English `123`, `12.5%`, `21st` | one hundred twenty three, twelve point five percent, twenty first |
| English `007`, `v12` | zero zero seven, v one two |

- Pure digits under `text_language: "auto"` default to **Chinese**; pass `text_language: "en"` for English digits.
- **Rewrite context-dependent entities before calling TTS**: expand dates, times, currency amounts, and phone numbers into spoken words (e.g. `"下午三点半"`, `"twenty twenty-six"`).
- **Cross-language reference**: set `prompt_language` independently of `text_language` (or pin `prompt_language` inside `voice.json` so requests stay `voice` + `text`).

## 7. Diagnostics

- Save the exact failing request JSON and returned WAV before tuning parameters.
- To inspect chunk boundaries, token counts, duration, and chars/sec locally, restart with chunk text logging temporarily enabled (**keep disabled in production to protect user privacy**):

```bash
GPT_SOVITS_LOG_CHUNK_TEXT=1 ./gpt-sovits --http --port 9880 --voice demo
```

- Need a new server or voice? See [`docs/DEPLOYMENT.md`](../docs/DEPLOYMENT.md) and [`docs/MODELS.md`](../docs/MODELS.md).
