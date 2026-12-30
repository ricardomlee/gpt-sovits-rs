# API Reference

GPT-SoVITS-RS provides three integration surfaces:

- [**CLI**](#cli) — one-shot synthesis, diagnostics, and weight inspection.
- [**Rust API**](#rust-api) — embed the inference pipeline directly in Rust applications.
- [**HTTP Server**](#http-server) — local speech API with streaming, batch, and OpenAI compatibility.

For Claude Code, Cursor, Codex, and other Streamable HTTP MCP clients, use the built-in `POST /mcp` endpoint and static manifests under [`plugin/`](../plugin/README.md).
For AI assistant integration patterns (Hermes, streaming LLM queues, retry rules), see [`agents/VOICE_API_PLAYBOOK.md`](../agents/VOICE_API_PLAYBOOK.md).

> [!NOTE]
> Production deployments default to `http://127.0.0.1:9880`; the [first-run Docker demo](../README.md#docker-service) listens on **`9881`**.
> Supported synthesis languages are Chinese (`zh`), English (`en`), and `auto`. Reference text language (`prompt_language`) defaults to `auto` independently.

---

## CLI

One-shot synthesis from a reference recording and transcript:

```bash
./gpt-sovits \
  --text "你好，这是一次语音合成测试。" \
  --reference-audio ref.wav \
  --reference-text "参考音频对应的文字" \
  --output output.wav
```

Preflight diagnostics (checks file layout, safetensors headers, voice profile, and configuration without running inference):

```bash
./gpt-sovits --doctor --voice demo
```

### Synthesis & Voice Options

| Option | Default | Purpose |
| --- | --- | --- |
| `--text` | — | Target text to synthesize (`-t`) |
| `--output` | `output.wav` | Destination WAV path (`-o`) |
| `--voice` | — | Load profile `voices/<name>/voice.json` |
| `--voices-dir` | `voices` | Root directory containing voice profiles |
| `--models-dir` | `models` | Directory searched for model weights |
| `--gpt-model` | auto-discovered | Explicit path to GPT `.safetensors` weights |
| `--sovits-model` | auto-discovered | Explicit path to SoVITS `.safetensors` weights |
| `--bert-model` | auto-discovered | Explicit path to BERT `.safetensors` weights |
| `--hubert-model` | auto-discovered | Explicit path to HuBERT `.safetensors` weights |
| `--sv-model` | auto-discovered | Optional ERes2NetV2 `.safetensors` model (`models/sv/sv.safetensors`) to auto-extract v2Pro SV embeddings from reference audio |
| `--reference-audio` | — | Direct reference WAV path (3–10 s recommended) |
| `--reference-text` | — | Exact transcript of the reference audio |
| `--sv-embedding` | — | Optional precomputed v2Pro speaker-verification embedding (`.safetensors`); auto-extracted when omitted and `--sv-model` / `models/sv/sv.safetensors` is present |
| `--language` | voice / `zh` | Target text language (`zh`, `en`, or `auto`) |
| `--prompt-language` | voice / `auto` | Reference text language (`zh`, `en`, or `auto`; CLI-only, conflicts with `--http`) |
| `--device` | `auto` | `auto`, `cuda`, `cpu`, or `mps` (published macOS binaries are CPU-only) |
| `--mode` | `auto` | `auto` (CUDA Graph on CUDA F32, KV elsewhere), `plain`, `kv`, or `cuda-graph` |
| `--fast` | off | Reduce sampling steps on v3, v4 and v5 Dev or reuse reference attention on v5 Turbo. May change timbre. For HTTP, set `fast` per request. |
| `--seed` | random | Optional `u64` seed for reproducible GPT sampling & SoVITS noise (conflicts with `--http`) |
| `--speed` | `1.0` | Speech-rate multiplier (`0.25`–`4.0`) via SoVITS `EncP` latent interpolation |
| `--max-tokens` | `500` | Maximum semantic tokens per chunk (`1`–`2048`) |
| `--top-k` | `15` | GPT top-k sampling |
| `--top-p` | `0.95` | GPT nucleus sampling (`0`–`1`) |
| `--temperature` | `0.8` | GPT sampling temperature (`> 0`) |
| `--repetition-penalty` | `1.35` | GPT repetition penalty (`> 0`) |
| `--split-sentences` | `true` | Split long input into sentence chunks (`--no-split-sentences` disables) |
| `--split-method` | `sentence` | `sentence` (sentence boundaries) or `cut5` (also splits on commas/semicolons) |
| `--min-sentence-chars` | `12` | Merge very short chunks up to this character threshold |
| `--sentence-gap-ms` | `120` | Silence inserted between chunks (`0`–`10000` ms) |
| `--sentence-fade-ms` | `8` | Edge fade applied to each chunk (`0`–`1000` ms) |

### Server & Diagnostics Options

| Option | Default | Purpose |
| --- | --- | --- |
| `--http` | `false` | Run as an HTTP speech server |
| `--host` | `127.0.0.1` | Bind IPv4 or unbracketed IPv6 (`::1`, `::`); overrides `GPT_SOVITS_HOST` |
| `--port` | `9880` | HTTP listening port |
| `--max-cached-pipelines` | `2` | Bounded LRU cache capacity for GPT/SoVITS model pairs |
| `--preload-voices` | — | Comma-separated voice IDs warmed at startup (fails startup on invalid voice) |
| `--max-text-chars` | `10000` | Maximum Unicode characters per HTTP synthesis item |
| `--max-batch-items` | `64` | Maximum items per `/tts/batch` request |
| `--queue-timeout-secs` | `120` | Max seconds a request waits for the inference slot before `503` |
| `--allow-external-reference-paths` | `false` | Allow HTTP requests to reference audio/SV files outside `--voices-dir` |
| `--doctor` | `false` | Validate setup without synthesizing |
| `--list-voices` | `false` | Print discovered voice IDs and exit |
| `--inspect` | — | Print tensor names and shapes of a `.safetensors` file |
| `--bigvgan-model` | — | External paths are rejected. The converted v3 SoVITS file includes BigVGAN |
| `--half` | `false` | Compatibility flag only; production inference remains F32 |
| `--verbose` | `false` | Enable debug logging (`-v`) |

Each CLI synthesis prints a per-chunk profile summary (`profile mode=... target=... ref=... target_bert=... gpt=... sovits=... total=...`). See [measurement boundaries](PERFORMANCE.md#指标边界说明) before using profile lines for GPU benchmarking.

---

## Rust API

`Pipeline::load_sovits` selects the acoustic backend from the [converted weights](MODELS.md#准备-v3-到-v5-模型). For v3, v4 and v5, load HuBERT and supply a reference transcript. These models cache the reference mel and acoustic features alongside the semantic prompt. Use `Pipeline::sampling_rate()` to obtain the loaded output rate. The low-level `sovits_model()` accessor and `SoVITSModel::synthesize` are specific to VITS (v2 family).

```rust,no_run
use gpt_sovits_rs::{Config, InferenceOptions, Language, Pipeline};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut pipeline = Pipeline::new(Config::builder().with_device("auto").build())?;
    pipeline.load_gpt("models/gpt-model.safetensors")?;
    pipeline.load_sovits("models/sovits-model.safetensors")?;
    pipeline.load_bert("models/bert/bert.safetensors")?;
    pipeline.load_hubert("models/hubert/hubert.safetensors")?;

    let options = InferenceOptions::builder()
        .top_k(15)
        .top_p(0.95)
        .temperature(0.8)
        .language(Language::Chinese)
        .max_tokens(500)
        .build();

    let audio = pipeline.inference_with_mode(
        "auto",
        "你好，这是合成语音。",
        "ref.wav",
        "参考音频对应的文字",
        &options,
    )?;

    audio.save("output.wav")?;
    Ok(())
}
```

After `load_sovits`, call `pipeline.set_fast_sampling(true)` to enable [fast synthesis](MODELS.md#准备-v3-到-v5-模型) for subsequent calls. Pass `false` to restore standard sampling. Loading a new model also resets this setting. This leaves the speaker cache key and `InferenceOptions::speed` unchanged. Call `pipeline.clear_speaker_cache()` to discard all speaker features, including v5 Turbo’s fast cache.

### Decode Entry Points

| Method | Strategy | Typical Use |
| --- | --- | --- |
| `inference_with_mode("auto", ...)` | Picks `cuda-graph` on CUDA F32, `kv` otherwise | Recommended default |
| `inference_cuda_graph()` | Static KV + persistent CUDA Graph replay (delegates to KV on CPU) | CUDA F32 production |
| `inference_kv_cache()` | Prefill + single-token dynamic KV decode | CPU / explicit KV |
| `inference()` | Full-prefix recomputation per step | Debugging & numerical parity |
| `inference_split_with_method()` | Sentence chunking + gap/fade concatenation | Long passages |

Key Rust API notes:
- **Device binding**: Select the device before loading via `Config` or `load_with_device()`. `Model::to_device()` only accepts the current device as a no-op; reload weights to change devices.
- **v2Pro & reference caching**: Set `options.sv_embedding` and use `preload_speaker_with_options()`. Reference features are cached by `(audio_path, reference_text, prompt_language, sv_path)`; call `clear_speaker_cache()` if overwriting a file in place.
- **Cross-language reference**: Set `.prompt_language(Language::Chinese)` independently of `.language(Language::English)`. Struct literals for `InferenceOptions` must include `prompt_language` or `..Default::default()`.
- **Cooperative cancellation**: Create a `CancelToken` (re-exported at crate root) and pass `&token` to `Pipeline::inference_with_mode_cancellable`, `inference_split_cancellable` / `inference_split_with_method_cancellable`, `inference_sentences_cancellable` / `inference_sentences_with_method_cancellable`, `preload_speaker_with_options_cancellable`, `GPTModel::generate_*_cancellable`, or `SoVITSModel::synthesize_with_speed_and_sv_cancellable`. Calling `token.cancel()` aborts at the next GPT decode step, flow matching step or stage boundary with `Error::Cancelled` (`err.is_cancelled()`).
- **Low-level invariants**: See [`agents/ARCHITECTURE.md`](../agents/ARCHITECTURE.md) for `GPTModel` capacity errors, legacy compatibility paths, and Candle version alignment.

---

## HTTP Server

Start from a release binary, [Docker Compose](DEPLOYMENT.md), or a source build:

```bash
cargo run --locked --release --features http-api --bin gpt-sovits -- \
  --http --models-dir models --voices-dir voices --port 9880
```

Add `--features cuda,http-api` and `--device cuda` for GPU builds. Standalone binaries bind `127.0.0.1` by default (Docker sets `GPT_SOVITS_HOST=0.0.0.0`). Set `GPT_SOVITS_API_KEY` to require `Authorization: Bearer <key>` on all business endpoints; keep the backend on loopback or a private Docker network and put a reverse proxy in front for HTTPS and rate limiting when exposing publicly.

### Authentication (`GPT_SOVITS_API_KEY`)

When `GPT_SOVITS_API_KEY` is set to a non-empty value (no leading/trailing whitespace or control characters), every business endpoint (`/status`, `/voices`, `/warmup`, `/tts`, `/tts/stream`, `/tts/batch`, `/v1/audio/speech`, `/mcp`, `/mcp/audio/{clip}`) requires:

```text
Authorization: Bearer <key>
```

- Missing or invalid keys return `401 Unauthorized` with `WWW-Authenticate: Bearer` **before** request parsing or entering the inference queue.
- `GET /health` remains unauthenticated for container liveness/readiness checks, and `GET /` serves the static workbench shell (which provides an in-memory temporary key input cleared on refresh).
- OpenAI SDK clients pass the same key via `api_key` (`OpenAI(base_url=".../v1", api_key=os.environ["GPT_SOVITS_API_KEY"])`); HTTP MCP clients send the same `Authorization: Bearer <key>` header to `/mcp` and `/mcp/audio/{clip}`.
- Leaving `GPT_SOVITS_API_KEY` unset or empty disables authentication.

### Endpoints

| Endpoint | Response | Purpose |
| --- | --- | --- |
| [`GET /`](#get-) | `text/html` | Built-in local Web workbench (zero external CDN) |
| [`GET /health`](#get-health) | `text/plain` (`OK` / `STOPPING`) | Readiness & shutdown probe |
| [`GET /voices`](#get-voices) | JSON | Configured voice IDs |
| [`GET /status`](#get-status) | JSON | Queue depth, cache counters, limits |
| [`POST /warmup`](#post-warmup) | JSON | Preload a voice's weights & reference features |
| [`POST /tts`](#post-tts) | `audio/wav` (mono PCM16) | Single complete WAV |
| [`POST /tts/stream`](#post-ttsstream) | Streamed `audio/wav` | Play sentence chunks as they finish |
| [`POST /tts/batch`](#post-ttsbatch) | NDJSON | Multiple texts reusing reference features |
| [`POST /v1/audio/speech`](#post-v1audiospeech) | `wav`, `pcm`, `mp3`, `opus` | OpenAI-compatible speech endpoint |
| `POST /mcp` | JSON-RPC 2.0 (`application/json` / `202`) | Built-in Streamable HTTP MCP endpoint (`check_service`, `list_voices`, `warmup_voice`, `synthesize_speech`) |
| `GET /mcp/audio/{clip}` | `audio/wav`, `audio/mpeg`, `audio/ogg`, `application/octet-stream` | Bounded in-memory download for audio clips produced via `POST /mcp` |

WAV, PCM and MP3 use the selected voice's native sample rate. Expect 32 kHz for the v2 family, 24 kHz for v3, and 48 kHz for v4, v5 Turbo and v5 Dev. Read `x-tts-sample-rate` for buffered audio, the WAV header for streams, or `sample_rate` for batch items. Opus always uses 48 kHz.

### `GET /`

Serves the built-in single-file local Web workbench (`GET /` and `GET /index.html`) with strict zero-CDN CSP headers. Open `http://127.0.0.1:9880/` in a browser to inspect `/status`, pick or warm a voice, audition `/tts`, `/tts/stream`, and `/v1/audio/speech` (`mp3` / `opus`), view waveforms and latency/RTF metrics, and copy ready-to-run `curl` / OpenAI Python / Hermes snippets. When `GPT_SOVITS_API_KEY` is enabled on the server, the workbench offers an in-memory temporary key input (automatically shown on `401` and cleared on page refresh).

### `GET /health`

Returns `200 OK` while serving, or `503 STOPPING` during graceful shutdown (`30s` grace period; `45s` in Compose).

```bash
curl --fail http://127.0.0.1:9880/health
```

### `GET /voices`

Lists voice directories under `--voices-dir`:

```bash
curl --fail http://127.0.0.1:9880/voices
```

```json
{"voices":["demo","character_a"]}
```

The workbench requests `GET /voices?models=true` to display the acoustic version and native sample rate next to each ID. This inspects local file headers without loading inference weights. The server leaves unknown or unreadable models out of `models` and keeps their IDs in `voices`. A header match does not guarantee successful inference. Send only the original voice ID in synthesis requests.

```json
{"voices":["demo","character_a"],"models":{"demo":{"version":"v5turbo","sample_rate":48000},"character_a":{"version":"v2ProPlus","sample_rate":32000}}}
```

### `GET /status`

Returns process-local runtime state without triggering model loads:

```json
{"status":"ready","cached_pipelines":1,"pipeline_cache_capacity":2,"pipeline_cache_hits":4,"pipeline_cache_misses":1,"pipeline_evictions":0,"queued_requests":0,"busy":false,"gpu_inference_serialized":true,"max_text_chars":10000,"max_batch_items":64,"queue_timeout_seconds":120}
```

### `POST /warmup`

Preloads a voice's GPT/SoVITS pair and reference features before live traffic arrives (evicting the LRU pipeline if cache capacity is exceeded):

```bash
curl --fail-with-body http://127.0.0.1:9880/warmup \
  -H 'Content-Type: application/json' \
  -d '{"voice":"demo"}'
```

### `POST /tts`

Synthesizes one complete mono PCM16 WAV:

```bash
curl --fail-with-body http://127.0.0.1:9880/tts \
  -H 'Content-Type: application/json' \
  -d '{"voice":"demo","text":"Your local voice service is ready."}' \
  --output output.wav
```

For ad-hoc debugging, pass reference files directly (paths must lie inside `--voices-dir` unless `--allow-external-reference-paths` is set):

```bash
curl --fail-with-body http://127.0.0.1:9880/tts \
  -H 'Content-Type: application/json' \
  -d '{
    "text": "你好世界。",
    "text_language": "zh",
    "refer_wav_path": "voices/demo/ref.wav",
    "prompt_text": "参考音频对应的文字"
  }' \
  --output output.wav
```

#### Request Parameters & Precedence

Settings merge in order: **request field → `voice.json` → built-in default**. Out-of-range values return `HTTP 400` before queueing (values are never silently clamped).

| Field | Default | Valid Range / Notes |
| --- | --- | --- |
| `voice` | — | Profile name under `--voices-dir` |
| `text` | — | Required target text (alias: `input`) |
| `text_language` | `zh` | `zh`, `en`, or `auto` (aliases: `language`, `lang`, `languageCode`; voice field is `language`) |
| `prompt_language` | `auto` | Reference transcript language, independent of `text_language` |
| `refer_wav_path` | from voice | Reference WAV (aliases: `reference_audio`, `referenceAudio`, `prompt_wav_path`, `promptWavPath`) |
| `prompt_text` | from voice | Reference transcript (aliases: `reference_text`, `referenceText`) |
| `sv_embedding` | from voice | Optional v2Pro SV `.safetensors` (aliases: `svEmbedding`, `speakerEmbedding`) |
| `top_k` | `15` | GPT top-k |
| `top_p` | `0.95` | `0.0`–`1.0` |
| `temperature` | `0.8` | Finite, `> 0` |
| `repetition_penalty` | `1.35` | Finite, `> 0` (alias: `repetitionPenalty`) |
| `speed` | `1.0` | `0.25`–`4.0` (interpolates SoVITS `EncP` latent time axis) |
| `fast` | `false` | Request-only boolean. Use 8 steps for v3 and v5 Dev, 16 for v4. v5 Turbo keeps 4 steps and reuses approximate reference keys and values. No effect on v2 models. |
| `seed` | random | Optional `u64` (including `0`); chunks use `seed + chunk_index (mod 2^64)` |

Set `"fast": true` in the request to `/tts`, `/tts/stream`, `/tts/batch` (all items) or `/v1/audio/speech`. For example, send `{"voice":"demo","text":"The rain has stopped.","fast":true}` to `/tts`. This can change the timbre or clarity. It preserves the intended speaking rate, output sample rate and GPT sampling settings. Omit it for standard sampling, including after a fast request on the same server.

On v5 Turbo, the first fast request for a voice builds a reference cache. The first audio chunk may take longer. Each loaded pipeline keeps at most one such cache (up to 344 MiB in F32). Switching voices in fast mode replaces it. Standard requests bypass it. [See the latency and quality comparison](benchmarks/2026-12-25-turbo-reference.md).

#### Chunking

| Field | Default | Notes |
| --- | --- | --- |
| `split_sentences` | `true` | Split long passages into chunks |
| `split_method` | `sentence` | `sentence` (soft/hard 32/60 chars ZH, 80/140 EN) or `cut5` (adds commas/semicolons); alias `splitMethod` |
| `min_sentence_chars` | `12` | Merge very short chunks up to this length; alias `minSentenceChars` |
| `sentence_gap_ms` | `120` | `0`–`10000` ms silence between chunks |
| `sentence_fade_ms` | `8` | `0`–`1000` ms edge fade per chunk |
| `max_tokens` | `500` | `1`–`2048` semantic tokens per chunk; alias `maxTokens` |

Example with explicit chunking for long Chinese prose:

```bash
curl --fail-with-body http://127.0.0.1:9880/tts \
  -H 'Content-Type: application/json' \
  -d '{
    "voice": "demo",
    "text": "臣亮言：先帝创业未半而中道崩殂，今天下三分，益州疲弊，此诚危急存亡之秋也。",
    "text_language": "auto",
    "split_method": "sentence",
    "min_sentence_chars": 12,
    "sentence_gap_ms": 120,
    "sentence_fade_ms": 8
  }' \
  --output prose.wav
```

#### Pronunciation Overrides & Number Expansion

- **Mandarin polyphones**: Append `[pinyin+tone]` (`1`–`4`, `5` neutral) immediately after an ambiguous character. Brackets are stripped before BERT/G2P alignment:
  ```json
  {
    "voice": "demo",
    "text": "这个人很好[hao4]学，银行的行[hang2]长正在重[chong2]新安排会议。",
    "text_language": "auto"
  }
  ```
- **Numbers**: Chinese (`50%`, `3.140`, `-3.5`, fullwidth digits) and English (`123`, `12.5%`, `21st`, `007`, `v12`) expand automatically. Pure digits under `auto` default to Chinese; set `text_language: "en"` for English digits. Pre-format dates, times, currencies, and phone numbers into spoken words when exact phrasing matters.

#### Response Headers

| Header | Present On | Value |
| --- | --- | --- |
| `x-tts-language` | All synthesis routes | Selected language mode (including literal `auto`) |
| `x-tts-text-chars` | All synthesis routes | Character count of input text |
| `x-tts-voice` | When a named voice is used | Voice ID (non-ASCII sanitized to `_`) |
| `x-tts-seed` | When `seed` was supplied | Echoed `u64` seed |
| `x-tts-duration-s`, `x-tts-sample-rate`, `x-tts-channels` | `/tts`, `/v1/audio/speech` | Output duration, encoded sample rate, channel count |
| `x-tts-api`, `x-tts-response-format` | `/v1/audio/speech` | `openai-audio-speech` and chosen format |

### `POST /tts/stream`

Streams a single unknown-length mono PCM16 WAV as sentence chunks complete (always splits sentences via `split_method`):

```bash
curl --fail-with-body http://127.0.0.1:9880/tts/stream \
  -H 'Content-Type: application/json' \
  -d '{"voice":"demo","text":"第一句话。第二句话。第三句话。","text_language":"auto"}' \
  --output stream.wav
```

> [!WARNING]
> Because headers are flushed before inference finishes, an error after `HTTP 200` aborts the TCP stream rather than appending JSON to PCM bytes. For streaming LLM tokens sentence-by-sentence, prefer [`POST /tts` in a client queue](../agents/VOICE_API_PLAYBOOK.md#4-streaming-llm-output-sentence-queue--interruption).

### `POST /tts/batch`

Synthesizes `texts` (alias: `inputs`) sequentially while reusing reference features, streaming one NDJSON object per item:

```bash
set -euo pipefail
curl --fail-with-body http://127.0.0.1:9880/tts/batch \
  -H 'Content-Type: application/json' \
  -d '{
    "voice": "demo",
    "text_language": "auto",
    "texts": ["第一句话", "第二句话", "第三句话"]
  }' | while IFS= read -r line; do
    if ! echo "$line" | jq -e '.error == null and (.wav_base64 | type == "string")' > /dev/null; then
      echo "$line" >&2
      exit 1
    fi
    index=$(echo "$line" | jq -r '.index')
    echo "$line" | jq -r '.wav_base64' | base64 -d > "out_${index}.wav"
    echo "$line" | jq -r '"[\(.index)] \(.duration_s)s  \(.inference_ms)ms"'
done
```

Line schema (`error` omitted on success; `wav_base64` omitted on failure):

```jsonl
{"index":0,"voice":"demo","language":"auto","text_chars":4,"wav_base64":"...","sample_rate":32000,"duration_s":1.5,"inference_ms":820}
{"index":1,"voice":"demo","language":"auto","text_chars":4,"error":"synthesis failed","sample_rate":0,"duration_s":0.0,"inference_ms":12}
```

### `POST /v1/audio/speech`

OpenAI-compatible speech endpoint for Hermes and standard OpenAI SDKs (set base URL to `http://127.0.0.1:9880/v1`):

```bash
curl --fail-with-body http://127.0.0.1:9880/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "gpt-sovits",
    "voice": "demo",
    "input": "Your local voice service is ready.",
    "response_format": "wav"
  }' \
  --output output.wav
```

Required fields: `input` (alias: `text`) and `voice` (aliases: `speakerVoice`, `speakerVoiceId`, `voiceId`). Also accepts `fast`, `speed`, `seed`, `prompt_language`, `text_language`, and chunking options; `model` and `instructions` are accepted for client compatibility and ignored.

For a field report on long Chinese replies, detecting truncated WAVs, and tuning pauses, see [Hermes Agent 接入实测（中文）](AGENT_INTEGRATION.zh-CN.md).

| `response_format` | `Content-Type` | Encoding |
| --- | --- | --- |
| `wav` *(default)* | `audio/wav` | mono PCM16 WAV |
| `pcm` | `application/octet-stream` | Raw signed 16-bit little-endian mono PCM at the model rate |
| `mp3` | `audio/mpeg` | 64 kbps mono MP3 (complete file with delay/padding metadata) |
| `opus` | `audio/ogg` | Ogg/Opus 48 kHz mono (`libsoxr` resampled, 48 kbps VBR) |

## Errors

Validation and pre-stream errors return JSON:

```json
{"success":false,"error":"text must not be empty","message":"text must not be empty"}
```

| Status | Meaning |
| --- | --- |
| `400` | Empty text, unknown/invalid voice, unsupported language, out-of-range parameter, unsupported format, BERT `> 512` tokens, non-empty `bigvgan_model`, or invalid reference WAV (supports 8/16/24/32-bit PCM & 32-bit float; rejects NaN/Inf/truncated frames) |
| `503` | Inference queue wait exceeded `--queue-timeout-secs`, or server is gracefully shutting down |
| `500` | Buffered synthesis or encoder failure (stage name included in message) |

Malformed JSON or content-type errors may come directly from Axum. Streaming or batch worker panics abort the transport so clients never mistake truncated audio for a clean EOF. Disconnecting an in-flight `/tts`, `/tts/stream`, `/tts/batch`, or `/v1/audio/speech` client cooperatively cancels synthesis at the next GPT decode step, flow matching step or stage boundary and releases the inference slot.
