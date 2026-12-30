---
name: gpt-sovits-tts
description: Synthesize natural local speech in Chinese, English, or mixed text through a running GPT-SoVITS-RS HTTP service via its built-in Streamable HTTP /mcp endpoint or REST API. Use when the user asks to list configured voices, warm up a voice, or generate WAV, MP3, Opus, or PCM speech audio.
---

# GPT-SoVITS-RS Voice Synthesis

Synthesize speech through a running local or self-hosted GPT-SoVITS-RS HTTP server (`http://127.0.0.1:9880` for production deployments, `http://127.0.0.1:9881` for the first-run Docker demo). The server exposes a native Streamable HTTP MCP endpoint at `POST /mcp` alongside `POST /tts` and OpenAI-compatible `POST /v1/audio/speech`.

## 1. Choose the Right Action

When connected to the `gpt-sovits` HTTP MCP endpoint (`POST /mcp`):
- **Check readiness or troubleshoot**: call `check_service`.
- **Inspect available voices & model sample rates**: call `list_voices`.
- **Preload a voice before synthesis**: call `warmup_voice`.
- **Generate speech audio**: call `synthesize_speech` (`wav`, `mp3`, `opus`, or `pcm`). The tool stores the clip temporarily in server memory and returns `audio_path` (`/mcp/audio/<id>.<ext>`) plus metadata (`duration_s`, `sample_rate`, `bytes`). Download it with `curl` (include `Authorization: Bearer $GPT_SOVITS_API_KEY` if auth is enabled) or pass `inline_audio: true` only when the client consumes MCP `audio` content directly.

When MCP is not connected:
- Send `POST /tts` for WAV or `POST /v1/audio/speech` for `wav` / `mp3` / `opus` / `pcm`.

## 2. Voice & Sampling Selection

- Omit `voice` when only one voice profile is configured on the server (auto-selected).
- If multiple voices exist and the user did not specify one, call `list_voices` and pick the requested voice or ask the user.
- Supported languages are `zh`, `en`, and `auto`. Do not pass unsupported language codes (`ja`, `ko`, `yue`, etc.).
- Pass `fast: true` when the user prioritizes lower latency on v3, v4, or v5 models (note that timbre may change; v2 models ignore `fast`).

## 3. Prepare Spoken Text Before Calling TTS

Raw Markdown or terminal output sounds unnatural when read literally. Rewrite the text into clean spoken prose first:

1. **Strip formatting and code**: remove Markdown markers (`**`, `` ` ``, `#`, table pipes), URLs, raw stack traces, and file paths; summarize code or diffs into concise spoken sentences.
2. **Pre-expand context-dependent numbers**: convert dates, times, currency amounts, and phone numbers into spoken words (for example `"下午三点半"`, `"二零二六年十月二十五日"`, `"twenty twenty-six"`). Percentages, decimals, and ordinals expand automatically, though pure digits under `auto` default to Chinese—pass `language: "en"` for English digits.
3. **Pin ambiguous Mandarin polyphones only where needed**: append `字[pinyin+tone]` (tones `1`–`4`, `5` for neutral), for example:
   ```text
   这个人很好[hao4]学，银行的行[hang2]长正在重[chong2]新安排会议。
   ```

## 4. Handle Errors Cleanly

- **Connection refused**: tell the user the server is unreachable and remind them to start `gpt-sovits --http` (port `9880`, or `9881` for the Docker demo).
- **HTTP 400**: fix invalid text, unknown voice, unsupported language, or out-of-range parameters instead of retrying blindly.
- **HTTP 401**: ask the user to configure `Authorization: Bearer <key>` matching `GPT_SOVITS_API_KEY`.
- **HTTP 503**: the server queue timed out or is shutting down (`STOPPING`); inform the user and retry at most once if still relevant.
