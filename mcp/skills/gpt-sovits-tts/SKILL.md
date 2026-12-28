---
name: gpt-sovits-tts
description: Synthesize and play natural local speech or export WAV, MP3, Opus, or PCM audio through a running GPT-SoVITS-RS HTTP service. Use when the user asks you to read aloud, speak a summary, announce task completion, list configured voices, or generate voiceover/audio files in Chinese, English, or mixed text.
---

# GPT-SoVITS-RS Voice Synthesis

Speak through a running local or self-hosted GPT-SoVITS-RS HTTP speech service (default `http://127.0.0.1:9880`; Docker first-run demo `http://127.0.0.1:9881`).

## 1. Choose the Right Action

When the `gpt-sovits` MCP server is connected:
- **Verify server or troubleshoot**: call `check_service`.
- **Inspect available voices & model sample rates**: call `list_voices`.
- **Read aloud or announce completion now**: call `speak` (synthesizes WAV and plays immediately on local speakers; pass `save_path` only if the user also wants to keep the WAV).
- **Save an audio file to disk**: call `synthesize_speech` with `output_path` (extension infers `wav`, `mp3`, `opus`, or `pcm`).

When MCP is not connected (shell-only environments):
- Use `POST /tts` for WAV or `POST /v1/audio/speech` for `wav` / `mp3` / `opus` / `pcm`, or run `node mcp/bin/gpt-sovits-mcp.mjs --speak "Your spoken summary"`.
- Include `Authorization: Bearer $GPT_SOVITS_API_KEY` whenever `GPT_SOVITS_API_KEY` is set.

## 2. Voice & Sampling Selection

- Omit `voice` if `GPT_SOVITS_VOICE` is set or the server only has one voice (it is auto-selected).
- If multiple voices exist and the user did not specify one, call `list_voices` and pick the requested voice or ask the user.
- Supported languages are `zh`, `en`, and `auto`. Do not pass unsupported language codes (`ja`, `ko`, `yue`, etc.).
- Pass `fast: true` when the user prioritizes lower latency on v3, v4, or v5 models (note that timbre may change; v2 models ignore `fast`).

## 3. Prepare Spoken Text Before Calling TTS

Raw Markdown or terminal output sounds unnatural when read literally. Rewrite the text into clean spoken prose first:

1. **Strip formatting and code**: remove Markdown markers (`**`, `` ` ``, `#`, table pipes), URLs, raw stack traces, and file paths; summarize code or diffs into 1–3 concise spoken sentences.
2. **Pre-expand context-dependent numbers**: convert dates, times, currency amounts, and phone numbers into spoken words (for example `"下午三点半"`, `"二零二六年十月二十五日"`, `"twenty twenty-six"`). Percentages, decimals, and ordinals expand automatically, though pure digits under `auto` default to Chinese—pass `language: "en"` if English digits are intended.
3. **Pin ambiguous Mandarin polyphones only where needed**: append `字[pinyin+tone]` (tones `1`–`4`, `5` for neutral), for example:
   ```text
   这个人很好[hao4]学，银行的行[hang2]长正在重[chong2]新安排会议。
   ```
4. **Keep replies concise for `speak`**: prefer short, clear sentences so playback finishes promptly and feels conversational.

## 4. Handle Errors Cleanly

- **Connection refused**: tell the user the configured URL is unreachable and remind them to start `gpt-sovits --http` (port `9880`, or set `TTS_URL=http://127.0.0.1:9881` for the Docker demo).
- **HTTP 400**: fix invalid text, unknown voice, unsupported language, or out-of-range parameters instead of retrying blindly.
- **HTTP 401**: ask the user to configure `GPT_SOVITS_API_KEY` matching the server.
- **HTTP 503**: the server queue timed out or is shutting down (`STOPPING`); inform the user and retry at most once if still relevant.
- **No local audio player found**: fall back to `synthesize_speech` to save an audio file and tell the user where it was saved.
