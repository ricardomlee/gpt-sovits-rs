---
name: gpt-sovits-tts
description: Synthesize natural local speech or play spoken summaries through a running GPT-SoVITS-RS HTTP service (WAV, MP3, Ogg/Opus, PCM). Use when the user asks you to read aloud, speak a summary, list configured voices, or generate Chinese, English, or mixed-language voice audio.
---

# GPT-SoVITS-RS Voice Synthesis

Call a running local or self-hosted GPT-SoVITS-RS HTTP speech service directly over HTTP (`http://127.0.0.1:9880` for production deployments, `http://127.0.0.1:9881` for the first-run Docker demo).

## 1. Discover the Service and Voices

Use `TTS_URL` (default `http://127.0.0.1:9880`). If `GPT_SOVITS_API_KEY` is set, include `-H "Authorization: Bearer $GPT_SOVITS_API_KEY"` on every request except `/health`.

```bash
TTS_URL=${TTS_URL:-http://127.0.0.1:9880}
curl -fsS --max-time 5 "$TTS_URL/health"
curl -fsS --max-time 5 "$TTS_URL/voices?models=true"
```

- If only one voice is configured, use it automatically.
- If multiple voices exist and the user did not specify one, pick the requested voice or ask the user.

## 2. Prepare Spoken Text Before Calling TTS

Raw Markdown or terminal output sounds unnatural when read literally. Rewrite into clean spoken prose first:

1. **Strip formatting and code**: remove Markdown markers (`**`, `` ` ``, `#`, table pipes), URLs, raw stack traces, and file paths; summarize code or diffs into 1–3 concise spoken sentences.
2. **Pre-expand context-dependent numbers**: convert dates, times, currency amounts, and phone numbers into spoken words (for example `"下午三点半"`, `"二零二六年十月二十五日"`, `"twenty twenty-six"`). Percentages, decimals, and ordinals expand automatically, though pure digits under `auto` default to Chinese—pass `"text_language": "en"` when English digits are intended.
3. **Pin ambiguous Mandarin polyphones only where needed**: append `字[pinyin+tone]` (tones `1`–`4`, `5` for neutral):
   ```text
   这个人很好[hao4]学，银行的行[hang2]长正在重[chong2]新安排会议。
   ```
4. **Supported languages**: only `zh`, `en`, and `auto`. Do not send `ja`, `ko`, `yue`, or other unsupported codes.
5. **Fast sampling**: add `"fast": true` for lower latency on v3, v4, or v5 models (may change timbre; ignored on v2).

## 3. Synthesize or Speak Aloud

**Complete WAV (`POST /tts`)**:

```bash
TTS_URL=${TTS_URL:-http://127.0.0.1:9880}
curl --fail-with-body --max-time 300 "$TTS_URL/tts" \
  -H 'Content-Type: application/json' \
  -d '{"voice":"demo","text":"Your local voice service is ready."}' \
  --output reply.wav
```

**MP3, Ogg/Opus, or PCM (`POST /v1/audio/speech`)**:

```bash
TTS_URL=${TTS_URL:-http://127.0.0.1:9880}
curl --fail-with-body --max-time 300 "$TTS_URL/v1/audio/speech" \
  -H 'Content-Type: application/json' \
  -d '{"model":"tts-1","voice":"demo","input":"Your local voice service is ready.","response_format":"mp3"}' \
  --output reply.mp3
```

**When the user wants to hear it now**:
- Synthesize a temporary WAV via `POST /tts`, play it using the host's native audio command (macOS `afplay`, Linux `paplay` / `pw-play` / `aplay` / `ffplay`, Windows PowerShell `System.Media.SoundPlayer`), and remove the temporary WAV afterward.
- If no local audio player is available (for example in a headless container or remote SSH session), save the audio file to disk and tell the user the path instead.

## 4. Handle Errors Cleanly

- **Connection refused**: report the `TTS_URL` being probed and remind the user to start `gpt-sovits --http` (port `9880`, or set `TTS_URL=http://127.0.0.1:9881` for the Docker demo).
- **HTTP 400**: fix invalid text, unknown voice, unsupported language, or out-of-range parameters instead of retrying blindly.
- **HTTP 401**: ask the user to export `GPT_SOVITS_API_KEY` matching the server.
- **HTTP 503**: queue wait timed out or server is shutting down (`STOPPING`); inform the user and retry at most once if still relevant.
