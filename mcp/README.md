# GPT-SoVITS-RS MCP Server

Zero-dependency [Model Context Protocol (MCP)](https://modelcontextprotocol.io/) server for a running GPT-SoVITS-RS HTTP speech service.
Connect Claude Code, Cursor, Codex, Claude Desktop, OpenCode, or any other stdio MCP client without installing npm packages or Python runtimes (requires **Node.js 20+**).

- **Zero install**: run directly from a cloned checkout with `node mcp/bin/gpt-sovits-mcp.mjs` (or install locally with `npm install -g ./mcp`).
- **Auto voice selection**: omit `voice` when only one voice profile is configured on the server, or set `GPT_SOVITS_VOICE`.
- **Local playback + file export**: `speak` plays speech directly on your local speakers; `synthesize_speech` saves WAV, MP3, Ogg/Opus, or PCM atomically to disk.
- **Built-in preflight**: run `--check` once to verify connectivity, Bearer auth, voices, and your local audio player before wiring into an agent.

---

## 1. Preflight Check

Start your GPT-SoVITS-RS HTTP server (`9880` for production deployments, `9881` for the [first-run Docker demo](../README.md#docker-service)), then run:

```bash
node mcp/bin/gpt-sovits-mcp.mjs --check
```

For the Docker demo on port `9881` or a remote server with Bearer authentication:

```bash
TTS_URL="http://127.0.0.1:9881" node mcp/bin/gpt-sovits-mcp.mjs --check
```

---

## 2. Connect Your Agent

Replace `/path/to/gpt-sovits-rs` with the absolute path to your local clone.
Set `TTS_URL` if your server runs on another port or host, and set `GPT_SOVITS_API_KEY` only if your server enables Bearer authentication.

### Claude Code

```bash
claude mcp add gpt-sovits -e TTS_URL=http://127.0.0.1:9880 -- \
  node /path/to/gpt-sovits-rs/mcp/bin/gpt-sovits-mcp.mjs
```

### Codex CLI

```bash
codex mcp add gpt-sovits --env TTS_URL=http://127.0.0.1:9880 -- \
  node /path/to/gpt-sovits-rs/mcp/bin/gpt-sovits-mcp.mjs
```

### Cursor / Claude Desktop / Generic MCP JSON

Add to `.cursor/mcp.json` or `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "gpt-sovits": {
      "command": "node",
      "args": ["/path/to/gpt-sovits-rs/mcp/bin/gpt-sovits-mcp.mjs"],
      "env": {
        "TTS_URL": "http://127.0.0.1:9880"
      }
    }
  }
}
```

Optional global link (lets you use `"command": "gpt-sovits-mcp"` with empty `"args"`):

```bash
npm install -g ./mcp
gpt-sovits-mcp --check
```

---

## 3. Tools

| Tool | Purpose | Key Inputs |
| --- | --- | --- |
| `check_service` | Verify `/health`, `/status`, local audio player, and available voices | *(none)* |
| `list_voices` | List configured voice IDs with model version and native sample rate | *(none)* |
| `speak` | Synthesize via `POST /tts` and play immediately on local speakers | `text`, optional `voice`, `language`, `speed`, `fast`, `save_path` |
| `synthesize_speech` | Synthesize via `POST /v1/audio/speech` and save atomically to disk | `text`, `output_path`, optional `voice`, `format` (`wav`/`mp3`/`opus`/`pcm`), `language`, `speed`, `fast`, `seed` |

Notes:
- **Voice resolution order**: explicit `voice` argument → `GPT_SOVITS_VOICE` (or `--voice`) → automatic selection when the server has exactly one voice.
- **Format inference**: `synthesize_speech` infers `mp3`, `opus` (`.opus` / `.ogg`), `pcm`, or `wav` from `output_path` when `format` is omitted.
- **Fast sampling**: pass `fast: true` for lower latency on v3, v4, and v5 models (may change timbre; ignored on v2).
- **Local playback (`speak`)**: uses `afplay` on macOS, `paplay` / `pw-play` / `aplay` / `ffplay` on Linux, and `System.Media.SoundPlayer` via PowerShell on Windows. Override with `GPT_SOVITS_PLAYER` or `--player`.

---

## 4. Configuration Reference

| Flag | Environment Variable | Default | Purpose |
| --- | --- | --- | --- |
| `--url <url>` | `GPT_SOVITS_URL` / `TTS_URL` | `http://127.0.0.1:9880` | Service base URL (without `/tts` or `/v1`) |
| `--voice <id>` | `GPT_SOVITS_VOICE` / `TTS_VOICE` | *(auto if 1 voice)* | Default voice ID |
| `--timeout <secs>` | `GPT_SOVITS_TIMEOUT_SECS` | `180` | HTTP request timeout in seconds |
| `--player <cmd>` | `GPT_SOVITS_PLAYER` | *(auto-detected)* | Custom WAV player executable for `speak` |
| — | `GPT_SOVITS_API_KEY` | *(disabled)* | Optional Bearer key sent via `Authorization: Bearer <key>` |

For OpenAI-compatible clients (such as Hermes), streaming queues, and pronunciation rules (`字[pinyin+tone]`), see the [Agent Voice Playbook](../agents/VOICE_API_PLAYBOOK.md).
