# GPT-SoVITS-RS MCP Server, Skill & Agent Plugin

Zero-dependency [Model Context Protocol (MCP)](https://modelcontextprotocol.io/) server, universal Agent Skill ([`SKILL.md`](skills/gpt-sovits-tts/SKILL.md)), Claude Code plugin bundle, and one-line `--speak` playback CLI for a running GPT-SoVITS-RS HTTP speech service (**Node.js 20+**, no `npm install`).

- **No npm publish or repo clone required**: included directly in Linux, macOS, and Windows [GitHub Release archives](https://github.com/ricardomlee/gpt-sovits-rs/releases/latest) under `mcp/`, and installable in Claude Code directly from GitHub via `.claude-plugin/marketplace.json`.
- **Auto voice selection**: omit `voice` when only one voice profile is configured on the server, or set `GPT_SOVITS_VOICE`.
- **Local playback + file export**: `speak` plays WAV directly on your local speakers; `synthesize_speech` saves WAV, MP3, Ogg/Opus, or PCM atomically to disk.
- **One-line hooks & scripts**: `--speak` synthesizes and plays text from an argument or stdin for agent completion hooks and shell alerts.

---

## 1. Quick Client Matrix

Pick the integration style that matches your agent or client:

| Client / Agent | Best Integration | Setup |
| --- | --- | --- |
| **Claude Code** | Plugin (MCP + Skill) or MCP + Hook | `/plugin marketplace add ricardomlee/gpt-sovits-rs` → `/plugin install gpt-sovits@gpt-sovits-rs` |
| **Codex CLI** | MCP + Skill | `codex mcp add gpt-sovits -- node /path/to/mcp/bin/gpt-sovits-mcp.mjs` + copy [`SKILL.md`](skills/gpt-sovits-tts/SKILL.md) |
| **Cursor / Claude Desktop / OpenCode / Cline** | Stdio MCP JSON | Point `"command": "node"` to `mcp/bin/gpt-sovits-mcp.mjs` (see below) |
| **Hermes** | Native OpenAI `/v1/audio/speech` | Set `tts.openai.base_url` to `$TTS_URL/v1` (see [Playbook](../agents/VOICE_API_PLAYBOOK.md#3-hermes-configuration)) |
| **Cherry Studio / Open WebUI / SillyTavern / OpenAI SDKs** | Native OpenAI `/v1/audio/speech` | Base URL `$TTS_URL/v1`, Model `tts-1`, Voice `<voice_id>`, Key `local` (or `GPT_SOVITS_API_KEY`) |
| **Shell hooks & automation** | `--speak` CLI | `node mcp/bin/gpt-sovits-mcp.mjs --speak "Build complete."` |

---

## 2. Preflight Check

Start your GPT-SoVITS-RS HTTP server (`9880` for production deployments, `9881` for the [first-run Docker demo](../README.md#docker-service)), then verify connectivity, authentication, voices, and your local audio player:

```bash
node mcp/bin/gpt-sovits-mcp.mjs --check
```

For the Docker demo on port `9881`:

```bash
TTS_URL="http://127.0.0.1:9881" node mcp/bin/gpt-sovits-mcp.mjs --check
```

---

## 3. Connect Your Agent

Replace `/path/to/mcp` with either the `mcp/` folder inside an extracted [Release archive](https://github.com/ricardomlee/gpt-sovits-rs/releases/latest) or your local clone.
Set `TTS_URL` if your server runs on another port or host, and set `GPT_SOVITS_API_KEY` only if your server enables Bearer authentication.

### Claude Code Plugin (MCP + Skill, zero npm)

Run inside Claude Code to install directly from GitHub:

```text
/plugin marketplace add ricardomlee/gpt-sovits-rs
/plugin install gpt-sovits@gpt-sovits-rs
```

Or add the MCP server alone from the CLI:

```bash
claude mcp add gpt-sovits -e TTS_URL=http://127.0.0.1:9880 -- \
  node /path/to/mcp/bin/gpt-sovits-mcp.mjs
```

### Codex CLI

```bash
codex mcp add gpt-sovits --env TTS_URL=http://127.0.0.1:9880 -- \
  node /path/to/mcp/bin/gpt-sovits-mcp.mjs
```

### Cursor / Claude Desktop / Generic MCP JSON

Add to `.cursor/mcp.json` or `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "gpt-sovits": {
      "command": "node",
      "args": ["/path/to/mcp/bin/gpt-sovits-mcp.mjs"],
      "env": {
        "TTS_URL": "http://127.0.0.1:9880"
      }
    }
  }
}
```

### Universal Agent Skill (`SKILL.md`)

For agents that load `SKILL.md` directories (Codex, Cursor, OpenClaw, Antigravity, Claude Code without marketplace), copy `mcp/skills/gpt-sovits-tts/` into your agent's skills folder (for example `~/.agents/skills/gpt-sovits-tts/` or `~/.claude/skills/gpt-sovits-tts/`). The skill teaches agents to strip code/Markdown before speaking, expand dates/times, pin Mandarin polyphones (`字[pinyin+tone]`), and pick `speak` vs `synthesize_speech`.

Optional global command link (lets you invoke `gpt-sovits-mcp` directly without `node /path/to/...`):

```bash
npm install -g /path/to/mcp
gpt-sovits-mcp --check
```

---

## 4. One-Line Playback & Completion Hooks (`--speak`)

Speak directly from a terminal, script, or agent hook (argument or UTF-8 stdin):

```bash
node /path/to/mcp/bin/gpt-sovits-mcp.mjs --speak "Build complete."
printf '%s\n' '测试全部通过，可以提交了。' | node /path/to/mcp/bin/gpt-sovits-mcp.mjs --speak --fast
```

Example Claude Code `Stop` hook in `.claude/settings.json` to announce when a turn finishes:

```json
{
  "hooks": {
    "Stop": [
      {
        "hooks": [
          {
            "type": "command",
            "command": "node /path/to/mcp/bin/gpt-sovits-mcp.mjs --speak 'Task finished.' --fast"
          }
        ]
      }
    ]
  }
}
```

---

## 5. MCP Tools

| Tool | Purpose | Key Inputs |
| --- | --- | --- |
| `check_service` | Verify `/health`, `/status`, local audio player, and available voices | *(none)* |
| `list_voices` | List configured voice IDs with model version and native sample rate | *(none)* |
| `speak` | Synthesize via `POST /tts` and play immediately on local speakers | `text`, optional `voice`, `language`, `speed`, `fast`, `save_path` |
| `synthesize_speech` | Synthesize via `POST /v1/audio/speech` and save atomically to disk | `text`, `output_path`, optional `voice`, `format` (`wav`/`mp3`/`opus`/`pcm`), `language`, `speed`, `fast`, `seed` |

Notes:
- **Voice resolution order**: explicit `voice` argument → `GPT_SOVITS_VOICE` (or `--voice`) → automatic selection when the server has exactly one voice.
- **Format inference**: `synthesize_speech` infers `mp3`, `opus` (`.opus` / `.ogg`), `pcm`, or `wav` from `output_path` when `format` is omitted.
- **Fast sampling**: pass `fast: true` (or `--fast`) for lower latency on v3, v4, and v5 models (may change timbre; ignored on v2).
- **Local playback (`speak` / `--speak`)**: uses `afplay` on macOS, `paplay` / `pw-play` / `aplay` / `ffplay` on Linux, and `System.Media.SoundPlayer` via PowerShell on Windows. Override with `GPT_SOVITS_PLAYER` or `--player`.

---

## 6. Configuration Reference

| Flag | Environment Variable | Default | Purpose |
| --- | --- | --- | --- |
| `--url <url>` | `GPT_SOVITS_URL` / `TTS_URL` | `http://127.0.0.1:9880` | Service base URL (without `/tts` or `/v1`) |
| `--voice <id>` | `GPT_SOVITS_VOICE` / `TTS_VOICE` | *(auto if 1 voice)* | Default voice ID |
| `--timeout <secs>` | `GPT_SOVITS_TIMEOUT_SECS` | `180` | HTTP request timeout in seconds |
| `--player <cmd>` | `GPT_SOVITS_PLAYER` | *(auto-detected)* | Custom WAV player executable for `speak` / `--speak` |
| `--language <lang>` | — | *(server default)* | Text language override for `--speak` (`auto`, `zh`, `en`) |
| `--speed <num>` | — | *(server default)* | Speaking rate override for `--speak` (`0.25`–`4.0`) |
| `--fast` | — | off | Enable fast sampling for `--speak` on v3/v4/v5 |
| `--save <path>` | — | *(temp file deleted)* | Keep the generated WAV file after `--speak` playback |
| — | `GPT_SOVITS_API_KEY` | *(disabled)* | Optional Bearer key sent via `Authorization: Bearer <key>` |

For OpenAI-compatible clients (such as Hermes), streaming queues, and pronunciation rules (`字[pinyin+tone]`), see the [Agent Voice Playbook](../agents/VOICE_API_PLAYBOOK.md).
