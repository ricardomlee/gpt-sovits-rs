# Agent Integration, Built-in HTTP MCP & Claude Code Plugin

`gpt-sovits --http` ships with a **built-in Streamable HTTP MCP endpoint (`POST /mcp`)** implemented in pure Rust—no Node.js, Python, npm packages, or platform scripts required. Every Linux, macOS, Windows, and Docker build exposes `/mcp` out of the box and shares the same `GPT_SOVITS_API_KEY` Bearer authentication as the REST routes.

This `plugin/` directory contains only static manifests (Claude Code plugin + universal [`SKILL.md`](skills/gpt-sovits-tts/SKILL.md)) pointing to `http://127.0.0.1:9880/mcp`.

---

## 1. Quick Client Matrix

| Client / Agent | Integration | Setup |
| --- | --- | --- |
| **Claude Code** | Built-in HTTP MCP or Plugin (MCP + Skill) | `claude mcp add --transport http gpt-sovits http://127.0.0.1:9880/mcp` (or `/plugin marketplace add ricardomlee/gpt-sovits-rs`) |
| **Codex CLI / Cursor / VS Code / OpenCode** | Built-in HTTP MCP | Configure `"type": "http"` with `"url": "http://127.0.0.1:9880/mcp"` (see below) |
| **Hermes** | Native OpenAI `/v1/audio/speech` | Set `tts.openai.base_url` to `$TTS_URL/v1` (see [Playbook](../agents/VOICE_API_PLAYBOOK.md#3-hermes-configuration)) |
| **Cherry Studio / Open WebUI / SillyTavern / OpenAI SDKs** | Native OpenAI `/v1/audio/speech` | Base URL `$TTS_URL/v1`, Model `tts-1`, Voice `<voice_id>`, Key `local` (or `GPT_SOVITS_API_KEY`) |

> [!NOTE]
> Production deployments default to `http://127.0.0.1:9880/mcp`; the [first-run Docker demo](../README.md#docker-service) listens on `http://127.0.0.1:9881/mcp`.

---

## 2. Connect Your Agent

### Claude Code (One-Line HTTP MCP)

```bash
claude mcp add --transport http gpt-sovits http://127.0.0.1:9880/mcp
```

With Bearer authentication enabled (`GPT_SOVITS_API_KEY`):

```bash
claude mcp add --transport http gpt-sovits http://127.0.0.1:9880/mcp \
  --header "Authorization: Bearer ${GPT_SOVITS_API_KEY:?}"
```

### Claude Code Plugin (HTTP MCP + Skill, zero dependencies)

Run inside Claude Code to install directly from GitHub:

```text
/plugin marketplace add ricardomlee/gpt-sovits-rs
/plugin install gpt-sovits@gpt-sovits-rs
```

### Cursor / Generic HTTP MCP JSON

Add to `.cursor/mcp.json` or your agent's MCP config:

```json
{
  "mcpServers": {
    "gpt-sovits": {
      "type": "http",
      "url": "http://127.0.0.1:9880/mcp"
    }
  }
}
```

### Universal Agent Skill (`SKILL.md`)

For agents that load `SKILL.md` directories (Codex, Cursor, OpenClaw, Antigravity, Claude Code without marketplace), copy `plugin/skills/gpt-sovits-tts/` into your agent's skills directory (for example `~/.agents/skills/gpt-sovits-tts/` or `~/.claude/skills/gpt-sovits-tts/`).

---

## 3. Built-in MCP Tools (`POST /mcp`)

| Tool | Purpose | Key Inputs |
| --- | --- | --- |
| `check_service` | Inspect readiness (`ready`/`stopping`), queue/cache stats, and voices | *(none)* |
| `list_voices` | List configured voice IDs with model version and native sample rate | *(none)* |
| `warmup_voice` | Preload a voice's weights and reference features into the pipeline cache | optional `voice` |
| `synthesize_speech` | Synthesize `wav`, `mp3`, `opus`, or `pcm` audio | `text`, optional `voice`, `format`, `language`, `speed`, `fast`, `seed`, `inline_audio` |

Notes:
- **Temporary audio download (`GET /mcp/audio/<id>.<ext>`)**: `synthesize_speech` stores generated audio in a bounded in-memory cache (up to 16 clips / 32 MiB total) and returns `audio_path` alongside `duration_s`, `sample_rate`, and `bytes`. This keeps large base64 payloads out of LLM context while avoiding arbitrary server filesystem writes. Pass `inline_audio: true` only for audio-capable MCP clients (capped at 8 MiB).
- **Security**: `POST /mcp`, `DELETE /mcp`, and `GET /mcp/audio/<id>.<ext>` enforce `GPT_SOVITS_API_KEY` Bearer auth when configured. Non-loopback browser `Origin` headers on `/mcp` are rejected with `403 Forbidden` to prevent DNS rebinding.
- **Voice auto-selection**: omit `voice` when the server has exactly one configured voice profile.

For OpenAI-compatible clients, streaming queues, and pronunciation rules (`字[pinyin+tone]`), see the [Agent Voice Playbook](../agents/VOICE_API_PLAYBOOK.md).
