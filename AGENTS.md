# Agent Entry Point

All agent-facing documentation lives in [`agents/`](agents/README.md).
Human-facing user and contributor documentation lives in [`README.md`](README.md), [`README.zh-CN.md`](README.zh-CN.md), and [`docs/`](docs/README.md).

**Keep the smallest complete change.** Decide how to verify the requested outcome first. If the existing code already delivers it, demonstrate that and stop. Otherwise reuse existing code, skip unrelated cleanup and speculative options, and keep the tests that protect the behavior. For performance work, [justify each added inference path](agents/CONVENTIONS.md#inference-optimizations).

## Start Here by Role

| Role | Read First |
| --- | --- |
| Coding / modifying this repo | [`agents/CONVENTIONS.md`](agents/CONVENTIONS.md) → [`agents/ARCHITECTURE.md`](agents/ARCHITECTURE.md) |
| Preparing or verifying a release | [`agents/RELEASE_RUNBOOK.md`](agents/RELEASE_RUNBOOK.md) |
| Calling a running TTS service (Hermes, MCP, scripts) | [`agents/VOICE_API_PLAYBOOK.md`](agents/VOICE_API_PLAYBOOK.md) · [简体中文](agents/VOICE_API_PLAYBOOK.zh-CN.md) |

## Non-Negotiable Guardrails

1. **Privacy & repository cleanliness.** Never commit models, weights (`*.safetensors`, `*.ckpt`, `*.pth`, `*.pt`), voice profiles, private recordings, generated regression audio, `.env`, or debug dumps.
2. **Pinned packaging & doc-test contracts.** Keep `THIRD_PARTY.md` at repo root; keep `docs/API.md` (with `## CLI` before `## Rust API`), `docs/WINDOWS.md` (shipped verbatim in Windows ZIPs), `docs/MODELS.md`, `docs/DEVELOPMENT.md`, and `docs/releases/v<version>.md` intact and valid.
3. **Sync behavior and docs in the same PR.** Any change to CLI flags, HTTP fields, defaults, model formats, or Pages allowlists must update both `docs/` and `agents/` (plus `tests/documentation.rs` / `site/check.cjs` when applicable).
4. **Precision invariant.** GPT and SoVITS inference remain **F32**. Do not re-introduce FP16/BF16 inference paths without meeting the gates recorded in [`docs/experiments/mixed-precision.md`](docs/experiments/mixed-precision.md).
5. **Run the verification matrix before reporting done.** See [`agents/CONVENTIONS.md#4-verification-matrix`](agents/CONVENTIONS.md#4-verification-matrix).
