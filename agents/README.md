# Agent Documentation (`agents/`)

This directory holds **machine-oriented operational specifications** for AI agents.
Human-facing guides live separately in [`docs/`](../docs/README.md).

## Index

| File | Audience | Contents |
| --- | --- | --- |
| [`CONVENTIONS.md`](CONVENTIONS.md) | Coding & review agents | Verification commands, CI/doc-test traps, packaging constraints, engineering discipline, privacy boundaries |
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | Coding & debugging agents | Module ownership, numerical/runtime invariants, CUDA Graph reuse & fallback rules, cache keys, debug env vars |
| [`RELEASE_RUNBOOK.md`](RELEASE_RUNBOOK.md) | Release & QA agents | Candidate CPU image, Linux/macOS/Windows packages, local GPU benchmark, HTTP/ASR regression, rollback, publish steps |
| [`VOICE_API_PLAYBOOK.md`](VOICE_API_PLAYBOOK.md) | Runtime voice assistants (EN) | Service discovery, endpoint selection, Hermes setup, streaming playback queue, HTTP error contract, pronunciation/numbers |
| [`VOICE_API_PLAYBOOK.zh-CN.md`](VOICE_API_PLAYBOOK.zh-CN.md) | Runtime voice assistants (ZH) | Chinese mirror of the voice API integration playbook |

## Authoring Rule

- Put **invariants, checklists, CI traps, release gates, and machine contracts** in `agents/`.
- Put **narrative guides, conceptual architecture, and clean human examples** in `README*.md` and `docs/`.
- Avoid duplicating long prose across both trees; state each rule once in its canonical file and link to it.
