# Coding Agent Conventions & Verification Matrix

Use this specification before editing code, documentation, workflows, or GitHub Pages assets in `gpt-sovits-rs`.

## 1. Repository Facts

- **Workspace layout**: Root crate `gpt-sovits-rs` (Rust edition `2024`, binaries `gpt-sovits` and `gpt-sovits-convert`) + standalone HTTP client crate under `client/` (`gpt-sovits-client`, independent `Cargo.lock` with zero ML/libsoxr/CUDA dependencies) + standalone experiments under `experiments/wasm-sovits/` and `experiments/cuda-oxide/`.
- **Cargo features (root)**: `default = []`, `cuda`, `http-api`, `mkl`.
- **Profiles**: `release` (shipping), `release-fast` (no LTO), `dev-gpu` (fast CUDA iteration; never cite `dev-gpu` numbers as release performance).
- **Candle coupling**: Public Rust API exposes Candle `Tensor`/`Device` types; callers must match the Candle minor version in `Cargo.toml`.

## 2. Hard CI, Packaging & Test Contracts

Do not break these couplings silently:

| Contract | Checked By | Rule |
| --- | --- | --- |
| `docs/API.md` headings & flags | `tests/documentation.rs`, `src/lib.rs` | Must contain literal `## CLI\n` before `## Rust API\n`, at least 10 `--flag` code spans between them that match `gpt-sovits --help`, and compilable `rust,no_run` doctests. |
| Release-note working-tree links | `tests/documentation.rs`, `.github/workflows/release.yml` | `docs/releases/v<CARGO_PKG_VERSION>.md` must use absolute HTTPS links; any `blob/v<ver>/<path>` link must resolve to an existing file in the working tree (`docs/WINDOWS.md`, `docs/MODELS.md`, `docs/DEVELOPMENT.md` for `1.3.5`). |
| Markdown validation | `tests/documentation.rs` | Checks local links, `json`/`jsonl` parseability, and `bash`/`sh` syntax (`bash -n`) across root docs, `docs/`, `agents/`, and subproject READMEs. |
| `THIRD_PARTY.md` at repo root | `Dockerfile`, `Dockerfile.cuda`, `.github/workflows/release.yml`, `.github/windows/package.ps1` | Bundled verbatim into Docker images, Linux/macOS tarballs, and Windows ZIPs. Keep at repo root. |
| `docs/WINDOWS.md` end-user scope | `.github/windows/package.ps1` | Copied verbatim into Windows ZIPs as `README-Windows.md`. Keep it strictly user-facing (no maintainer CI instructions). |
| GitHub Pages allowlist & zero-CDN | `site/build.sh`, `site/check.cjs`, `.github/workflows/pages.yml` | Explicit file allowlist only (never copy repo root, `models/`, or `voices/`). **Zero external network requests** at runtime. First `<audio>` player must remain visible above the fold on both `1440x1000` and `320x740`. |
| Shell & Compose linting | `.github/workflows/ci.yml` | `shellcheck` on `examples/first-run/*.sh`, `examples/trained-voice/prepare.sh`, `tests/trained_voice_prepare.sh`, `examples/verify-http-formats.sh`, `site/build.sh`; `docker compose --env-file .env.example -f compose.{cpu,cuda}.yml config --quiet`. |

## 3. Engineering Discipline

- **Interface stability**: Keep public Rust signatures, CLI flags, HTTP endpoints, and voice-profile fields backwards-compatible unless an intentional breaking change is planned.
- **Single source of truth for defaults**: Keep CLI/HTTP/Pipeline defaults centralized; reject invalid parameter ranges (`400` / error) rather than silently clamping.
- **Same-PR documentation sync**: Update `docs/` and `agents/` in the same PR when adding or changing CLI options, HTTP fields, defaults, env vars, or model formats.
- **Diagrams**: Use Mermaid code blocks (`mermaid`) for technical diagrams in Markdown so diffs remain reviewable alongside code.
- **History immutability**: Never rewrite published `docs/releases/v*.md` or past benchmark reports to match later commits; tie measurements to their recorded commit and version.
- **Privacy boundary**: Never commit `.env`, model weights, voice profiles, private recordings, debug intermediates, or local ASR outputs. Only explicitly reviewed public audio under `examples/samples/` belongs in Git.

## 4. Verification Matrix

### Standard Rust & Docs Checks (Model-Free, Required on Every Code/Doc PR)

```bash
cargo fmt --all -- --check
RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps --lib --features http-api
cargo clippy --locked --all-targets --features http-api -- -D warnings
cargo test --locked
cargo test --locked --features http-api
cargo test --locked --example speech_regression
cargo test --locked --example gpu_benchmark
cargo check --locked --bin gpt-sovits-convert
```

### Standalone HTTP Client (`client/`)

Run whenever `client/` or HTTP wire formats change:

```bash
cargo fmt --manifest-path client/Cargo.toml -- --check
cargo clippy --locked --manifest-path client/Cargo.toml --all-targets -- -D warnings
cargo test --locked --manifest-path client/Cargo.toml
```

### Shell Scripts & Compose Templates

```bash
shellcheck examples/first-run/*.sh examples/trained-voice/prepare.sh \
  tests/trained_voice_prepare.sh examples/verify-http-formats.sh site/build.sh
bash tests/trained_voice_prepare.sh
docker compose --env-file .env.example -f compose.cpu.yml config --quiet
docker compose --env-file .env.example -f compose.cuda.yml config --quiet
```

### Targeted Model / Numerical Unit Tests

```bash
cargo test --locked --features http-api --lib models::gpt
cargo test --locked --features http-api --lib models::sovits_
```

### GitHub Pages (`site/` or `experiments/wasm-sovits/`)

Requires `wasm-bindgen` `0.2.130`, `wasm32-unknown-unknown`, Node 22+, Chrome/Chromium, and `playwright-core`:

```bash
bash site/build.sh /tmp/gpt-sovits-site
NODE_PATH=/tmp/pages-test/node_modules node site/check.cjs /tmp/gpt-sovits-site
```

### Opt-In GPU & Real-Model Checks (CUDA Host with Local Models)

```bash
cargo test --locked --release --features cuda --lib nearest_upsample -- --include-ignored
cargo test --locked --release --features cuda --lib \
  channels_first_layer_norm_cuda_matches_cpu_at_length_boundary -- --ignored --nocapture

GPT_SOVITS_RUN_MODEL_SMOKE=1 \
GPT_SOVITS_MODELS_DIR=models \
GPT_SOVITS_VOICES_DIR=voices \
GPT_SOVITS_SMOKE_VOICE=demo \
GPT_SOVITS_SMOKE_DEVICE=cuda \
cargo test --locked --release --features cuda --test model_smoke -- --nocapture
```

For full pre-tag verification (candidate Docker image, Windows packages, GPU benchmark, HTTP/ASR regression, rollback), follow [`RELEASE_RUNBOOK.md`](RELEASE_RUNBOOK.md).
