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
| `docs/API.md` headings & bi-directional CLI sync | `tests/documentation.rs`, `src/lib.rs` | Must contain literal `## CLI\n` before `## Rust API\n`, document every `--flag` exposed by `gpt-sovits --help` (bi-directional exact match), and keep `rust,no_run` doctests compiling. |
| Tagged builds and release notes | `tests/documentation.rs`, `tests/release.sh`, `.github/workflows/release.yml` | Keep the development version in the root and client manifests and their lockfiles, including the root entry in the Wasm lockfile. The workflow takes the version from the pushed tag in disposable checkouts. Preserve archived release notes. Link general guides to GitHub Releases and keep project version numbers out of them. |
| Markdown links, `#anchors` & privacy guard | `tests/documentation.rs` | Checks local file paths, `#heading` / HTML anchors, `json`/`jsonl` parseability, `bash`/`sh` syntax, and asserts `git ls-files` contains no `.env`, model weights, or unauthorized audio files. |
| `THIRD_PARTY.md` at repo root | `tests/documentation.rs`, `Dockerfile*`, `release.yml`, `package.ps1` | Bundled verbatim into Docker images, Linux/macOS tarballs, and Windows ZIPs. Keep at repo root. |
| `docs/WINDOWS.md` end-user scope | `tests/documentation.rs`, `.github/windows/package.ps1` | Copied verbatim into Windows ZIPs as `README-Windows.md`. Keep it strictly user-facing (no maintainer CI sections). |
| GitHub Pages allowlist & zero-CDN | `site/manifest.json`, `site/build.sh`, `site/check.cjs`, `pages.yml` | Single explicit allowlist in `site/manifest.json` shared by build and check (plus `site/serve.cjs` MIME check). **Zero external network requests** at runtime. First `<audio>` player visible above the fold on `1440x1000`, `390x844`, and `320x740`. |
| Shell & Compose linting | `.github/workflows/ci.yml`, `.github/check.sh` | `shellcheck` on all repo shell scripts; `docker compose --env-file .env.example -f compose.{cpu,cuda}.yml config --quiet`. |

## 3. Engineering Discipline

- **Interface stability**: Keep public Rust signatures, CLI flags, HTTP endpoints, and voice-profile fields backwards-compatible unless an intentional breaking change is planned.
- **Single source of truth for defaults**: Keep CLI/HTTP/Pipeline defaults centralized; reject invalid parameter ranges (`400` / error) rather than silently clamping.
- **Same-PR documentation sync**: Update `docs/` and `agents/` in the same PR when adding or changing CLI options, HTTP fields, defaults, env vars, or model formats.
- **Diagrams**: Use Mermaid code blocks (`mermaid`) for technical diagrams in Markdown so diffs remain reviewable alongside code.
- **History immutability**: Never rewrite published `docs/releases/v*.md` or past benchmark reports to match later commits; tie measurements to their recorded commit and version.
- **Privacy boundary**: Never commit `.env`, model weights, voice profiles, private recordings, debug intermediates, or local ASR outputs. Only explicitly reviewed public audio under `examples/samples/` belongs in Git.

### Inference optimizations

1. **Measure first.** Pick the target workload and metric, such as time to first playable audio, end-to-end latency or peak VRAM. Record a [release baseline](../docs/PERFORMANCE.md) with real weights and locate the bottleneck.
2. **Try the simple fix first.** Remove repeated work or reuse Candle operations before writing a custom kernel. Measure independent changes separately. Check that benchmark tensor shapes and feature flags exercise the same branch as real requests.
3. **Compare like for like.** Repeat both versions on the same hardware with matching build features, thread counts, model, voice, corpus, seeds and warmup. If other jobs share the machine, move timings to a quiet instance. Run one service at a time and check CPU load, GPU processes and idle VRAM between runs. Report before and after values per tested backend, generated audio duration and [speech regression results](RELEASE_RUNBOOK.md#http-format--speech--asr-regression). Label microbenchmarks separately.
4. **Decide what stays.** Explain what each extra path buys over the simpler implementation and what it costs to maintain. If the gain falls within run-to-run variation, keep the simpler version. If only synthetic data is available, report the gap and [keep the optimization experimental](../docs/experiments/cuda-oxide.md#接入判断).

## 4. Verification Matrix

### One-Command Full Local Check (Matches CI)

```bash
bash .github/check.sh            # Rust + client + shell + Compose checks
bash .github/check.sh --pages    # Same + Wasm build + Playwright Pages check
```

Individual commands (when targeting a single area):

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
  tests/trained_voice_prepare.sh tests/release.sh examples/verify-http-formats.sh \
  site/build.sh .github/prepare-release.sh
bash tests/trained_voice_prepare.sh
bash tests/release.sh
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
