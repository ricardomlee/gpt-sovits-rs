# Development & Build Guide

This guide covers building `gpt-sovits-rs` from source, understanding the repository layout, and running local tests.

> [!NOTE]
> Working as an AI coding agent or preparing a release? See [`AGENTS.md`](../AGENTS.md), [`agents/CONVENTIONS.md`](../agents/CONVENTIONS.md), and [`agents/RELEASE_RUNBOOK.md`](../agents/RELEASE_RUNBOOK.md) for the complete verification matrix and CI/packaging contracts.

The repository centers on a single Rust crate (`gpt-sovits-rs`, edition `2024`) providing the inference library, `gpt-sovits` CLI/HTTP server, and `gpt-sovits-convert` weight converter, plus a portable Agent Skill under `skills/`.

---

## Build From Source

Ordinary source builds report a development version. The [release workflow](../.github/workflows/release.yml) sets the package version from the Git tag in each temporary build directory. To reproduce a tagged build locally, use a disposable copy of that tag, run `python3 .github/release-version.py --stamp "$tag"` there with `tag` set to the full tag name, then follow the build commands below. Keep those generated changes out of Git.

### Prerequisites
- Stable Rust & Cargo (Edition 2024), C/C++ toolchain, `pkg-config`, and `libsoxr` headers.
- For `--features http-api`: `cmake` and `libmp3lame` (`libopus` is compiled from bundled sources).
- For `--features cuda`: NVIDIA driver, CUDA Toolkit (`nvcc`), and `CUDA_COMPUTE_CAP` (set `80` for a forward-compatible PTX build with native BF16 BERT kernels covering Ampere through Blackwell via driver JIT, or match your exact GPU CC; Turing `sm_75` builds require `CUDA_COMPUTE_CAP=75` and `GPT_SOVITS_BERT_F32=1` at runtime).
- For `--features metal`: Apple Silicon Mac. The feature is unused on other platforms.

### Linux (Debian / Ubuntu)

```bash
sudo apt-get install -y build-essential pkg-config libsoxr-dev libmp3lame-dev cmake
cargo build --locked --release --features http-api
target/release/gpt-sovits --version
target/release/gpt-sovits-convert --version
```

**Linux x86_64 release-style static MKL build** (requires `curl` and `jq`):

```bash
export XDG_DATA_HOME="$(mktemp -d)"
bash .github/prepare-mkl.sh
cargo build --locked --release --features http-api,mkl
```

**Linux / WSL2 CUDA build** (`80` builds a forward-compatible PTX binary with BF16 BERT for RTX 30–50 / A100–H100; you may also pass your exact GPU CC such as `89`, or `75` with `GPT_SOVITS_BERT_F32=1` on Turing):

```bash
CUDA_COMPUTE_CAP=80 cargo build --locked --release --features cuda,http-api
```

### macOS

```bash
brew install libsoxr lame pkg-config cmake
export LAME_LIB_DIR="$(brew --prefix lame)/lib"
cargo build --locked --release --features http-api
```

Apple Silicon can enable Candle Metal with `--features metal`. `--device auto` then prefers MPS, and `--device mps` requires that feature:

```bash
cargo build --locked --release --features http-api,metal
target/release/gpt-sovits --doctor --device mps
```

The first Metal process compiles kernels and uploads weights, so a one-shot CLI run can be slower than CPU. Later synthesis on a warm device is the useful comparison. Pass `--device cpu` to stay on CPU. Published Apple Silicon archives are built with `metal`. Linux ARM64 builds natively without `--features mkl`.

### Fast CUDA Iteration (`dev-gpu`)

Use the `dev-gpu` profile during development to cut link times (never compare `dev-gpu` timings against `release`):

```bash
cargo build --locked --profile dev-gpu --features cuda,http-api
cargo run --locked --profile dev-gpu --features cuda --bin gpt-sovits -- \
  --voice demo --text '你好，这是一次测试。' --output /tmp/demo.wav
```

---

## Code Map

| Location | Responsibility |
| --- | --- |
| `src/cli.rs`, `src/config/`, `src/doctor.rs` | CLI parsing, configuration, and setup preflight diagnostics |
| `src/bin/gpt-sovits-convert.rs`, `src/bin/converter/` | Pure-Rust checkpoint/SV converter, `prepare-demo`, and `prepare-voice` |
| `src/voice.rs`, `src/model_paths.rs` | `voice.json` loading, per-voice model bindings, and path discovery |
| `src/text_frontend/` | Inline pinyin overrides, language detection, numeric normalization, Mandarin polyphone lexicon (`polyphone.rs`), G2P, tone sandhi |
| `src/inference/` | `Pipeline` orchestration, speaker feature cache, STFT extraction, sentence splitting & concatenation |
| `src/models/` | GPT, BERT, HuBERT, SoVITS (`enc_p`, `flow`, `ref_enc`, `decoder`), KV cache, and persistent CUDA Graph |
| `src/server.rs`, `src/server/` | Axum routes, request validation, LRU pipeline registry, serialized inference slot, WAV/MP3/Opus encoding |
| `src/audio_checks.rs`, `tests/` | Signal checks, model-free integration tests, and documentation lint tests |
| `skills/` | Portable Agent Skill (`SKILL.md`) for shell-capable coding agents |
| `examples/gpu_benchmark/`, `examples/speech_regression/` | Local GPU benchmark runner and offline HTTP/ASR regression suite |
| `experiments/wasm-sovits/`, `site/` | WebAssembly browser engine and GitHub Pages showcase (`tts.ricli.tech`) |

For a conceptual walkthrough of how these pieces fit together, read [Architecture Walkthrough](ARCHITECTURE.md).

### GPT Core

`GPTModel` exposes its stable public surface in `src/models/gpt.rs` while keeping numerical concerns modular under `src/models/gpt/`:

| Module | Role |
| --- | --- |
| `weights.rs` | Safetensors loading and precomputed scaled sinusoidal positions |
| `conditioning.rs` | Token embeddings, BERT alignment, hybrid prefill masks, KV capacity checks |
| `sampling.rs` | `DecoderSampler` (top-k/top-p/temperature, EOS guard, deterministic RNG order) |
| `decode.rs` | Reference-conditioned `plain`, dynamic `kv`, and static KV loops |
| `cuda_graph.rs`, `cuda_graph/workspace.rs` | Persistent CUDA Graph capture/replay, bounded LRU bucket cache, eager-KV verification fallback |
| `contracts.rs` | Tiny 1-layer CPU contract tests covering tokens, masks, offsets, sampling, and error boundaries |
| `legacy.rs` | Historical unconditioned generator (kept for backwards compatibility; logs a warning) |
| `debug.rs` | Public numerical inspection helpers |

---

## Local Checks

Run the full model-free check suite (format, rustdoc, clippy, root tests, shell & Compose checks) with one command:

```bash
bash .github/check.sh
```

Add `--rust-only` to skip shell/Compose checks, or `--pages` to also build the Wasm lab and run `site/check.cjs`.

Or run individual checks directly:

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

Targeted numerical unit tests:

```bash
cargo test --locked --features http-api --lib models::gpt
cargo test --locked --features http-api --lib models::sovits_
```

---

## Real-Model, GPU & Docker Checks (Opt-In)

On a CUDA host, check the 2× upsampler, DiT attention, projections and position convolutions, HiFi-GAN residual convolutions and BigVGAN filters against their reference operations. The `cuda` feature builds `src/models/flow_cuda.cu` with the same `nvcc` and `CUDA_COMPUTE_CAP` used by Candle.

```bash
cargo test --locked --release --features cuda --lib nearest_upsample -- --include-ignored
cargo test --locked --release --features cuda --lib flow_matching -- --include-ignored
cargo test --locked --release --features cuda --lib cuda_hifigan -- --include-ignored
cargo test --locked --release --features cuda --lib filtered_snake -- --include-ignored
```

**Real-model smoke test** (honors the selected voice's model pair, SV, and splitting):

```bash
GPT_SOVITS_RUN_MODEL_SMOKE=1 \
GPT_SOVITS_MODELS_DIR=models \
GPT_SOVITS_VOICES_DIR=voices \
GPT_SOVITS_SMOKE_VOICE=demo \
GPT_SOVITS_SMOKE_DEVICE=cuda \
cargo test --locked --release --features cuda --test model_smoke -- --nocapture
```

On Apple Silicon with a Metal build, use `--features metal` and `GPT_SOVITS_SMOKE_DEVICE=mps`.

Set `GPT_SOVITS_SMOKE_SEED=42` for a seeded replay check that switches to fast sampling and back on one pipeline. The test checks duration and sample rate in both modes and identical v2 samples. On flow models it repeats fast synthesis with a warm speaker cache and again after clearing the cache. Both replays must match the first fast result.

**Quality smoke (saves WAVs + signal report):**

```bash
cargo run --locked --release --features cuda --example quality_smoke -- \
  --voice demo --output-dir quality_outputs/demo
```

**HTTP audio formats check (WAV, PCM, MP3, Ogg/Opus; requires `ffmpeg` and `jq`):**

```bash
bash examples/verify-http-formats.sh http://127.0.0.1:9880 demo /tmp/speech-formats
```

**Docker Compose & image smoke:**

```bash
docker compose --env-file .env.example -f compose.cpu.yml config --quiet
docker compose --env-file .env.example -f compose.cuda.yml config --quiet
docker build -t gpt-sovits-rs:dev .
GPT_SOVITS_SMOKE_IMAGE=gpt-sovits-rs:dev \
  cargo test --locked --features http-api --test deployment_smoke -- --ignored --nocapture
```

For GPU performance benchmarking see [Performance Guide](PERFORMANCE.md). For full release verification and tagging steps, follow [`agents/RELEASE_RUNBOOK.md`](../agents/RELEASE_RUNBOOK.md).
