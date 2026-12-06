# Release Acceptance & Publishing Runbook

Releasing is designed to be **one PR + one tag** with **no post-release follow-up PR**.
`.github/workflows/release.yml` automatically builds all platforms, runs end-to-end Docker CPU, HTTP codec (WAV/PCM/MP3/Opus), and Linux archive verification, and only publishes `vX.Y.Z` + `latest` tags after verification succeeds.

Never commit private weights, embeddings, reference recordings, or local regression audio.

## SemVer Policy

Choose the bump level strictly by user-visible scope (and batch related features into a cohesive minor release instead of tagging after every PR):

| Level | Pattern | When to Use |
| --- | --- | --- |
| `patch` | `x.y.Z` | Bug fixes, crash/security hotfixes, doc/CI/packaging fixes with no new features or CLI/HTTP surface |
| `minor` | `x.Y.0` | Backwards-compatible features, new CLI flags/subcommands, new HTTP endpoints/fields, or new hardware/runtime capabilities |
| `major` | `X.0.0` | Breaking CLI, HTTP, `voice.json`, or model-format changes |

Always use the uniform annotated tag format `git tag -a vX.Y.Z -m "gpt-sovits-rs vX.Y.Z"`.

## 1. Standard Release Flow (2 Steps)

### Step A — Prepare the release PR (CLI or GitHub Web UI)

Run locally (pass `patch`, `minor`, `major`, or explicit `X.Y.Z`):

```bash
git checkout -b release/vX.Y.Z master
bash .github/prepare-release.sh minor   # or patch / major / X.Y.Z
```

Or trigger **Prepare release PR** (`.github/workflows/prepare-release.yml`) from GitHub Actions with input `patch`, `minor`, `major`, or `X.Y.Z` to open the draft PR automatically without a local shell.

The helper automatically:
- Bumps `Cargo.toml`, `Cargo.lock`, `client/Cargo.toml`, `client/Cargo.lock`, and `experiments/wasm-sovits/Cargo.lock` to `X.Y.Z`.
- Scaffolds `docs/releases/vX.Y.Z.md` from commits since the last tag (using absolute HTTPS links pinned to `blob/vX.Y.Z/...`) and adds it to `docs/README.md`.
- Runs `release.yml`-equivalent `cargo metadata --locked` preflight, `tests/documentation.rs`, and the `--locked` Wasm check.

Edit `docs/releases/vX.Y.Z.md` into concise user-facing highlights, commit, open a PR, and merge after CI passes.

### Step B — Tag and publish

```bash
git checkout master && git pull --ff-only
git tag -a vX.Y.Z -m "gpt-sovits-rs vX.Y.Z"
git push origin vX.Y.Z
```

Monitor `.github/workflows/release.yml` until Linux, macOS, Windows (CPU + unified CUDA), Docker CPU + unified CUDA (`latest-cuda` plus legacy `latest-cuda-sm*` aliases), `SHA256SUMS`, and the GitHub Release are published.
Because `examples/first-run/` and user docs reference `latest` / `releases/latest`, **no post-release version-bump PR is required**.

---

## 2. When to Run Deeper Pre-Tag Checks

Run these additional checks **only when the release changes the corresponding subsystem**:

| Change Scope | Additional Pre-Tag Check |
| --- | --- |
| Docs, CLI ergonomics, minor fixes | Standard CI + `release.yml` automated verification is sufficient |
| Windows packaging, launchers, or `docs/WINDOWS.md` | Manually dispatch **Windows packages** (`.github/workflows/windows.yml`) on `master` before tagging (optionally tick **Run synthesis on a self-hosted Windows NVIDIA GPU** if the self-hosted runner is online) |
| CUDA kernels, GPT decode, SoVITS math, or text frontend | Run local GPU benchmark, CUDA LayerNorm boundary test, and HTTP/ASR speech regression below |
| Dockerfiles, Compose templates, or server lifecycle | Optionally reproduce candidate image check locally via `examples/first-run/verify.sh` and an isolated rollback test |

---

## 3. Optional Deep Verification Commands

### Candidate CPU Image & Linux Archive (automated in `release.yml`, locally reproducible)

```bash
docker build -t gpt-sovits-rs:candidate .
export DEMO_EXPECTED_VERSION
DEMO_EXPECTED_VERSION=$(cargo metadata --no-deps --format-version 1 --locked | jq -r '.packages[] | select(.name == "gpt-sovits-rs") | .version')
DEMO_IMAGE=gpt-sovits-rs:candidate DEMO_PULL_POLICY=never \
  bash examples/first-run/verify.sh /tmp/tts-candidate-demo /tmp/tts-candidate-evidence
```

Reproduce the clean-container Linux tarball check:

```bash
bash examples/first-run/verify-archive.sh \
  /path/to/linux-x86_64.tar.gz /tmp/tts-candidate-demo /tmp/tts-archive-check
```

### Local GPU Benchmark & CUDA LayerNorm Boundary

Run in `release` mode on a quiet CUDA host with fixed models, voice, matching v2Pro SV, and corpus:

```bash
cargo build --locked --release --features cuda --example gpu_benchmark
mkdir -p outputs/gpu-benchmark
target/release/examples/gpu_benchmark \
  --voice sun --voices-dir voices --models-dir models \
  --build-label 'release; cuda' \
  --output-dir "outputs/gpu-benchmark/$(date -u +%Y%m%dT%H%M%SZ)"

cargo test --locked --release --features cuda --lib \
  channels_first_layer_norm_cuda_matches_cpu_at_length_boundary -- --ignored --nocapture
```

Pass `--seeds 11,22,33,44,55` for deterministic A/B comparisons (keep seeded and unseeded baselines separate). Sanitize any summary before committing under `docs/benchmarks/`.

### HTTP Format & Speech / ASR Regression

Run baseline and candidate sequentially on a spare loopback port with identical read-only mounts:

```bash
bash examples/verify-http-formats.sh http://127.0.0.1:19881 demo /tmp/speech-formats

cargo build --locked --example speech_regression
target/debug/examples/speech_regression capture \
  --url http://127.0.0.1:19881 --voice sun \
  --label 'published baseline; version ...; image sha256:...' \
  --output-dir /tmp/tts-baseline --repeats 3
# Swap isolated service to candidate, then:
target/debug/examples/speech_regression capture \
  --url http://127.0.0.1:19881 --voice sun \
  --label 'candidate commit ...; image sha256:...' \
  --output-dir /tmp/tts-candidate --repeats 3
```

Evaluate both runs offline with Audire (schema v1) and a pinned Qwen3-ASR snapshot:

```bash
audire evaluate /tmp/tts-baseline/asr.jsonl --backend qwen3-asr \
  --model-dir /path/to/pinned-asr-model --device cpu --max-new-tokens 256 --json \
  > /tmp/tts-baseline/asr.json
audire evaluate /tmp/tts-candidate/asr.jsonl --backend qwen3-asr \
  --model-dir /path/to/pinned-asr-model --device cpu --max-new-tokens 256 --json \
  > /tmp/tts-candidate/asr.json
target/debug/examples/speech_regression compare \
  --baseline /tmp/tts-baseline --candidate /tmp/tts-candidate \
  --output /tmp/tts-comparison.json
```

Default tolerances (absolute CER/WER/MER delta, set **before** running via `--max-mean-increase` / `--max-case-increase`): `+0.05` overall equal-weight mean, `+0.20` per case. Listen to suspect clips manually for speaker similarity, digits, and polyphones.

### Isolated Upgrade & Rollback Check

Using a distinct container name, spare loopback port, and read-only mounts, exercise `last published -> candidate -> last published`, checking `/health`, `/status`, `/voices`, one WAV, and unchanged SHA-256 hashes of models/voices before and after.
