# Release Acceptance & Publishing Runbook

Execute every applicable gate before creating a version tag. Never overwrite a running personal deployment or commit private weights, embeddings, recordings, or regression outputs.
Pinned first-run defaults stay on the last verified published image until the new artifacts are live.

## 1. Gate Matrix

| Gate | Environment | Tool / Workflow | Required Before Tag |
| --- | --- | --- | --- |
| Candidate CI (fmt, clippy, rustdoc, tests, shellcheck, client) | GitHub Actions / local Linux | `.github/workflows/ci.yml` | Yes |
| Candidate CPU Docker image & demo verification | Linux x86_64 + Docker + FFmpeg | `examples/first-run/verify.sh` | Yes |
| Linux native tarball runtime check | Linux x86_64 + Docker | `examples/first-run/verify-archive.sh` | Yes (automated in `release.yml`, reproducible locally) |
| Windows x64 CPU & CUDA SM 8.9 packages | GitHub Actions `windows.yml` (+ optional self-hosted `sm89`) | Manual `workflow_dispatch` on default branch | Yes when Windows or inference code changes |
| Local GPU performance & CUDA LayerNorm boundary | Local NVIDIA CUDA host | `examples/gpu_benchmark`, `channels_first_layer_norm_cuda_matches_cpu_at_length_boundary` | Yes (record pending if no GPU available) |
| HTTP speech & ASR regression | Isolated HTTP server + Audire (`qwen3-asr`) | `examples/speech_regression`, `examples/verify-http-formats.sh` | Yes |
| Upgrade & rollback manifest audit | Isolated Compose project (spare loopback port) | `compose.{cpu,cuda}.yml` variant | Yes |

## 2. Candidate CPU Image

Use fresh output directories; set `DEMO_PORT` if `9881` is occupied. Never point `verify.sh` at a production `voices/` directory.

```bash
docker build -t gpt-sovits-rs:candidate .
export DEMO_EXPECTED_VERSION
DEMO_EXPECTED_VERSION=$(cargo metadata --no-deps --format-version 1 --locked | jq -r '.packages[] | select(.name == "gpt-sovits-rs") | .version')
DEMO_IMAGE=gpt-sovits-rs:candidate DEMO_PULL_POLICY=never \
  bash examples/first-run/verify.sh /tmp/tts-candidate-demo /tmp/tts-candidate-evidence
```

`verify.sh` downloads/verifies upstream models, converts with the candidate image, starts a unique Compose project, verifies `/health` and binary version, runs a real `/tts` request, checks WAV signal integrity, records image ID/headers/logs, and tears down only its own container/network on exit.

## 3. Linux & macOS Native Archives

On a version tag, `.github/workflows/release.yml` verifies the CPU digest (Compose checks, demo run, WAV/PCM/MP3/Opus decode, clean shutdown) before applying version and `latest` tags, and tests the Linux archive inside a clean Ubuntu 24.04 runtime container.

Reproduce the Linux archive check locally:

```bash
bash examples/first-run/verify-archive.sh \
  /path/to/linux-x86_64.tar.gz /tmp/tts-candidate-demo /tmp/tts-archive-check
```

macOS runners verify bundled `.dylib` paths, all three binaries (`gpt-sovits`, `gpt-sovits-convert`, `gpt-sovits-client`), and `prepare-models.sh`.

## 4. Windows x64 Packages (CPU & CUDA SM 8.9)

Pushing a version tag invokes **Windows packages** (`.github/workflows/windows.yml`) via `release.yml`. To validate before tagging:

1. Manually dispatch **Windows packages** from GitHub Actions on the target branch.
2. Hosted Windows x64 runners compile CPU and CUDA (`sm89`, CUDA Toolkit `12.5.1`) packages, unpack the CPU runtime ZIP, run `prepare-models.cmd`, execute `--doctor` and synthesis, and verify WAV integrity.
3. To validate real CUDA hardware execution, enable **Run synthesis on a self-hosted Windows SM 8.9 GPU** during dispatch. Prerequisites on the self-hosted `sm89`-labeled Windows x64 runner: NVIDIA driver, CUDA Toolkit `12.5.1`, PowerShell 7, `nsys`, and `sqlite3` on `PATH`. The job unpacks the GPU ZIP, prepares models, exercises system CUDA DLLs, and asserts GPU kernel launches via Nsight Systems.

## 5. Local GPU Benchmark & CUDA Boundary Check

Run in `release` mode on a quiet CUDA host using the same fixed models, voice, matching v2Pro SV, and corpus as the previous baseline:

```bash
cargo build --locked --release --features cuda --example gpu_benchmark
mkdir -p outputs/gpu-benchmark
target/release/examples/gpu_benchmark \
  --voice sun --voices-dir voices --models-dir models \
  --build-label 'release; cuda' \
  --output-dir "outputs/gpu-benchmark/$(date -u +%Y%m%dT%H%M%SZ)"
```

- Pass `--seeds 11,22,33,44,55` for deterministic A/B comparisons (remember seeded noise runs on host, so keep seeded and unseeded baselines separate).
- Retain `report.json`, `report.md`, `inference.log`, WAVs, and `asr.jsonl` locally outside Git. Sanitize before publishing any summary under `docs/benchmarks/`.
- Run the SoVITS channel-axis boundary test (190 / 192 / 194 frames, guarding against the 96-token LayerNorm regression):

```bash
cargo test --locked --release --features cuda --lib \
  channels_first_layer_norm_cuda_matches_cpu_at_length_boundary -- --ignored --nocapture
```

## 6. HTTP Speech & Format Regression

Run baseline and candidate sequentially in isolated containers on a spare loopback port (same hardware, models, voice, SV, corpus). For CUDA, test the image built from `Dockerfile.cuda` with matching `CUDA_COMPUTE_CAP`.

### Audio Formats Check (WAV, PCM, MP3, Ogg/Opus)

```bash
bash examples/verify-http-formats.sh http://127.0.0.1:19881 demo /tmp/speech-formats
```

### Capture & ASR Comparison

```bash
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

- When both servers support seeds, also run paired `--seeds 11,22,33` captures (tool asserts `x-tts-seed` header). Keep unseeded repeated captures for stochastic quality coverage.
- Evaluate both runs offline with Audire (schema v1) and a pinned Qwen3-ASR snapshot:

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

- Default tolerances (absolute CER/WER/MER delta, set **before** running via `--max-mean-increase` / `--max-case-increase`): `+0.05` overall equal-weight mean, `+0.20` per case.
- Missing or failed captures never pass. Manually listen to suspect clips for speaker similarity, naturalness, digits, and polyphones.

## 7. Upgrade & Rollback Audit

In an isolated deployment (distinct container name, spare loopback port, read-only model/voice mounts):

1. Exercise `last published -> candidate -> last published`.
2. At each step verify `/health`, `/status`, `/voices`, and one synthesized WAV.
3. Record image IDs and compare SHA-256 manifests of models, `voice.json`, reference WAV, and SV embedding before and after to confirm zero mutation.

## 8. Publish Checklist

1. Confirm candidate CI, GPU report, Windows package run, HTTP/ASR regression, and rollback audit are complete.
2. Bump versions in lockstep across `Cargo.toml`, `Cargo.lock`, `client/Cargo.toml`, `client/Cargo.lock`, `experiments/wasm-sovits/Cargo.lock`, and create `docs/releases/vX.Y.Z.md`.
   - Verify `cargo run --quiet --bin gpt-sovits -- --version` and `cargo run --quiet --manifest-path client/Cargo.toml -- --version`.
   - Use **absolute HTTPS links** in `docs/releases/vX.Y.Z.md`, pinning repo doc links to `blob/vX.Y.Z/...` (enforced by `tests/documentation.rs`).
3. Push tag `vX.Y.Z` and monitor all Linux, macOS, Windows, and Docker CPU/CUDA jobs in `release.yml`.
4. After publication, open every link on the live GitHub Release page to verify it resolves.
5. In a follow-up PR, update pinned first-run defaults (`examples/first-run/prepare.sh`, `examples/first-run/compose.yml`, `tests/first_run.rs`), `docs/FIRST_RUN.zh-CN.md`, `docs/DEPLOYMENT.md`, and verified native archive sizes in `README.md` and `README.zh-CN.md`.
6. Upgrade any personal deployment last, keeping the previous image tag ready for rollback.
