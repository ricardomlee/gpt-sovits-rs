# Publish a release

Use a clean checkout of the tested `master` commit with Git, Bash, Python 3, Rust and the [native build dependencies](../docs/DEVELOPMENT.md#prerequisites). Fetch tags before choosing a version. The release tag is the only input that sets the published version. Keep Cargo files, docs indexes and download examples unchanged when tagging.

| Choose | When |
| --- | --- |
| `patch` | Fixes and packaging or documentation corrections |
| `minor` | Compatible features, CLI flags, HTTP endpoints or runtime capabilities |
| `major` | Breaking changes to CLI, HTTP, voice profiles or model formats |

## 1. Verify and tag the tested commit

1. Sync the checkout. Check that `git status` is clean and `HEAD` equals `origin/master`.

   ```bash
   git fetch origin master --tags
   git status --short
   git rev-parse HEAD origin/master
   ```

2. Run the [verification matrix](CONVENTIONS.md#4-verification-matrix) and the applicable checks in section 2 below. Run the preview with `patch`, `minor`, `major` or an explicit `X.Y.Z` without the leading `v`.

   ```bash
   bash .github/prepare-release.sh minor
   git status --short
   ```

   The helper finds the highest stable tag reachable from `HEAD` and checks a temporary copy of that commit. The working tree stays clean. The **Preview release** workflow performs the same checks on `master` with read-only permissions.

3. Confirm the preview's commit and tag, then run its printed `git tag -a` and `git push` commands. This publishes only the annotated tag on the tested commit. No release commit or release PR is needed.

4. Watch [Release runs](https://github.com/ricardomlee/gpt-sovits-rs/actions/workflows/release.yml) through **Verify and publish release**. Check [the latest GitHub Release](https://github.com/ricardomlee/gpt-sovits-rs/releases/latest) for Linux, macOS, Windows CPU and Windows CUDA archives plus `SHA256SUMS`. Check the CPU and CUDA image digests against their respective `latest` and `latest-cuda` tags. If an infrastructure job fails, retry that job on the same tag.

The workflow stamps the Cargo manifests and lockfiles in disposable build directories before compiling binaries and building Docker images. GitHub generates release notes and links to guides at that tag. Preserve archived files under `docs/releases/` and keep project release numbers out of general documentation.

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

Capture flags any continuous interval of at least 3 seconds below −40 dBFS at the native output rate. Check the audio and the token budget even if ASR transcribes both sentences correctly.

Default tolerances (absolute CER/WER/MER delta, set **before** running via `--max-mean-increase` / `--max-case-increase`): `+0.05` overall equal-weight mean, `+0.20` per case. Listen to suspect clips manually for speaker similarity, digits, and polyphones.

### Isolated Upgrade & Rollback Check

Using a distinct container name, spare loopback port, and read-only mounts, exercise `last published -> candidate -> last published`, checking `/health`, `/status`, `/voices`, one WAV, and unchanged SHA-256 hashes of models/voices before and after.
