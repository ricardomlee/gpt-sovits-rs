# GPT-SoVITS-RS

**English** | [简体中文](README.zh-CN.md) | [Live Showcase (`tts.ricli.tech`)](https://tts.ricli.tech/en/)

<p align="center">
  <a href="https://tts.ricli.tech/en/">
    <img src="assets/gpt-sovits-rs-hero.webp" alt="GPT-SoVITS-RS — Pure Rust Neural Voice Synthesis Engine" width="880">
  </a>
</p>

**Local voice cloning and text-to-speech in pure Rust.**
Give GPT-SoVITS-RS a 3–10 second recording and its transcript, and it speaks new English, Mandarin, or mixed text in that voice — built on [Candle](https://github.com/huggingface/candle) with **no Python runtime** for conversion or inference.

- **Fast on GPU, portable on CPU**: Persistent CUDA Graph decoding (~88 ms median for short utterances on RTX 4060 Ti), static MKL on Linux CPU, native macOS & Windows packages, and an experimental WebAssembly browser engine.
- **Drop-in HTTP speech API**: `POST /tts`, chunked WAV streaming (`/tts/stream`), batch NDJSON (`/tts/batch`), and an OpenAI-compatible `/v1/audio/speech` endpoint (WAV, PCM, MP3, Ogg/Opus).
- **Zero-Python weight converter** supports the v2 family and [v3, v4, v5 Turbo and v5 Dev](docs/MODELS.md#准备-v3-到-v5-模型), including upstream LoRA merging.

---

## Hear It First

[Compare five models on one line](https://tts.ricli.tech/en/#compare) · [RTX 4060 Ti timings and quality checks](docs/benchmarks/2026-12-24-models.md)

For a fast first response, start with v2ProPlus. To try 48 kHz, start with v5 Turbo. [Prepare either model](docs/MODELS.md#一键准备指定模型) with `gpt-sovits-convert prepare-demo --model v5turbo --output-dir demo-v5turbo`. The command still defaults to v2.

For lower latency, add `--fast` to a synthesis command or send `"fast": true` over HTTP. This [reduces sampling steps on v3, v4 and v5 Dev](docs/benchmarks/2026-12-25-dit.md) or [reuses reference attention on v5 Turbo](docs/benchmarks/2026-12-25-turbo-reference.md). Timbre can change. Omit the flag for standard quality.

Unedited 32 kHz mono CPU renders — [play in your browser](https://tts.ricli.tech/en/#samples) or inspect [sample provenance & parameters](examples/samples/README.md):

| Voice | Spoken Text | Audio |
| --- | --- | --- |
| Public English Demo (`v2`) | *The rain has stopped. We can walk home by the river.* | [Play WAV](examples/samples/local-assistant-en.wav) |
| Sun (`v2Pro + SV`) | 面包刚出炉，坐下来一起吃早餐吧。 | [Play WAV](examples/samples/sun-greeting.wav) |
| Sun (`v2Pro + SV`) | 雨停了，河边的路灯亮了。我们慢慢走回家吧。 | [Play WAV](examples/samples/sun-zh.wav) |

---

## Inference Runtime Comparison (vs Upstream Python `api_v2.py`)

<p align="center">
  <a href="docs/benchmarks/2026-12-13-pr96-low-vram-l4.md">
    <img src="assets/benchmark-l4-pr96-en.webp" alt="GPT-SoVITS-RS (PR #96) vs Upstream Python api_v2.py on NVIDIA L4" width="880">
  </a>
</p>

Measured on the same **NVIDIA L4 (24 GiB, Ada Lovelace `sm_89`)** with identical SHA-256-verified GPT-SoVITS v2 weights and the same 4.98 s Mandarin reference clip (`gpt-sovits-rs` PR #96 `d0ba833`, `sm_80` PTX, **F32** GPT persistent CUDA Graph & SoVITS + CUDA BF16 BERT + CPU HuBERT/SV vs upstream Python `api_v2.py` commit `6d51ffc`, PyTorch `2.14.1+cu130`, **`is_half=True` FP16**, `torch.compile=False`; full breakdown, VRAM attribution, and waveform audit in [2026-12-13 L4 comparison report](docs/benchmarks/2026-12-13-pr96-low-vram-l4.md)):

| Metric | Upstream Python `api_v2.py` (FP16) | `gpt-sovits-rs` (Pure Rust) |
| --- | ---: | ---: |
| **Runtime requirement** | Python + PyTorch + CUDA | **Zero Python** (conversion & inference) |
| **Release package / image** | **9.3 GiB `venv`** (`10.5 GiB` w/ text assets, excl. weights) | **9–15 MiB native archive** (`220 MB` CPU / `1.36 GB` CUDA Docker) |
| **Cold start to first WAV** *(warm page cache)* | `20.77 s` (`11.21 s` to ready) | **`3.75 s`** (`2.06 s` to `/health`, **5.5x faster**) |
| **Short utterance median (`好。` / `收到。`)** | `643.9 ms` / `655.6 ms` | **`96.0 ms` / `96.5 ms`** (**6.7x–6.8x faster**; `88.3 ms` on RTX 4060 Ti) |
| **Warm throughput (30 runs, 6 prompts × 5)** | `35.12 s` (RTF `0.280`) | **`10.87 s`** (**RTF `0.102`**, **3.23x faster**) |
| **Peak VRAM (from `0 MiB` idle)** | `1.79 GiB` (`1838 MiB` peak / `1762 MiB` steady) | **`1.80 GiB`** (`1844 MiB` peak / **`1652 MiB`** steady / **`1422 MiB`** zero-spike load) |
| **Drop-in integration** | Custom API | **OpenAI `/v1/audio/speech` + built-in Web UI** |

> Use [GPT-SoVITS](https://github.com/bilibili/GPT-SoVITS) for training. For local inference, the CLI and HTTP server select the acoustic model from the converted weights. WAV output is 32 kHz for v2, 24 kHz for v3 and 48 kHz for v4 and v5.

---

## Choose Your Path

| Goal | Fastest Start |
| --- | --- |
| **Listen or test in browser** | Open [tts.ricli.tech/en](https://tts.ricli.tech/en/) to play samples, or try the local [WebAssembly Speech Lab](https://tts.ricli.tech/lab/en.html) with your [prepared voice files](experiments/wasm-sovits/README.md#prepare-a-voice). |
| **Generate a WAV on Linux / macOS** | Jump to [Native CLI](#native-cli) below. |
| **Run on Windows (CPU or RTX 40-series CUDA)** | Follow the [Windows x64 Guide](docs/WINDOWS.md). |
| **Deploy a local HTTP speech API** | Jump to [Docker Service](#docker-service) or the full [Deployment Guide](docs/DEPLOYMENT.md). |
| **Connect an AI assistant (Hermes, MCP, scripts)** | Jump to [Connect Your App](#connect-your-app) or the [Agent Voice Playbook](agents/VOICE_API_PLAYBOOK.md). |

---

## Native CLI

Download the archive from [GitHub Releases (latest)](https://github.com/ricardomlee/gpt-sovits-rs/releases/latest) (Linux x86_64 CPU, or Apple Silicon macOS with Metal) — or grab a [Windows CPU/CUDA ZIP](docs/WINDOWS.md). Keep the bundled shared libraries beside the executables.

For Apple Silicon, replace `linux-x86_64` with `macos-aarch64` before running the commands. Verify the archive against `SHA256SUMS` from the same release. The commands below download with `curl`, which Gatekeeper does not block. The binaries are not notarized, so an archive downloaded in a browser is blocked on first launch. After verifying the checksum, run `xattr -dr com.apple.quarantine <extracted folder>`, or build from source.

```bash
releases=https://github.com/ricardomlee/gpt-sovits-rs/releases
url=$(curl -fsSL -o /dev/null -w '%{url_effective}' "$releases/latest")
tag=${url##*/}
pkg="gpt-sovits-${tag#v}-linux-x86_64"
curl -fLO "$releases/download/$tag/$pkg.tar.gz"
tar -xzf "$pkg.tar.gz"
"./$pkg/gpt-sovits" --version
```

Once your `models/` and `voices/` directories are ready ([model preparation guide](docs/MODELS.md)):

```bash
data="$HOME/gpt-sovits-demo"
"./$pkg/gpt-sovits" --models-dir "$data/models" --voices-dir "$data/voices" \
  --voice demo --seed 42 \
  --text "The rain has stopped. We can walk home by the river." \
  --output first.wav
```

---

## Docker Service

The one-command Linux x86_64 CPU demo verifies ~1.1 GB of [public v2 models](examples/first-run/models.toml), converts them to `safetensors`, and launches an HTTP service on port **`9881`** (production Compose defaults to **`9880`**). Requires Docker Engine with Compose v2, Git, Bash, `curl`, 6 GiB disk, and 4 GiB RAM.

```bash
git clone https://github.com/ricardomlee/gpt-sovits-rs.git
cd gpt-sovits-rs
bash examples/first-run/prepare.sh "$HOME/gpt-sovits-demo"
cd "$HOME/gpt-sovits-demo"
docker compose up -d --wait --wait-timeout 900

export TTS_URL="http://127.0.0.1:${DEMO_PORT:-9881}"
curl --fail-with-body --max-time 300 "$TTS_URL/tts" \
  -H 'Content-Type: application/json' \
  --data-binary @request.json \
  --output first.wav
```

> [!TIP]
> Interrupted downloads resume from verified files when you rerun `prepare.sh`. Stop the demo with `docker compose down` — your downloaded models stay intact.

---

## Connect Your App

Check available voices and send a sentence to any running server (`9880` for deployment, `9881` for the demo):

```bash
TTS_URL=${TTS_URL:-http://127.0.0.1:9880}
curl -fsS "$TTS_URL/voices"
curl --fail-with-body --max-time 300 "$TTS_URL/tts" \
  -H 'Content-Type: application/json' \
  -d '{"voice":"demo","text":"The backup is complete."}' \
  --output reply.wav
```

- **Built-in Web workbench**: Open `$TTS_URL/` in your browser (zero external CDN — audition voices, warm pipelines, tune parameters, and copy `curl` / OpenAI Python / Hermes snippets)
- **Streaming WAV**: `POST /tts/stream`
- **OpenAI-compatible speech** (`wav`, `pcm`, `mp3`, `opus`): `POST /v1/audio/speech` (point Hermes or OpenAI SDKs at `$TTS_URL/v1`)
- **Agent Skill (`SKILL.md`)**: [`skills/gpt-sovits-tts/SKILL.md`](skills/gpt-sovits-tts/SKILL.md) (drop into Claude Code, Codex, Cursor, OpenClaw, or Antigravity—no extra runtime required)

---

## Models and Speech Quality

| Area | Current Support |
| --- | --- |
| **Voice Models** | GPT-SoVITS v2, v2Pro, v2ProPlus, v3, v4, v5 Dev and v5 Turbo (F32). Use a clean 3–10 s reference WAV and its exact transcript; v2Pro supports both precomputed SV embeddings and live pure-Rust ERes2NetV2 extraction. |
| **Languages** | Chinese (`zh`), English (`en`), and mixed (`auto`), with Mandarin polyphone lexicon and inline `字[pinyin+tone]` overrides. |
| **Hardware** | **Linux x86_64**: CPU (MKL) binary & Docker + unified CUDA Docker (`latest-cuda`, RTX 30–50 / A100–H100 via `sm_80` PTX; Turing `sm_75` can build from source with `GPT_SOVITS_BERT_F32=1`). **Windows x64**: CPU ZIP & unified CUDA ZIP (`windows-x64-cuda.zip`, RTX 30–50). **macOS**: Apple Silicon archive (`macos-aarch64`) with Metal/`--device mps`; `--device auto` prefers MPS, `--device cpu` stays on CPU. Intel Mac: source build. **Linux ARM64**: source build. |
| **Security** | Optional deployment-level Bearer auth via `GPT_SOVITS_API_KEY` (validates `Authorization: Bearer <key>` before queueing and works with OpenAI SDK `api_key`; `/health` stays unauthenticated for probes). Bind to `127.0.0.1` or a private Docker network and terminate HTTPS/rate limiting at a reverse proxy for public deployments. |

---

## Documentation

Documentation is intentionally split by audience:

### For Humans (`docs/`)
- **Get started**: [Documentation Hub](docs/README.md) · [Docker First Run (中文)](docs/FIRST_RUN.zh-CN.md) · [Windows x64 Guide](docs/WINDOWS.md) · [Model & Voice Setup (中文)](docs/MODELS.md)
- **Operate & integrate**: [Deployment Guide (中文)](docs/DEPLOYMENT.md) · [API Reference (CLI, Rust, HTTP)](docs/API.md) · [Agent Skill](skills/gpt-sovits-tts/SKILL.md)
- **Go deeper**: [Architecture Walkthrough](docs/ARCHITECTURE.md) · [Performance & Benchmarks](docs/PERFORMANCE.md) · [Build & Contribute](docs/DEVELOPMENT.md)

### For AI Agents (`agents/`)
- **Coding & release agents**: Start at [`AGENTS.md`](AGENTS.md) → [`agents/CONVENTIONS.md`](agents/CONVENTIONS.md), [`agents/ARCHITECTURE.md`](agents/ARCHITECTURE.md), and [`agents/RELEASE_RUNBOOK.md`](agents/RELEASE_RUNBOOK.md).
- **Runtime voice assistants (Hermes / tool callers)**: [`agents/VOICE_API_PLAYBOOK.md`](agents/VOICE_API_PLAYBOOK.md) · [简体中文](agents/VOICE_API_PLAYBOOK.zh-CN.md).

Stuck on first run? [Open a first-run feedback issue](https://github.com/ricardomlee/gpt-sovits-rs/issues/new?template=first-run.yml) (never upload private models, recordings, or credentials).

---

## License & Credits

Source code is licensed under [MIT](LICENSE); bundled audio library notices live in [THIRD_PARTY.md](THIRD_PARTY.md). Model weights retain their publishers' licenses, and you must have rights to any reference audio you clone (see [sample provenance](examples/samples/README.md)). Built on [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) and [Candle](https://github.com/huggingface/candle). For voice training, use upstream GPT-SoVITS.
