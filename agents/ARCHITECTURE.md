# Engine Architecture & Invariants (Coding Agent Reference)

Concise map of module ownership, numerical contracts, cache keys, and diagnostic switches for coding agents modifying the inference engine or HTTP server.
For the human-oriented walkthrough, see [`docs/ARCHITECTURE.md`](../docs/ARCHITECTURE.md).

## 1. Module Ownership

| Path | Responsibility |
| --- | --- |
| `src/cli.rs`, `src/config/`, `src/doctor.rs` | CLI parsing (`clap`), runtime config, model/voice/device preflight checks |
| `src/bin/gpt-sovits-convert.rs`, `src/bin/converter/{demo,voice,flow_matching}.rs` | Rust-only weight/SV conversion (`gpt`, `sovits`, `bert`, `hubert`, `sv`, `sv-model`), offline `extract-sv`, manifest-driven `prepare-demo`, and cross-platform `prepare-voice` |
| `src/voice.rs`, `src/model_paths.rs` | `voice.json` loading, per-voice model bindings, model path discovery |
| `src/utils/weights.rs` | Memory-mapped native `safetensors` loading directly onto target device |
| `src/text_frontend/` | Inline pinyin annotations, language detection (`lang_detect.rs`), number expansion (`normalizer/`), Mandarin polyphone lexicon (`polyphone.rs`), G2P (`g2p.rs`), tone sandhi (`tone_sandhi.rs`), symbol IDs (`symbols.rs`, `symbols_v2.json`) |
| `src/inference/` | `Pipeline` orchestration (`mod.rs`), validated `InferenceOptions` (`options.rs`), reference cache & feature prep (`speaker.rs`), SoVITS STFT (`ref_audio.rs`), sentence splitting/concatenation (`split.rs`) |
| `src/models/bert.rs`, `hubert.rs`, `wav2vec2.rs`, `semantic_tokenizer.rs`, `sv/` | Text & reference audio encoders; HuBERT 16 kHz + VQ semantic token extraction; pure-Candle ERes2NetV2 (`forward3`) + Kaldi FBank + Hann-sinc resampler for v2Pro SV extraction |
| `src/models/gpt.rs`, `src/models/gpt/` | Public `GPTModel` facade + isolated numerical submodules (see below) |
| `src/inference/flow_matching/`, `src/models/bigvgan.rs` | EncP/WaveNet features, 22-block DiT, reference rolling, 24 kHz BigVGAN and 48 kHz decoder selection |
| `src/models/sovits.rs`, `sovits_encp.rs`, `sovits_flow.rs`, `sovits_ref_enc.rs`, `sovits_decoder.rs`, `sovits_encq.rs`, `mrte.rs` | Acoustic synthesis stack (`enc_p -> flow -> decoder`), v2Pro SV conditioning, built-in vocoder |
| `src/server.rs`, `src/server/` | Axum router, optional Bearer API key middleware (`auth.rs`), built-in Streamable HTTP MCP (`mcp.rs`, bounded in-memory `/mcp/audio/{clip}` cache), handlers, request/response schemas, lifecycle/shutdown, LRU `pipeline_registry.rs`, MP3/Opus encoders (`encoding/`), embedded zero-CDN Web workbench (`ui.rs`, `ui/workbench.html`) |
| `src/audio_checks.rs` | Signal integrity checks (duration, silence/RMS, clipping, NaN/Inf) |
| `plugin/`, `.claude-plugin/` | Static Claude Code plugin manifests (`type: "http"` -> `/mcp`) and universal `SKILL.md` (zero Node/Python runtime) |

### GPT Core Submodules (`src/models/gpt/`)

| File | Contract |
| --- | --- |
| `weights.rs` | Safetensors load + precomputed scaled sinusoidal positional encodings |
| `conditioning.rs` | Token embeddings, BERT CLS/SEP strip + 512-dim projection + `word2ph` expansion, hybrid prefill mask (text bidirectional, audio causal), KV capacity checks |
| `sampling.rs` | `DecoderSampler`: reusable scratch, EOS masked when `< 11` tokens generated, stops on argmax or sampled EOS, deterministic pre-stop RNG consumption order |
| `decode.rs` | Reference-conditioned `plain`, dynamic `kv`, and static KV decode loops |
| `cuda_graph.rs` | CUDA Graph capture/replay, first-replay eager-KV validation, automatic KV fallback |
| `cuda_graph/workspace.rs` | Persistent bounded CUDA Graph workspace LRU cache & bucket management |
| `legacy.rs` | Historical unconditioned generator (`generate`, `generate_with_features`); `Pipeline` logs a warning if entered |
| `contracts.rs` | Tiny 1-layer CPU contract tests (tokens, BERT alignment, masks, offsets, sampling, EOS/RNG, zero budgets, empty text, KV overflow) |
| `debug.rs` | Public numerical inspection helpers |

## 2. Numerical & Runtime Invariants

### Precision & Devices
- **F32 generators + low-VRAM encoders.** GPT and SoVITS stay strictly in **F32** (`--half` is a compatibility no-op; do not enable FP16/BF16 for GPT/SoVITS without clearing [`docs/experiments/mixed-precision.md`](../docs/experiments/mixed-precision.md)). On CUDA, the non-autoregressive text encoder `BertModel` streams weights into **BF16** on host before upload and casts its output back to F32 for GPT (`GPT_SOVITS_BERT_F32=1` forces F32 for A/B testing or `sm_75` builds). One-shot reference encoders `HubertModel` and `SvModel` (`ERes2NetV2`) are pinned to **CPU F32** inside `Pipeline` (only invoked on `ref_cache` misses, freeing ~535 MiB VRAM with zero warm-latency or VQ/SV parity loss).
- **Unified `sm_80` CUDA PTX.** Shipped CUDA binaries and containers compile with `CUDA_COMPUTE_CAP=80` so Candle emits forward-compatible PTX with native BF16 kernels for BERT (`cuBLAS` provides native multi-SM GEMM), covering Ampere through Blackwell (`CC >= 8.0`: RTX 30 / 40 / 50, A100 / L4 / H100 / B200) via driver JIT. Turing (`sm_75`, RTX 20 / T4) requires a source build with `CUDA_COMPUTE_CAP=75` and `GPT_SOVITS_BERT_F32=1`.
- **Explicit device binding.** Choose device via `Config` or `load_with_device()`. `Model::to_device()` is a case-insensitive no-op for the current device and returns `ConfigError` for any other device; reload weights to switch devices.
- **Acoustic model selection.** v2/v2Pro use the built-in VITS decoder at 32 kHz. v3 includes BigVGAN at 24 kHz. v4 and v5 include a 48 kHz HiFi-GAN generator. Each converted model is self-contained. External `bigvgan_model` / `--bigvgan-model` paths remain unsupported.
- **Supported languages.** Synthesis accepts only `zh`, `en`, and `auto`; other language codes (`ja`, `ko`, `yue`, etc.) fail validation before queueing.

### Text Frontend & Reference Features
- **Shared normalization.** G2P and BERT consume the same normalized text; inline `字[pinyin+tone]` annotations (tones `1`–`5`, `5` neutral) are stripped before BERT/G2P alignment and pin the preceding character's reading. Unterminated non-empty `reference_text` gets a trailing sentence stop (`。`, or `.` when `prompt_language` is `en`) before normalization and BERT, matching upstream `TTS.py` so the prompt does not fuse into the target utterance.
- **Mandarin pronunciation precedence.** Inline annotation (locks tone) > contextual lexicon (`polyphone.rs`, participates in `一`/`不`/3rd-tone/neutral sandhi) > single-character pinyin.
- **Mixed `auto` detection & per-segment BERT alignment.** Text containing Chinese characters plus ASCII words/abbreviations uses the mixed Chinese G2P path even when Latin characters outnumber Chinese characters; pure digits under `auto` default to Chinese. Inside `Pipeline` (for both `zh` and `auto`, on reference and target text), mixed text is split into contiguous Chinese and English runs: English runs reuse `convert_english` (keeping contractions, hyphenated compounds, and voiced OOV `'s` possessives intact) and receive zero-BERT input (`bert_proj.bias`), while each Chinese run sends only its phoneme-bearing characters (stripping spaces and unvoiced punctuation) to Chinese BERT so `bert_len == word2ph.len()` stays exact without nearest-neighbor fallback. Intentionally out of scope for the core frontend: hardcoded hot-word/acronym override lists, synthetic pauses/commas before short English runs, CamelCase/neural OOV G2P, and upstream `LangSegmenter` / `G2PWModel` stacks; remaining code-switching and OOV limits follow the v2/v2Pro base weights and embedded `cmudict.txt`.
- **Two reference audio paths**:
  1. `HuBERT`: resampled to 16 kHz via `soxr` + **9,600 trailing zero samples** (appended even if input is already 16 kHz).
  2. `SoVITS ref_enc`: STFT magnitude spectrum (`FFT 2048`, `hop 640`, first `704` frequency bins; internally named `ref_mel` for historical reasons).
- **Reference WAV validation**: accepts 8/16/24/32-bit PCM and 32-bit float; rejects truncated frames and NaN/Inf.
- **Speaker cache**: bounded at **16 entries per `Pipeline`**, keyed by `(reference_audio_path, reference_text, prompt_language, sv_embedding_path)`. Caches HuBERT prompt tokens, reference phonemes + aligned BERT, reference STFT, optional v2Pro SV embedding, and precomputed SoVITS `(ge, ge_enc)` speaker conditioning (`ref_enc` + `sv_emb` + PReLU) so warm utterances skip `ref_enc` completely. Target `language` is excluded from the key so changing target language reuses cached reference features. Model reloads or mutable model/frontend access invalidate the cache; failed loads preserve existing models and cache. In-place file edits require `clear_speaker_cache()`, a new path, or restart.

### GPT Decode & Persistent CUDA Graph
- **Mode selection (`--mode auto`)**: `cuda-graph` on CUDA F32 (unless `GPT_SOVITS_DISABLE_CUDA_GRAPH=1`), pre-allocated in-place `kv` (`KvCache::with_capacity` + `slice_set`, zero per-step `Tensor::cat`) everywhere else. On CPU, the CUDA Graph entry delegates to `kv`; non-MKL CPU builds fuse single-token F32 decode attention (`FusedCpuDecodeAttention`) and single-row GEMV (`CpuGemv`), while MKL builds dispatch through BLAS `sgemm`.
- **F32 fusion ordering**: Static KV and CUDA Graph preserve their F32 BERT-fusion operation order; `plain` and dynamic `kv` preserve native addition. Keep any numerical reordering explicit and tested.
- **Zero-budget & capacity errors**: Low-level conditioned `GPTModel` returns empty tokens on empty phonemes or zero budget, and `ConfigError` on KV overflow. `Pipeline` enforces `max_tokens` in `1..=2048`.
- **CUDA Graph reuse (`#77`)**:
  - Prefill samples the 1st token; graph replay begins at **decode step 1**.
  - Capacity buckets: `[256, 384, 512, 640, 768, 1024, 1536, max_seq_len (2048)]`.
  - LRU cache per `GPTModel`: max **3 buckets** AND max **2,560 total KV positions** (240 MiB cap for 24-layer F32). Evicts LRU bucket before inserting if either limit would be exceeded.
  - Reuse restores prefill K/V with one 2D copy per layer per tensor, updates mask, and zeros only the tail when the new prefix is shorter than the previous high-water mark.
  - First replay of any newly captured bucket is verified against eager KV logits: must be finite with `max_abs_diff <= 1e-3`, else falls back to eager KV.
  - **Cooperative cancellation (`CancelToken`)**: Cancellable decode paths check `CancelToken` before prefill, after prefill, and on every autoregressive token step, returning `Error::Cancelled`. Cancelling mid-replay returns any already-validated `DecodeWorkspace` back to `GraphCache` so warm buckets are never evicted by barge-in.

### Public demos and voice discovery

1. Run `gpt-sovits-convert prepare-demo --model v5turbo --output-dir demo-v5turbo`. See [the model guide](../docs/MODELS.md#一键准备指定模型) for all seven choices. Preserve the v2 defaults, marker and packaged manifest. Other demos use the pinned s1v3 inputs and split even short sentences. Verify the selected model with `--doctor` and confirm reruns reject a different model in the same directory.
2. Use `GET /voices?models=true` for optional version and rate details. The server reuses pipeline path resolution, reads only safetensors headers and retains the original ID list. Never return filesystem paths. Check legacy v2ProPlus headers against the decoder width.
3. For the [five-model comparison](../docs/benchmarks/2026-12-24-models.md), publish only reviewed public demo clips under `examples/samples/`. Keep local evaluation WAVs, manifests and traces out of Git. Update the explicit Pages allowlist, both locales and the playback checks together. Run `bash .github/check.sh --pages`.

### Converting and checking v3, v4 and v5

1. Start with [the model guide](../docs/MODELS.md#准备-v3-到-v5-模型). Use `s1v3.ckpt` for the public base models. Supply HuBERT, a reference WAV and its transcript. Leave SV unset.
2. Use `gpt-sovits-convert sovits` or `prepare-voice`. Supply `--vocoder` for nonstandard paths, `--base-sovits` for upstream LoRA headers 03/04/07/08, or `--sovits-version` for an unknown complete checkpoint. Keep the official SHA-256 pairs in `src/bin/converter/flow_matching.rs`. Shape checks alone cannot distinguish v3 from v4 or Dev from Turbo.
3. Confirm `--doctor` reports the expected version and rate. Check the actual WAV header, seeded replay, speaker preload and a voice switch across output rates. Use the [real-model smoke test](CONVENTIONS.md#opt-in-gpu--real-model-checks-cuda-host-with-local-models) for each available model.
4. Compare a seeded standard request, a fast request and another standard request on the same loaded pipeline. The first and last must match. The CLI flag is `--fast`, and every synthesis route accepts `"fast": true`. Apply the resolved boolean even when false, including on the streaming path. Set `Pipeline::set_fast_sampling` after loading SoVITS. The flag changes neither GPT decoding nor the speaker cache key.

The converter records `model_version` and prefixes generator tensors with `vocoder.<variant>.` so the tensor map preserves version identity. `Pipeline::load_sovits` builds the acoustic model, vocoder and tokenizer before replacing the previous set. Use `Pipeline::sampling_rate()` for either backend. `sovits_model()` exposes only the v2 family.

Precompute DiT time conditioning at load and release the projection weights. Standard sampling uses 32 steps for v3, v4 and v5 Dev. Fast sampling uses 8, 16 and 8 respectively. v3/v4 must embed the step size for each grid. For v5 Dev, keep both guidance branches and CFG 1.30. CUDA stacks their projections and isolates their attention maps along the third grid dimension. CPU evaluates the branches separately. v5 Turbo always uses four steps, and v2 bypasses DiT.

For [v5 Turbo fast synthesis](../docs/benchmarks/2026-12-25-turbo-reference.md), build attention keys and values from the reference alone, separately for each step and layer. This approximates bidirectional attention. Exclude the final 30 reference frames and any rolled speech from reuse. Keep one cache per model, keyed by the prepared mel tensor identity. Drop it before replacing it or when clearing speakers. Standard requests bypass the cache. Verify seeded A/B/A voice switches and replay after a cache clear.

The two width-31 input convolutions have a combined radius of 30. Reuse only prompt rows farther than that from the target, per chunk and guidance branch. Keep all keys and values when limiting the final layer to target queries. On CUDA, replace the DiT projection weights one at a time before cloning the tensor map. Preserve their logical shapes. The width-31 position filters operate on groups of 64 channels. Only standalone v4/v5 HiFi-GAN can fuse LeakyReLU into its residual convolutions. The v2 decoder uses the original weight-normalized path.

CUDA builds compile `src/models/flow_cuda.cu` to PTX with the same toolchain as Candle. Keep argument order, grid geometry and bounds in sync with `flow_cuda.rs`. Run the [CUDA numerical tests](../docs/DEVELOPMENT.md#real-model-gpu--docker-checks-opt-in) after changes. See the [DiT measurements](../docs/benchmarks/2026-12-25-dit.md) and [v5 Turbo latency tests](../docs/benchmarks/2026-12-25-turbo.md).

Cache the 32 kHz reference STFT, speaker condition, encoded prompt and aligned, normalized 100-band Slaney mel. v3 uses a 24 kHz mel with hop 256 and a 468/934-frame prompt/window limit. v4 and v5 use a 32 kHz mel with hop 320 and a 500/1000-frame limit. v3/v4 roll the complete generated suffix. Both v5 models retain the reference prefix, replace up to 32 tail frames and cap target blocks at 640 frames. Poll cancellation at block and sampling step boundaries and between vocoder stages.

### SoVITS & v2Pro
- **Atomic `load_sovits`**: reads weights once, builds both `SoVITS` and `SemanticTokenizer`, and swaps both in (clearing speaker cache) only if both succeed.
- **v2Pro SV**: detected automatically when weights contain `sv_emb.*`. Accepts precomputed `[20480]` or `[1, 20480]` safetensors; when omitted and `SvModel` (`models/sv/sv.safetensors` or `--sv-model`) is loaded, `Pipeline` extracts `[1, 20480]` directly from `ref_audio` via pure-Candle `ERes2NetV2.forward3` + Kaldi 80-bin FBank + `torchaudio`-compatible Hann-sinc 16 kHz resampling (`lowpass_filter_width=6`, `rolloff=0.99`) and caches it in `CachedSpeaker`. Absent both precomputed SV and `SvModel`, falls back to zero vector with a warning. `gpt-sovits-convert` also supports `sv-model`, `extract-sv`, and auto-extraction inside `prepare-voice`.
- **Numerical details**:
  - `EncP` uses post-norm: `LayerNorm(x + block(x))`.
  - `Flow` gate computes `a + b` before channel split into `tanh` / `sigmoid`.
  - Regular `Conv1d` weights use the shared loader preserving exact weight magnitude and zero rows; `weight_g`/`weight_v` continue using weight normalization.
  - CUDA 2× nearest upsample uses a height-1 2D tensor on-device; CPU retains 1D upsampling.
  - `speed` (`0.25..=4.0`) interpolates the `EncP` latent time axis rather than post-resampling audio.
- **Validation**: Flow layer counts and WaveNet layer groups are validated on load; missing layers report the offending tensor prefix.

### HTTP Server Runtime
- **Shared encoders + bounded LRU**: One shared BERT + HuBERT + optional SV (`Arc<ERes2NetV2>`) instance across voices; GPT/SoVITS `Pipeline` instances cached in an LRU (default capacity `2`, `--max-cached-pipelines`).
- **Single inference slot & client-disconnect cancellation**: All GPU/CPU synthesis requests serialize through one inference slot; waiters queue up to `--queue-timeout-secs` (default `120`s) then return `503`. Timeout cancels waiting only, never another request's in-flight model load or synthesis. When a synthesis client disconnects (`/tts`, `/tts/stream`, `/tts/batch`, `/v1/audio/speech`), dropping the handler future or response body stream triggers a `CancelToken` that aborts the blocking worker at the next GPT token step or stage boundary (reference preload, BERT, SoVITS `enc_p`/`flow`/`decoder`, chunk/batch boundary) while holding `PipelineLease` until clean unwind, freeing the slot immediately for the next request. Cold model loading (`acquire_pipeline`) and `POST /warmup` remain uncancelled on disconnect.
- **Seed determinism**: Request-local `u64` seed (including `0`). Chunks use `seed.wrapping_add(chunk_index)`. Seeded SoVITS noise is generated on host and copied to device (measure separately from unseeded latency).
- **Graceful shutdown**: `SIGTERM` / `Ctrl+C` switches `/health` to `503 STOPPING` and `/status` to `stopping`, rejects queued requests with `503`, grants **30s** (`shutdown::GRACE_PERIOD`) for active requests, exits nonzero if exceeded. Compose sets `stop_grace_period: 45s`.
- **Path confinement**: Request-supplied `refer_wav_path` and `sv_embedding` must resolve inside `--voices-dir` unless `--allow-external-reference-paths` is explicitly set. `voice.json` paths on disk are trusted.
- **Optional Bearer API key (`GPT_SOVITS_API_KEY`)**: When non-empty (no leading/trailing whitespace or ASCII control chars), `auth.rs` stores only a per-process random-salted SHA-256 digest and enforces constant-time `Authorization: Bearer <key>` on `/status`, `/voices`, `/warmup`, `/tts`, `/tts/stream`, `/tts/batch`, `/v1/audio/speech`, `/mcp`, and `/mcp/audio/{clip}` via router middleware (`401` + `WWW-Authenticate: Bearer`) before body parsing or queueing. `GET /health` and the static shell `GET /` (`/index.html`) stay unauthenticated; the workbench holds any entered key in page memory only. On `/mcp`, non-loopback `Origin` headers are also rejected with `403 Forbidden`.
- **BERT token limit**: Inputs exceeding 512 BERT tokens (including special tokens) or out-of-vocab IDs are rejected prior to GPU execution.

## 3. Diagnostic & Runtime Environment Variables

| Variable | Effect | Safe in Production / Benchmarks? |
| --- | --- | --- |
| `GPT_SOVITS_HOST` | Default HTTP bind IP (`127.0.0.1` for binaries, `0.0.0.0` in Docker); overridden by `--host` | Yes |
| `GPT_SOVITS_API_KEY` | Optional deployment-level Bearer API key enforced on business HTTP and MCP routes; empty disables auth | Yes |
| `GPT_SOVITS_BERT_F32=1` | Forces CUDA BERT to stay in F32 instead of default BF16 (required on Turing `sm_75` builds; useful for A/B checks) | Yes / A-B comparison |
| `GPT_SOVITS_DISABLE_CUDA_GRAPH=1` | Forces `--mode auto` to use dynamic `kv` instead of `cuda-graph` | Diagnostics / A-B comparison |
| `GPT_SOVITS_SYNC_PROFILE=1` | Inserts CUDA synchronization for per-stage timing (pair with CLI `--verbose`) | **No** — distorts latency |
| `SOVITS_DEBUG=1` | Dumps SoVITS intermediate tensors into cwd | **No** — slow & may leak private data |
| `GPT_SOVITS_LOG_CHUNK_TEXT=1` | Logs per-chunk text alongside token/duration stats in HTTP server | **No** — may log private user text |
| `GPT_SOVITS_RUN_MODEL_SMOKE=1` | Enables opt-in real-model `tests/model_smoke.rs` (pair with `GPT_SOVITS_MODELS_DIR`, `GPT_SOVITS_VOICES_DIR`, `GPT_SOVITS_SMOKE_VOICE`, `GPT_SOVITS_SMOKE_DEVICE`, `GPT_SOVITS_SMOKE_SEED`) | Local QA only |
| `GPT_SOVITS_SMOKE_IMAGE` | Image tag for ignored `tests/deployment_smoke.rs` (optional `GPT_SOVITS_SMOKE_GPUS=all`) | Local QA only |
