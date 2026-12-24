# GitHub Pages Showcase

The [Chinese homepage](https://tts.ricli.tech/) and [English homepage](https://tts.ricli.tech/en/)
present three unedited 32 kHz voice samples with PCM waveform scrubbing, a [five-model comparison](../docs/benchmarks/2026-12-24-models.md) with native-rate downloads, a 14-second audiovisual
showcase reel with chapter navigation, interactive NVIDIA L4 benchmarks, the four-stage Rust
pipeline overview, the local WebAssembly lab, and copy-ready deployment snippets.
The Mandarin synthesis lab has a [Chinese interface](https://tts.ricli.tech/lab/) and an
[English interface](https://tts.ricli.tech/lab/en.html), sharing the same local WebAssembly worker.

`site/build.sh` reads [`site/manifest.json`](manifest.json) to copy an explicit allowlist of public images,
the showcase MP4/WebM reel, WAV samples, static pages, and compiled Wasm artifacts — never repository
internals, models, or voices. `site/check.cjs` validates against the same manifest and verifies MIME mappings in `site/serve.cjs`.
The lab shares its source with [`experiments/wasm-sovits/`](../experiments/wasm-sovits/README.md).

## Local Preview & Verification

With Rust, `wasm-bindgen` CLI `0.2.130`, and Node 22+ installed, run from the repository root:

```bash
rustup target add wasm32-unknown-unknown
(
  cd experiments/wasm-sovits
  CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS='-C target-feature=+simd128' \
    cargo build --locked --release --target wasm32-unknown-unknown --lib
  wasm-bindgen --target web --no-typescript --out-dir web/pkg \
    target/wasm32-unknown-unknown/release/wasm_sovits.wasm
)
bash site/build.sh _site
node site/serve.cjs _site
```

Open `http://127.0.0.1:9898/gpt-sovits-rs/` in a browser (the preview exercises relative links under a project subpath).

To run the full Playwright check (both locales, 1440×1000 & 320×740 viewports, above-the-fold player,
the three original WAVs and all five model selections, showcase WebM video, images, zero external network requests, and Wasm Worker startup):

```bash
npm install --prefix /tmp/pages-test --no-save --ignore-scripts playwright-core@1.59.1
NODE_PATH=/tmp/pages-test/node_modules node site/check.cjs _site
```

Set `CHROME_BIN` if using Chromium instead of Google Chrome.

## Publishing

In repository **Settings > Pages > Build and deployment**, select **GitHub Actions**.
The **Audio showcase** workflow (`.github/workflows/pages.yml`) validates every pull request touching
`site/`, `assets/`, `examples/samples/`, or `experiments/wasm-sovits/`, and deploys automatically on `master` to [tts.ricli.tech](https://tts.ricli.tech/).

Studio hardware and acoustic imagery in `assets/pages-*.webp` and `assets/gpt-sovits-rs-hero.webp` is generated artwork;
`assets/pages-showcase.mp4` and `assets/pages-showcase.webm` composite that artwork with real FFT spectrum rendering
and the 32 kHz WAV samples under `examples/samples/` (linearly peak-matched for balanced playback, with subtle ambient tone
only in silent transitions).
