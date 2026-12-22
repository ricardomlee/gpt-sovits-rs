#!/usr/bin/env bash
# Single-command local verification runner matching .github/workflows/ci.yml.
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: bash .github/check.sh [--rust-only] [--pages]

Runs the standard model-free verification matrix:
  - Root crate: rustfmt, rustdoc (-D warnings), clippy (-D warnings), unit/doc/integration tests
  - Examples & converter: speech_regression, gpu_benchmark, gpt-sovits-convert
  - Standalone HTTP client: client/ fmt, clippy, test
  - Shell & Compose (unless --rust-only): shellcheck (if installed), trained_voice_prepare.sh, docker compose config (if docker installed)
  - GitHub Pages (with --pages): Wasm release build, wasm-bindgen, site/build.sh, site/check.cjs
EOF
}

rust_only=0
run_pages=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --rust-only) rust_only=1; shift ;;
    --pages) run_pages=1; shift ;;
    *) printf 'Unknown option: %s\n' "$1" >&2; usage >&2; exit 2 ;;
  esac
done

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"

if [[ $rust_only == 0 ]]; then
  printf '==> Shell scripts and Compose templates\n'
  scripts=(
    examples/first-run/*.sh
    examples/trained-voice/prepare.sh
    tests/trained_voice_prepare.sh tests/release.sh
    examples/verify-http-formats.sh
    site/build.sh
    .github/prepare-release.sh
    .github/check.sh
  )
  bash -n "${scripts[@]}"
  if command -v shellcheck >/dev/null 2>&1; then
    shellcheck "${scripts[@]}"
  else
    printf '  (shellcheck not installed; ran bash -n syntax checks)\n'
  fi
  bash tests/trained_voice_prepare.sh
  bash tests/release.sh
  if command -v docker >/dev/null 2>&1 && docker compose version >/dev/null 2>&1; then
    docker compose --env-file .env.example -f compose.cpu.yml config --quiet
    docker compose --env-file .env.example -f compose.cuda.yml config --quiet
  else
    printf '  (docker compose not available; skipped compose config check)\n'
  fi
fi

printf '==> Root crate: fmt, rustdoc, clippy, tests\n'
cargo fmt --all -- --check
RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps --lib --features http-api
cargo clippy --locked --all-targets --features http-api -- -D warnings
cargo test --locked
cargo test --locked --features http-api
cargo test --locked --example speech_regression
cargo test --locked --example gpu_benchmark
cargo check --locked --bin gpt-sovits-convert

printf '==> Standalone HTTP client (client/)\n'
cargo fmt --manifest-path client/Cargo.toml -- --check
cargo clippy --locked --manifest-path client/Cargo.toml --all-targets -- -D warnings
cargo test --locked --manifest-path client/Cargo.toml

if [[ $run_pages == 1 ]]; then
  printf '==> GitHub Pages & WebAssembly lab\n'
  command -v wasm-bindgen >/dev/null 2>&1 || { printf 'Missing wasm-bindgen (expected 0.2.130).\n' >&2; exit 1; }
  command -v node >/dev/null 2>&1 || { printf 'Missing node.\n' >&2; exit 1; }
  scratch=$(mktemp -d)
  trap 'rm -rf -- "$scratch"' EXIT
  (
    cd experiments/wasm-sovits
    CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS='-C target-feature=+simd128' \
      cargo build --locked --release --target wasm32-unknown-unknown --lib
    wasm-bindgen --target web --no-typescript --out-dir "$scratch/pkg" \
      target/wasm32-unknown-unknown/release/wasm_sovits.wasm
  )
  bash site/build.sh "$scratch/site" "$scratch/pkg"
  node site/check.cjs "$scratch/site"
fi

printf 'All checks passed.\n'
