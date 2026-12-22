#!/usr/bin/env bash
# Preview a release of HEAD without changing the checkout or creating a tag.
set -euo pipefail

usage() {
  echo 'Usage: bash .github/prepare-release.sh [--no-verify] <patch|minor|major|X.Y.Z>'
}

verify=1
case "${1:-}" in
  -h|--help) usage; exit 0 ;;
  --no-verify) verify=0; shift ;;
esac
if [[ $# != 1 ]]; then usage >&2; exit 2; fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
tag=$(python3 .github/release-version.py "$1")
commit=$(git rev-parse HEAD)

if [[ $verify == 1 ]]; then
  tmp=$(mktemp -d)
  trap 'rm -r -- "$tmp"' EXIT
  git archive "$commit" | tar -x -C "$tmp"
  (
    cd "$tmp"
    python3 .github/release-version.py --stamp "$tag"
    cargo test --locked --test documentation
    cargo metadata --locked --manifest-path client/Cargo.toml --no-deps --format-version 1 >/dev/null
    if rustup target list --installed 2>/dev/null | grep -qx wasm32-unknown-unknown; then
      cargo check --locked --manifest-path experiments/wasm-sovits/Cargo.toml --target wasm32-unknown-unknown --lib
    fi
  )
fi

printf 'Release preview for %s at %s\n' "$tag" "$commit"
printf 'git tag -a %s %s -m "gpt-sovits-rs %s"\n' "$tag" "$commit" "$tag"
printf 'git push origin refs/tags/%s\n' "$tag"
