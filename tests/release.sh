#!/usr/bin/env bash
# Exercise release preparation without touching the caller's tags or Cargo files.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

# Preserve historical evidence and dependency pins. General guides follow Releases.
if grep -nE '(^|[^[:alnum:]_])v[0-9]+\.[0-9]+|gpt-sovits(-rs:|-)[0-9]+\.[0-9]+|ver=[0-9]+\.[0-9]+' \
    README*.md AGENTS.md docs/*.md agents/*.md mcp/README.md mcp/skills/gpt-sovits-tts/SKILL.md examples/samples/README.md \
    site/README.md site/index.html site/en/index.html; then
  echo 'Use the latest release or a placeholder in general documentation.' >&2
  exit 1
fi

tmp=$(mktemp -d)
trap 'rm -r -- "$tmp"' EXIT
mkdir -p "$tmp/.github" "$tmp/.claude-plugin" "$tmp/mcp/.claude-plugin" "$tmp/experiments/wasm-sovits"
cp .github/{prepare-release.sh,release-version.py} "$tmp/.github/"
cp Cargo.{toml,lock} "$tmp/"
cp .claude-plugin/marketplace.json "$tmp/.claude-plugin/"
cp mcp/package.json "$tmp/mcp/"
cp mcp/.claude-plugin/plugin.json "$tmp/mcp/.claude-plugin/"
cp experiments/wasm-sovits/Cargo.lock "$tmp/experiments/wasm-sovits/"
cd "$tmp"
git init -q
git add .
git -c user.name=Test -c user.email=test@example.invalid -c commit.gpgsign=false commit -qm fixture
git tag v2.9.9
git tag v2.10.0
git tag v3.0.0-rc.1
preview() { bash .github/prepare-release.sh --no-verify "$1"; }
preview patch | grep -q '^git tag -a v2\.10\.1 '
preview minor | grep -q '^git tag -a v2\.11\.0 '
preview major | grep -q '^git tag -a v3\.0\.0 '
preview 4.5.6 | grep -q '^git tag -a v4\.5\.6 '
for bad in 2.10.0 01.0.0 1.2 1.2.3-rc.1; do
  if preview "$bad" >/dev/null 2>&1; then echo "Accepted invalid or existing tag $bad" >&2; exit 1; fi
done
if python3 .github/release-version.py --stamp v01.2.3 >/dev/null 2>&1; then exit 1; fi
test -z "$(git status --porcelain)"
test "$(git tag --list | wc -l)" -eq 3
python3 .github/release-version.py --stamp v2.10.1
test "$(git diff --name-only | wc -l)" -eq 6
for file in Cargo.{toml,lock} experiments/wasm-sovits/Cargo.lock; do
  grep -Fxq 'version = "2.10.1"' "$file"
done
grep -Fxq '  "version": "2.10.1",' mcp/package.json
grep -Fxq '  "version": "2.10.1",' mcp/.claude-plugin/plugin.json
grep -Fq '"version": "2.10.1"' .claude-plugin/marketplace.json
echo 'Release preview and tag stamping passed.'
