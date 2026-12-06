#!/usr/bin/env bash
# Bump all workspace manifests/lockfiles, scaffold docs/releases/vX.Y.Z.md,
# and run release preflight checks in one command.
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: bash .github/prepare-release.sh [--no-verify] <patch|minor|major|X.Y.Z>

Bumps gpt-sovits-rs and gpt-sovits-client to the requested SemVer level
(computed from Cargo.toml) or explicit <X.Y.Z> across all Cargo manifests
and lockfiles, scaffolds docs/releases/v<X.Y.Z>.md if missing, updates
docs/README.md, and runs release preflight + documentation tests.
EOF
}

verify=1
while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --no-verify) verify=0; shift ;;
    -*) printf 'Unknown option: %s\n' "$1" >&2; usage >&2; exit 2 ;;
    *) break ;;
  esac
done

if [[ $# != 1 ]]; then
  usage >&2
  exit 2
fi

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"

command -v python3 >/dev/null || { printf 'python3 is required.\n' >&2; exit 1; }

version_arg=$1
case "$version_arg" in
  patch|minor|major)
    version=$(BUMP_KIND="$version_arg" python3 - <<'PY'
import os, re
from pathlib import Path

text = Path("Cargo.toml").read_text(encoding="utf-8")
m = re.search(r'\[package\]\nname = "gpt-sovits-rs"\nversion = "(\d+)\.(\d+)\.(\d+)"', text)
if not m:
    raise SystemExit("Failed to read current version from Cargo.toml")
major, minor, patch = map(int, m.groups())
kind = os.environ["BUMP_KIND"]
if kind == "major":
    major, minor, patch = major + 1, 0, 0
elif kind == "minor":
    minor, patch = minor + 1, 0
else:
    patch += 1
print(f"{major}.{minor}.{patch}")
PY
    )
    printf 'Resolved %s bump -> %s\n' "$version_arg" "$version"
    ;;
  *)
    version=$version_arg
    if [[ ! $version =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
      printf 'Invalid version "%s" (expected patch, minor, major, or X.Y.Z without leading "v").\n' "$version" >&2
      exit 2
    fi
    ;;
esac

tag="v$version"
if git rev-parse -q --verify "refs/tags/$tag" >/dev/null; then
  printf 'Tag %s already exists.\n' "$tag" >&2
  exit 1
fi

prev_tag=$(git tag -l 'v[0-9]*.[0-9]*.[0-9]*' --sort=-v:refname | head -n 1 || true)
commits=""
if [[ -n $prev_tag ]]; then
  commits=$(git log "${prev_tag}..HEAD" --pretty='format:- %s' || true)
fi

VERSION="$version" PREV_TAG="$prev_tag" COMMITS="$commits" python3 - <<'PY'
import os
import re
from pathlib import Path

version = os.environ["VERSION"]
prev_tag = os.environ["PREV_TAG"]
commits = os.environ["COMMITS"].strip()
repo_url = "https://github.com/ricardomlee/gpt-sovits-rs"


def bump_manifest(path: Path, pkg_name: str) -> None:
    text = path.read_text(encoding="utf-8")
    pattern = rf'(\[package\]\nname = "{re.escape(pkg_name)}"\nversion = ")[^"]+(")'
    updated, count = re.subn(pattern, rf"\g<1>{version}\g<2>", text, count=1)
    if count != 1:
        raise SystemExit(f"Failed to update {pkg_name} version in {path}")
    path.write_text(updated, encoding="utf-8")


def bump_lockfile(path: Path, pkg_name: str) -> None:
    text = path.read_text(encoding="utf-8")
    pattern = rf'(\[\[package\]\]\nname = "{re.escape(pkg_name)}"\nversion = ")[^"]+(")'
    updated, count = re.subn(pattern, rf"\g<1>{version}\g<2>", text, count=1)
    if count != 1:
        raise SystemExit(f"Failed to update {pkg_name} version in {path}")
    path.write_text(updated, encoding="utf-8")


bump_manifest(Path("Cargo.toml"), "gpt-sovits-rs")
bump_lockfile(Path("Cargo.lock"), "gpt-sovits-rs")
bump_manifest(Path("client/Cargo.toml"), "gpt-sovits-client")
bump_lockfile(Path("client/Cargo.lock"), "gpt-sovits-client")
bump_lockfile(Path("experiments/wasm-sovits/Cargo.lock"), "gpt-sovits-rs")

notes_path = Path(f"docs/releases/v{version}.md")
if not notes_path.exists():
    bullets = commits or "- Describe the user-visible highlights in this release."
    compare_line = (
        f"\n[Full changelog]({repo_url}/compare/{prev_tag}...v{version})\n"
        if prev_tag
        else "\n"
    )
    notes_path.write_text(
        f"# gpt-sovits-rs {version}\n\n"
        f"{bullets}\n\n"
        f"- [Documentation]({repo_url}/blob/v{version}/docs/README.md) · "
        f"[Windows guide]({repo_url}/blob/v{version}/docs/WINDOWS.md) · "
        f"[Model guide]({repo_url}/blob/v{version}/docs/MODELS.md)\n"
        f"{compare_line}",
        encoding="utf-8",
    )

index_path = Path("docs/README.md")
index_text = index_path.read_text(encoding="utf-8")
entry = f"[v{version}](releases/v{version}.md)"
if entry not in index_text:
    marker = "- **版本发布说明（`docs/releases/`）**\n  - "
    if marker not in index_text:
        raise SystemExit(f"Release-notes list marker not found in {index_path}")
    index_path.write_text(
        index_text.replace(marker, f"{marker}{entry} · ", 1),
        encoding="utf-8",
    )
PY

if [[ $verify == 1 ]]; then
  root_ver=$(cargo metadata --no-deps --format-version 1 --locked | python3 -c 'import json,sys; print(next(p["version"] for p in json.load(sys.stdin)["packages"] if p["name"]=="gpt-sovits-rs"))')
  client_ver=$(cargo metadata --manifest-path client/Cargo.toml --no-deps --format-version 1 --locked | python3 -c 'import json,sys; print(next(p["version"] for p in json.load(sys.stdin)["packages"] if p["name"]=="gpt-sovits-client"))')
  if [[ $root_ver != "$version" || $client_ver != "$version" ]]; then
    printf 'Version mismatch after bump: root=%s client=%s expected=%s\n' "$root_ver" "$client_ver" "$version" >&2
    exit 1
  fi
  cargo test --locked --test documentation
  if rustup target list --installed 2>/dev/null | grep -qx wasm32-unknown-unknown; then
    cargo check --locked --manifest-path experiments/wasm-sovits/Cargo.toml --target wasm32-unknown-unknown --lib
  fi
fi

cat <<EOF

Prepared release $tag:
  1. Review and polish docs/releases/$tag.md
  2. Commit & merge the release PR to master
  3. Tag and push to trigger .github/workflows/release.yml:
       git tag -a $tag -m "gpt-sovits-rs $tag" && git push origin $tag
EOF
