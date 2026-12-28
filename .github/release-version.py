"""Resolve the next stable tag or stamp a disposable release checkout."""

from pathlib import Path
import re
import subprocess
import sys


STABLE = re.compile(r"v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)")
PACKAGES = {
    "Cargo.toml": "gpt-sovits-rs",
    "Cargo.lock": "gpt-sovits-rs",
    "experiments/wasm-sovits/Cargo.lock": "gpt-sovits-rs",
}
NPM_PACKAGES = {
    "mcp/package.json": "gpt-sovits-mcp",
    "mcp/.claude-plugin/plugin.json": "gpt-sovits",
}
MARKETPLACE_FILES = [
    ".claude-plugin/marketplace.json",
]


def next_tag(request):
    bumps = ("major", "minor", "patch")
    if request in bumps:
        tags = subprocess.check_output(["git", "tag", "--merged", "HEAD"], text=True)
        versions = [tuple(map(int, m.groups())) for t in tags.splitlines()
                    if (m := STABLE.fullmatch(t))]
        if not versions:
            sys.exit("No stable tag found on this history. Fetch tags or specify X.Y.Z.")
        version = list(max(versions))
        index = bumps.index(request)
        version[index] += 1
        version[index + 1:] = [0] * (2 - index)
        request = ".".join(map(str, version))
    tag = "v" + request
    if not STABLE.fullmatch(tag):
        sys.exit("Expected patch, minor, major, or X.Y.Z without leading zeros.")
    if subprocess.check_output(["git", "tag", "--list", tag]):
        sys.exit(f"Tag {tag} already exists.")
    return tag


def stamp(tag):
    if not STABLE.fullmatch(tag):
        sys.exit(f"Invalid release tag {tag!r}. Expected vX.Y.Z.")
    updates = {}
    for name, package in PACKAGES.items():
        path = Path(name)
        text = path.read_text(encoding="utf-8")
        prefix = f'name = "{package}"\nversion = "'
        source = prefix + '0.0.0-dev"'
        if text.count(source) != 1:
            sys.exit(f"Expected one development version for {package} in {path}.")
        updates[path] = text.replace(source, prefix + tag[1:] + '"')
    for name, package in NPM_PACKAGES.items():
        path = Path(name)
        text = path.read_text(encoding="utf-8")
        prefix = f'  "name": "{package}",\n  "version": "'
        source = prefix + '0.0.0-dev"'
        if text.count(source) != 1:
            sys.exit(f"Expected one development version for {package} in {path}.")
        updates[path] = text.replace(source, prefix + tag[1:] + '"')
    for name in MARKETPLACE_FILES:
        path = Path(name)
        text = path.read_text(encoding="utf-8")
        source = '"version": "0.0.0-dev"'
        if text.count(source) != 1:
            sys.exit(f"Expected one development version in {path}.")
        updates[path] = text.replace(source, f'"version": "{tag[1:]}"')
    for path, text in updates.items():
        path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--stamp":
        stamp(sys.argv[2])
    elif len(sys.argv) == 2:
        print(next_tag(sys.argv[1]))
    else:
        sys.exit("Usage: release-version.py patch|minor|major|X.Y.Z or --stamp vX.Y.Z")
