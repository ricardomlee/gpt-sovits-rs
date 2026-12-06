#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
out=${1:?Usage: bash site/build.sh OUTPUT_DIRECTORY [WASM_PKG_DIRECTORY]}
pkg=${2:-"$root/experiments/wasm-sovits/web/pkg"}

# Explicit allowlist driven by site/manifest.json: never publish repo internals, voices, or models.
node - "$root" "$out" "$pkg" <<'JS'
const fs = require('node:fs');
const path = require('node:path');

const [root, out, pkg] = process.argv.slice(2);
const manifest = JSON.parse(fs.readFileSync(path.join(root, 'site', 'manifest.json'), 'utf8'));

for (const file of manifest.wasm) {
  const full = path.join(pkg, file);
  if (!fs.existsSync(full) || fs.statSync(full).size === 0) {
    process.stderr.write(`Missing browser artifact: ${full}. See site/README.md.\n`);
    process.exit(1);
  }
}

if (fs.existsSync(out) && fs.readdirSync(out).length > 0) {
  process.stderr.write(`Refusing nonempty output directory: ${out}\n`);
  process.exit(1);
}

for (const { src, dest } of manifest.static) {
  const sourcePath = path.join(root, src);
  const destPath = path.join(out, dest);
  fs.mkdirSync(path.dirname(destPath), { recursive: true });
  fs.copyFileSync(sourcePath, destPath);
}

for (const file of manifest.wasm) {
  const destPath = path.join(out, 'lab', 'pkg', file);
  fs.mkdirSync(path.dirname(destPath), { recursive: true });
  fs.copyFileSync(path.join(pkg, file), destPath);
}

fs.writeFileSync(path.join(out, '.nojekyll'), '');
JS
