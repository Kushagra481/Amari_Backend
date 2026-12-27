#!/usr/bin/env bash
# Builds the Python module and installs it into the MonoGS environment.
set -euo pipefail
ROOT="${AMARI_MONOGS_HOME:-$HOME/amari-monogs}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -x "$ROOT/rust/bin/cargo" ]; then export PATH="$ROOT/rust/bin:$PATH"; fi
export PATH="$HOME/.local/bin:$PATH" CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$ROOT/target}"
cd "$REPO/crates/amari-bridge"
rm -rf "$ROOT/wheels"
"$ROOT/venv/bin/maturin" build --release -q -i "$ROOT/venv/bin/python" --out "$ROOT/wheels"
VIRTUAL_ENV="$ROOT/venv" uv pip install -q --force-reinstall --no-deps "$ROOT"/wheels/amari-*.whl
"$ROOT/venv/bin/python" -c "import amari; print('amari', amari.__version__)"
