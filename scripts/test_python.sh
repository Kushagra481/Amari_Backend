#!/usr/bin/env bash
# Bridge and integration tests. The latter need a GPU and TUM fr1_desk and are skipped otherwise.
# Arguments go to pytest, for example `tests/test_bridge.py`.
set -euo pipefail
ROOT="${AMARI_MONOGS_HOME:-$HOME/amari-monogs}"
cd "$(dirname "${BASH_SOURCE[0]}")/.."
[ $# -gt 0 ] || set -- tests
PYTHONDONTWRITEBYTECODE=1 "$ROOT/venv/bin/python" -m pytest -q -p no:cacheprovider "$@"
