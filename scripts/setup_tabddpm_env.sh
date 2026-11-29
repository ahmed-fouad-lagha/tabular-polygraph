#!/usr/bin/env bash
# Create the isolated TabDDPM environment (synthcity pins torch 2.2, which
# conflicts with the main project environment).  CPU-only torch is used.
#
#   scripts/setup_tabddpm_env.sh            # creates .venv-tabddpm/
#   export TP_TABDDPM_PYTHON=$PWD/.venv-tabddpm/bin/python
set -euo pipefail
cd "$(dirname "$0")/.."
ENV_DIR="${1:-.venv-tabddpm}"
uv venv -p 3.11 "$ENV_DIR"
VIRTUAL_ENV="$PWD/$ENV_DIR" uv pip install \
    -r requirements-tabddpm.lock \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    --index-strategy unsafe-best-match
echo "TabDDPM environment ready: export TP_TABDDPM_PYTHON=$PWD/$ENV_DIR/bin/python"
