#!/usr/bin/env bash
# Isolated TabDDPM environment (synthcity pins torch 2.2 and numpy < 2, which
# conflict with the main project environment).  requirements-tabddpm.lock is
# the CPU lock used locally; requirements-tabddpm-gpu.lock is resolved from the
# same requirements with CUDA torch and is used by the Kaggle kernel.
#
#   scripts/setup_tabddpm_env.sh             # create/sync .venv-tabddpm/ from the lock
#   scripts/setup_tabddpm_env.sh --lock      # re-resolve requirements-tabddpm.lock
#   export TP_TABDDPM_PYTHON=$PWD/.venv-tabddpm/bin/python
set -euo pipefail
cd "$(dirname "$0")/.."
INDEX=(--extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match)

if [[ "${1:-}" == "--lock" ]]; then
    # CPU lock (local) and CUDA lock (Kaggle GPU) from the same requirements.
    uv pip compile requirements-tabddpm.in -o requirements-tabddpm.lock \
        --python-version 3.11 --python-platform x86_64-manylinux_2_28 "${INDEX[@]}"
    uv pip compile requirements-tabddpm.in -o requirements-tabddpm-gpu.lock \
        --python-version 3.11 --python-platform x86_64-manylinux_2_28 \
        --extra-index-url https://download.pytorch.org/whl/cu121 \
        --index-strategy unsafe-best-match
    exit 0
fi

ENV_DIR="${1:-.venv-tabddpm}"
[[ -d "$ENV_DIR" ]] || uv venv -p 3.11 "$ENV_DIR"
uv pip sync --python "$ENV_DIR/bin/python" requirements-tabddpm.lock "${INDEX[@]}"
echo "TabDDPM environment ready: export TP_TABDDPM_PYTHON=$PWD/$ENV_DIR/bin/python"
