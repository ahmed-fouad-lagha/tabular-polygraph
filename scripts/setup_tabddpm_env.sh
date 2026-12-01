#!/usr/bin/env bash
# Isolated TabDDPM environment (synthcity pins torch 2.2 and numpy < 2, which
# conflict with the main project environment).  CPU-only torch locally; the
# Kaggle kernel installs the same lock with the CUDA build of torch.
#
#   scripts/setup_tabddpm_env.sh             # create/sync .venv-tabddpm/ from the lock
#   scripts/setup_tabddpm_env.sh --lock      # re-resolve requirements-tabddpm.lock
#   export TP_TABDDPM_PYTHON=$PWD/.venv-tabddpm/bin/python
set -euo pipefail
cd "$(dirname "$0")/.."
INDEX=(--extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match)

if [[ "${1:-}" == "--lock" ]]; then
    uv pip compile requirements-tabddpm.in -o requirements-tabddpm.lock \
        --python-version 3.11 "${INDEX[@]}"
    exit 0
fi

ENV_DIR="${1:-.venv-tabddpm}"
[[ -d "$ENV_DIR" ]] || uv venv -p 3.11 "$ENV_DIR"
uv pip sync --python "$ENV_DIR/bin/python" requirements-tabddpm.lock "${INDEX[@]}"
echo "TabDDPM environment ready: export TP_TABDDPM_PYTHON=$PWD/$ENV_DIR/bin/python"
