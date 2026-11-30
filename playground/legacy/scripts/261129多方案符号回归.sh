#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../../.."
# This host already has a matching PySR/Julia installation in the sibling project.
shared_env="../../45-MechanismDiscoveryBench/MechanismDiscoveryBench/venv"
if [[ -z "${PYSR_PYTHON:-}" && -x "$shared_env/bin/python" ]]; then
    export PYSR_PYTHON="$(cd "$shared_env" && pwd)/bin/python"
    export PYTHON_JULIACALL_PROJECT="${PYTHON_JULIACALL_PROJECT:-$(cd "$shared_env/julia_env" && pwd)}"
    export PYTHON_JULIACALL_EXE="${PYTHON_JULIACALL_EXE:-$(command -v julia)}"
fi
export PYTHON_JULIACALL_HANDLE_SIGNALS=yes JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec venv/bin/python -m playground.legacy.scripts.261129多方案符号回归 "$@"
