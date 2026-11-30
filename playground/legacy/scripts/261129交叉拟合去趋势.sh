#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../../.."
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 venv/bin/python -u -m playground.legacy.scripts.261129交叉拟合去趋势 "$@"
