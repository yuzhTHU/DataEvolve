#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 venv/bin/python -m scripts.261130符号回归斜率上界 "$@"
