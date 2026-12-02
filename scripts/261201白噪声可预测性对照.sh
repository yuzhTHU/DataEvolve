#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 exec venv/bin/python -m scripts.261201白噪声可预测性对照 "$@"
