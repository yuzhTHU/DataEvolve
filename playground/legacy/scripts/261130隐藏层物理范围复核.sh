#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../../.."
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 venv/bin/python -m playground.legacy.scripts.261130隐藏层物理范围复核 "$@"
