#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../../.."
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 venv/bin/python -u -m playground.legacy.scripts.261129多尺度复访上界 "$@"
