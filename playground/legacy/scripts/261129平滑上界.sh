#!/usr/bin/env bash
cd "$(dirname "$0")/../../.." || exit 1
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 exec venv/bin/python -m playground.legacy.scripts.261129平滑上界 "$@"
