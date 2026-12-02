#!/usr/bin/env bash
root=$(cd -- "$(dirname -- "$0")/.." && pwd) || exit 1
OPENBLAS_NUM_THREADS=6 OMP_NUM_THREADS=6 exec "$root/venv/bin/python" "$root/scripts/261201空间增量筛选.py" "$@"
