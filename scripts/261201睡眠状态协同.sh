#!/usr/bin/env bash
root=$(cd -- "$(dirname -- "$0")/.." && pwd) || exit 1
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 exec "$root/venv/bin/python" "$root/scripts/261201睡眠状态协同.py" "$@"
