#!/usr/bin/env bash
root=$(cd -- "$(dirname -- "$0")/.." && pwd) || exit 1
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 exec "$root/venv/bin/python" "$root/scripts/261201非重叠波形增量.py" "$@"
