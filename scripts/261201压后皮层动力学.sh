#!/usr/bin/env bash
root=$(cd -- "$(dirname -- "$0")/.." && pwd) || exit 1
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 exec "$root/venv/bin/python" "$root/scripts/261201压后皮层动力学.py" "$@"
