#!/usr/bin/env bash
set -eu
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-16} OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
exec venv/bin/python -u scripts/261128全量搜索耗时.py "$@"
