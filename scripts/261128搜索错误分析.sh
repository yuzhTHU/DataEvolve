#!/bin/sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 exec venv/bin/python scripts/261128搜索错误分析.py "$@"
