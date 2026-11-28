#!/usr/bin/env bash
set -eu
out=${1:-"results/scripts/261128全量指标测速/$(date +%y%m%d-%H%M%S)-full"}
src=scripts/kg_benchmark
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
bench() { venv/bin/python scripts/261128全量指标测速.py "$1" "$out"; }

bench numpy
nvcc -ccbin "${CUDAHOSTCXX:-g++-12}" -arch="${CUDA_ARCH:-sm_89}" -O3 --shared -Xcompiler=-fPIC "$src/bounds.cu" -o "$out/cuda.so"
bench cuda
gcc -shared -fPIC -O3 -march=native -fopenmp "$src/bounds.c" -o "$out/aot.so" -lm
bench aot
"${RUSTC:-rustc}" --crate-type cdylib -O -C target-cpu=native "$src/bounds.rs" -o "$out/rust.so"
bench rust
bench objectives
bench revisits
