#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>

// One lane per column; adjacent reads are coalesced. Each tile covers 256 rows.
__global__ void partial_bounds(const float *x, size_t rows, size_t cols, float *lo, float *hi) {
    size_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= cols) return;
    size_t first = size_t(blockIdx.y) * 256;
    float a = INFINITY, b = -INFINITY;
    for (size_t row = first; row < first + 256 && row < rows; ++row) {
        float v = x[row * cols + col];
        if (!isfinite(v)) { a = b = NAN; break; }
        a = fminf(a, v);
        b = fmaxf(b, v);
    }
    size_t pos = size_t(blockIdx.y) * cols + col;
    lo[pos] = a;
    hi[pos] = b;
}

__global__ void finish_bounds(float *lo, float *hi, size_t tiles, size_t cols) {
    size_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= cols) return;
    float a = INFINITY, b = -INFINITY;
    for (size_t k = 0; k < tiles; ++k) {
        size_t i = k * cols + col;
        if (!isfinite(lo[i])) { a = b = NAN; break; }
        a = fminf(a, lo[i]);
        b = fmaxf(b, hi[i]);
    }
    lo[col] = a;
    hi[col] = b;
}

extern "C" int bounds(const float *host, size_t rows, size_t cols, float *low, float *high) {
    size_t tiles = (rows + 255) / 256, bytes = rows * cols * sizeof(float);
    dim3 grid((cols + 255) / 256, tiles);
    float *x = nullptr, *lo = nullptr, *hi = nullptr;
    cudaError_t err;
#define CHECK(call) do { err = (call); if (err != cudaSuccess) goto done; } while (0)
    CHECK(cudaMalloc(&x, bytes));
    CHECK(cudaMalloc(&lo, tiles * cols * sizeof(float)));
    CHECK(cudaMalloc(&hi, tiles * cols * sizeof(float)));
    CHECK(cudaMemcpy(x, host, bytes, cudaMemcpyHostToDevice));
    partial_bounds<<<grid, 256>>>(x, rows, cols, lo, hi);
    CHECK(cudaGetLastError());
    finish_bounds<<<grid.x, 256>>>(lo, hi, tiles, cols);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(low, lo, cols * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(high, hi, cols * sizeof(float), cudaMemcpyDeviceToHost));
done:
    cudaFree(hi);
    cudaFree(lo);
    cudaFree(x);
    return static_cast<int>(err);
}
