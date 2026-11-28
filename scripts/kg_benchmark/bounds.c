#include <math.h>
#include <omp.h>
#include <stddef.h>
#include <stdlib.h>

// Each worker streams contiguous frames. The working sets are two column vectors.
int bounds(const float *x, size_t rows, size_t cols, float *low, float *high) {
    int workers = rows < 8 ? (int)rows : 8;
    float *tmp = malloc(2 * workers * cols * sizeof(float));
    if (!tmp) return 1;
    int invalid = 0;
    #pragma omp parallel for num_threads(workers) reduction(|:invalid)
    for (int w = 0; w < workers; ++w) {
        float *lo = tmp + 2 * w * cols, *hi = lo + cols;
        for (size_t j = 0; j < cols; ++j) { lo[j] = INFINITY; hi[j] = -INFINITY; }
        for (size_t i = rows*w/workers; i < rows*(w+1)/workers; ++i) {
            const float *row = x + i*cols;
            #pragma omp simd reduction(|:invalid)
            for (size_t j = 0; j < cols; ++j) {
                float v = row[j];
                invalid |= !isfinite(v);
                lo[j] = v < lo[j] ? v : lo[j];
                hi[j] = v > hi[j] ? v : hi[j];
            }
        }
    }
    for (size_t j = 0; j < cols; ++j) {
        float a = INFINITY, b = -INFINITY;
        for (int w = 0; w < workers; ++w) {
            a = fminf(a, tmp[2*w*cols+j]);
            b = fmaxf(b, tmp[(2*w+1)*cols+j]);
        }
        low[j] = invalid ? NAN : a;
        high[j] = invalid ? NAN : b;
    }
    free(tmp);
    return 0;
}
