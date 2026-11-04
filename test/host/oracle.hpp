// SPDX-License-Identifier: Apache-2.0

#pragma once

// The fp64 oracle: weights from ggml's reference dequantizers (test/host/ggml/),
// activations dequantized from the same Q8_K blocks the kernels see, sums in fp64.

#include <cstddef>
#include <vector>

namespace ttiom::test::host {

// One weight row of k values to fp32 (exact: every IQ weight is a short product).
void dequantize_weight_row(int type, const void* row, float* out, int k);

// k_blocks Q8_K blocks to k_blocks * 256 doubles (d · q).
void dequantize_q8k(const void* blocks, int k_blocks, double* out);

// out[r * (c1 - c0) + c - c0] = Σ_k W[c][k] · x_r[k] in fp64, for the weights and
// Q8_K rows as kernels.hpp's MatmulRows describes them; spread over threads.
void oracle_matmul(
    int type,
    const void* weights,
    std::size_t row_bytes,
    int k_blocks,
    int c0,
    int c1,
    int n_rows,
    const void* const* x,
    double* out);

// The same over activation rows already in fp64 (n_rows × k_blocks · 256).
void oracle_matmul_f64(
    int type,
    const void* weights,
    std::size_t row_bytes,
    int k_blocks,
    int c0,
    int c1,
    int n_rows,
    const double* x,
    double* out);

// ‖got − want‖ / ‖want‖ over n values.
double rel_l2(const float* got, const double* want, std::size_t n);

}  // namespace ttiom::test::host
