// SPDX-License-Identifier: Apache-2.0

#pragma once

// The MXFP4 Host Form's CPU kernel (K-BF16, 005-SSD-STREAMING/MXFP4-KERNEL-BENCH) over Coded Form pages
// (docs/formats.md § Coded Pack, Page layout), and the activation rounding it takes. Only mxfp4_kernels.cpp is
// compiled with AVX-512 BF16: callers check require_mxfp4_cpu_features first.
//
// A tile row tr of W [N, K] (32 outputs) is computed for n activation rows by 8-row W-groups with vdpbf16ps; each
// row takes the same instruction sequence whatever the other rows of the call, so its bits do not depend on them.

#include <cstddef>

namespace ttiom::host::detail::mxfp4 {

constexpr int page_bytes = 1088;  // two tiles

// Bytes of one activation row of K values: K bf16 values, natural order (act_quant's values, exact in bf16).
constexpr std::size_t act_bytes(int K) { return static_cast<std::size_t>(K) * 2; }

// Rounds n_vals fp32 values (a multiple of 32) to bf16, then act_quant (kernel.py, scale_fmt ue8m0, block 32) into
// out (act_bytes(n_vals)): the float path. The bf16 step is the identity on bf16-exact values such as h.
void quantize_row(const float* v, int n_vals, std::byte* out);
// The values quantize_row wrote, as fp32.
void act_values(const std::byte* act, int n_vals, float* dst);

// h = bf16(weight · silu(min(bf16(g), limit)) · clamp(bf16(u), ±limit)) for 32 values (AVX-512 exp, ~1 ulp).
void h_block(const float* g, const float* u, float weight, float limit, float* h);

// The 32 outputs of tile row tr of the matrix at mat (ct = K / 32) for n_rows ≥ 1 rows: out[r] gets 32 floats from
// acts[r] (act_bytes(K)).
void rows_dot(const std::byte* mat, int ct, int tr, int n_rows, const std::byte* const* acts, float* const* out);

// All N outputs (N a multiple of 32) for n_rows rows through rows_dot: the matrix entry of the ggml check.
void matmul_rows(const std::byte* mat, int N, int K, int n_rows, const std::byte* const* acts, float* const* out);

}  // namespace ttiom::host::detail::mxfp4
