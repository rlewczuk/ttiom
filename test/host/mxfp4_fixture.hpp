// SPDX-License-Identifier: Apache-2.0

#pragma once

// The mxfp4 suites' synthetic Coded Form records and the ggml check (findings § Error bound, float path) shared with
// the model test.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "emulation.hpp"
#include "record_fixture.hpp"

namespace ttiom::test::host {

inline constexpr int mxfp4_layers = 2;
inline constexpr int mxfp4_experts = 16;
inline constexpr std::size_t mxfp4_matrix_bytes = 6266880;  // 5,760 pages
inline constexpr std::size_t mxfp4_record_bytes = 3 * mxfp4_matrix_bytes;

// 2 layers × 16 experts, real dimensions: per layer one page set per matrix from devexp::make_coded_pages (scale bytes
// 117-127); expert e's matrices are those pages rotated by 3e mod Rt whole tile rows (devexp::Matrix::shifted by 32
// times that), its record gate | up | down back to back in 4 KiB-aligned memory. Built once per process (≈ 0.9 GB).
class Mxfp4Records {
public:
    static const Mxfp4Records& get();
    const std::byte* record(int layer, int expert) const;
    // Expert e's fp32 weights (devexp's decode of the same pages).
    const ttiom::test::devexp::Expert& expert(int layer, int e) const;

private:
    Mxfp4Records();
    std::unique_ptr<AlignedBytes> records_;
    std::vector<ttiom::test::devexp::Expert> experts_;  // layer × experts
};

// Seeded bf16-exact rows of K values: normal times scale, times 2^(b mod 13 − 6) per block b of 32.
std::vector<float> mxfp4_rows(int n_rows, int K, double scale, std::uint64_t seed);

struct GgmlCheck {
    double worst = 0;  // max |y − y_ggml| ÷ bound
    long outputs = 0;  // checked
    long over = 0;     // outputs over their bound
};

// The ggml check of one matrix (pages mat, weights w [N, K]) on n_rows rows x (bf16-exact): the kernel's
// mxfp4::matmul_rows over all n_rows at once, or with edge_only only its first and last tile row (rows_dot, the same
// path), against quantize_row_q8_0_ref + ggml_vec_dot_mxfp4_q8_0_generic on the pages as block_mxfp4 rows, with
// |y − y_ggml| ≤ Σ_b (ε_b + ε′_b) ‖w_b‖₁ + 2 K 2⁻²⁴ Σ_k |w_k x_k|. The reference runs on 16 threads.
GgmlCheck ggml_check(
    const std::byte* mat, const ttiom::test::devexp::Matrix& w, std::span<const float> x, int n_rows, bool edge_only);

}  // namespace ttiom::test::host
