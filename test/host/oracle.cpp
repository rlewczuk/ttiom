// SPDX-License-Identifier: Apache-2.0

#include "oracle.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <thread>

#include "ggml/ref_dequant.h"
#include "host/kernels.hpp"

namespace ttiom::test::host {

namespace hd = ttiom::host::detail;

void dequantize_weight_row(int type, const void* row, float* out, int k) {
    switch (type) {
        case hd::type_iq2_xxs: dequantize_row_iq2_xxs(row, out, k); return;
        case hd::type_iq2_xs: dequantize_row_iq2_xs(row, out, k); return;
        case hd::type_iq2_s: dequantize_row_iq2_s(row, out, k); return;
        case hd::type_iq3_xxs: dequantize_row_iq3_xxs(row, out, k); return;
        default: throw std::invalid_argument("dequantize_weight_row: unknown type");
    }
}

void dequantize_q8k(const void* blocks, int k_blocks, double* out) {
    const auto* p = static_cast<const std::byte*>(blocks);
    for (int b = 0; b < k_blocks; ++b, p += hd::q8k_block_bytes) {
        float d = 0.0F;
        std::memcpy(&d, p, sizeof d);
        const auto* qs = reinterpret_cast<const std::int8_t*>(p + 4);
        for (int j = 0; j < hd::qk_k; ++j) {
            out[b * hd::qk_k + j] = static_cast<double>(d) * qs[j];
        }
    }
}

void oracle_matmul_f64(
    int type,
    const void* weights,
    std::size_t row_bytes,
    int k_blocks,
    int c0,
    int c1,
    int n_rows,
    const double* x,
    double* out) {
    const int k = k_blocks * hd::qk_k;
    const int n_cols = c1 - c0;
    const auto columns = [&](int begin, int end) {
        std::vector<float> wf(static_cast<std::size_t>(k));
        std::vector<double> w(static_cast<std::size_t>(k));
        for (int c = begin; c < end; ++c) {
            dequantize_weight_row(
                type, static_cast<const std::byte*>(weights) + static_cast<std::size_t>(c) * row_bytes, wf.data(), k);
            std::copy(wf.begin(), wf.end(), w.begin());
            for (int r = 0; r < n_rows; ++r) {
                const double* xr = x + static_cast<std::size_t>(r) * static_cast<std::size_t>(k);
                double acc[4] = {0, 0, 0, 0};  // four chains: fp64 keeps the error negligible
                for (int i = 0; i < k; i += 4) {
                    acc[0] += w[i] * xr[i];
                    acc[1] += w[i + 1] * xr[i + 1];
                    acc[2] += w[i + 2] * xr[i + 2];
                    acc[3] += w[i + 3] * xr[i + 3];
                }
                out[static_cast<std::size_t>(r) * static_cast<std::size_t>(n_cols) + (c - c0)] =
                    (acc[0] + acc[1]) + (acc[2] + acc[3]);
            }
        }
    };
    const int threads = std::max(1, std::min<int>(static_cast<int>(std::thread::hardware_concurrency()), n_cols / 16));
    std::vector<std::thread> pool;
    pool.reserve(static_cast<std::size_t>(threads));
    for (int t = 0; t < threads; ++t) {
        pool.emplace_back(columns, c0 + n_cols * t / threads, c0 + n_cols * (t + 1) / threads);
    }
    for (auto& th : pool) {
        th.join();
    }
}

void oracle_matmul(
    int type,
    const void* weights,
    std::size_t row_bytes,
    int k_blocks,
    int c0,
    int c1,
    int n_rows,
    const void* const* x,
    double* out) {
    const std::size_t k = static_cast<std::size_t>(k_blocks) * hd::qk_k;
    std::vector<double> xd(static_cast<std::size_t>(n_rows) * k);
    for (int r = 0; r < n_rows; ++r) {
        dequantize_q8k(x[r], k_blocks, xd.data() + static_cast<std::size_t>(r) * k);
    }
    oracle_matmul_f64(type, weights, row_bytes, k_blocks, c0, c1, n_rows, xd.data(), out);
}

double rel_l2(const float* got, const double* want, std::size_t n) {
    double num = 0.0;
    double den = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double e = static_cast<double>(got[i]) - want[i];
        num += e * e;
        den += want[i] * want[i];
    }
    return den == 0.0 ? std::sqrt(num) : std::sqrt(num / den);
}

}  // namespace ttiom::test::host
