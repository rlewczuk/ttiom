// SPDX-License-Identifier: Apache-2.0

#include "emulation.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <stdexcept>
#include <thread>

#include "act_quant.hpp"

namespace ttiom::test::devexp {

namespace {

// fn(begin, end) over [0, n) in contiguous chunks on up to 16 threads.
template <class Fn>
void parallel_for(int n, Fn&& fn) {
    const int threads = std::clamp(static_cast<int>(std::thread::hardware_concurrency()), 1, 16);
    const int chunk = (n + threads - 1) / threads;
    std::vector<std::thread> pool;
    for (int begin = 0; begin < n; begin += chunk) {
        pool.emplace_back([&fn, begin, end = std::min(n, begin + chunk)] { fn(begin, end); });
    }
    for (std::thread& t : pool) {
        t.join();
    }
}

// sum_k a[k] b[k] in fp32, 16 partial sums added in a fixed order.
[[gnu::always_inline]] inline float dot(const float* a, const float* b, int n) {
    float acc[16] = {};
    int k = 0;
    for (; k + 16 <= n; k += 16) {
        for (int i = 0; i < 16; ++i) {
            acc[i] += a[k + i] * b[k + i];
        }
    }
    for (; k < n; ++k) {
        acc[0] += a[k] * b[k];
    }
    float sum = 0.0F;
    for (const float v : acc) {
        sum += v;
    }
    return sum;
}

// No clones under ThreadSanitizer: target_clones makes an ifunc, whose resolver runs during ld.so relocation, before
// the TSan runtime is initialised, and the instrumented resolver segfaults. The TSan build runs the SSE2 loop.
#if defined(__SANITIZE_THREAD__)
#define TTIOM_GEMM_CLONES
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define TTIOM_GEMM_CLONES
#endif
#endif
#ifndef TTIOM_GEMM_CLONES
#define TTIOM_GEMM_CLONES __attribute__((target_clones("avx512f", "avx2", "default")))
#endif

// gemm's columns [begin, end), with dot inlined. Cloned for AVX-512 and AVX2 (~4x the SSE2 build's speed): dot's 16
// partial sums are 16 independent lanes and nothing is contracted (-ffp-contract=off), so each clone gives the bits
// of the "default" one, which runs on CPUs without them and under valgrind.
TTIOM_GEMM_CLONES void gemm_columns(const float* in, int m, const Matrix& w, float* out, int begin, int end) {
    for (int n = begin; n < end; ++n) {
        const float* wn = w.row(n);
        for (int r = 0; r < m; ++r) {
            out[static_cast<std::size_t>(r) * w.rows + n] = dot(in + static_cast<std::size_t>(r) * w.cols, wn, w.cols);
        }
    }
}

// out[r, n] = sum_k in[r, k] W[n, k] for the m rows of in, on threads over n.
void gemm(const float* in, int m, const Matrix& w, float* out) {
    parallel_for(w.rows, [&](int begin, int end) { gemm_columns(in, m, w, out, begin, end); });
}

float silu(float v) { return v / (1.0F + std::exp(-v)); }

}  // namespace

std::vector<float> pick_outputs(std::span<const float> x, std::span<const Pick> picks, int dim) {
    if (dim <= 0 || x.size() % dim != 0) {
        throw std::invalid_argument("devexp::pick_outputs: x is not [rows, dim]");
    }
    std::vector<float> out(picks.size() * dim);
    // Per expert, its picks' rows at once.
    std::map<const Expert*, std::vector<std::size_t>> by_expert;
    for (std::size_t i = 0; i < picks.size(); ++i) {
        if (picks[i].row < 0 || static_cast<std::size_t>(picks[i].row) >= x.size() / dim) {
            throw std::out_of_range("devexp::pick_outputs: pick row outside x");
        }
        const Expert& e = *picks[i].ffn;
        if (e.gate.cols != dim || e.up.cols != dim || e.down.rows != dim || e.up.rows != e.gate.rows ||
            e.down.cols != e.gate.rows) {
            throw std::invalid_argument("devexp::pick_outputs: expert shapes do not match dim");
        }
        by_expert[picks[i].ffn].push_back(i);
    }
    for (const auto& [ffn, which] : by_expert) {
        const int m = static_cast<int>(which.size());
        const int inter = ffn->gate.rows;
        std::vector<float> in(static_cast<std::size_t>(m) * dim);
        for (int r = 0; r < m; ++r) {
            std::copy_n(
                x.data() + static_cast<std::size_t>(picks[which[r]].row) * dim,
                dim,
                in.data() + static_cast<std::size_t>(r) * dim);
        }
        std::vector<float> gate(static_cast<std::size_t>(m) * inter);
        std::vector<float> up(gate.size());
        gemm(in.data(), m, ffn->gate, gate.data());
        gemm(in.data(), m, ffn->up, up.data());
        std::vector<float> h(gate.size());
        for (int r = 0; r < m; ++r) {
            const float weight = picks[which[r]].weight;
            for (int n = 0; n < inter; ++n) {
                const std::size_t i = static_cast<std::size_t>(r) * inter + n;
                const float g = std::min(round_bf16(gate[i]), kSwigluLimit);
                const float u = std::clamp(round_bf16(up[i]), -kSwigluLimit, kSwigluLimit);
                h[i] = round_bf16(weight * (silu(g) * u));
            }
        }
        const std::vector<float> h_fp8 = act_quant_fp8(std::span<const float>(h));
        std::vector<float> y(static_cast<std::size_t>(m) * dim);
        gemm(h_fp8.data(), m, ffn->down, y.data());
        for (int r = 0; r < m; ++r) {
            std::copy_n(y.data() + static_cast<std::size_t>(r) * dim, dim, out.data() + which[r] * dim);
        }
    }
    return out;
}

std::vector<float> row_sums(int rows, std::span<const Pick> picks, std::span<const float> outputs, int dim) {
    if (outputs.size() != picks.size() * dim) {
        throw std::invalid_argument("devexp::row_sums: outputs do not match the picks");
    }
    std::vector<std::size_t> order(picks.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::stable_sort(
        order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return picks[a].expert < picks[b].expert; });
    std::vector<float> sums(static_cast<std::size_t>(rows) * dim, 0.0F);
    for (const std::size_t i : order) {
        float* row = sums.data() + static_cast<std::size_t>(picks[i].row) * dim;
        const float* y = outputs.data() + i * dim;
        for (int n = 0; n < dim; ++n) {
            row[n] += y[n];
        }
    }
    return sums;
}

}  // namespace ttiom::test::devexp
