// SPDX-License-Identifier: Apache-2.0

#include "mxfp4_fixture.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <thread>

#include "coded.hpp"
#include "ggml/ref_mxfp4.h"
#include "host/mxfp4_kernels.hpp"
#include "synthetic.hpp"

namespace ttiom::test::host {

namespace devexp = ttiom::test::devexp;
namespace mx = ttiom::host::detail::mxfp4;

namespace {

constexpr int dims[3][2] = {{2304, 5120}, {2304, 5120}, {5120, 2304}};  // N, K of gate, up, down

float bf16r(float v) {
    std::uint32_t b = 0;
    std::memcpy(&b, &v, 4);
    b = (b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000U;
    std::memcpy(&v, &b, 4);
    return v;
}

// Stored nibble of W[n, k] from the pages (docs/formats.md § Page layout) and the block's exponent byte e = s + 1.
int nibble(const std::byte* mat, int ct, int n, int k) {
    const int tr = n / 32, tc = k / 32, i = n % 32, j = k % 32;
    const int t = tr * ct + tc;
    const auto* c = reinterpret_cast<const std::uint8_t*>(mat) + static_cast<std::size_t>(t >> 1) * mx::page_bytes +
                    static_cast<std::ptrdiff_t>(t & 1) * 576;
    const int f = 2 * (i / 16) + j / 16, fr = i % 16, b = (j % 16) / 2;
    const int byte = c[128 * f + 8 * fr + b];
    return (j & 1) != 0 ? byte >> 4 : byte & 15;
}
int exp_byte(const std::byte* mat, int ct, int n, int k) {
    const int t = (n / 32) * ct + k / 32;
    return reinterpret_cast<const std::uint8_t*>(
        mat)[static_cast<std::size_t>(t >> 1) * mx::page_bytes + 512 + static_cast<std::size_t>(t & 1) * 32 + n % 32];
}

// Row n of the matrix as ggml block_mxfp4s: e = exp byte − 1, qs[j] = element j | element j + 16 << 4, with the
// checkpoint's nibbles (the page's 5 ↔ 6 swap undone).
void ggml_row(const std::byte* mat, int K, int n, std::uint8_t* out) {
    const auto unmap = [](int q) { return (q & 7) == 5 ? q + 1 : (q & 7) == 6 ? q - 1 : q; };
    for (int b = 0; b < K / 32; ++b) {
        std::uint8_t* blk = out + static_cast<std::size_t>(b) * 17;
        blk[0] = static_cast<std::uint8_t>(exp_byte(mat, K / 32, n, 32 * b) - 1);
        for (int j = 0; j < 16; ++j) {
            blk[1 + j] = static_cast<std::uint8_t>(
                unmap(nibble(mat, K / 32, n, 32 * b + j)) | unmap(nibble(mat, K / 32, n, 32 * b + 16 + j)) << 4);
        }
    }
}

double fp16_value(std::uint16_t h) {
    const int ex = (h >> 10) & 31, mant = h & 1023;
    const double v = ex == 0 ? std::ldexp(mant, -24) : std::ldexp(1024 + mant, ex - 25);
    return (h & 0x8000) != 0 ? -v : v;
}

template <class F>
void on_threads(int n, F&& f) {
    std::atomic<int> next{0};
    std::vector<std::thread> threads;
    threads.reserve(16);
    for (int t = 0; t < 16; ++t) {
        threads.emplace_back([&] {
            for (int i; (i = next.fetch_add(1)) < n;) {
                f(i);
            }
        });
    }
    for (auto& t : threads) {
        t.join();
    }
}

}  // namespace

const Mxfp4Records& Mxfp4Records::get() {
    static const Mxfp4Records records;
    return records;
}

Mxfp4Records::Mxfp4Records() :
    records_(std::make_unique<AlignedBytes>(mxfp4_record_bytes * mxfp4_layers * mxfp4_experts)),
    experts_(static_cast<std::size_t>(mxfp4_layers * mxfp4_experts)) {
    std::vector<std::thread> threads;
    for (int l = 0; l < mxfp4_layers; ++l) {
        for (int m = 0; m < 3; ++m) {
            threads.emplace_back([this, l, m] {
                const int N = dims[m][0], K = dims[m][1];
                const auto pages = devexp::make_coded_pages(N, K, 0x3F40000ULL + static_cast<std::uint64_t>(l * 3 + m));
                const devexp::Matrix w = devexp::decode_coded(pages, N, K);
                const int rt = N / 32;
                const std::size_t row_bytes = static_cast<std::size_t>(K / 64) * mx::page_bytes;  // one tile row
                for (int e = 0; e < mxfp4_experts; ++e) {
                    const int by = 3 * e % rt;
                    auto* dst = const_cast<std::byte*>(record(l, e)) + static_cast<std::size_t>(m) * mxfp4_matrix_bytes;
                    const std::size_t head = static_cast<std::size_t>(rt - by) * row_bytes;
                    std::memcpy(dst, pages.data() + static_cast<std::size_t>(by) * row_bytes, head);
                    std::memcpy(dst + head, pages.data(), static_cast<std::size_t>(by) * row_bytes);
                    devexp::Expert& x =
                        experts_[static_cast<std::size_t>(l) * mxfp4_experts + static_cast<std::size_t>(e)];
                    (m == 0 ? x.gate : m == 1 ? x.up : x.down) = w.shifted(32 * by);
                }
            });
        }
    }
    for (auto& t : threads) {
        t.join();
    }
}

const std::byte* Mxfp4Records::record(int layer, int expert) const {
    return records_->data() + static_cast<std::size_t>(layer * mxfp4_experts + expert) * mxfp4_record_bytes;
}

const devexp::Expert& Mxfp4Records::expert(int layer, int e) const {
    return experts_.at(static_cast<std::size_t>(layer) * mxfp4_experts + static_cast<std::size_t>(e));
}

std::vector<float> mxfp4_rows(int n_rows, int K, double scale, std::uint64_t seed) {
    Rng rng(seed);
    std::vector<float> x(static_cast<std::size_t>(n_rows) * K);
    for (std::size_t i = 0; i < x.size(); ++i) {
        const int b = static_cast<int>(i % static_cast<std::size_t>(K)) / 32;
        x[i] = bf16r(static_cast<float>(scale * rng.normal() * std::ldexp(1.0, b % 13 - 6)));
    }
    return x;
}

GgmlCheck ggml_check(
    const std::byte* mat, const devexp::Matrix& w, std::span<const float> x, int n_rows, bool edge_only) {
    const int N = w.rows, K = w.cols, nb = K / 32;
    if (x.size() < static_cast<std::size_t>(n_rows) * K) {
        throw std::invalid_argument("ggml_check: x too short");
    }
    // The kernel's activations and outputs.
    const std::size_t ab = mx::act_bytes(K);
    std::vector<std::byte> acts(ab * static_cast<std::size_t>(n_rows));
    std::vector<const std::byte*> ap(static_cast<std::size_t>(n_rows));
    std::vector<float> y(static_cast<std::size_t>(n_rows) * N, std::nanf(""));
    std::vector<float*> yp(static_cast<std::size_t>(n_rows));
    for (int r = 0; r < n_rows; ++r) {
        ap[r] = acts.data() + ab * r;
        yp[r] = y.data() + static_cast<std::size_t>(r) * N;
    }
    on_threads(
        n_rows, [&](int r) { mx::quantize_row(x.data() + static_cast<std::size_t>(r) * K, K, acts.data() + ab * r); });
    std::vector<int> tile_rows;
    if (edge_only) {
        tile_rows = {0, N / 32 - 1};
        std::vector<float*> op(static_cast<std::size_t>(n_rows));
        for (const int tr : tile_rows) {
            for (int r = 0; r < n_rows; ++r) {
                op[r] = yp[r] + std::ptrdiff_t{32} * tr;
            }
            mx::rows_dot(mat, K / 32, tr, n_rows, ap.data(), op.data());
        }
    } else {
        for (int tr = 0; tr < N / 32; ++tr) {
            tile_rows.push_back(tr);
        }
        mx::matmul_rows(mat, N, K, n_rows, ap.data(), yp.data());
    }
    std::vector<int> outs;
    for (const int tr : tile_rows) {
        for (int i = 0; i < 32; ++i) {
            outs.push_back(32 * tr + i);
        }
    }
    // The matrix's checked rows as ggml blocks, and their per-block ‖w_b‖₁.
    const std::size_t gb = static_cast<std::size_t>(nb) * 17;
    std::vector<std::uint8_t> gm(outs.size() * gb);
    std::vector<double> l1(outs.size() * nb);
    on_threads(static_cast<int>(outs.size()), [&](int o) {
        ggml_row(mat, K, outs[o], gm.data() + o * gb);
        const float* wr = w.row(outs[o]);
        for (int b = 0; b < nb; ++b) {
            double s = 0;
            for (int j = 0; j < 32; ++j) {
                s += std::fabs(static_cast<double>(wr[32 * b + j]));
            }
            l1[static_cast<std::size_t>(o) * nb + b] = s;
        }
    });
    std::vector<double> worst(static_cast<std::size_t>(n_rows), 0.0);
    std::vector<long> over(static_cast<std::size_t>(n_rows), 0);
    on_threads(n_rows, [&](int r) {
        const float* xr = x.data() + static_cast<std::size_t>(r) * K;
        std::vector<std::uint8_t> q8(static_cast<std::size_t>(nb) * 34);
        quantize_row_q8_0_ref(xr, q8.data(), K);
        std::vector<float> a(static_cast<std::size_t>(K));
        mx::act_values(acts.data() + ab * r, K, a.data());
        std::vector<double> eps(static_cast<std::size_t>(nb));
        for (int b = 0; b < nb; ++b) {
            double e = 0, amax = 0;
            for (int j = 0; j < 32; ++j) {
                e = std::max(e, std::fabs(static_cast<double>(xr[32 * b + j]) - a[32 * b + j]));
                amax = std::max(amax, std::fabs(static_cast<double>(xr[32 * b + j])));
            }
            std::uint16_t dh = 0;
            std::memcpy(&dh, q8.data() + std::size_t{34} * b, 2);
            const auto d = static_cast<double>(static_cast<float>(amax) / 127.0F);
            eps[static_cast<std::size_t>(b)] = e + 0.5 * d + std::fabs(d - fp16_value(dh)) * 127;
        }
        for (std::size_t o = 0; o < outs.size(); ++o) {
            float yg = 0;
            ggml_vec_dot_mxfp4_q8_0_generic(K, &yg, 0, gm.data() + o * gb, 0, q8.data(), 0, 1);
            const float* wr = w.row(outs[o]);
            double bound = 0, wx = 0;
            for (int k = 0; k < K; ++k) {
                wx += std::fabs(static_cast<double>(wr[k]) * xr[k]);
            }
            for (int b = 0; b < nb; ++b) {
                bound += eps[static_cast<std::size_t>(b)] * l1[o * nb + b];
            }
            bound += 2.0 * K * std::ldexp(1.0, -24) * wx;
            const double err = std::fabs(static_cast<double>(y[static_cast<std::size_t>(r) * N + outs[o]]) - yg);
            const double ratio = bound > 0 ? err / bound : (err == 0 ? 0 : 1e30);
            worst[static_cast<std::size_t>(r)] =
                std::max(worst[static_cast<std::size_t>(r)], std::isnan(ratio) ? 1e30 : ratio);
            over[static_cast<std::size_t>(r)] += ratio > 1 || std::isnan(ratio) ? 1 : 0;
        }
    });
    GgmlCheck c;
    for (int r = 0; r < n_rows; ++r) {
        c.worst = std::max(c.worst, worst[static_cast<std::size_t>(r)]);
        c.over += over[static_cast<std::size_t>(r)];
    }
    c.outputs = static_cast<long>(outs.size()) * n_rows;
    return c;
}

}  // namespace ttiom::test::host
