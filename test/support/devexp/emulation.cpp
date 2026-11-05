// SPDX-License-Identifier: Apache-2.0

#include "emulation.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <numeric>
#include <stdexcept>
#include <thread>

#include <tt-metalium/bfloat4.hpp>
#include <tt-metalium/bfloat8.hpp>
#include <tt_stl/span.hpp>

#include "act_quant.hpp"

namespace ttiom::test::devexp {

namespace {

constexpr int kTile = 32;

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
float dot(const float* a, const float* b, int n) {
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

// out[r, n] = sum_k in[r, k] W[n, k] for the m rows of in, on threads over n.
void gemm(const float* in, int m, const Matrix& w, float* out) {
    parallel_for(w.rows, [&](int begin, int end) {
        for (int n = begin; n < end; ++n) {
            const float* wn = w.row(n);
            for (int r = 0; r < m; ++r) {
                out[static_cast<std::size_t>(r) * w.rows + n] =
                    dot(in + static_cast<std::size_t>(r) * w.cols, wn, w.cols);
            }
        }
    });
}

float silu(float v) { return v / (1.0F + std::exp(-v)); }

}  // namespace

Matrix unpack(std::span<const std::byte> pages, TensixFormat format, int rows, int cols) {
    if (rows % kTile != 0 || cols % kTile != 0 || pages.size() % 4 != 0) {
        throw std::invalid_argument("devexp::unpack: shape not in whole tiles");
    }
    if (format != TensixFormat::bfp8_b && format != TensixFormat::bfp4_b) {
        throw std::invalid_argument("devexp::unpack: only bfp8_b and bfp4_b slots");
    }
    const int tiles = (rows / kTile) * (cols / kTile);
    const std::size_t page = tile_bytes(format);
    if (pages.size() != static_cast<std::size_t>(tiles) * page) {
        throw std::invalid_argument("devexp::unpack: page bytes do not match the shape and format");
    }
    auto data = std::make_shared<std::vector<float>>(static_cast<std::size_t>(rows) * cols);
    const int tiles_per_row = cols / kTile;
    // The unpackers create tt-metal's MetalContext on first use, which opens the cluster and takes UMD's chip
    // mutex on that thread; one tile on the calling thread first keeps that off a short-lived worker (at exit
    // another thread would unlock it: "pthread_mutex_unlock failed ... CHIP_IN_USE"). Tiles are independent: then
    // chunks of them unpack on threads.
    if (tiles > 0) {
        std::vector<std::uint32_t> one(page / 4);
        std::memcpy(one.data(), pages.data(), page);
        (void)(format == TensixFormat::bfp8_b
                   ? unpack_bfp8_tiles_into_float_vec(ttsl::make_const_span(one), true, false)
                   : unpack_bfp4_tiles_into_float_vec(ttsl::make_const_span(one), true, false));
    }
    parallel_for(tiles, [&](int begin, int end) {
        std::vector<std::uint32_t> words(static_cast<std::size_t>(end - begin) * page / 4);
        std::memcpy(words.data(), pages.data() + static_cast<std::size_t>(begin) * page, words.size() * 4);
        const std::vector<float> tiled =
            format == TensixFormat::bfp8_b
                ? unpack_bfp8_tiles_into_float_vec(ttsl::make_const_span(words), true, false)
                : unpack_bfp4_tiles_into_float_vec(ttsl::make_const_span(words), true, false);
        for (int t = begin; t < end; ++t) {
            const int tr = t / tiles_per_row;
            const int tc = t % tiles_per_row;
            for (int i = 0; i < kTile; ++i) {
                std::memcpy(
                    data->data() + static_cast<std::size_t>(tr * kTile + i) * cols +
                        static_cast<std::size_t>(tc) * kTile,
                    tiled.data() + static_cast<std::size_t>(t - begin) * kTile * kTile +
                        static_cast<std::size_t>(i) * kTile,
                    kTile * sizeof(float));
            }
        }
    });
    return {std::move(data), rows, cols, 0};
}

void round_fp4_per16(std::span<float> w) {
    if (w.size() % 16 != 0) {
        throw std::invalid_argument("devexp::round_fp4_per16: the size is not a multiple of 16");
    }
    for (std::size_t i = 0; i < w.size(); i += 16) {
        float amax = 0.0F;
        for (std::size_t j = i; j < i + 16; ++j) {
            amax = std::max(amax, std::fabs(w[j]));
        }
        if (amax == 0.0F) {
            continue;
        }
        const float scale = std::exp2(std::ceil(std::log2(amax / 6.0F)));
        for (std::size_t j = i; j < i + 16; ++j) {
            const float q = std::fabs(w[j]) / scale;  // <= 6
            const float e2m1 = q < 2.0F   ? std::nearbyint(q * 2.0F) / 2.0F
                               : q < 4.0F ? std::nearbyint(q)
                                          : std::nearbyint(q / 2.0F) * 2.0F;
            w[j] = std::copysign(std::min(e2m1, 6.0F) * scale, w[j]);
        }
    }
}

std::vector<std::byte> pack(std::span<const float> w, TensixFormat format, int rows, int cols) {
    if (rows % kTile != 0 || cols % kTile != 0 || w.size() != static_cast<std::size_t>(rows) * cols) {
        throw std::invalid_argument("devexp::pack: shape not in whole tiles");
    }
    // Each tile's values row-major, the tiles row by row (row_major_input = true).
    std::vector<float> tiled(w.size());
    const int tiles_per_row = cols / kTile;
    for (std::size_t t = 0; t < tiled.size() / (static_cast<std::size_t>(kTile) * kTile); ++t) {
        const int tr = static_cast<int>(t) / tiles_per_row;
        const int tc = static_cast<int>(t) % tiles_per_row;
        for (int i = 0; i < kTile; ++i) {
            std::memcpy(
                tiled.data() + t * kTile * kTile + static_cast<std::size_t>(i) * kTile,
                w.data() + static_cast<std::size_t>(tr * kTile + i) * cols + static_cast<std::size_t>(tc) * kTile,
                kTile * sizeof(float));
        }
    }
    std::vector<std::uint32_t> words;
    if (format == TensixFormat::bfp8_b) {
        words = pack_as_bfp8_tiles<float>(ttsl::make_const_span(tiled), true, false);
    } else if (format == TensixFormat::bfp4_b) {
        words = pack_as_bfp4_tiles<float>(ttsl::make_const_span(tiled), true, false);
    } else {
        throw std::invalid_argument("devexp::pack: only bfp8_b and bfp4_b slots");
    }
    std::vector<std::byte> bytes(words.size() * 4);
    std::memcpy(bytes.data(), words.data(), bytes.size());
    return bytes;
}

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
