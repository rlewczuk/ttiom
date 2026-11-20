// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "host/cpu_features.hpp"
#include "host/ggml/iq_vec_dot.h"
#include "host/kernels.hpp"
#include "host_test.hpp"
#include "oracle.hpp"
#include "synthetic.hpp"

namespace hd = ttiom::host::detail;
using ttiom::test::host::block_bytes;
using ttiom::test::host::fill_random_blocks;
using ttiom::test::host::oracle_matmul;
using ttiom::test::host::random_q8k_rows;
using ttiom::test::host::rel_l2;
using ttiom::test::host::Rng;
using ttiom::test::host::same_bits;
using ttiom::test::host::type_name;

namespace {

constexpr int all_types[] = {hd::type_iq2_xxs, hd::type_iq2_xs, hd::type_iq2_s, hd::type_iq3_xxs};

struct Case {
    int type;
    int k;
    int n_rows;
};

// Output columns [64, 192) of a 192-row weight slab: two TILED_MMID_GROUP groups at an
// offset. Rows are passed in reverse order, and each output row has its own buffer
// with a gap behind it, so strides and row pointers are exercised.
struct Fixture {
    static constexpr int n = 192;
    static constexpr int c0 = 64;
    static constexpr int c1 = 192;
    static constexpr int width = c1 - c0;

    Case c;
    std::vector<std::byte> weights;
    std::size_t row_bytes;
    std::vector<std::byte> x;
    std::vector<const void*> x_rows;
    std::vector<std::vector<float>> y;
    std::vector<float*> y_rows;
    void* workspace;

    explicit Fixture(Case cs) : c(cs) {
        Rng rng(
            0x51ED + static_cast<std::uint64_t>(c.type) * 1000 + static_cast<std::uint64_t>(c.k) +
            static_cast<std::uint64_t>(c.n_rows) * 7);
        const int k_blocks = c.k / hd::qk_k;
        row_bytes = static_cast<std::size_t>(k_blocks) * block_bytes(c.type);
        weights.resize(row_bytes * n);
        fill_random_blocks(c.type, weights.data(), static_cast<std::size_t>(k_blocks) * n, rng);
        x = random_q8k_rows(c.n_rows, c.k, 1.0, rng);
        const std::size_t x_row_bytes = static_cast<std::size_t>(k_blocks) * hd::q8k_block_bytes;
        for (int r = c.n_rows - 1; r >= 0; --r) {
            x_rows.push_back(x.data() + static_cast<std::size_t>(r) * x_row_bytes);
        }
        y.assign(static_cast<std::size_t>(c.n_rows), std::vector<float>(width + 3, -7.0F));
        for (auto& row : y) {
            y_rows.push_back(row.data());
        }
        workspace = std::aligned_alloc(64, hd::matmul_workspace_bytes());
    }
    ~Fixture() { std::free(workspace); }
    Fixture(const Fixture&) = delete;
    Fixture& operator=(const Fixture&) = delete;

    void run(bool tiled, bool accumulate = false) { run_rows(0, c.n_rows, tiled, y_rows.data(), accumulate); }

    // Rows [first, first + n) of x into out[0, n), on the given path.
    void run_rows(int first, int n, bool tiled, float* const* out, bool accumulate = false) {
        hd::matmul_rows(hd::MatmulRows{
            c.type,
            weights.data(),
            row_bytes,
            c.k / hd::qk_k,
            c0,
            c1,
            n,
            x_rows.data() + first,
            out,
            accumulate,
            tiled,
            workspace});
    }

    std::vector<double> oracle() const {
        std::vector<double> want(static_cast<std::size_t>(c.n_rows) * width);
        oracle_matmul(c.type, weights.data(), row_bytes, c.k / hd::qk_k, c0, c1, c.n_rows, x_rows.data(), want.data());
        return want;
    }
};

void check_against_oracle(Case c, bool tiled) {
    const std::string type = type_name(c.type);
    CAPTURE(type);
    CAPTURE(c.k);
    CAPTURE(c.n_rows);
    Fixture f(c);
    f.run(tiled);
    const auto want = f.oracle();
    double worst = 0.0;
    for (int r = 0; r < c.n_rows; ++r) {
        const auto& row = f.y[static_cast<std::size_t>(r)];
        worst = std::max(
            worst, rel_l2(row.data(), want.data() + static_cast<std::size_t>(r) * Fixture::width, Fixture::width));
        // the columns behind the range stay untouched
        CHECK(row[Fixture::width] == -7.0F);
    }
    CAPTURE(worst);
    CHECK(worst <= 1e-5);
}

using VecDot = void (*)(int, float*, std::size_t, const void*, std::size_t, const void*, std::size_t, int);

VecDot ggml_vec_dot(int type) {
    switch (type) {
        case hd::type_iq2_xxs: return ggml_vec_dot_iq2_xxs_q8_K;
        case hd::type_iq2_xs: return ggml_vec_dot_iq2_xs_q8_K;
        case hd::type_iq2_s: return ggml_vec_dot_iq2_s_q8_K;
        case hd::type_iq3_xxs: return ggml_vec_dot_iq3_xxs_q8_K;
        default: return nullptr;
    }
}

// Every 4-bit scale of a block at 15: the scale fields of IQ2_XXS and IQ3_XXS are the
// top nibbles of their sign words, IQ2_XS and IQ2_S keep 8 scale bytes at the end.
void set_max_scales(int type, std::byte* block) {
    const auto top_nibbles = [&](std::size_t first, std::size_t stride, int n) {
        for (int i = 0; i < n; ++i) {
            block[first + stride * static_cast<std::size_t>(i)] |= std::byte{0xf0};
        }
    };
    switch (type) {
        case hd::type_iq2_xxs: top_nibbles(2 + 7, 8, 8); break;
        case hd::type_iq3_xxs: top_nibbles(66 + 3, 4, 8); break;
        case hd::type_iq2_xs: std::memset(block + 66, 0xff, 8); break;
        case hd::type_iq2_s: std::memset(block + 74, 0xff, 8); break;
        default: FAIL("unknown type");
    }
}

// A block_q8_K with every value at ±127 (the largest |q8| quantize_row_q8_K_ref gives).
void set_extreme_q8(std::byte* block, Rng& rng) {
    const float d = 0.01F;
    std::memcpy(block, &d, sizeof d);
    std::int16_t bsums[16] = {};
    for (int j = 0; j < hd::qk_k; ++j) {
        const std::int8_t q = (rng.next() & 1U) != 0 ? 127 : -127;
        std::memcpy(block + 4 + j, &q, 1);
        bsums[j / 16] = static_cast<std::int16_t>(bsums[j / 16] + q);
    }
    std::memcpy(block + 4 + hd::qk_k, bsums, sizeof bsums);
}

// The vec_dot path (matmul_rows without tiled) against ggml_vec_dot_<type>_q8_K called
// directly, compared bit for bit per output: weights of random bytes with random finite fp16 d
// (subnormals included) and every 5th block at max scales; 64 Q8_K rows of
// quantize_q8k, row 60 and block 0 of row 62 at ±127; the last 1-9, 15-17, 33 and 64 rows
// (one row group to several, with a short last one). Returns the differing outputs.
int vec_dot_mismatches(int type, int k, std::uint64_t seed) {
    Rng rng(seed * 0x9E37 + static_cast<std::uint64_t>(type) * 131 + static_cast<std::uint64_t>(k));
    const int k_blocks = k / hd::qk_k;
    const int n = k == 5120 ? 64 : 128;
    const std::size_t bb = block_bytes(type);
    const std::size_t row_bytes = static_cast<std::size_t>(k_blocks) * bb;
    const std::size_t n_blocks = static_cast<std::size_t>(k_blocks) * static_cast<std::size_t>(n);
    std::vector<std::byte> w(row_bytes * static_cast<std::size_t>(n));
    fill_random_blocks(type, w.data(), n_blocks, rng);
    for (std::size_t b = 0; b < n_blocks; ++b) {
        auto d = static_cast<std::uint16_t>(rng.next());
        if (((d >> 10) & 0x1fU) == 0x1fU) {
            d = static_cast<std::uint16_t>(d & ~0x0400U);  // no inf or NaN
        }
        std::memcpy(w.data() + b * bb, &d, 2);
        if (b % 5 == 0) {
            set_max_scales(type, w.data() + b * bb);
        }
    }
    constexpr int max_rows = 64;
    constexpr int extreme_row = max_rows - 4;
    auto x = random_q8k_rows(max_rows, k, 1.0, rng);
    const std::size_t x_row_bytes = static_cast<std::size_t>(k_blocks) * hd::q8k_block_bytes;
    for (int b = 0; b < k_blocks; ++b) {
        set_extreme_q8(x.data() + extreme_row * x_row_bytes + static_cast<std::size_t>(b) * hd::q8k_block_bytes, rng);
    }
    set_extreme_q8(x.data() + (extreme_row + 2) * x_row_bytes, rng);
    std::vector<const void*> x_rows;
    x_rows.reserve(max_rows);
    for (int r = 0; r < max_rows; ++r) {
        x_rows.push_back(x.data() + static_cast<std::size_t>(r) * x_row_bytes);
    }
    const VecDot dot = ggml_vec_dot(type);
    struct Range {
        int c0, c1;
    };
    const Range ranges[] = {{0, n}, {13, 14}, {7, 7 + 37}};
    int mismatches = 0;
    for (const int rows : {1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 33, 64}) {
        const int first = max_rows - rows;  // row 60 is in from 4 rows on, row 62 from 2
        for (const Range rg : ranges) {
            const int width = rg.c1 - rg.c0;
            for (const bool accumulate : {false, true}) {
                std::vector<std::vector<float>> y(static_cast<std::size_t>(rows));
                std::vector<float*> y_rows;
                for (auto& row : y) {
                    row.resize(static_cast<std::size_t>(width) + 1);
                    for (auto& v : row) {
                        v = static_cast<float>(rng.normal());
                    }
                    y_rows.push_back(row.data());
                }
                const auto before = y;
                hd::matmul_rows(hd::MatmulRows{
                    type,
                    w.data(),
                    row_bytes,
                    k_blocks,
                    rg.c0,
                    rg.c1,
                    rows,
                    x_rows.data() + first,
                    y_rows.data(),
                    accumulate,
                    false,
                    nullptr});
                for (int r = 0; r < rows; ++r) {
                    const auto& got = y[static_cast<std::size_t>(r)];
                    const auto& old = before[static_cast<std::size_t>(r)];
                    for (int c = rg.c0; c < rg.c1; ++c) {
                        float s = 0.0F;
                        dot(k, &s, 0, w.data() + static_cast<std::size_t>(c) * row_bytes, 0, x_rows[first + r], 0, 1);
                        const auto j = static_cast<std::size_t>(c - rg.c0);
                        const float want = accumulate ? old[j] + s : s;
                        mismatches +=
                            std::bit_cast<std::uint32_t>(want) == std::bit_cast<std::uint32_t>(got[j]) ? 0 : 1;
                    }
                    // the column behind the range stays untouched
                    mismatches += std::bit_cast<std::uint32_t>(got[static_cast<std::size_t>(width)]) ==
                                          std::bit_cast<std::uint32_t>(old[static_cast<std::size_t>(width)])
                                      ? 0
                                      : 1;
                }
            }
        }
    }
    return mismatches;
}

}  // namespace

TEST_SUITE("kernels") {
    TEST_CASE(
        "the MXFP4 CPU check names the first missing of AVX512 F, BW, DQ, VL and BF16, and not VNNI or VPOPCNTDQ") {
        hd::CpuFeatures all;
        all.avx512f = all.avx512bw = all.avx512dq = all.avx512vl = all.avx512bf16 = true;
        CHECK(hd::missing_mxfp4_cpu_feature(all) == nullptr);
        const std::pair<bool hd::CpuFeatures::*, const char*> needed[] = {
            {&hd::CpuFeatures::avx512f, "AVX512F"},
            {&hd::CpuFeatures::avx512bw, "AVX512BW"},
            {&hd::CpuFeatures::avx512dq, "AVX512DQ"},
            {&hd::CpuFeatures::avx512vl, "AVX512VL"},
            {&hd::CpuFeatures::avx512bf16, "AVX512_BF16"},
        };
        for (const auto& [flag, name] : needed) {
            CAPTURE(name);
            hd::CpuFeatures f = all;
            f.*flag = false;
            REQUIRE(hd::missing_mxfp4_cpu_feature(f) != nullptr);
            CHECK(std::string(hd::missing_mxfp4_cpu_feature(f)) == name);
            const hd::ScopedCpuFeatures scoped(f);
            const std::string want = std::string("who: the CPU lacks ") + name;
            CHECK_THROWS_WITH_AS(
                hd::require_mxfp4_cpu_features("who"), doctest::Contains(want.c_str()), std::runtime_error);
        }
        hd::CpuFeatures no_bf16 = all;
        no_bf16.avx512bf16 = false;
        no_bf16.avx512dq = false;
        CHECK(std::string(hd::missing_mxfp4_cpu_feature(no_bf16)) == "AVX512DQ");
        const hd::ScopedCpuFeatures scoped(all);  // no VNNI, VPOPCNTDQ, AVX2
        CHECK_NOTHROW(hd::require_mxfp4_cpu_features("who"));
    }

    TEST_CASE(
        "the own vec_dot kernels give ggml's vec_dot bits: 1-64 rows, K 256/2304/5120, column ranges, accumulate") {
        for (const int type : all_types) {
            for (const int k : {256, 2304, 5120}) {
                for (std::uint64_t seed = 1; seed <= 3; ++seed) {
                    const std::string name = type_name(type);
                    CAPTURE(name);
                    CAPTURE(k);
                    CAPTURE(seed);
                    CHECK(vec_dot_mismatches(type, k, seed) == 0);
                }
            }
        }
    }

    TEST_CASE("same_bits compares bit patterns: -0 differs from 0, a NaN equals itself") {
        const float nan = std::numeric_limits<float>::quiet_NaN();
        const std::vector<float> zero{0.0F};
        const std::vector<float> minus_zero{-0.0F};
        const std::vector<float> row{1.0F, -0.0F};
        const std::vector<float> nans{nan};
        CHECK_FALSE(same_bits(zero, minus_zero));
        CHECK(same_bits(row, row));
        CHECK(same_bits(nans, std::vector<float>{nan}));
        CHECK_FALSE(same_bits(row, std::vector<float>{1.0F}));
    }

    TEST_CASE("the single-row path (vec_dot) matches the fp64 oracle") {
        for (const int type : all_types) {
            for (const int k : {2304, 5120}) {
                for (const int rows : {1, 7}) {
                    check_against_oracle({type, k, rows}, false);
                }
            }
        }
    }

    TEST_CASE("the tiled path matches the fp64 oracle") {
        for (const int type : all_types) {
            for (const int k : {2304, 5120}) {
                // 260: a second window of 4 rows, still on the tiled path
                for (const int rows : {8, 16, 33, 256, 260, 300}) {
                    check_against_oracle({type, k, rows}, true);
                }
            }
        }
    }

    TEST_CASE("an expert takes one path for all its rows: from tiled_min_rows on the tiled one") {
        CHECK_FALSE(hd::tiled_for(1));
        CHECK_FALSE(hd::tiled_for(hd::tiled_min_rows - 1));
        CHECK(hd::tiled_for(hd::tiled_min_rows));
        // the own vec_dots won at every bench case, up to 256 rows (docs/PERF.md § Host kernels)
        CHECK_FALSE(hd::tiled_for(260));
    }

    TEST_CASE("a tiled window computes its rows bit for bit as a call of those rows alone, unlike the vec_dots") {
        // The FFN relies on this: a row's result depends only on the path its expert takes.
        for (const int type : all_types) {
            const std::string name = type_name(type);
            CAPTURE(name);
            Fixture f({type, 2304, 260});
            f.run(true);
            constexpr int tail = 260 - hd::tiled_max_rows;
            std::vector<std::vector<float>> alone(tail, std::vector<float>(Fixture::width));
            std::vector<std::vector<float>> dots(tail, std::vector<float>(Fixture::width));
            std::vector<float*> alone_rows;
            std::vector<float*> dot_rows;
            for (int i = 0; i < tail; ++i) {
                alone_rows.push_back(alone[static_cast<std::size_t>(i)].data());
                dot_rows.push_back(dots[static_cast<std::size_t>(i)].data());
            }
            f.run_rows(hd::tiled_max_rows, tail, true, alone_rows.data());
            f.run_rows(hd::tiled_max_rows, tail, false, dot_rows.data());
            bool same_as_alone = true;
            bool same_as_dots = true;
            for (int i = 0; i < tail; ++i) {
                const std::size_t row = static_cast<std::size_t>(hd::tiled_max_rows) + static_cast<std::size_t>(i);
                // f.y's rows have a gap behind the window's columns.
                const auto got = std::span<const float>(f.y[row]).first(Fixture::width);
                same_as_alone = same_as_alone && same_bits(got, alone[static_cast<std::size_t>(i)]);
                same_as_dots = same_as_dots && same_bits(got, dots[static_cast<std::size_t>(i)]);
            }
            CHECK(same_as_alone);
            CHECK_FALSE(same_as_dots);
        }
    }

    TEST_CASE("accumulate adds the stored result to the output") {
        for (const int type : all_types) {
            for (const auto& [rows, tiled] : {std::pair{1, false}, {16, false}, {16, true}, {33, true}}) {
                const std::string name = type_name(type);
                CAPTURE(name);
                CAPTURE(rows);
                CAPTURE(tiled);
                Fixture f({type, 2304, rows});
                f.run(tiled);
                const auto stored = f.y;
                for (auto& row : f.y) {
                    for (int j = 0; j < Fixture::width; ++j) {
                        row[static_cast<std::size_t>(j)] = 0.25F * static_cast<float>(j - 50);
                    }
                }
                const auto before = f.y;
                f.run(tiled, true);
                bool exact = true;
                for (std::size_t r = 0; r < f.y.size(); ++r) {
                    for (std::size_t j = 0; j < Fixture::width; ++j) {
                        exact = exact && f.y[r][j] == before[r][j] + stored[r][j];
                    }
                }
                CHECK(exact);
            }
        }
    }
}
