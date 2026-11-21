// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <algorithm>
#include <iterator>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "alloc_hook.hpp"
#include "ffn_fixture.hpp"
#include "host/cpu_features.hpp"
#include "host_test.hpp"
#include "meta_gguf.hpp"
#include "synthetic.hpp"
#include "ttiom/host/cold_expert_ffn.hpp"

using ttiom::host::ColdExpertFfn;
using ttiom::host::ColdPick;
using ttiom::host::ThreadPool;
using ttiom::host::ThreadPoolOptions;
namespace hd = ttiom::host::detail;
namespace th = ttiom::test::host;

namespace {

constexpr std::size_t row_values = th::hidden;

// Scales x so that well over 10% of gate values exceed 10 and of up values ±10.
constexpr double x_scale = 0.4;

ThreadPool& test_pool() {
    static ThreadPool pool(th::pool_options(8));
    return pool;
}

std::vector<float> run_ffn(ColdExpertFfn& ffn, int layer, const th::Batch& b) {
    std::vector<float> y(static_cast<std::size_t>(b.n_rows) * th::hidden, 123.0F);
    ffn.run(layer, b.x, b.n_rows, b.picks, y);
    return y;
}

void check_layer(ColdExpertFfn& ffn, int layer, const th::Batch& b, bool check_clamps) {
    const std::string types =
        std::string(th::type_name(th::pairings[layer].gate_up)) + "/" + th::type_name(th::pairings[layer].down);
    CAPTURE(types);
    CAPTURE(b.n_rows);
    const auto y = run_ffn(ffn, layer, b);
    const auto want = th::oracle_ffn(layer, b);
    const auto e = th::row_errors(y, want, b);
    CAPTURE(e.mean);
    CAPTURE(e.max);
    CAPTURE(want.gate_over);
    CAPTURE(want.up_over);
    MESSAGE(
        types << " rows " << b.n_rows << ": mean " << e.mean << " max " << e.max << " gate>10 " << want.gate_over
              << " |up|>10 " << want.up_over);
    CHECK(e.mean <= 1e-4);
    CHECK(e.max <= 1e-2);
    CHECK(e.empty_rows_zero);
    if (check_clamps) {
        CHECK(want.gate_over >= 0.10);
        CHECK(want.up_over >= 0.10);
    }
}

}  // namespace

TEST_SUITE("ffn") {
    TEST_CASE("decode: one row with 6 experts matches the fp64 oracle, for every type pairing") {
        ColdExpertFfn ffn(th::SyntheticModel::get().source(), test_pool(), 512);
        for (int layer = 0; layer < 4; ++layer) {
            check_layer(ffn, layer, th::decode_batch(100 + static_cast<std::uint64_t>(layer), x_scale), false);
        }
    }

    // ~3.3 s quiet (load 14-16), 5.5 s at load ~22-29 (7.0 s before the oracle's block claiming), ~21 s at load
    // 60-80 and 43.7 s once at load ~22 with io full avg60 ~12; the fp64 oracle is ~2/3 of it, the engine's kernels
    // ~0.5 s; no faster version keeps its coverage, the only multi-expert check at every row count 1-64 with the
    // clamps active (002-ENGINE/SLOW-UNDER-LOAD-REASONS, 003-SERVER/HOSTEXP-FFN-BATCH-512-43S-AT-LOAD-22).
    TEST_CASE("batch: 512 rows over 64 experts match the fp64 oracle, with the clamps active") {
        ColdExpertFfn ffn(th::SyntheticModel::get().source(), test_pool(), 512);
        for (int layer = 0; layer < 4; ++layer) {
            check_layer(ffn, layer, th::prefill_batch(200 + static_cast<std::uint64_t>(layer), x_scale), true);
        }
    }
}

TEST_SUITE("ffn") {
    // ~1.6 s quiet (load 5-9), up to 5.2 s at load ~25-36 before the faster oracle; no faster version keeps its
    // coverage, phase 2's second window on all 4 layers (002-ENGINE/SLOW-UNDER-LOAD-REASONS,
    // 002-ENGINE/FFN-260-ROWS-UNDER-LOAD).
    TEST_CASE("an expert with 260 rows (two windows) matches the fp64 oracle") {
        ColdExpertFfn ffn(th::SyntheticModel::get().source(), test_pool(), 512);
        for (int layer = 0; layer < 4; ++layer) {
            check_layer(ffn, layer, th::skewed_batch(250 + static_cast<std::uint64_t>(layer), x_scale), false);
        }
    }

    TEST_CASE("on the tiled path every row of an expert takes it, a short last window too") {
        // A row's result depends only on its expert's path (test_kernels), so rows 255-262
        // of a 263-row expert (the last 7 in a second window) equal the same rows run as an
        // 8-row expert, bit for bit. A vec_dot slip shows only where it flips a Q8_K
        // rounding of h, hence several seeds. The tiled path is forced: no expert reaches
        // tiled_min_rows (kernels.hpp).
        ColdExpertFfn ffn(th::SyntheticModel::get().source(), test_pool(), 512);
        const th::ScopedPath tiled(hd::Path::tiled);
        constexpr int rows = 263;
        constexpr std::size_t first = rows - 8;
        int differing = 0;
        for (int layer = 0; layer < 4; ++layer) {
            for (std::uint64_t seed = 0; seed < 3; ++seed) {
                const auto big =
                    th::one_expert_batch(260 + 10 * seed + static_cast<std::uint64_t>(layer), x_scale, rows, 9);
                th::Batch small;
                small.n_rows = 8;
                small.x.assign(big.x.begin() + static_cast<std::ptrdiff_t>(first * row_values), big.x.end());
                for (int i = 0; i < small.n_rows; ++i) {
                    small.picks.push_back({i, 9, big.picks[first + static_cast<std::size_t>(i)].weight});
                }
                const auto y_big = run_ffn(ffn, layer, big);
                const auto y_small = run_ffn(ffn, layer, small);
                for (int i = 0; i < small.n_rows; ++i) {
                    const std::size_t row = first + static_cast<std::size_t>(i);
                    const auto got = std::span(y_big).subspan(row * row_values, row_values);
                    const auto want = std::span(y_small).subspan(static_cast<std::size_t>(i) * row_values, row_values);
                    differing += th::same_bits(got, want) ? 0 : 1;
                }
            }
        }
        CHECK(differing == 0);
    }

    TEST_CASE("the own vec_dot kernels give the ggml vec_dots' bits: decode and 1-64 rows per expert, every pairing") {
        // 64 rows; the i-th expert (10 + 3i) has rows 0..n_i - 1, n_i one of 1-9, 15-17,
        // 33 and 64: one row group to several, with a short last one.
        constexpr int row_counts[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 33, 64};
        static_assert(row_counts[std::size(row_counts) - 1] < hd::tiled_min_rows);
        th::Batch small;
        small.n_rows = 64;
        th::Rng rng(500);
        small.x.resize(static_cast<std::size_t>(small.n_rows) * row_values);
        for (auto& v : small.x) {
            v = static_cast<float>(x_scale * rng.normal());
        }
        for (std::size_t i = 0; i < std::size(row_counts); ++i) {
            for (int r = 0; r < row_counts[i]; ++r) {
                small.picks.push_back({r, 10 + 3 * static_cast<int>(i), static_cast<float>(rng.uniform(0.1, 0.6))});
            }
        }
        ColdExpertFfn ffn(th::SyntheticModel::get().source(), test_pool(), 64);
        int differing = 0;
        for (int layer = 0; layer < 4; ++layer) {
            for (const auto& b : {th::decode_batch(510 + static_cast<std::uint64_t>(layer), x_scale), small}) {
                const auto own = run_ffn(ffn, layer, b);
                std::vector<float> ggml;
                {
                    const th::ScopedGgmlVecDots forced;
                    ggml = run_ffn(ffn, layer, b);
                }
                differing += th::same_bits(own, ggml) ? 0 : 1;
            }
        }
        CHECK(differing == 0);
    }

    TEST_CASE("experts of 16 and 260 rows take the vec_dots: the ggml vec_dots' bits, over two windows too") {
        ColdExpertFfn ffn(th::SyntheticModel::get().source(), test_pool(), 512);
        int differing = 0;
        for (int layer = 0; layer < 4; ++layer) {
            for (const int rows : {16, 260}) {
                const auto b = th::one_expert_batch(530 + static_cast<std::uint64_t>(layer), x_scale, rows, 12);
                const auto own = run_ffn(ffn, layer, b);
                std::vector<float> ggml;
                {
                    const th::ScopedGgmlVecDots forced;
                    ggml = run_ffn(ffn, layer, b);
                }
                differing += th::same_bits(own, ggml) ? 0 : 1;
            }
        }
        CHECK(differing == 0);
    }

    TEST_CASE("the forced path holds for every expert: 16 rows on the vec_dots give the ggml vec_dots' bits") {
        // The tiled path gives other bits, so the forced vec_dot run is not the tiled one.
        ColdExpertFfn ffn(th::SyntheticModel::get().source(), test_pool(), 16);
        int differing = 0;
        int tiled_differing = 0;
        for (int layer = 0; layer < 4; ++layer) {
            const auto b = th::one_expert_batch(520 + static_cast<std::uint64_t>(layer), x_scale, 16, 11);
            std::vector<float> own;
            std::vector<float> ggml;
            std::vector<float> tiled;
            {
                const th::ScopedPath vec_dot(hd::Path::vec_dot);
                own = run_ffn(ffn, layer, b);
                const th::ScopedGgmlVecDots forced;
                ggml = run_ffn(ffn, layer, b);
            }
            {
                const th::ScopedPath tiled_path(hd::Path::tiled);
                tiled = run_ffn(ffn, layer, b);
            }
            differing += th::same_bits(own, ggml) ? 0 : 1;
            tiled_differing += th::same_bits(own, tiled) ? 0 : 1;
        }
        CHECK(differing == 0);
        CHECK(tiled_differing == 4);
    }

    TEST_CASE("run() allocates no heap memory") {
        ColdExpertFfn ffn(th::SyntheticModel::get().source(), test_pool(), 512);
        const auto batch = th::prefill_batch(300, x_scale);
        const auto decode = th::decode_batch(301, x_scale);
        const auto groups = th::groups_batch(302, x_scale);
        std::vector<float> y(static_cast<std::size_t>(batch.n_rows) * th::hidden);
        ffn.run(1, batch.x, batch.n_rows, batch.picks, y);  // warm: first-touch of everything
        th::start_counting_allocations();
        ffn.run(1, batch.x, batch.n_rows, batch.picks, y);
        ffn.run(2, decode.x, decode.n_rows, decode.picks, y);
        ffn.run(0, groups.x, groups.n_rows, groups.picks, y);
        ffn.run(3, batch.x, batch.n_rows, {}, y);
        const std::size_t allocations = th::stop_counting_allocations();
        CHECK(allocations == 0);
        // and the hook counts. Direct calls, not a new-expression: no compiler may elide them
        // (clang elides the allocation of an unused std::vector).
        th::start_counting_allocations();
        ::operator delete(::operator new(sizeof(int)));
        CHECK(th::stop_counting_allocations() >= 1);
    }

    TEST_CASE("rows without picks are 0, and no picks give all zeros") {
        ColdExpertFfn ffn(th::SyntheticModel::get().source(), test_pool(), 16);
        const auto b = th::decode_batch(400, x_scale);
        std::vector<float> x(4 * row_values, 1.0F);
        std::vector<float> y(4 * row_values, 5.0F);
        ffn.run(0, x, 4, {}, y);
        CHECK(std::all_of(y.begin(), y.end(), [](float v) { return v == 0.0F; }));
        std::fill(y.begin(), y.end(), 5.0F);
        std::vector<ColdPick> picks = b.picks;
        for (auto& p : picks) {
            p.row = 2;
        }
        ffn.run(0, x, 4, picks, y);
        for (std::size_t r = 0; r < 4; ++r) {
            CAPTURE(r);
            const auto row = std::span<const float>(y).subspan(r * row_values, row_values);
            const bool zero = std::all_of(row.begin(), row.end(), [](float v) { return v == 0.0F; });
            CHECK(zero == (r != 2));
        }
    }

    TEST_CASE("invalid arguments throw std::invalid_argument") {
        ColdExpertFfn ffn(th::SyntheticModel::get().source(), test_pool(), 4);
        std::vector<float> x(5 * row_values, 0.5F);
        std::vector<float> y(5 * row_values);
        const auto run = [&](int layer, int n_rows, const std::vector<ColdPick>& picks) {
            ffn.run(layer, x, n_rows, picks, y);
        };
        CHECK_NOTHROW(run(0, 4, {{0, 1, 0.5F}, {3, 63, 0.5F}}));
        CHECK_THROWS_AS(run(0, 5, {}), std::invalid_argument);  // n_rows > max_rows
        CHECK_THROWS_AS(run(0, -1, {}), std::invalid_argument);
        CHECK_THROWS_AS(run(4, 1, {}), std::invalid_argument);  // layer
        CHECK_THROWS_AS(run(-1, 1, {}), std::invalid_argument);
        CHECK_THROWS_AS(run(0, 2, {{2, 0, 0.5F}}), std::invalid_argument);  // row out of range
        CHECK_THROWS_AS(run(0, 2, {{-1, 0, 0.5F}}), std::invalid_argument);
        CHECK_THROWS_AS(run(0, 2, {{0, 64, 0.5F}}), std::invalid_argument);  // expert out of range
        CHECK_THROWS_AS(run(0, 2, {{0, -1, 0.5F}}), std::invalid_argument);
        CHECK_THROWS_AS(run(0, 2, {{1, 5, 0.5F}, {0, 3, 0.5F}, {1, 5, 0.25F}}), std::invalid_argument);  // duplicate
        CHECK_THROWS_AS(run(0, 1, std::vector<ColdPick>(25, ColdPick{0, 0, 0.5F})), std::invalid_argument);  // > 4 × 6
        CHECK_THROWS_AS(ffn.run(0, std::span<const float>(x).first(th::hidden), 2, {}, y), std::invalid_argument);
        CHECK_THROWS_AS(ffn.run(0, x, 2, {}, std::span<float>(y).first(th::hidden)), std::invalid_argument);
        // groups: y untouched by the throw
        std::fill(y.begin(), y.end(), 7.0F);
        const auto untouched = [&] { return std::all_of(y.begin(), y.end(), [](float v) { return v == 7.0F; }); };
        CHECK_THROWS_AS(run(0, 2, {{0, 1, 0.5F, -1}}), std::invalid_argument);  // negative group
        CHECK(untouched());
        CHECK_THROWS_AS(run(0, 2, {{0, 1, 0.5F, 0}, {0, 2, 0.5F, 1}}), std::invalid_argument);  // two groups in a row
        CHECK(untouched());
        CHECK_NOTHROW(run(0, 2, {{0, 1, 0.5F, 3}, {1, 2, 0.5F, 3}, {0, 2, 0.5F, 3}}));  // one group over rows
    }

    TEST_CASE("construction throws without deepseek41.swiglu_clamp_exp") {
        const auto meta = th::ffn_metadata(4, false).read();
        auto source = th::SyntheticModel::get().source();
        source.metadata = &meta;
        CHECK_THROWS_WITH_AS(
            ColdExpertFfn(source, test_pool(), 4),
            doctest::Contains("deepseek41.swiglu_clamp_exp"),
            std::invalid_argument);
    }

    TEST_CASE("construction throws naming AVX512_VNNI on a CPU without it") {
        hd::CpuFeatures fake = hd::detect_cpu_features();
        fake.avx512vnni = false;
        const hd::ScopedCpuFeatures scoped(fake);
        CHECK_THROWS_WITH_AS(
            ColdExpertFfn(th::SyntheticModel::get().source(), test_pool(), 4),
            doctest::Contains("AVX512_VNNI"),
            std::runtime_error);
    }

    TEST_CASE("construction throws naming AVX512_VPOPCNTDQ on a CPU without it") {
        hd::CpuFeatures fake = hd::detect_cpu_features();
        fake.avx512vpopcntdq = false;
        const hd::ScopedCpuFeatures scoped(fake);
        CHECK_THROWS_WITH_AS(
            ColdExpertFfn(th::SyntheticModel::get().source(), test_pool(), 4),
            doctest::Contains("AVX512_VPOPCNTDQ"),
            std::runtime_error);
    }

    TEST_CASE("construction throws on a tensor without data or a wrong shape") {
        auto unmapped = th::SyntheticModel::get().source();
        unmapped.data[4] = nullptr;
        CHECK_THROWS_WITH_AS(
            ColdExpertFfn(unmapped, test_pool(), 4), doctest::Contains("has no data"), std::invalid_argument);
        auto short_data = th::SyntheticModel::get().source();
        short_data.data.pop_back();
        CHECK_THROWS_AS(ColdExpertFfn(short_data, test_pool(), 4), std::invalid_argument);
        auto shape = th::SyntheticModel::get().source();
        shape.experts[2].ne[0] = 5120;
        CHECK_THROWS_AS(ColdExpertFfn(shape, test_pool(), 4), std::invalid_argument);
        CHECK_THROWS_AS(ColdExpertFfn(th::SyntheticModel::get().source(), test_pool(), 0), std::invalid_argument);
    }

    TEST_CASE("construction throws when max_rows reaches tiled_min_rows") {
        // before any scratch: at 1 << 30 rows it would be terabytes
        CHECK_THROWS_WITH_AS(
            ColdExpertFfn(th::SyntheticModel::get().source(), test_pool(), hd::tiled_min_rows),
            doctest::Contains("tiled"),
            std::invalid_argument);
        CHECK_NOTHROW(ColdExpertFfn(th::SyntheticModel::get().source(), test_pool(), 512));
    }

    TEST_CASE("construction throws when max_rows × expert_used_count overflows int") {
        // The synthetic model's expert_used_count is 6 (meta_gguf.hpp); below the tiled threshold, so
        // the overflow check throws, before any scratch (unchecked, the product wraps).
        constexpr int rows = std::numeric_limits<int>::max() / 6 + 1;
        static_assert(rows < hd::tiled_min_rows);
        CHECK_THROWS_WITH_AS(
            ColdExpertFfn(th::SyntheticModel::get().source(), test_pool(), rows),
            doctest::Contains("overflow"),
            std::invalid_argument);
    }
}
