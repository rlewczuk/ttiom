// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <cstddef>
#include <cstdlib>
#include <limits>
#include <span>
#include <string>
#include <vector>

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

    void run(bool accumulate) { run_rows(0, c.n_rows, hd::tiled_for(c.n_rows), y_rows.data(), accumulate); }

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

void check_against_oracle(Case c) {
    const std::string type = type_name(c.type);
    CAPTURE(type);
    CAPTURE(c.k);
    CAPTURE(c.n_rows);
    Fixture f(c);
    f.run(false);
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

}  // namespace

TEST_SUITE("kernels") {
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
                    check_against_oracle({type, k, rows});
                }
            }
        }
    }

    TEST_CASE("the tiled path matches the fp64 oracle") {
        for (const int type : all_types) {
            for (const int k : {2304, 5120}) {
                // 260: a second window of 4 rows, still on the tiled path
                for (const int rows : {8, 16, 33, 256, 260, 300}) {
                    check_against_oracle({type, k, rows});
                }
            }
        }
    }

    TEST_CASE("an expert takes one path for all its rows: from 8 rows on the tiled one") {
        CHECK_FALSE(hd::tiled_for(1));
        CHECK_FALSE(hd::tiled_for(7));
        CHECK(hd::tiled_for(8));
        CHECK(hd::tiled_for(260));
    }

    TEST_CASE("a tiled window computes its rows bit for bit as a call of those rows alone, unlike the vec_dots") {
        // The FFN relies on this: a row's result depends only on the path its expert takes.
        for (const int type : all_types) {
            const std::string name = type_name(type);
            CAPTURE(name);
            Fixture f({type, 2304, 260});
            f.run(false);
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
            for (const int rows : {1, 16, 33}) {
                const std::string name = type_name(type);
                CAPTURE(name);
                CAPTURE(rows);
                Fixture f({type, 2304, rows});
                f.run(false);
                const auto stored = f.y;
                for (auto& row : f.y) {
                    for (int j = 0; j < Fixture::width; ++j) {
                        row[static_cast<std::size_t>(j)] = 0.25F * static_cast<float>(j - 50);
                    }
                }
                const auto before = f.y;
                f.run(true);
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
