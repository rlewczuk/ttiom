// SPDX-License-Identifier: Apache-2.0

// DEVEXP's host cases: the act_quant port against the GPU golden rounding set, and the emulation against a direct
// fp32 reference on tiny synthetic slots.

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#include <ttnn/tensor/host_buffer/functions.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "act_quant.hpp"
#include "coded.hpp"
#include "devexp/tables.hpp"
#include "emulation.hpp"
#include "ref_dump.hpp"
#include "test_paths.hpp"
#include "ttiom/ops/row_write.hpp"

using namespace ttiom::test::devexp;
using ttiom::TensixFormat;

namespace {

// Integers in [-7, 7] times 2^e per 16 consecutive columns (one face row), e in [-8, -5], the first of the 16 at
// least 4 in magnitude: the face row's shared exponent is then e + 2, so bfp8_b and bfp4_b (3 mantissa bits) hold
// every value exactly, and the products with small FP8-grid x sum exactly in fp32.
std::vector<float> exact_weights(int rows, int cols, std::mt19937& rng) {
    std::uniform_int_distribution<int> value(-7, 7);
    std::uniform_int_distribution<int> large(4, 7);
    std::uniform_int_distribution<int> exponent(-8, -5);
    std::vector<float> w(static_cast<std::size_t>(rows) * cols);
    for (std::size_t i = 0; i < w.size(); i += 16) {
        const int e = exponent(rng);
        w[i] = std::ldexp(static_cast<float>(value(rng) < 0 ? -large(rng) : large(rng)), e);
        for (std::size_t j = i + 1; j < i + 16; ++j) {
            w[j] = std::ldexp(static_cast<float>(value(rng)), e);
        }
    }
    return w;
}

// Integers in [-32, 32] / 8: on the FP8 grid.
std::vector<float> small_x(int rows, int dim, std::mt19937& rng) {
    std::uniform_int_distribution<int> value(-32, 32);
    std::vector<float> x(static_cast<std::size_t>(rows) * dim);
    for (float& v : x) {
        v = static_cast<float>(value(rng)) / 8.0F;
    }
    return x;
}

double rel_l2(const std::vector<float>& got, const std::vector<float>& want) {
    double num = 0;
    double den = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        num += (static_cast<double>(got[i]) - want[i]) * (static_cast<double>(got[i]) - want[i]);
        den += static_cast<double>(want[i]) * want[i];
    }
    return std::sqrt(num / den);
}

// The Numerics of the Spec, written out directly: one row, one pick, sequential fp32 sums.
std::vector<float> reference(
    const std::vector<float>& x,
    const std::vector<float>& w1,
    const std::vector<float>& w3,
    const std::vector<float>& w2,
    int dim,
    int inter,
    float weight) {
    std::vector<float> h(inter);
    for (int n = 0; n < inter; ++n) {
        float g = 0;
        float u = 0;
        for (int k = 0; k < dim; ++k) {
            g += x[k] * w1[static_cast<std::size_t>(n) * dim + k];
            u += x[k] * w3[static_cast<std::size_t>(n) * dim + k];
        }
        g = std::fmin(round_bf16(g), 10.0F);
        u = std::fmax(std::fmin(round_bf16(u), 10.0F), -10.0F);
        h[n] = round_bf16(weight * (g / (1.0F + std::exp(-g)) * u));
    }
    const std::vector<float> hq = act_quant_fp8(std::span<const float>(h));
    std::vector<float> y(dim);
    for (int n = 0; n < dim; ++n) {
        float s = 0;
        for (int k = 0; k < inter; ++k) {
            s += hq[k] * w2[static_cast<std::size_t>(n) * inter + k];
        }
        y[n] = s;
    }
    return y;
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("act_quant_fp8 maps the GPU golden rounding set bit for bit") {
        const auto path = ttiom::test::require_path("TTIOM_DATA_DIR") / "refdata" / "kernels" / "rounding" /
                          "fp8_e8m0_32.safetensors";
        const auto dump = ttiom::test::RefDump::open(path);
        const auto x = dump.data<std::uint16_t>("x");
        const auto y = dump.data<std::uint16_t>("y");
        REQUIRE(x.size() == y.size());
        REQUIRE(dump.shape("x").size() == 2);
        const std::vector<std::uint16_t> got = act_quant_fp8(x);
        std::size_t differing = 0;
        for (std::size_t i = 0; i < got.size(); ++i) {
            if (got[i] != y[i]) {
                if (differing < 4) {
                    MESSAGE("value ", i, ": x ", x[i], " y ", y[i], " got ", got[i]);
                }
                ++differing;
            }
        }
        MESSAGE(got.size(), " values in ", dump.shape("x")[0], " rows");
        CHECK(differing == 0);
    }

    TEST_CASE("act_quant_fp8 edge values") {
        std::vector<float> block(32, 0.0F);
        block[0] = -0.0F;
        block[1] = 448.0F;    // amax 448: s = 1
        block[2] = 17.0F;     // between 16 and 18: ties to even, 16
        block[3] = 19.0F;     // between 18 and 20: ties to even, 20
        block[4] = 0x1p-10F;  // half the smallest subnormal step 2^-9: ties to even, +0
        block[5] = -0x1p-10F;
        const std::vector<float> y = act_quant_fp8(std::span<const float>(block));
        CHECK(std::signbit(y[0]));
        CHECK(y[1] == 448.0F);
        CHECK(y[2] == 16.0F);
        CHECK(y[3] == 20.0F);
        CHECK(y[4] == 0.0F);
        CHECK(std::signbit(y[5]));
        CHECK(y[6] == 0.0F);
        // amax under 1e-4 uses the floor: s = 2^ceil(log2(1e-4 / 448)) = 2^-22.
        std::vector<float> tiny(32, 0.0F);
        tiny[0] = 0x1p-20F;
        CHECK(act_quant_fp8(std::span<const float>(tiny))[0] == 0x1p-20F);
    }

    TEST_CASE("bf16 rounds to nearest even") {
        CHECK(float_to_bf16(1.0F) == 0x3F80);
        CHECK(float_to_bf16(std::bit_cast<float>(0x3F808000U)) == 0x3F80);  // tie, even below
        CHECK(float_to_bf16(std::bit_cast<float>(0x3F818000U)) == 0x3F82);  // tie, even above
        CHECK(float_to_bf16(std::bit_cast<float>(0x3F808001U)) == 0x3F81);
        CHECK(float_to_bf16(-0.0F) == 0x8000);
    }

    TEST_CASE("pack and unpack are exact on bfp-exact weights, in tile order") {
        std::mt19937 rng(1);
        const int rows = 64;
        const int cols = 96;
        const std::vector<float> w = exact_weights(rows, cols, rng);
        for (const TensixFormat format : {TensixFormat::bfp8_b, TensixFormat::bfp4_b}) {
            CAPTURE(static_cast<int>(format));
            const auto pages = pack(w, format, rows, cols);
            CHECK(pages.size() == 6 * ttiom::tile_bytes(format));
            const Matrix m = unpack(pages, format, rows, cols);
            bool same = true;
            for (int r = 0; r < rows; ++r) {
                for (int c = 0; c < cols; ++c) {
                    same = same && m.row(r)[c] == w[static_cast<std::size_t>(r) * cols + c];
                }
            }
            CHECK(same);
            // Rotating the pages by one row of tiles rotates the rows by 32.
            const auto half = static_cast<std::ptrdiff_t>(pages.size() / 2);
            std::vector<std::byte> rotated(pages.begin() + half, pages.end());
            rotated.insert(rotated.end(), pages.begin(), pages.begin() + half);
            const Matrix r = unpack(rotated, format, rows, cols);
            CHECK(r.row(0)[5] == m.shifted(32).row(0)[5]);
            CHECK(r.row(40)[90] == m.shifted(32).row(40)[90]);
            // No tiles: an empty matrix, nothing read.
            CHECK(unpack({}, format, 0, cols).data->empty());
        }
    }

    TEST_CASE("emulation against a direct fp32 reference on tiny slots") {
        const int dim = 64;
        const int inter = 64;
        std::mt19937 rng(2);
        // Scaled so that gate and up reach past the clamp at 10 for some outputs.
        auto scaled = [&](int rows, int cols, float by) {
            std::vector<float> w = exact_weights(rows, cols, rng);
            for (float& v : w) {
                v *= by;
            }
            return w;
        };
        const std::vector<float> w1 = scaled(inter, dim, 64.0F);
        const std::vector<float> w3 = scaled(inter, dim, 64.0F);
        const std::vector<float> w2 = scaled(dim, inter, 1.0F);
        const std::vector<float> x = small_x(3, dim, rng);
        for (const auto [gate_up, down] :
             {std::pair{TensixFormat::bfp8_b, TensixFormat::bfp4_b},
              std::pair{TensixFormat::bfp4_b, TensixFormat::bfp8_b}}) {
            const Expert e{
                unpack(pack(w1, gate_up, inter, dim), gate_up, inter, dim),
                unpack(pack(w3, gate_up, inter, dim), gate_up, inter, dim),
                unpack(pack(w2, down, dim, inter), down, dim, inter)};
            // Expert 7 rotated by a tile row of gate, up and down: another expert.
            const Expert other{e.gate.shifted(32), e.up.shifted(32), e.down.shifted(32)};
            const std::vector<Pick> picks{{2, 9, 0.5F, &other}, {0, 3, 0.25F, &e}, {2, 3, 1.5F, &e}};
            const std::vector<float> got = pick_outputs(x, picks, dim);
            REQUIRE(got.size() == 3 * static_cast<std::size_t>(dim));

            auto rotated = [&](const std::vector<float>& w, int rows, int cols) {
                std::vector<float> r(w.size());
                for (int n = 0; n < rows; ++n) {
                    std::copy_n(
                        &w[static_cast<std::size_t>((n + 32) % rows) * cols],
                        cols,
                        &r[static_cast<std::size_t>(n) * cols]);
                }
                return r;
            };
            std::vector<std::vector<float>> want;
            for (const Pick& p : picks) {
                const std::vector<float> xr(
                    x.begin() + static_cast<std::ptrdiff_t>(p.row) * dim,
                    x.begin() + static_cast<std::ptrdiff_t>(p.row + 1) * dim);
                want.push_back(
                    p.ffn == &e ? reference(xr, w1, w3, w2, dim, inter, p.weight)
                                : reference(
                                      xr,
                                      rotated(w1, inter, dim),
                                      rotated(w3, inter, dim),
                                      rotated(w2, dim, inter),
                                      dim,
                                      inter,
                                      p.weight));
            }
            for (std::size_t i = 0; i < picks.size(); ++i) {
                const auto at = static_cast<std::ptrdiff_t>(i) * dim;
                const std::vector<float> g(got.begin() + at, got.begin() + at + dim);
                CHECK(rel_l2(g, want[i]) < 1e-6);
            }
            // Row 2 adds expert 3 before expert 9; row 1 has no picks.
            const std::vector<float> sums = row_sums(3, picks, got, dim);
            for (int n = 0; n < dim; ++n) {
                CHECK(sums[dim + n] == 0.0F);
                CHECK(sums[n] == 0.0F + got[dim + n]);
                CHECK(sums[2 * dim + n] == (0.0F + got[2 * dim + n]) + got[n]);
            }
        }
    }

    TEST_CASE("scan tables: the mask and the per (slot, row) weights") {
        const std::vector<ttiom::HotPick> picks{{0, 40, 3, 0.25F}, {5, 7, 1, 0.5F}, {0, 7, 1, 1.5F}};
        const auto t = ttiom::devexp::scan_tables(4, picks);
        CHECK(t.mask == std::vector<float>{0.0F, 1.0F, 0.0F, 1.0F});
        REQUIRE(t.weights.size() == 4 * 32);
        CHECK(t.weights[3 * 32 + 0] == 0.25F);
        CHECK(t.weights[1 * 32 + 5] == 0.5F);
        CHECK(t.weights[1 * 32 + 0] == 1.5F);
        CHECK(std::count(t.weights.begin(), t.weights.end(), 0.0F) == 4 * 32 - 3);
        const auto none = ttiom::devexp::scan_tables(4, {});
        CHECK(none.mask == std::vector<float>(4, 0.0F));
        CHECK(ttiom::devexp::scan_tables(0, {}).mask.empty());
    }

    TEST_CASE("scan stage: only changed tables are written; an unchanged layer, and one without picks, writes none") {
        using ttiom::HotPick;
        using ttiom::devexp::ScanStage;
        ScanStage stage(4);
        // The device tables start zero-filled: no picks is no change.
        CHECK(stage.update({}) == ScanStage::Changed{.mask = false, .weights = false});
        CHECK(stage.mask_bits() == std::vector<std::uint16_t>(4, 0));
        const std::vector<HotPick> picks{{0, 40, 3, 0.25F}, {5, 7, 1, 0.5F}};
        CHECK(stage.update(picks) == ScanStage::Changed{.mask = true, .weights = true});
        CHECK(stage.mask_bits() == std::vector<std::uint16_t>{0, 0x3F80, 0, 0x3F80});  // bf16 1.0
        CHECK(stage.update(picks) == ScanStage::Changed{.mask = false, .weights = false});
        // The same slots with another weight: the mask stays.
        const std::vector<HotPick> reweighted{{0, 40, 3, 0.75F}, {5, 7, 1, 0.5F}};
        CHECK(stage.update(reweighted) == ScanStage::Changed{.mask = false, .weights = true});
        // Back to no picks: both tables return to zero, the tiles included.
        CHECK(stage.update({}) == ScanStage::Changed{.mask = true, .weights = true});
        CHECK(std::all_of(stage.weight_tiles().begin(), stage.weight_tiles().end(), [](float w) { return w == 0.0F; }));
        // A weight of -0 differs from +0 by its bits.
        CHECK(stage.update(std::vector<HotPick>{{2, 1, 0, -0.0F}}).weights);
        CHECK_THROWS_AS(stage.update(std::vector<HotPick>{{0, 1, 4, 1.0F}}), std::invalid_argument);
        CHECK(ScanStage(0).update({}) == ScanStage::Changed{.mask = false, .weights = false});
    }

    TEST_CASE("scan stage: the weight tiles are the bytes TTNN's [1, S, 32, 1] fp32 TILE tensor holds") {
        using ttiom::HotPick;
        namespace mt = tt::tt_metal;
        constexpr int S = 3;
        std::vector<HotPick> picks;
        picks.reserve(32);
        for (int r = 0; r < 32; ++r) {
            picks.push_back({r, 1, static_cast<std::int16_t>(r % S), 0.5F + static_cast<float>(r)});
        }
        ttiom::devexp::ScanStage stage(S);
        stage.update(picks);
        const auto table = ttiom::devexp::scan_tables(S, picks);
        const mt::TensorSpec spec(
            ttnn::Shape({1, S, 32, 1}),
            mt::TensorLayout(ttnn::DataType::FLOAT32, mt::PageConfig(ttnn::Layout::TILE), mt::MemoryConfig{}));
        const ttnn::Tensor host = ttnn::Tensor::from_vector(table.weights, spec);
        const auto bytes = mt::host_buffer::get_as<float>(host);
        REQUIRE(bytes.size() == stage.weight_tiles().size());
        CHECK(std::equal(bytes.begin(), bytes.end(), stage.weight_tiles().begin()));
    }

    TEST_CASE("picks outside the contract are refused") {
        using ttiom::HotPick;
        auto refused = [](const std::vector<HotPick>& picks) {
            try {
                ttiom::devexp::check_picks(4, 32, picks);
            } catch (const std::invalid_argument&) {
                return true;
            }
            return false;
        };
        CHECK(refused({{32, 1, 0, 1.0F}}));
        CHECK(refused({{-1, 1, 0, 1.0F}}));
        CHECK(refused({{0, 1, 4, 1.0F}}));
        CHECK(refused({{0, 1, -1, 1.0F}}));
        CHECK(refused({{0, 1, 2, 1.0F}, {0, 9, 2, 1.0F}}));
        CHECK(refused({{0, 1, 2, std::nanf("")}}));
        CHECK_FALSE(refused({{0, 1, 2, 1.0F}, {1, 1, 2, 1.0F}, {31, 5, 3, 0.0F}}));
    }

    TEST_CASE("round_fp4_per16 gives E2M1 values with one power-of-two scale per 16") {
        std::vector<float> w(32);
        for (int i = 0; i < 16; ++i) {
            w[i] = 0.01F * static_cast<float>(i - 7);  // amax 0.08: scale 2^ceil(log2(0.08 / 6)) = 2^-6
        }
        w[16] = 3.0F;     // amax 3: scale 2^-1, 3 / 0.5 = 6
        w[17] = 1.25F;    // 2.5: tie between E2M1 2 and 3, to even (2)
        w[18] = -0.375F;  // -0.75: tie between 0.5 and 1, to even (1)
        w[19] = 0.1F;     // 0.2: nearest 0 (E2M1 has 0, 0.5)
        round_fp4_per16(w);
        const float grid[] = {0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F};
        for (int i = 0; i < 16; ++i) {
            const float q = std::fabs(w[i]) / 0x1p-6F;
            CHECK(std::find(std::begin(grid), std::end(grid), q) != std::end(grid));
        }
        CHECK(w[0] == -0.0625F);  // -0.07 / 2^-6 = -4.48: E2M1 4
        CHECK(w[16] == 3.0F);
        CHECK(w[17] == 1.0F);
        CHECK(w[18] == -0.5F);
        CHECK(w[19] == 0.0F);
        CHECK(std::signbit(w[19]) == false);
    }

    TEST_CASE("pack_coded round trip: decode_coded gives the packed FP4 values bitwise, -0 as +0") {
        for (const auto [rows, cols] : {std::pair{kInter, kDim}, std::pair{kDim, kInter}}) {
            CAPTURE(rows);
            std::mt19937 rng(static_cast<unsigned>(rows));
            std::normal_distribution<float> normal(0.0F, 0.02F);
            std::vector<float> w(static_cast<std::size_t>(rows) * cols);
            for (float& v : w) {
                v = normal(rng);
            }
            round_fp4_per32(w);
            w[1] = -0.0F;
            std::fill_n(w.begin() + 64, 32, 0.0F);  // an all-zero block
            const Matrix got = decode_coded(pack_coded(w, rows, cols), rows, cols);
            std::size_t differ = 0;
            for (std::size_t i = 0; i < w.size(); ++i) {
                const float want = w[i] == 0.0F ? 0.0F : w[i];
                differ += std::bit_cast<std::uint32_t>((*got.data)[i]) != std::bit_cast<std::uint32_t>(want);
            }
            CHECK(differ == 0);
        }
    }

    TEST_CASE("pack_coded is the inverse of decode_coded on make_coded_pages' pages") {
        // An independent writer. Its blocks whose largest magnitude is below 4 (stored codes without 4 or 6) would
        // repack at another scale; at this shape and seed every block has one (probability ~(11/15)^32 per block).
        constexpr int kRows = 64, kCols = 128;
        const std::vector<std::byte> pages = make_coded_pages(kRows, kCols, 3);
        CHECK(pack_coded(*decode_coded(pages, kRows, kCols).data, kRows, kCols) == pages);
    }

    TEST_CASE("pack_coded refuses off-grid values and scales outside 3-252") {
        std::vector<float> w(64 * 32, 0.0F);
        w[0] = 6.0F;
        w[1] = 0.75F;  // the block's scale is 1: 0.75 is not E2M1
        CHECK_THROWS_AS(pack_coded(w, 32, 64), std::invalid_argument);
        w[1] = 0.5F;
        CHECK_NOTHROW(pack_coded(w, 32, 64));
        w[0] = 0x1p-124F * 6.0F;  // scale 2^-124: byte 3
        w[1] = 0.0F;
        CHECK_NOTHROW(pack_coded(w, 32, 64));
        w[0] = 0x1p-125F * 6.0F;  // byte 2
        CHECK_THROWS_AS(pack_coded(w, 32, 64), std::invalid_argument);
        w[0] = 0x1p125F * 6.0F;  // byte 252, the largest a finite fp32 block reaches
        CHECK_NOTHROW(pack_coded(w, 32, 64));
        w[0] = std::numeric_limits<float>::infinity();
        CHECK_THROWS_AS(pack_coded(w, 32, 64), std::invalid_argument);
        CHECK_THROWS_AS(pack_coded(w, 32, 32), std::invalid_argument);
    }

    TEST_CASE("prefill passes: groups, padding and ranks") {
        using ttiom::HotPick;
        using ttiom::ops::skip_row;
        const std::vector<HotPick> picks{{5, 70, 2, 0.5F}, {1, 70, 2, 0.25F}, {1, 9, 0, 0.75F}};
        const auto passes = ttiom::devexp::prefill_passes(4, 128, picks);
        REQUIRE(passes.size() == 1);
        const auto& p = passes[0];
        CHECK(p.groups == 2);
        CHECK(p.group_rows == 32);
        CHECK(p.slots == std::vector<std::uint16_t>{0, 2});
        CHECK(p.gather[0] == 1);
        CHECK(p.gather[32] == 1);
        CHECK(p.gather[33] == 5);
        CHECK(p.weights[0] == 0.75F);
        CHECK(p.weights[32] == 0.25F);
        CHECK(p.weights[33] == 0.5F);
        CHECK(std::count(p.weights.begin(), p.weights.end(), 0.0F) == 64 - 3);
        REQUIRE(p.targets.size() == 2);  // row 1: slot 0 is its rank 0, slot 2 its rank 1
        CHECK(p.targets[0][0] == 1);
        CHECK(p.targets[0][33] == 5);
        CHECK(p.targets[1][32] == 1);
        CHECK(std::count(p.targets[0].begin(), p.targets[0].end(), skip_row) == 62);
        CHECK(std::count(p.targets[1].begin(), p.targets[1].end(), skip_row) == 63);
        CHECK(ttiom::devexp::prefill_passes(4, 128, {}).empty());
    }

    TEST_CASE("prefill passes refuse a row with more than 6 picks: the tables hold 6 per row") {
        std::vector<ttiom::HotPick> picks;
        picks.reserve(6);
        for (std::int16_t s = 0; s < 6; ++s) {
            picks.push_back({3, s, s, 0.1F});
        }
        CHECK(ttiom::devexp::prefill_passes(8, 128, picks).size() == 1);
        picks.push_back({3, 6, 6, 0.1F});
        CHECK_THROWS_AS(ttiom::devexp::prefill_passes(8, 128, picks), std::invalid_argument);
    }

    TEST_CASE("prefill passes: large groups split at 128 rows, passes hold at most 2R rows and `slots` groups") {
        using ttiom::HotPick;
        std::vector<HotPick> picks;
        picks.reserve(300);
        for (int r = 0; r < 300; ++r) {
            picks.push_back({r, 1, 1, 1.0F});  // slot 1: 128 + 128 + 44 rows
        }
        picks.push_back({7, 2, 0, 1.0F});  // slot 0: one row
        const int R = 320;
        const auto passes = ttiom::devexp::prefill_passes(3, R, picks);
        int groups = 0;
        std::vector<std::uint16_t> order;
        for (const auto& p : passes) {
            CHECK(p.rows() <= 2 * R);
            CHECK(p.groups <= 3);
            order.insert(order.end(), p.slots.begin(), p.slots.end());
            groups += p.groups;
        }
        // 640 rows per pass at Mg 128 allow 5 groups, but at most 3 (the slots): passes of 3 and 1 groups.
        REQUIRE(passes.size() == 2);
        CHECK(groups == 4);
        CHECK(passes[0].slots == std::vector<std::uint16_t>{0, 1, 1});
        CHECK(passes[1].slots == std::vector<std::uint16_t>{1});
        CHECK(passes[0].group_rows == 128);
        CHECK(passes[1].group_rows == 64);  // Mg per pass: its largest group, 44 rows
        CHECK(passes[1].gather[43] == 299);
        // Row 7 is slot 0's rank 0 and slot 1's rank 1 in pass 0.
        CHECK(passes[0].targets[0][0] == 7);
        CHECK(passes[0].targets[1][128 + 7] == 7);
        // A pass of 2R = 128 rows at Mg 128 holds one group.
        const auto narrow =
            ttiom::devexp::prefill_passes(8, 64, std::vector<HotPick>{{0, 1, 1, 1.0F}, {0, 2, 2, 1.0F}});
        CHECK(narrow.size() == 1);  // two 1-row groups at Mg 32: 4 groups fit
        std::vector<HotPick> full;  // three 64-row groups: two fill 2R = 128 rows
        for (int r = 0; r < 64; ++r) {
            for (std::int16_t slot = 1; slot <= 3; ++slot) {
                full.push_back({r, slot, slot, 1.0F});
            }
        }
        const auto split = ttiom::devexp::prefill_passes(8, 64, full);
        REQUIRE(split.size() == 2);
        CHECK(split[0].group_rows == 64);
        CHECK(split[0].groups == 2);
        CHECK(split[1].groups == 1);
        CHECK(split[1].targets.size() == 1);  // the rows' third pick is rank 0 of pass 1
    }

    TEST_CASE("prefill passes stay within max_prefill_rows") {
        std::mt19937 rng(9);
        for (const auto [slots, R] : {std::pair{8, 128}, std::pair{33, 2048}, std::pair{1, 2048}, std::pair{14, 256}}) {
            CAPTURE(slots);
            CAPTURE(R);
            for (int trial = 0; trial < 5; ++trial) {
                std::vector<ttiom::HotPick> picks;
                std::uniform_int_distribution<int> slot(0, slots - 1);
                std::uniform_int_distribution<int> count(0, std::min(6, slots));
                for (int r = 0; r < R; ++r) {
                    std::vector<int> used;
                    const int k = trial == 0 ? std::min(6, slots) : count(rng);
                    while (static_cast<int>(used.size()) < k) {
                        const int s = slot(rng);
                        if (std::find(used.begin(), used.end(), s) == used.end()) {
                            used.push_back(s);
                            picks.push_back({r, static_cast<std::int16_t>(s), static_cast<std::int16_t>(s), 1.0F});
                        }
                    }
                }
                std::size_t rows = 0;
                std::size_t grouped = 0;
                for (const auto& p : ttiom::devexp::prefill_passes(slots, R, picks)) {
                    rows += p.rows();
                    for (const auto& t : p.targets) {
                        grouped += t.size() - std::count(t.begin(), t.end(), ttiom::ops::skip_row);
                    }
                }
                CHECK(grouped == picks.size());
                CHECK(rows <= ttiom::devexp::max_prefill_rows(slots, R));
            }
        }
    }
}
