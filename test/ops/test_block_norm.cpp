// SPDX-License-Identifier: Apache-2.0

// ttiom::ops::block_norm. The `partition: …` cases are host only (dense_op_block_norm_host): the W partition and the
// reducer order of block_norm_partition on several grids. The `device: …` cases (dense_op_block_norm_long) run the op
// against a host fp64 evaluation of the formula with bf16 rounding to nearest even, and against the composite it
// replaces (dense::block_norm), on golden s2 rows of layer 1 and the Device Pack's layers.1.attn_norm.weight, and on
// random rows up to R = 8,192 (several launches) against fp64 and the hashes of the single-program op's outputs. The
// `rows: …` case (also in dense_op_block_norm_long) checks that a row's bits do not depend on its row index.

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/program_cache.hpp>
#include <ttnn/device.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/trace.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "dense/model_args.hpp"
#include "dense/stages/hc_shared.hpp"
#include "dense/weights.hpp"
#include "device_fixture.hpp"
#include "golden.hpp"
#include "ops/block_norm/block_norm_detail.hpp"
#include "ops/block_norm/partition.hpp"
#include "test_paths.hpp"
#include "ttiom/loader/device_pack.hpp"
#include "ttiom/ops/block_norm.hpp"

using ttiom::ops::detail::block_norm_l1_bytes;
using ttiom::ops::detail::block_norm_partition;
using ttiom::ops::detail::BlockNormLaunch;
using ttiom::ops::detail::BlockNormPartition;
using ttiom::ops::detail::kBlockNormChunksByWidth;
using ttiom::ops::detail::kBlockNormL1Budget;
using ttiom::ops::detail::kBlockNormMinChunkTiles;

namespace {

constexpr std::pair<std::uint32_t, std::uint32_t> kGrids[] = {{11, 10}, {13, 10}, {8, 8}, {7, 9}, {1, 1}};
constexpr std::uint32_t kWidths[] = {128, 512, 1280, 2048, 5120};  // 2048: no table entry

// The launches tile row tiles [0, T) in order, each of at most `grid` row tiles, all full but the last. In each launch
// every local unit (t, c) is run once, each core's units are contiguous, the cores' loads differ by at most one, and no
// core gets more units than it has scale slots (C).
void check_deal(const BlockNormPartition& p, std::uint32_t grid) {
    REQUIRE(!p.launches.empty());
    std::uint32_t row_tile = 0;
    for (std::size_t k = 0; k < p.launches.size(); ++k) {
        CAPTURE(k);
        const BlockNormLaunch& l = p.launches[k];
        CHECK(l.row_tile0 == row_tile);
        CHECK(l.row_tiles >= 1);
        CHECK(l.row_tiles <= grid);
        if (k + 1 < p.launches.size()) {
            CHECK(l.row_tiles == grid);
        }
        row_tile += l.row_tiles;
        REQUIRE(l.first.size() == l.cores);
        REQUIRE(l.count.size() == l.cores);
        CHECK(l.cores == std::min(grid, l.row_tiles * p.chunks));
        CHECK(l.row_tiles <= l.cores);  // reducer t is core t: the launch's row tiles on distinct cores
        std::uint32_t next = 0;
        std::uint32_t lo = l.count.front(), hi = l.count.front();
        for (std::uint32_t i = 0; i < l.cores; ++i) {
            CHECK(l.first[i] == next);
            next += l.count[i];
            lo = std::min(lo, l.count[i]);
            hi = std::max(hi, l.count[i]);
        }
        CHECK(next == l.row_tiles * p.chunks);
        CHECK(hi - lo <= 1);
        CHECK(lo >= 1);
        CHECK(hi <= p.chunks);
    }
    CHECK(row_tile == p.row_tiles);
}

}  // namespace

TEST_CASE("partition: every unit once, C fixed by (W, grid), L1 within budget") {
    for (const auto& [gx, gy] : kGrids) {
        for (const std::uint32_t width : kWidths) {
            CAPTURE(gx);
            CAPTURE(gy);
            CAPTURE(width);
            const std::uint32_t grid = gx * gy;
            const std::uint32_t wt = width / 32;
            const BlockNormPartition p32 = block_norm_partition(32, width, gx, gy);
            CHECK(p32.width_tiles == wt);
            CHECK(wt % p32.chunks == 0);
            CHECK(p32.chunk_tiles * p32.chunks == wt);
            CHECK(p32.chunks <= grid);
            CHECK(p32.l1_bytes == block_norm_l1_bytes(wt, p32.chunks));
            CHECK(p32.l1_bytes <= kBlockNormL1Budget);
            const auto* entry = std::find_if(
                std::begin(kBlockNormChunksByWidth), std::end(kBlockNormChunksByWidth), [&](const auto& e) {
                    return e.width_tiles == wt;
                });
            if (entry != std::end(kBlockNormChunksByWidth) && entry->chunks <= grid &&
                block_norm_l1_bytes(wt, entry->chunks) <= kBlockNormL1Budget) {
                CHECK(p32.chunks == entry->chunks);  // the tuned entry
            } else {
                // The fallback: the largest such divisor; every larger divisor of Wt breaks a rule.
                CHECK((p32.chunks == 1 || p32.chunk_tiles >= kBlockNormMinChunkTiles));
                for (std::uint32_t c = p32.chunks + 1; c <= wt; ++c) {
                    if (wt % c == 0) {
                        CHECK(
                            (c > grid || wt / c < kBlockNormMinChunkTiles ||
                             block_norm_l1_bytes(wt, c) > kBlockNormL1Budget));
                    }
                }
            }
            for (const std::uint32_t rows : {32U, 64U, 2048U, 32 * grid, 32 * (grid + 1), 4096U, 8192U}) {
                CAPTURE(rows);
                const BlockNormPartition p = block_norm_partition(rows, width, gx, gy);
                CHECK(p.chunks == p32.chunks);  // the same chunk boundaries and fold order at every R
                CHECK(p.row_tiles == rows / 32);
                CHECK(p.l1_bytes == p32.l1_bytes);
                check_deal(p, grid);
                CHECK(p.launches.size() == (p.row_tiles + grid - 1) / grid);
            }
        }
    }
}

TEST_CASE("partition: the defaults on the p150a's grid") {
    CHECK(block_norm_partition(32, 5120, 11, 10).chunks == 32);
    CHECK(block_norm_partition(32, 1280, 11, 10).chunks == 8);
    CHECK(block_norm_partition(32, 512, 11, 10).chunks == 8);
    CHECK(block_norm_partition(32, 128, 11, 10).chunks == 4);
    CHECK(block_norm_partition(32, 2048, 11, 10).chunks == 8);  // no entry: the fallback rule
    CHECK(block_norm_partition(32, 512, 2, 2).chunks == 2);     // the entry exceeds the grid: the fallback rule
    const BlockNormPartition p = block_norm_partition(32, 5120, 11, 10);
    CHECK(p.chunk_tiles == 5);
    REQUIRE(p.launches.size() == 1);
    CHECK(p.launches[0].cores == 32);
    CHECK(p.launches[0].count == std::vector<std::uint32_t>(32, 1));
    for (const std::uint32_t rows : {2048U, 3520U}) {  // R <= 32 × 110: one launch, the single program's deal
        CAPTURE(rows);
        const BlockNormPartition big = block_norm_partition(rows, 5120, 11, 10);
        REQUIRE(big.launches.size() == 1);
        CHECK(big.launches[0].row_tile0 == 0);
        CHECK(big.launches[0].row_tiles == rows / 32);
        CHECK(big.launches[0].cores == 110);
    }
    const BlockNormLaunch big = block_norm_partition(2048, 5120, 11, 10).launches[0];
    CHECK(big.count.front() == 19);  // 2,048 units: 68 cores of 19, 42 of 18
    CHECK(big.count.back() == 18);
    // 8,192 rows: 256 row tiles in launches of 110, 110 and 36.
    const BlockNormPartition rows8k = block_norm_partition(8192, 5120, 11, 10);
    REQUIRE(rows8k.launches.size() == 3);
    CHECK(rows8k.launches[0].row_tiles == 110);
    CHECK(rows8k.launches[1].row_tile0 == 110);
    CHECK(rows8k.launches[1].row_tiles == 110);
    CHECK(rows8k.launches[2].row_tile0 == 220);
    CHECK(rows8k.launches[2].row_tiles == 36);
    CHECK(rows8k.launches[2].cores == 110);
    CHECK(rows8k.chunks == 32);
}

TEST_CASE("partition: overrides that divide Wt and fit the grid") {
    for (const std::uint32_t c : {10U, 16U, 20U, 32U, 40U}) {
        CAPTURE(c);
        const BlockNormPartition p = block_norm_partition(32, 5120, 11, 10, c);
        CHECK(p.chunks == c);
        CHECK(p.chunk_tiles == 160 / c);
        check_deal(p, 110);
        check_deal(block_norm_partition(2048, 5120, 11, 10, c), 110);
        check_deal(block_norm_partition(8192, 5120, 11, 10, c), 110);
    }
    for (const auto& [width, c] : {std::pair{512U, 8U}, std::pair{128U, 4U}}) {
        CAPTURE(width);
        const BlockNormPartition p = block_norm_partition(32, width, 11, 10, c);
        CHECK(p.chunks == c);
        CHECK(p.chunk_tiles == width / 32 / c);
        check_deal(p, 110);
        check_deal(block_norm_partition(2048, width, 11, 10, c), 110);
    }
}

TEST_CASE("partition: invalid inputs throw") {
    CHECK_THROWS_AS(block_norm_partition(0, 5120, 11, 10), std::invalid_argument);
    CHECK_THROWS_AS(block_norm_partition(48, 5120, 11, 10), std::invalid_argument);
    CHECK_THROWS_AS(block_norm_partition(32, 0, 11, 10), std::invalid_argument);
    CHECK_THROWS_AS(block_norm_partition(32, 5100, 11, 10), std::invalid_argument);
    CHECK_NOTHROW(block_norm_partition(32 * 110, 5120, 11, 10));
    CHECK_NOTHROW(block_norm_partition(32 * 111, 5120, 11, 10));                         // R / 32 > cores: two launches
    CHECK_THROWS_AS(block_norm_partition(32, 5120, 11, 10, 30), std::invalid_argument);  // does not divide 160
    CHECK_THROWS_AS(block_norm_partition(32, 5120, 11, 10, 160), std::invalid_argument);   // over the grid's cores
    CHECK_THROWS_AS(block_norm_partition(32, 20480, 13, 10, 128), std::invalid_argument);  // 2 × 128 slots of L1
    CHECK_THROWS_AS(block_norm_partition(32, 10240, 1, 1), std::invalid_argument);  // C = 1: Kc = 320 tiles of L1
}

// ---- device -------------------------------------------------------------------------------------------------------

namespace {

using tt::tt_metal::BufferType;
using tt::tt_metal::MemoryConfig;
using tt::tt_metal::TensorMemoryLayout;
using tt::tt_metal::TensorSpec;
using ttiom::test::dense::device;
using ttnn::DataType;
using Floats = std::vector<float>;

constexpr std::uint32_t kW = 5120;

const MemoryConfig dram{};
const MemoryConfig l1{TensorMemoryLayout::INTERLEAVED, BufferType::L1};

TensorSpec spec(
    std::uint32_t rows,
    std::uint32_t width,
    DataType dtype = DataType::FLOAT32,
    const MemoryConfig& memory = dram,
    ttnn::Layout layout = ttnn::Layout::TILE) {
    return TensorSpec(
        ttnn::Shape({1, 1, rows, width}), tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(layout), memory));
}

ttnn::Tensor fp32(const Floats& v, std::uint32_t rows, std::uint32_t width, const MemoryConfig& memory = dram) {
    return ttnn::Tensor::from_vector(v, spec(rows, width, DataType::FLOAT32, memory), &device());
}

float bf16_rne(float f) {
    std::uint32_t b = std::bit_cast<std::uint32_t>(f);
    b += 0x7FFFU + ((b >> 16) & 1U);
    return std::bit_cast<float>(b & 0xFFFF0000U);
}

// A norm weight: bf16 [1, W] on the device and its values on the host.
struct Weight {
    ttnn::Tensor t;
    Floats v;
};

const ttiom::DevicePack& pack() {
    static const ttiom::DevicePack p =
        ttiom::DevicePack::open(ttiom::test::require_path("TTIOM_MODEL_DIR") / "device-pack.gguf");
    return p;
}

// The Device Pack's layers.1.attn_norm.weight, uploaded as Weights does.
Weight pack_weight(const MemoryConfig& memory = dram) {
    const ttiom::PackTensor* p = pack().find("layers.1.attn_norm.weight");
    REQUIRE(p != nullptr);
    ttnn::Tensor t = ttiom::dense::upload_pack_tensor(device(), pack(), *p);
    REQUIRE(t.dtype() == DataType::BFLOAT16);
    REQUIRE(t.logical_shape() == ttnn::Shape({1, kW}));
    Floats v = t.to_vector<float>();
    if (memory.buffer_type() != BufferType::DRAM) {
        t = ttnn::to_memory_config(t, memory);
    }
    return {std::move(t), std::move(v)};
}

// splitmix64
struct Random {
    std::uint64_t state;
    std::uint64_t next() {
        std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * static_cast<float>(static_cast<double>(next() >> 11) * 0x1p-53);
    }
};

Floats random_values(std::size_t n, float lo, float hi, std::uint64_t seed) {
    Random rng{seed};
    Floats v(n);
    for (float& x : v) {
        x = rng.uniform(lo, hi);
    }
    return v;
}

// A random bf16 weight of width W (values near the Pack's, in [0.5, 1.5]).
Weight random_weight(std::uint32_t width, std::uint64_t seed) {
    Floats v = random_values(width, 0.5f, 1.5f, seed);
    std::transform(v.begin(), v.end(), v.begin(), bf16_rne);
    const ttnn::Tensor f = ttnn::Tensor::from_vector(
        v,
        TensorSpec(
            ttnn::Shape({1, width}),
            tt::tt_metal::TensorLayout(DataType::FLOAT32, tt::tt_metal::PageConfig(ttnn::Layout::TILE), dram)),
        &device());
    return {ttnn::typecast(f, DataType::BFLOAT16), std::move(v)};  // exact: bf16 values
}

// Golden s2 rows 0-31 of layer 1's `in` (stream 0's first W columns), every other value × √2 to fill all 24
// significand bits (as hc_checks.cpp's check_rms_scale).
Floats golden_rows(std::uint32_t width = kW) {
    static const ttiom::test::dense::Golden g = ttiom::test::dense::Golden::open("s2");
    const Floats src = g.rows(1, "in", 0, 32).data;
    const std::size_t src_width = src.size() / 32;
    REQUIRE(width <= src_width);
    Floats v(std::size_t{32} * width);
    for (std::size_t r = 0; r < 32; ++r) {
        for (std::size_t c = 0; c < width; ++c) {
            const float x = src[(r * src_width) + c];
            v[(r * width) + c] = c % 2 == 0 ? x * 1.4142135f : x;
        }
    }
    return v;
}

float norm_eps() {
    static const float eps = static_cast<float>(
        ttiom::dense::ModelArgs::parse(pack().metadata().get<std::string>("ttiom-pack.config.inference")).norm_eps);
    return eps;
}

// The formula in fp64 on fp32 x and the weight: [rows × W], before the bf16 rounding.
std::vector<double> reference(const Floats& x, const Floats& w, float eps) {
    const std::size_t width = w.size();
    const std::size_t rows = x.size() / width;
    std::vector<double> out(x.size());
    for (std::size_t r = 0; r < rows; ++r) {
        double ss = 0;
        for (std::size_t c = 0; c < width; ++c) {
            ss += double{x[(r * width) + c]} * x[(r * width) + c];
        }
        const double s = 1.0 / std::sqrt((ss / static_cast<double>(width)) + eps);
        for (std::size_t c = 0; c < width; ++c) {
            out[(r * width) + c] = double{x[(r * width) + c]} * s * w[c];
        }
    }
    return out;
}

// x with the low 13 significand bits cleared: what a TF32 path would read.
Floats tf32(Floats x) {
    for (float& v : x) {
        v = std::bit_cast<float>(std::bit_cast<std::uint32_t>(v) & 0xFFFFE000U);
    }
    return x;
}

struct Matches {
    std::size_t mismatches = 0;  // values the rule rejects
    std::size_t boundary = 0;    // values that differ from bf16_rne(v) but lie at a rounding boundary
    std::size_t worst = 0;       // the first mismatch's index
};

// got == bf16_rne(v), or v lies within 2^-16 relative of the midpoint of its two bf16 neighbours and got is one of them
// (fp32 order and rsqrt noise, far below bf16's half ulp of 2^-9).
Matches matches(const Floats& got, const std::vector<double>& want) {
    REQUIRE(got.size() == want.size());
    Matches m;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double v = want[i];
        const float f = static_cast<float>(v);
        if (got[i] == bf16_rne(f)) {
            continue;
        }
        const std::uint32_t b = std::bit_cast<std::uint32_t>(f) & 0xFFFF0000U;
        const float a = std::bit_cast<float>(b), c = std::bit_cast<float>(b + 0x10000U);
        const double mid = (double{a} + double{c}) / 2;
        if (std::abs(v - mid) <= 0x1p-16 * std::abs(v) && (got[i] == a || got[i] == c)) {
            ++m.boundary;
        } else {
            m.worst = m.mismatches == 0 ? i : m.worst;
            ++m.mismatches;
        }
    }
    return m;
}

// On a miss: the first mismatch, and per row the spread of got / want, so that a wrong scale (a constant ratio per
// row) tells itself from a wrong weight (per column).
void diagnose(const std::string& what, const Floats& got, const std::vector<double>& want, std::size_t width) {
    const Matches m = matches(got, want);
    MESSAGE(
        what,
        ": first mismatch at row ",
        m.worst / width,
        " column ",
        m.worst % width,
        ": ",
        got[m.worst],
        " vs ",
        want[m.worst]);
    for (std::size_t r = 0; r < got.size() / width; r += 8) {
        double lo = std::numeric_limits<double>::infinity(), hi = -std::numeric_limits<double>::infinity();
        for (std::size_t c = 0; c < width; ++c) {
            if (want[(r * width) + c] != 0) {
                const double q = got[(r * width) + c] / want[(r * width) + c];
                lo = std::min(lo, q);
                hi = std::max(hi, q);
            }
        }
        MESSAGE(what, ": row ", r, " got / want in [", lo, ", ", hi, "]");
    }
}

Matches check_accuracy(const std::string& what, const Floats& got, const std::vector<double>& want, std::size_t width) {
    const Matches m = matches(got, want);
    MESSAGE(what, ": ", m.mismatches, " mismatches, ", m.boundary, " boundary values of ", got.size());
    CHECK_MESSAGE(m.mismatches == 0, what, ": ", m.mismatches, " values off the fp64 reference");
    if (m.mismatches != 0) {
        diagnose(what, got, want, width);
    }
    return m;
}

bool bitwise_equal(const Floats& a, const Floats& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// One call site: in and out on the device.
struct Site {
    std::uint32_t rows, width;
    ttnn::Tensor in, out;

    Site(const Floats& x, std::uint32_t w = kW, const MemoryConfig& memory = dram) :
        rows(static_cast<std::uint32_t>(x.size() / w)),
        width(w),
        in(fp32(x, rows, w, memory)),
        out(ttnn::create_device_tensor(spec(rows, w, DataType::BFLOAT16, memory), &device())) {}

    Floats call(const Weight& w, float eps) const {
        ttiom::ops::block_norm(in, w.t, eps, out);
        return out.to_vector<float>();
    }
};

void write_in(Site& s, const Floats& x) {
    ttnn::copy_to_device(ttnn::Tensor::from_vector(x, spec(s.rows, s.width)), s.in, ttnn::QueueId(0));
}

struct Differ {
    std::size_t differ = 0;  // values not bitwise equal to the composite's
    std::size_t far = 0;     // values more than one bf16 ulp from it (same sign)
};

// The composite dense::block_norm on the site's tensors against got, the op's output there.
Differ against_composite(const Site& site, const Weight& w, float eps, const Floats& got) {
    const ttnn::Tensor today = ttnn::create_device_tensor(spec(site.rows, site.width, DataType::BFLOAT16), &device());
    ttiom::dense::block_norm(site.in, w.t, eps, today);
    const Floats want = today.to_vector<float>();
    REQUIRE(want.size() == got.size());
    Differ d;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const auto a = static_cast<std::int64_t>(std::bit_cast<std::uint32_t>(got[i]));
        const auto b = static_cast<std::int64_t>(std::bit_cast<std::uint32_t>(want[i]));
        d.differ += static_cast<std::size_t>(a != b);
        d.far += static_cast<std::size_t>(std::abs(a - b) > 0x10000);
    }
    return d;
}

Floats repeat_rows(const Floats& x, std::size_t times) {
    Floats out;
    out.reserve(x.size() * times);
    for (std::size_t i = 0; i < times; ++i) {
        out.insert(out.end(), x.begin(), x.end());
    }
    return out;
}

}  // namespace

// The cheapest smoke test first.
TEST_CASE("device: random R = 32 against fp64") {
    const Floats x = random_values(std::size_t{32} * kW, -3.0f, 3.0f, 1);
    const Weight w = random_weight(kW, 2);
    check_accuracy("random", Site(x).call(w, 1e-6F), reference(x, w.v, 1e-6F), kW);
}

namespace {

// FNV-1a 64 over the values' bits.
std::uint64_t fnv1a(const Floats& v) {
    std::uint64_t h = 0xCBF29CE484222325ULL;
    for (const float f : v) {
        const std::uint32_t b = std::bit_cast<std::uint32_t>(f);
        for (int i = 0; i < 4; ++i) {
            h = (h ^ ((b >> (8 * i)) & 0xFFU)) * 0x100000001B3ULL;
        }
    }
    return h;
}

}  // namespace

// The outputs of the single-program op (one reducer core per row tile, R <= 32 × the grid's cores), recorded on the
// p150a before 005-SSD-STREAMING/OP-BLOCK-NORM-ROWS split R into launches, at commit 0c5b6ef: R <= 3,520 must keep
// them.
TEST_CASE("device: R <= 3,520 outputs are today's op's bits") {
    struct Case {
        std::uint32_t rows, width;
        std::uint64_t hash;
    };
    for (const Case& c :
         {Case{3520, 5120, 0xEE3A45AE332A6CF1ULL},
          Case{2048, 512, 0x63A7EF382E5BB4C6ULL},
          Case{32, 128, 0xA546BE5F39DE13ECULL}}) {
        CAPTURE(c.rows);
        CAPTURE(c.width);
        const Floats x = random_values(std::size_t{c.rows} * c.width, -3.0f, 3.0f, 100 + c.width);
        const Weight w = random_weight(c.width, 200 + c.width);
        const std::uint64_t h = fnv1a(Site(x, c.width).call(w, 1e-6F));
        CHECK(h == c.hash);
    }
}

TEST_CASE("device: golden s2 at R = 32 against fp64, the composite and a TF32 x") {
    const float eps = norm_eps();
    const Floats x = golden_rows();
    const Weight w = pack_weight();
    const Site site(x);
    const Floats got = site.call(w, eps);
    const Matches exact = check_accuracy("golden", got, reference(x, w.v, eps), kW);

    // The composite on the same tensors: equal, or one bf16 ulp apart.
    const Differ d = against_composite(site, w, eps, got);
    MESSAGE("golden: ", d.differ, " values differ from dense::block_norm, ", d.far, " by more than one bf16 ulp");
    CHECK(d.far == 0);

    // Not TF32: the op's output against a reference on x read at TF32 fails clearly more often.
    const Matches lost = matches(got, reference(tf32(x), w.v, eps));
    MESSAGE("golden: against a TF32 x, ", lost.mismatches, " mismatches (exact: ", exact.boundary, " boundary values)");
    CHECK(lost.mismatches >= got.size() / 100);
    CHECK(lost.mismatches >= 10 * exact.boundary);
}

TEST_CASE("device: R = 2048, L1 tensors and W = 128, 512, 1280") {
    const float eps = norm_eps();
    const Floats x = golden_rows();
    const Weight w = pack_weight();
    const Floats once = Site(x).call(w, eps);
    const Floats many = Site(repeat_rows(x, 64)).call(w, eps);
    REQUIRE(many.size() == once.size() * 64);
    std::size_t differ = 0;
    for (std::size_t i = 0; i < 64; ++i) {
        differ += static_cast<std::size_t>(
            std::memcmp(&many[i * once.size()], once.data(), once.size() * sizeof(float)) != 0);
    }
    CHECK_MESSAGE(differ == 0, differ, " of the 64 repeats differ from R = 32");
    CHECK(bitwise_equal(Site(x, kW, l1).call(pack_weight(l1), eps), once));

    // The attention stage's widths (indexer k_norm, kv_norm and the compressor's, q_norm): C = 4, 8, 8 on the p150a
    // (kBlockNormChunksByWidth); the output equals the composite's bitwise.
    for (const std::uint32_t width : {128U, 512U, 1280U}) {
        CAPTURE(width);
        const std::string what = "W = " + std::to_string(width);
        const Floats xw = golden_rows(width);
        const Weight ww = random_weight(width, width);
        const Site site(xw, width);
        const Floats got = site.call(ww, eps);
        check_accuracy(what, got, reference(xw, ww.v, eps), width);
        const Differ d = against_composite(site, ww, eps, got);
        MESSAGE(what, ": ", d.differ, " values differ from dense::block_norm, ", d.far, " by more than one bf16 ulp");
        CHECK(d.differ == 0);
    }
}

// kBlockNormChunksByWidth changed C at W = 128 (1 -> 4) and 512 (2 -> 8), which changes the fp32 order of the
// statistic: on many real rows both C round every value as fp64 does but for rounding-boundary ties, so neither is less
// exact.
TEST_CASE("device: W = 128, 512 on golden c1 rows, the tuned C and the earlier one against fp64") {
    static const ttiom::test::dense::Golden g = ttiom::test::dense::Golden::open("c1");
    const auto rows = static_cast<std::uint32_t>(std::min<std::int64_t>(2048, g.n_tokens() / 32 * 32));
    REQUIRE(rows >= 1024);
    const Floats src = g.rows(1, "in", 0, rows).data;
    const std::size_t src_width = src.size() / rows;
    const float eps = norm_eps();
    for (const auto& [width, earlier] : {std::pair{128U, 1U}, std::pair{512U, 2U}}) {
        CAPTURE(width);
        const std::string what = "c1 W = " + std::to_string(width);
        Floats x(std::size_t{rows} * width);
        for (std::size_t r = 0; r < rows; ++r) {
            std::copy_n(&src[r * src_width], width, &x[r * width]);
        }
        const Weight w = random_weight(width, width);
        const Site site(x, width);
        const Floats got = site.call(w, eps);
        REQUIRE(block_norm_partition(rows, width, 11, 10).chunks != earlier);
        ttiom::ops::detail::block_norm(site.in, w.t, eps, site.out, earlier);
        const Floats before = site.out.to_vector<float>();
        const std::vector<double> want = reference(x, w.v, eps);
        const Matches now = check_accuracy(what, got, want, width);
        const Matches then = check_accuracy(what + " earlier C", before, want, width);
        std::size_t differ = 0;
        for (std::size_t i = 0; i < got.size(); ++i) {
            differ += static_cast<std::size_t>(
                std::bit_cast<std::uint32_t>(got[i]) != std::bit_cast<std::uint32_t>(before[i]));
        }
        MESSAGE(what, ": ", differ, " values differ from the earlier C");
        CHECK(differ <= now.boundary + then.boundary);
    }
}

// Past 32 × 110 rows the op runs launches of up to 110 row tiles (8,192: 110, 110, 36). Distinct random rows, so that a
// wrong page offset in a later launch cannot read or write a copy of the right rows.
TEST_CASE("device: R = 4,096 and 8,192 against fp64, and the same bits as R <= 3,520") {
    constexpr float eps = 1e-6F;
    const Weight w = random_weight(kW, 21);
    {
        const Floats x = random_values(std::size_t{4096} * kW, -3.0f, 3.0f, 22);
        check_accuracy("R = 4096", Site(x).call(w, eps), reference(x, w.v, eps), kW);
    }
    {
        // A short width: C = 8, Kc = 2 on the p150a.
        const Weight w512 = random_weight(512, 23);
        const Floats x = random_values(std::size_t{4096} * 512, -3.0f, 3.0f, 24);
        check_accuracy("R = 4096 W = 512", Site(x, 512).call(w512, eps), reference(x, w512.v, eps), 512);
    }
    const Floats x = random_values(std::size_t{8192} * kW, -3.0f, 3.0f, 25);
    Floats got;
    {
        const Site site(x);
        got = site.call(w, eps);
        const std::size_t entries = device().get_program_cache().num_entries();
        CHECK(bitwise_equal(site.call(w, eps), got));
        CHECK(device().get_program_cache().num_entries() == entries);
    }
    check_accuracy("R = 8192", got, reference(x, w.v, eps), kW);
    // Each launch's rows as one R <= 3,520 call of their own.
    for (const auto& [row0, rows] : {std::pair{0U, 3520U}, std::pair{3520U, 3520U}, std::pair{7040U, 1152U}}) {
        CAPTURE(row0);
        const auto at = [&](const Floats& v, std::size_t row) {
            return v.begin() + static_cast<std::ptrdiff_t>(row * kW);
        };
        const Floats part = Site(Floats(at(x, row0), at(x, row0 + rows))).call(w, eps);
        CHECK(bitwise_equal(Floats(at(got, row0), at(got, row0 + rows)), part));
    }
}

TEST_CASE("device: repeated calls, a program-cache hit and a trace replay are bitwise equal") {
    const float eps = norm_eps();
    const Floats xa = golden_rows(), xb = random_values(std::size_t{32} * kW, -2.0f, 2.0f, 7);
    const Weight wa = pack_weight(), wb = random_weight(kW, 8);
    Site a(xa), b(xb);
    const Floats first = a.call(wa, eps);
    CHECK(bitwise_equal(a.call(wa, eps), first));
    const std::size_t entries = device().get_program_cache().num_entries();
    const Floats other = b.call(wb, eps);  // other buffers, the same program
    CHECK(device().get_program_cache().num_entries() == entries);
    CHECK(bitwise_equal(Site(xa).call(wa, eps), first));

    // Two sites in one trace, replayed after each site's input is swapped for the other's.
    ttnn::MeshDevice* mesh = &device();
    const auto trace = ttnn::operations::trace::begin_trace_capture(mesh, ttnn::QueueId(0));
    ttiom::ops::block_norm(a.in, wa.t, eps, a.out);
    ttiom::ops::block_norm(b.in, wb.t, eps, b.out);
    ttnn::operations::trace::end_trace_capture(mesh, trace, ttnn::QueueId(0));
    write_in(a, xb);
    write_in(b, xa);
    ttnn::operations::trace::execute_trace(mesh, trace, ttnn::QueueId(0), true);
    const Floats ra = a.out.to_vector<float>(), rb = b.out.to_vector<float>();
    ttnn::operations::trace::release_trace(mesh, trace);
    CHECK(bitwise_equal(ra, Site(xb).call(wa, eps)));
    CHECK(bitwise_equal(rb, Site(xa).call(wb, eps)));
    CHECK(!bitwise_equal(rb, other));  // the replay read the new input
}

TEST_CASE("device: calls allocate no device memory") {
    const Weight w = random_weight(kW, 3);
    const Site site(random_values(std::size_t{2048} * kW, -1.0f, 1.0f, 4));
    ttiom::ops::block_norm(site.in, w.t, 1e-6F, site.out);  // compiled
    tt::tt_metal::distributed::Synchronize(device(), std::nullopt);
    const auto& allocator = device().allocator();
    const std::size_t dram_bytes = allocator->get_statistics(BufferType::DRAM).total_allocated_bytes;
    const std::size_t l1_bytes = allocator->get_statistics(BufferType::L1).total_allocated_bytes;
    for (int i = 0; i < 3; ++i) {
        ttiom::ops::block_norm(site.in, w.t, 1e-6F, site.out);
    }
    tt::tt_metal::distributed::Synchronize(device(), std::nullopt);
    CHECK(allocator->get_statistics(BufferType::DRAM).total_allocated_bytes == dram_bytes);
    CHECK(allocator->get_statistics(BufferType::L1).total_allocated_bytes == l1_bytes);
}

TEST_CASE("device: invalid calls throw std::invalid_argument naming the tensor") {
    using Catch = doctest::Contains;
    const Weight w = random_weight(kW, 5);
    const Site site(random_values(std::size_t{32} * kW, -1.0f, 1.0f, 6));
    CHECK_NOTHROW(ttiom::ops::block_norm(site.in, w.t, 1e-6F, site.out));
    const auto tensor =
        [](std::uint32_t rows, std::uint32_t width, DataType dtype, ttnn::Layout layout = ttnn::Layout::TILE) {
            return ttnn::create_device_tensor(spec(rows, width, dtype, dram, layout), &device());
        };
    const auto weight = [](std::uint32_t width, DataType dtype) {
        return ttnn::create_device_tensor(
            TensorSpec(
                ttnn::Shape({1, width}),
                tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(ttnn::Layout::TILE), dram)),
            &device());
    };
    const auto throws = [](const ttnn::Tensor& in, const ttnn::Tensor& wt, const ttnn::Tensor& out, const char* name) {
        CAPTURE(name);
        CHECK_THROWS_WITH_AS(ttiom::ops::block_norm(in, wt, 1e-6F, out), Catch(name), std::invalid_argument);
    };
    throws(
        tensor(32, 5100, DataType::FLOAT32),
        weight(5100, DataType::BFLOAT16),
        tensor(32, 5100, DataType::BFLOAT16),
        "in");                                                                                 // W % 32
    throws(tensor(48, kW, DataType::FLOAT32), w.t, tensor(48, kW, DataType::BFLOAT16), "in");  // R % 32
    throws(tensor(32, kW, DataType::BFLOAT16), w.t, site.out, "in");                           // bf16 in
    throws(site.in, weight(kW, DataType::FLOAT32), site.out, "weight");                        // fp32 weight
    throws(site.in, w.t, tensor(32, kW, DataType::FLOAT32), "out");                            // fp32 out
    throws(tensor(32, kW, DataType::FLOAT32, ttnn::Layout::ROW_MAJOR), w.t, site.out, "in");   // ROW_MAJOR
    throws(site.in, w.t, site.in, "out");                                                      // out aliases in
    throws(site.in, weight(1280, DataType::BFLOAT16), site.out, "weight");                     // another width
}

// Row independence (docs/architecture.md § 8.2.7 row 4): a row's bits must not depend on where it sits in its tile.
// tt-metal's SFPU row SUM adds rows 0-3 and 4-7 of each 8-row group in different trees, which changed the last bit of
// Σ x² for some real rows. Each W = 5120 stream of the golden s2 rows (layers 0 and 1, `in` and the post-attention
// streams: the HC stages' block_norm reads their hc_pre mix) is copied into all 32 rows at R = 32, and into all 64 at
// R = 64: every output row must be bitwise row 0's at R = 32.
// The bf16 rounding of the output hides a last-bit change of the scale for most real rows, so crafted rows add values
// that land on a bf16 rounding midpoint: the first half of the row steps one fp32 ulp at a time across T, the second
// half is b, with T / rms(row) = 1 + 2^-8 (the midpoint above 1) and a weight of ones. Then the outputs near the
// midpoint round one way or the other with the scale's last bit.
Floats crafted_row(int k) {
    const double m = 1.0 + 0x1p-8;
    const double b = 1.0 + (k * 0x1p-6);
    const float t = static_cast<float>(m * b / std::sqrt(2.0 - (m * m)));  // T² = m² (T² + b²) / 2
    Floats row(kW, static_cast<float>(b));
    for (std::size_t j = 0; j < kW / 2; ++j) {
        row[j] = std::bit_cast<float>(std::bit_cast<std::uint32_t>(t) - (kW / 4) + static_cast<std::uint32_t>(j));
    }
    return row;
}

TEST_CASE("rows: a real row copied into 32 rows gives every row the same bits, and R = 64 the same") {
    static const ttiom::test::dense::Golden g = ttiom::test::dense::Golden::open("s2");
    const float eps = norm_eps();
    const Weight real = pack_weight();
    Weight ones{ttnn::Tensor(), Floats(kW, 1.0f)};
    ones.t = ttnn::typecast(
        ttnn::Tensor::from_vector(
            ones.v,
            TensorSpec(
                ttnn::Shape({1, kW}),
                tt::tt_metal::TensorLayout(DataType::FLOAT32, tt::tt_metal::PageConfig(ttnn::Layout::TILE), dram)),
            &device()),
        DataType::BFLOAT16);
    Site r32(Floats(std::size_t{32} * kW)), r64(Floats(std::size_t{64} * kW));
    std::size_t sources = 0, failing = 0;
    for (const int layer : {0, 1, -1}) {  // -1: the crafted rows
        for (const std::string point : {"in", "attn.stream"}) {
            if (layer == -1 && point != "in") {
                continue;
            }
            Floats x;
            if (layer == -1) {
                for (int k = 0; k < 32; ++k) {
                    const Floats row = crafted_row(k);
                    x.insert(x.end(), row.begin(), row.end());
                }
            } else {
                x = point == "in" ? g.rows(layer, point, 0, 32).data : g.post_attn_streams(layer, 0, 32).data;
                REQUIRE(x.size() == std::size_t{32} * 4 * kW);
            }
            const Weight& w = layer == -1 ? ones : real;
            const std::size_t streams = layer == -1 ? 1 : 4;
            for (std::size_t src = 0; src < x.size() / kW; ++src) {
                const auto first = x.begin() + static_cast<std::ptrdiff_t>(src * kW);
                const Floats row(first, first + kW);
                write_in(r32, repeat_rows(row, 32));
                const Floats got = r32.call(w, eps);
                write_in(r64, repeat_rows(row, 64));
                const Floats got64 = r64.call(w, eps);
                std::string differ;  // "5" is row 5 at R = 32, "R64:5" row 5 at R = 64
                for (std::size_t r = 1; r < 32; ++r) {
                    // NOLINTNEXTLINE(bugprone-suspicious-memory-comparison): bit-exact rows wanted
                    if (std::memcmp(&got[r * kW], got.data(), kW * sizeof(float)) != 0) {
                        differ += " " + std::to_string(r);
                    }
                }
                for (std::size_t r = 0; r < 64; ++r) {
                    // NOLINTNEXTLINE(bugprone-suspicious-memory-comparison): bit-exact rows wanted
                    if (std::memcmp(&got64[r * kW], got.data(), kW * sizeof(float)) != 0) {
                        differ += " R64:" + std::to_string(r);
                    }
                }
                ++sources;
                if (!differ.empty()) {
                    ++failing;
                    MESSAGE(
                        (layer == -1 ? std::string("crafted") : "layer " + std::to_string(layer) + " " + point),
                        " row ",
                        src / streams,
                        " stream ",
                        src % streams,
                        ": rows differing from row 0:",
                        differ);
                }
            }
        }
    }
    CHECK_MESSAGE(failing == 0, failing, " of ", sources, " source rows give row-dependent bits");
}

// Under TT_METAL_MOCK_CLUSTER_DESC_PATH (no device): the program is built and its kernels JIT-compiled. Not registered;
// a kernel edit's compile check.
TEST_CASE("mock: the kernels compile") {
    auto& d = device();
    for (const std::uint32_t width : {kW, 512U}) {
        for (const std::uint32_t rows : {32U, 2048U, 4096U}) {
            const ttnn::Tensor in = ttnn::create_device_tensor(spec(rows, width), &d);
            const ttnn::Tensor out = ttnn::create_device_tensor(spec(rows, width, DataType::BFLOAT16), &d);
            const ttnn::Tensor w = ttnn::create_device_tensor(
                TensorSpec(
                    ttnn::Shape({1, width}),
                    tt::tt_metal::TensorLayout(DataType::BFLOAT16, tt::tt_metal::PageConfig(ttnn::Layout::TILE), dram)),
                &d);
            ttiom::ops::block_norm(in, w, 1e-6F, out);
        }
    }
}
