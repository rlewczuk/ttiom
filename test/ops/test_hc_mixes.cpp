// SPDX-License-Identifier: Apache-2.0

// ttiom::ops::hc_mixes. The `partition: …` cases are host only (dense_op_hc_mixes_host): the K partition and the
// reducer order of hc_mixes_partition on several grids. The `device: …` cases (dense_op_hc_mixes_long) run the op
// against a host fp64 reference of the exact fp32 formula and against the composite it replaced
// (hc_reference::mix_projection), on golden s2 streams of layer 1 and the Device Pack's layer 1 hc_attn_fn / hc_ffn_fn,
// and on random rows up to R = 8,192 (several launches) against fp64 and the hashes of the single-program op's outputs.
// The `rows: …` case (dense_op_hc_mixes_rows, a default device entry) checks that a row's bits do not depend on its
// row index.

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/program_cache.hpp>
#include <ttnn/device.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/trace.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "dense/hc.hpp"
#include "dense/model_args.hpp"
#include "dense/weights.hpp"
#include "device_fixture.hpp"
#include "golden.hpp"
#include "hc_reference.hpp"
#include "ops/hc_mixes/partition.hpp"
#include "test_paths.hpp"
#include "ttiom/loader/device_pack.hpp"
#include "ttiom/ops/hc_mixes.hpp"

using ttiom::ops::detail::hc_mixes_l1_bytes;
using ttiom::ops::detail::hc_mixes_partition;
using ttiom::ops::detail::hc_mixes_role;
using ttiom::ops::detail::hc_mixes_square_reducer;
using ttiom::ops::detail::HcMixesLaunch;
using ttiom::ops::detail::HcMixesPartition;
using ttiom::ops::detail::HcMixesRole;
using ttiom::ops::detail::kHcMixesKTiles;
using ttiom::ops::detail::kHcMixesL1Budget;
using ttiom::ops::detail::kHcMixesMinChunkTiles;
using ttiom::ops::detail::kHcMixesProjection;
using ttiom::ops::detail::kHcMixesSquares;

namespace {

constexpr std::pair<std::uint32_t, std::uint32_t> kGrids[] = {{11, 10}, {13, 10}, {8, 8}, {7, 9}};

// One launch: every local unit (t, c) is run once, each core's units are contiguous, and the cores' loads differ by at
// most one.
void check_deal(const HcMixesLaunch& l, std::uint32_t chunks, std::uint32_t grid) {
    REQUIRE(l.first.size() == l.cores);
    REQUIRE(l.count.size() == l.cores);
    CHECK(l.cores == std::min(grid, l.row_tiles * chunks));
    CHECK(l.row_tiles <= l.cores);  // projection reducer t is core t: the launch's row tiles on distinct cores
    CHECK(l.split == (2 * l.row_tiles <= l.cores));
    std::uint32_t next = 0;
    std::uint32_t lo = l.count.front(), hi = l.count.front();
    for (std::uint32_t i = 0; i < l.cores; ++i) {
        CHECK(l.first[i] == next);
        next += l.count[i];
        lo = std::min(lo, l.count[i]);
        hi = std::max(hi, l.count[i]);
    }
    CHECK(next == l.row_tiles * chunks);
    CHECK(hi - lo <= 1);
    CHECK(lo >= 1);
}

// The launches tile row tiles [0, T) in order, each of at most `grid` row tiles, all full but the last, each dealt as
// check_deal says.
void check_deal(const HcMixesPartition& p, std::uint32_t grid) {
    REQUIRE(!p.launches.empty());
    CHECK(p.launches.size() == (p.row_tiles + grid - 1) / grid);
    std::uint32_t row_tile = 0;
    for (std::size_t k = 0; k < p.launches.size(); ++k) {
        CAPTURE(k);
        const HcMixesLaunch& l = p.launches[k];
        CHECK(l.row_tile0 == row_tile);
        CHECK(l.row_tiles >= 1);
        CHECK(l.row_tiles <= grid);
        if (k + 1 < p.launches.size()) {
            CHECK(l.row_tiles == grid);
        }
        row_tile += l.row_tiles;
        check_deal(l, p.chunks, grid);
    }
    CHECK(row_tile == p.row_tiles);
}

}  // namespace

TEST_CASE("partition: every unit once, C fixed by the grid, L1 within budget") {
    for (const auto& [gx, gy] : kGrids) {
        CAPTURE(gx);
        CAPTURE(gy);
        const std::uint32_t grid = gx * gy;
        const HcMixesPartition p32 = hc_mixes_partition(32, gx, gy);
        CHECK(kHcMixesKTiles % p32.chunks == 0);
        CHECK(p32.chunk_tiles * p32.chunks == kHcMixesKTiles);
        CHECK(p32.chunk_tiles >= kHcMixesMinChunkTiles);
        CHECK(p32.chunks <= grid);
        CHECK(p32.l1_bytes == hc_mixes_l1_bytes(p32.chunks));
        CHECK(p32.l1_bytes <= kHcMixesL1Budget);
        // The largest such divisor: the next larger divisor of 640 breaks a rule.
        for (std::uint32_t c = p32.chunks + 1; c <= kHcMixesKTiles; ++c) {
            if (kHcMixesKTiles % c == 0) {
                CHECK((
                    c > grid || kHcMixesKTiles / c < kHcMixesMinChunkTiles || hc_mixes_l1_bytes(c) > kHcMixesL1Budget));
                break;
            }
        }
        for (const std::uint32_t rows : {32U, 64U, 2048U, 32 * grid, 32 * (grid + 1), 4096U, 8192U}) {
            CAPTURE(rows);
            const HcMixesPartition p = hc_mixes_partition(rows, gx, gy);
            CHECK(p.chunks == p32.chunks);  // the same chunk boundaries and fold order at every R
            CHECK(p.row_tiles == rows / 32);
            CHECK(p.l1_bytes == p32.l1_bytes);
            check_deal(p, grid);
        }
    }
}

TEST_CASE("partition: 40 chunks of 16 K tiles on the p150a's grids") {
    CHECK(hc_mixes_partition(32, 11, 10).chunks == 40);
    CHECK(hc_mixes_partition(32, 13, 10).chunks == 40);
    const HcMixesPartition p = hc_mixes_partition(32, 11, 10);
    REQUIRE(p.launches.size() == 1);
    CHECK(p.launches[0].cores == 40);
    CHECK(p.launches[0].count == std::vector<std::uint32_t>(40, 1));
    for (const std::uint32_t rows : {2048U, 3520U}) {  // R <= 32 × 110: one launch, the single program's deal
        CAPTURE(rows);
        const HcMixesPartition one = hc_mixes_partition(rows, 11, 10);
        REQUIRE(one.launches.size() == 1);
        CHECK(one.launches[0].row_tile0 == 0);
        CHECK(one.launches[0].row_tiles == rows / 32);
        CHECK(one.launches[0].cores == 110);
    }
    const HcMixesLaunch big = hc_mixes_partition(2048, 11, 10).launches[0];
    CHECK(big.count.front() == 24);  // 2,560 units: 30 cores of 24, 80 of 23
    CHECK(big.count.back() == 23);
    // 8,192 rows: 256 row tiles in launches of 110, 110 and 36, the last split.
    const HcMixesPartition rows8k = hc_mixes_partition(8192, 11, 10);
    REQUIRE(rows8k.launches.size() == 3);
    CHECK(rows8k.chunks == 40);
    CHECK(rows8k.launches[0].row_tiles == 110);
    CHECK(!rows8k.launches[0].split);
    CHECK(rows8k.launches[1].row_tile0 == 110);
    CHECK(rows8k.launches[1].row_tiles == 110);
    CHECK(!rows8k.launches[1].split);
    CHECK(rows8k.launches[2].row_tile0 == 220);
    CHECK(rows8k.launches[2].row_tiles == 36);
    CHECK(rows8k.launches[2].cores == 110);
    CHECK(rows8k.launches[2].split);
}

TEST_CASE("partition: the square reducer is a second core when the grid has room") {
    const auto only = [](std::uint32_t rows) {
        const HcMixesPartition p = hc_mixes_partition(rows, 11, 10);
        REQUIRE(p.launches.size() == 1);
        return p.launches[0];
    };
    CHECK(only(32).split);
    CHECK(hc_mixes_square_reducer(only(32), 0) == 1);
    CHECK(only(32 * 55).split);
    CHECK(!only(32 * 56).split);
    CHECK(!only(2048).split);
    CHECK(hc_mixes_square_reducer(only(2048), 5) == 5);
}

TEST_CASE("partition: reducers are distinct cores, each among the cores used") {
    // Local row tile t's projection reducer is core t, its square reducer core row_tiles + t when split, else core t
    // (partition.hpp); each waits for one semaphore increment per partial it receives (the scale has its own).
    for (const auto& [gx, gy] : kGrids) {
        const std::uint32_t grid = gx * gy;
        for (const std::uint32_t rows : {32U, 64U, 2048U, 32 * grid, 32 * (grid + 1), 8192U}) {
            CAPTURE(gx);
            CAPTURE(gy);
            CAPTURE(rows);
            const HcMixesPartition p = hc_mixes_partition(rows, gx, gy);
            check_deal(p, grid);
            for (std::size_t k = 0; k < p.launches.size(); ++k) {
                CAPTURE(k);
                const HcMixesLaunch& l = p.launches[k];
                std::vector<std::uint32_t> projection(l.row_tiles, 0), squares(l.row_tiles, 0);
                for (std::uint32_t i = 0; i < l.cores; ++i) {
                    CAPTURE(i);
                    const HcMixesRole r = hc_mixes_role(l, p.chunks, i);
                    if (r.role == 0) {
                        CHECK(r.waits == 0);
                        continue;
                    }
                    REQUIRE(r.tile < l.row_tiles);
                    if ((r.role & kHcMixesProjection) != 0) {
                        CHECK(i == r.tile);
                        ++projection[r.tile];
                    }
                    if ((r.role & kHcMixesSquares) != 0) {
                        CHECK(hc_mixes_square_reducer(l, r.tile) == i);
                        ++squares[r.tile];
                    }
                    if (r.role == (kHcMixesProjection | kHcMixesSquares)) {
                        CHECK(!l.split);
                        CHECK(r.waits == 2 * p.chunks);
                    } else if (r.role == kHcMixesProjection) {
                        CHECK(l.split);
                        CHECK(r.waits == p.chunks);  // the C projections; then the scale, on its own semaphore
                    } else {
                        CHECK(l.split);
                        CHECK(r.role == kHcMixesSquares);
                        CHECK(r.waits == p.chunks);
                    }
                }
                CHECK(projection == std::vector<std::uint32_t>(l.row_tiles, 1));
                CHECK(squares == std::vector<std::uint32_t>(l.row_tiles, 1));
            }
        }
        const HcMixesPartition p = hc_mixes_partition(32 * grid, gx, gy);  // the largest one-launch R
        REQUIRE(p.launches.size() == 1);
        CHECK(p.launches[0].row_tiles == grid);
        CHECK(p.launches[0].cores == grid);
        CHECK(!p.launches[0].split);
    }
}

TEST_CASE("partition: overrides that divide 640 and fit the grid") {
    for (const std::uint32_t c : {20U, 32U, 40U, 80U}) {
        CAPTURE(c);
        const HcMixesPartition p = hc_mixes_partition(32, 11, 10, c);
        CHECK(p.chunks == c);
        CHECK(p.chunk_tiles == kHcMixesKTiles / c);
        check_deal(p, 110);
        check_deal(hc_mixes_partition(2048, 11, 10, c), 110);
        check_deal(hc_mixes_partition(8192, 11, 10, c), 110);
    }
}

TEST_CASE("partition: invalid inputs throw") {
    CHECK_THROWS_AS(hc_mixes_partition(0, 11, 10), std::invalid_argument);
    CHECK_THROWS_AS(hc_mixes_partition(48, 11, 10), std::invalid_argument);
    CHECK_NOTHROW(hc_mixes_partition(32 * 110, 11, 10));
    CHECK_NOTHROW(hc_mixes_partition(32 * 111, 11, 10));                          // R / 32 > cores: two launches
    CHECK_THROWS_AS(hc_mixes_partition(32, 11, 10, 30), std::invalid_argument);   // does not divide 640
    CHECK_THROWS_AS(hc_mixes_partition(32, 11, 10, 128), std::invalid_argument);  // over the grid's cores
    CHECK_THROWS_AS(hc_mixes_partition(32, 13, 10, 128), std::invalid_argument);  // over the L1 budget
    CHECK_THROWS_AS(hc_mixes_partition(32, 1, 1), std::invalid_argument);         // C = 1: Kc = 640 tiles of L1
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
namespace hc = ttiom::dense::hc;

constexpr std::uint32_t kK = 20480;
constexpr std::uint32_t kMix = 24;
constexpr double kBound = 1.3e-4;  // acceptance.md: PRECISION's 1.21e-4 plus 10 %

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

// One sublayer's weight: the bf16 halves on the device and fn's fp32 values [20480 × 24] on the host.
struct Weight {
    ttnn::Tensor hi, lo;
    Floats fn;
};

// The Device Pack's layers.<layer>.<name>, uploaded as Weights does (upload_pack_tensor_split).
Weight pack_weight(const char* name, int layer = 1) {
    static const ttiom::DevicePack pack =
        ttiom::DevicePack::open(ttiom::test::require_path("TTIOM_MODEL_DIR") / "device-pack.gguf");
    const ttiom::PackTensor* t = pack.find("layers." + std::to_string(layer) + "." + name);
    REQUIRE(t != nullptr);
    auto [hi, lo] = ttiom::dense::upload_pack_tensor_split(device(), pack, *t);
    Floats fn = ttiom::dense::upload_pack_tensor(device(), pack, *t).to_vector<float>();
    REQUIRE(fn.size() == std::size_t{kK} * kMix);
    return {std::move(hi), std::move(lo), std::move(fn)};
}

// fn's halves from fp32 values on the host, [1, 1, 20480, 24] bf16 TILE.
Weight host_weight(Floats fn) {
    std::vector<std::uint16_t> h(fn.size()), l(fn.size());
    hc::split_bf16(fn, h, l);
    const auto half = [&](const std::vector<std::uint16_t>& bits) {
        Floats v(bits.size());
        std::transform(bits.begin(), bits.end(), v.begin(), [](std::uint16_t b) {
            return std::bit_cast<float>(std::uint32_t{b} << 16);
        });
        return ttnn::typecast(fp32(v, kK, kMix), DataType::BFLOAT16);  // exact: bf16 values
    };
    return {half(h), half(l), std::move(fn)};
}

// Golden s2 streams of `layer` at `point` ("in" or "attn.stream"), rows 0-31, unmodified.
Floats golden_rows(int layer, const char* point) {
    static const ttiom::test::dense::Golden g = ttiom::test::dense::Golden::open("s2");
    Floats v =
        std::string(point) == "attn.stream" ? g.post_attn_streams(layer, 0, 32).data : g.rows(layer, point, 0, 32).data;
    REQUIRE(v.size() == std::size_t{32} * kK);
    return v;
}

// Layer 1's golden_rows, every other value × √2 to fill all 24 significand bits (as test/dense/blocks/hc.cpp's
// full_mantissa_streams).
Floats golden_streams(const char* point) {
    Floats v = golden_rows(1, point);
    for (std::size_t i = 0; i < v.size(); i += 2) {
        v[i] *= 1.4142135f;
    }
    return v;
}

float norm_eps() {
    static const float eps = [] {
        const ttiom::DevicePack pack =
            ttiom::DevicePack::open(ttiom::test::require_path("TTIOM_MODEL_DIR") / "device-pack.gguf");
        return static_cast<float>(
            ttiom::dense::ModelArgs::parse(pack.metadata().get<std::string>("ttiom-pack.config.inference")).norm_eps);
    }();
    return eps;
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

Floats random_values(std::size_t n, float scale, std::uint64_t seed) {
    Random rng{seed};
    Floats v(n);
    for (float& x : v) {
        x = rng.uniform(-scale, scale);
    }
    return v;
}

// The exact formula in double on fp32 x and fp32 fn: [rows × 24].
std::vector<double> reference(const Floats& x, const Floats& fn, float eps) {
    const std::size_t rows = x.size() / kK;
    std::vector<double> out(rows * kMix);
    for (std::size_t r = 0; r < rows; ++r) {
        const float* xr = &x[r * kK];
        double ss = 0;
        std::vector<double> proj(kMix, 0.0);
        for (std::size_t k = 0; k < kK; ++k) {
            const double xv = xr[k];
            ss += xv * xv;
            const float* f = &fn[k * kMix];
            for (std::size_t c = 0; c < kMix; ++c) {
                proj[c] += xv * f[c];
            }
        }
        const double scale = 1.0 / std::sqrt((ss / kK) + eps);
        for (std::size_t c = 0; c < kMix; ++c) {
            out[(r * kMix) + c] = proj[c] * scale;
        }
    }
    return out;
}

// mixes' [rows × 24] values (the pad columns are dropped by the logical shape).
Floats read(const ttnn::Tensor& mixes) { return mixes.to_vector<float>(); }

double rel_l2(const Floats& got, const std::vector<double>& want) {
    REQUIRE(got.size() == want.size());
    double d2 = 0, w2 = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double d = double{got[i]} - want[i];
        d2 += d * d;
        w2 += want[i] * want[i];
    }
    return std::sqrt(d2 / w2);
}

// On a miss: the worst element, how many values are off by more than the bound's share of the RMS, and per row the
// spread of got / want, so that a wrong scale (a constant ratio per row) tells itself from a wrong projection.
void diagnose(const std::string& what, const Floats& got, const std::vector<double>& want) {
    double w2 = 0;
    for (const double w : want) {
        w2 += w * w;
    }
    const double rms = std::sqrt(w2 / static_cast<double>(want.size()));
    std::size_t worst = 0, off = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double d = std::abs(double{got[i]} - want[i]);
        worst = d > std::abs(double{got[worst]} - want[worst]) ? i : worst;
        off += static_cast<std::size_t>(d > 10 * kBound * rms);
    }
    MESSAGE(
        what,
        ": worst at row ",
        worst / kMix,
        " column ",
        worst % kMix,
        ": ",
        got[worst],
        " vs ",
        want[worst],
        "; ",
        off,
        " values off by > 10 × bound × RMS");
    for (std::size_t r = 0; r < got.size() / kMix; r += 8) {
        double lo = std::numeric_limits<double>::infinity(), hi = -std::numeric_limits<double>::infinity();
        for (std::size_t c = 0; c < kMix; ++c) {
            const double q = got[(r * kMix) + c] / want[(r * kMix) + c];
            lo = std::min(lo, q);
            hi = std::max(hi, q);
        }
        MESSAGE(what, ": row ", r, " got / want in [", lo, ", ", hi, "]");
    }
}

double check_accuracy(const std::string& what, const Floats& got, const std::vector<double>& want) {
    const double e = rel_l2(got, want);
    MESSAGE(what, ": rel L2 to fp64 ", e);
    CHECK_MESSAGE(e <= kBound, what, ": rel L2 ", e, " over ", kBound);
    if (!(e <= kBound)) {
        diagnose(what, got, want);
    }
    return e;
}

bool bitwise_equal(const Floats& a, const Floats& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// One call site: streams and mixes on the device.
struct Site {
    std::uint32_t rows;
    ttnn::Tensor streams, mixes;

    Site(const Floats& x, const MemoryConfig& memory = dram) :
        rows(static_cast<std::uint32_t>(x.size() / kK)),
        streams(fp32(x, rows, kK, memory)),
        mixes(ttnn::create_device_tensor(spec(rows, kMix, DataType::FLOAT32, memory), &device())) {}

    Floats call(const Weight& w, float eps) const {
        ttiom::ops::hc_mixes(streams, w.hi, w.lo, eps, mixes);
        return read(mixes);
    }
};

// The composite the op replaced on the same inputs: hc_reference::mix_projection (hc::mixes before Sinkhorn).
Floats composite(const Site& s, const Weight& w, float eps) {
    const auto t = [&](std::uint32_t width, DataType dtype) {
        return ttnn::create_device_tensor(spec(s.rows, width, dtype), &device());
    };
    const ttnn::Tensor x_hi = t(kK, DataType::BFLOAT16), x_lo = t(kK, DataType::BFLOAT16),
                       m = t(kMix, DataType::FLOAT32);
    ttiom::test::hc_reference::mix_projection(s.streams, w.hi, w.lo, eps, x_hi, x_lo, m);
    return read(m);
}

void write_streams(Site& s, const Floats& x) {
    ttnn::copy_to_device(ttnn::Tensor::from_vector(x, spec(s.rows, kK)), s.streams, ttnn::QueueId(0));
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

// The cheapest smoke test first: random streams and weights at R = 32. Random mixes cancel far more than the model's,
// so the bf16 × 3 method's own error is above 1.3e-4 here: the op is held to the composite's error on the same inputs.
TEST_CASE("device: random R = 32 against fp64 and the composite") {
    const Floats x = random_values(std::size_t{32} * kK, 3.0f, 1);
    const Weight w = host_weight(random_values(std::size_t{kK} * kMix, 0.02f, 2));
    const Site site(x);
    const std::vector<double> want = reference(x, w.fn, 1e-6F);
    const Floats got = site.call(w, 1e-6F);
    const double op = rel_l2(got, want);
    const double today = rel_l2(composite(site, w, 1e-6F), want);
    MESSAGE("random: rel L2 to fp64 ", op, ", composite's ", today);
    CHECK(op <= 1.1 * today);
    if (!(op <= 1.1 * today)) {
        diagnose("random", got, want);
    }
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

// The outputs of the single-program op (one projection reducer core per row tile, R <= 32 × the grid's cores), recorded
// on the p150a before 005-SSD-STREAMING/OP-HC-MIXES-ROWS split R into launches, at commit 3d2ec94: R <= 3,520 must keep
// them. 3,520 is the full grid (flat reducers), 1,760 (2T = 110 cores) and 32 split ones.
TEST_CASE("device: R <= 3,520 outputs are today's op's bits") {
    const Weight w = host_weight(random_values(std::size_t{kK} * kMix, 0.02f, 7));
    for (const auto& [rows, hash] :
         {std::pair{3520U, 0x21DCCC731DB7C33DULL},
          std::pair{1760U, 0x6C20FFFD08A878F8ULL},
          std::pair{32U, 0xBFAE1A2E28DF6EA6ULL}}) {
        CAPTURE(rows);
        const Floats x = random_values(std::size_t{rows} * kK, 3.0f, 100 + (rows / 32));
        const std::uint64_t h = fnv1a(Site(x).call(w, 1e-6F));
        char hex[19];
        std::snprintf(hex, sizeof hex, "0x%016llX", static_cast<unsigned long long>(h));
        CHECK_MESSAGE(h == hash, "R = ", rows, ": hash ", hex);
    }
}

TEST_CASE("device: golden s2 at R = 32 against fp64 and the composite") {
    const float eps = norm_eps();
    for (const auto& [point, fn] : {std::pair{"in", "hc_attn_fn"}, std::pair{"attn.stream", "hc_ffn_fn"}}) {
        const std::string what = std::string(fn) + " on " + point;
        CAPTURE(what);
        const Floats x = golden_streams(point);
        const Weight w = pack_weight(fn);
        const std::vector<double> want = reference(x, w.fn, eps);
        const Site site(x);
        const double op = check_accuracy(what, site.call(w, eps), want);
        const double today = rel_l2(composite(site, w, eps), want);
        MESSAGE(what, ": composite rel L2 to fp64 ", today, ", op / composite ", op / today);
        CHECK(op <= 1.1 * today);

        // Not TF32: x rounded to bf16 (lo = 0) on the host misses the bound, so the test sees a lost lo.
        Floats hi_only = x;
        for (float& v : hi_only) {
            std::uint16_t h = 0, l = 0;
            hc::split_bf16(
                std::span<const float>(&v, 1), std::span<std::uint16_t>(&h, 1), std::span<std::uint16_t>(&l, 1));
            v = std::bit_cast<float>(std::uint32_t{h} << 16);
        }
        const double lost = rel_l2(Site(hi_only).call(w, eps), want);
        MESSAGE(what, ": with x's lo dropped, rel L2 to fp64 ", lost);
        CHECK(lost > kBound);
    }
}

TEST_CASE("device: R = 2048 rows and L1 tensors bitwise equal R = 32 in DRAM") {
    const float eps = norm_eps();
    const Floats x = golden_streams("in");
    const Weight w = pack_weight("hc_attn_fn");
    const Floats once = Site(x).call(w, eps);
    const Floats many = Site(repeat_rows(x, 64)).call(w, eps);
    REQUIRE(many.size() == once.size() * 64);
    std::size_t differ = 0;
    for (std::size_t i = 0; i < 64; ++i) {
        differ += static_cast<std::size_t>(
            std::memcmp(&many[i * once.size()], once.data(), once.size() * sizeof(float)) != 0);
    }
    CHECK_MESSAGE(differ == 0, differ, " of the 64 repeats differ from R = 32");
    CHECK(bitwise_equal(Site(x, l1).call(w, eps), once));
}

// Past 32 × 110 rows the op runs launches of up to 110 row tiles (4,096: 110, 18; 8,192: 110, 110, 36, the last split).
// Distinct random rows, so that a wrong page offset in a later launch cannot read or write a copy of the right rows;
// held to the composite's error on the same rows, as the R = 32 random case. One fp64 reference for both R (4,096's
// rows are 8,192's first). Each Site is freed before the next: 8,192's streams are 671 MB of DRAM.
TEST_CASE("device: R = 4,096 and 8,192 against fp64, and the same bits as R <= 3,520") {
    constexpr float eps = 1e-6F;
    constexpr std::size_t kRows = 8192;
    const Floats x = random_values(kRows * kK, 3.0f, 31);
    const Weight w = host_weight(random_values(std::size_t{kK} * kMix, 0.02f, 32));
    const std::vector<double> want = reference(x, w.fn, eps);
    const auto rows_of = [](const auto& v, std::size_t row0, std::size_t rows, std::size_t width) {
        using V = std::decay_t<decltype(v)>;
        return V(
            v.begin() + static_cast<std::ptrdiff_t>(row0 * width),
            v.begin() + static_cast<std::ptrdiff_t>((row0 + rows) * width));
    };
    const auto check_site = [&](const std::string& what, const Site& site, const Floats& got) {
        const std::vector<double> w_rows = rows_of(want, 0, site.rows, kMix);
        const double op = rel_l2(got, w_rows);
        const double today = rel_l2(composite(site, w, eps), w_rows);
        MESSAGE(what, ": rel L2 to fp64 ", op, ", composite's ", today);
        CHECK_MESSAGE(op <= 1.1 * today, what);
        if (!(op <= 1.1 * today)) {
            diagnose(what, got, w_rows);
        }
    };
    {
        const Site site(rows_of(x, 0, 4096, kK));
        check_site("R = 4096", site, site.call(w, eps));
    }
    Floats got;
    {
        const Site site(x);
        got = site.call(w, eps);
        const std::size_t entries = device().get_program_cache().num_entries();
        CHECK(bitwise_equal(site.call(w, eps), got));
        CHECK(device().get_program_cache().num_entries() == entries);
        check_site("R = 8192", site, got);
    }
    // Each launch's rows as one R <= 3,520 call of their own.
    for (const auto& [row0, rows] : {std::pair{0U, 3520U}, std::pair{3520U, 3520U}, std::pair{7040U, 1152U}}) {
        CAPTURE(row0);
        const Floats part = Site(rows_of(x, row0, rows, kK)).call(w, eps);
        CHECK(bitwise_equal(rows_of(got, row0, rows, kMix), part));
    }
}

TEST_CASE("device: repeated calls, a program-cache hit and a trace replay are bitwise equal") {
    const float eps = norm_eps();
    const Floats xa = golden_streams("in"), xb = golden_streams("attn.stream");
    const Weight wa = pack_weight("hc_attn_fn"), wb = pack_weight("hc_ffn_fn");
    Site a(xa), b(xb);
    const Floats first = a.call(wa, eps);
    CHECK(bitwise_equal(a.call(wa, eps), first));
    const std::size_t entries = device().get_program_cache().num_entries();
    const Floats other = b.call(wb, eps);  // other buffers, the same program
    CHECK(device().get_program_cache().num_entries() == entries);
    CHECK(bitwise_equal(Site(xa).call(wa, eps), first));

    // Two sites in one trace, replayed after each site's streams are swapped for the other's.
    ttnn::MeshDevice* mesh = &device();
    const auto trace = ttnn::operations::trace::begin_trace_capture(mesh, ttnn::QueueId(0));
    ttiom::ops::hc_mixes(a.streams, wa.hi, wa.lo, eps, a.mixes);
    ttiom::ops::hc_mixes(b.streams, wb.hi, wb.lo, eps, b.mixes);
    ttnn::operations::trace::end_trace_capture(mesh, trace, ttnn::QueueId(0));
    write_streams(a, xb);
    write_streams(b, xa);
    ttnn::operations::trace::execute_trace(mesh, trace, ttnn::QueueId(0), true);
    const Floats ra = read(a.mixes), rb = read(b.mixes);
    ttnn::operations::trace::release_trace(mesh, trace);
    CHECK(bitwise_equal(ra, Site(xb).call(wa, eps)));
    CHECK(bitwise_equal(rb, Site(xa).call(wb, eps)));
    CHECK(!bitwise_equal(rb, other));  // the replay read the new streams
}

TEST_CASE("device: calls allocate no device memory") {
    const Weight w = host_weight(random_values(std::size_t{kK} * kMix, 0.02f, 3));
    const Site site(random_values(std::size_t{2048} * kK, 1.0f, 4));
    ttiom::ops::hc_mixes(site.streams, w.hi, w.lo, 1e-6F, site.mixes);  // compiled
    tt::tt_metal::distributed::Synchronize(device(), std::nullopt);
    const auto& allocator = device().allocator();
    const std::size_t dram_bytes = allocator->get_statistics(BufferType::DRAM).total_allocated_bytes;
    const std::size_t l1_bytes = allocator->get_statistics(BufferType::L1).total_allocated_bytes;
    for (int i = 0; i < 3; ++i) {
        ttiom::ops::hc_mixes(site.streams, w.hi, w.lo, 1e-6F, site.mixes);
    }
    tt::tt_metal::distributed::Synchronize(device(), std::nullopt);
    CHECK(allocator->get_statistics(BufferType::DRAM).total_allocated_bytes == dram_bytes);
    CHECK(allocator->get_statistics(BufferType::L1).total_allocated_bytes == l1_bytes);
}

TEST_CASE("device: invalid calls throw std::invalid_argument") {
    const Weight w = host_weight(random_values(std::size_t{kK} * kMix, 0.02f, 5));
    const Site site(random_values(std::size_t{32} * kK, 1.0f, 6));
    CHECK_NOTHROW(ttiom::ops::hc_mixes(site.streams, w.hi, w.lo, 1e-6F, site.mixes));
    const auto tensor =
        [](std::uint32_t rows, std::uint32_t width, DataType dtype, ttnn::Layout layout = ttnn::Layout::TILE) {
            return ttnn::create_device_tensor(spec(rows, width, dtype, dram, layout), &device());
        };
    const auto throws =
        [&](const ttnn::Tensor& x, const ttnn::Tensor& hi, const ttnn::Tensor& lo, const ttnn::Tensor& m) {
            CHECK_THROWS_AS(ttiom::ops::hc_mixes(x, hi, lo, 1e-6F, m), std::invalid_argument);
        };
    throws(tensor(32, 10240, DataType::FLOAT32), w.hi, w.lo, site.mixes);                        // K != 20480
    throws(tensor(48, kK, DataType::FLOAT32), w.hi, w.lo, tensor(48, kMix, DataType::FLOAT32));  // R % 32
    throws(tensor(32, kK, DataType::BFLOAT16), w.hi, w.lo, site.mixes);                          // bf16 streams
    throws(site.streams, tensor(kK, kMix, DataType::FLOAT32), w.lo, site.mixes);                 // fp32 fn
    throws(tensor(32, kK, DataType::FLOAT32, ttnn::Layout::ROW_MAJOR), w.hi, w.lo, site.mixes);
    throws(site.streams, w.hi, w.lo, site.streams);  // mixes aliases streams
    throws(site.streams, w.hi, w.hi, site.mixes);    // fn_lo aliases fn_hi
}

// Row independence (docs/architecture.md § 8.2.7 row 4): a row's bits must not depend on where it sits in its tile.
// tt-metal's SFPU row SUM adds rows 0-3 and 4-7 of each 8-row group in different trees, which changed the last bit of
// Σ x² for some real rows. Each golden row (layers 0 and 1, both sublayers) is copied into all 32 rows at R = 32, and
// into all 64 at R = 64: every output row must be bitwise row 0's at R = 32.
TEST_CASE("rows: a real row copied into 32 rows gives every row the same bits, and R = 64 the same") {
    const float eps = norm_eps();
    Site r32(Floats(std::size_t{32} * kK)), r64(Floats(std::size_t{64} * kK));
    std::size_t sources = 0, failing = 0;
    for (const int layer : {0, 1}) {
        for (const auto& [point, fn] : {std::pair{"in", "hc_attn_fn"}, std::pair{"attn.stream", "hc_ffn_fn"}}) {
            const Floats x = golden_rows(layer, point);
            const Weight w = pack_weight(fn, layer);
            for (std::size_t src = 0; src < 32; ++src) {
                const Floats row(
                    x.begin() + static_cast<std::ptrdiff_t>(src * kK),
                    x.begin() + static_cast<std::ptrdiff_t>((src + 1) * kK));
                write_streams(r32, repeat_rows(row, 32));
                const Floats got = r32.call(w, eps);
                write_streams(r64, repeat_rows(row, 64));
                const Floats got64 = r64.call(w, eps);
                std::string differ;  // "5" is row 5 at R = 32, "R64:5" row 5 at R = 64
                for (std::size_t r = 1; r < 32; ++r) {
                    // NOLINTNEXTLINE(bugprone-suspicious-memory-comparison): bit-exact rows wanted
                    if (std::memcmp(&got[r * kMix], got.data(), kMix * sizeof(float)) != 0) {
                        differ += " " + std::to_string(r);
                    }
                }
                for (std::size_t r = 0; r < 64; ++r) {
                    // NOLINTNEXTLINE(bugprone-suspicious-memory-comparison): bit-exact rows wanted
                    if (std::memcmp(&got64[r * kMix], got.data(), kMix * sizeof(float)) != 0) {
                        differ += " R64:" + std::to_string(r);
                    }
                }
                ++sources;
                if (!differ.empty()) {
                    ++failing;
                    MESSAGE(
                        "layer ",
                        layer,
                        " ",
                        std::string(fn),
                        " on ",
                        std::string(point),
                        " row ",
                        src,
                        ": rows differing from row 0:",
                        differ);
                }
            }
        }
    }
    CHECK_MESSAGE(failing == 0, failing, " of ", sources, " source rows give row-dependent bits");
}

// Under TT_METAL_MOCK_CLUSTER_DESC_PATH (no device): the program is built and its kernels JIT-compiled. Not registered;
// a kernel edit's compile check (plan step 3).
TEST_CASE("mock: the kernels compile") {
    using tt::tt_metal::TensorSpec;
    const auto spec = [](std::uint32_t rows, std::uint32_t width, ttnn::DataType dtype) {
        return TensorSpec(
            ttnn::Shape({1, 1, rows, width}),
            tt::tt_metal::TensorLayout(
                dtype, tt::tt_metal::PageConfig(ttnn::Layout::TILE), tt::tt_metal::MemoryConfig{}));
    };
    auto& d = ttiom::test::dense::device();
    for (const std::uint32_t rows : {32U, 2048U, 4096U}) {
        const ttnn::Tensor x = ttnn::create_device_tensor(spec(rows, 20480, ttnn::DataType::FLOAT32), &d);
        const ttnn::Tensor hi = ttnn::create_device_tensor(spec(20480, 24, ttnn::DataType::BFLOAT16), &d);
        const ttnn::Tensor lo = ttnn::create_device_tensor(spec(20480, 24, ttnn::DataType::BFLOAT16), &d);
        const ttnn::Tensor m = ttnn::create_device_tensor(spec(rows, 24, ttnn::DataType::FLOAT32), &d);
        ttiom::ops::hc_mixes(x, hi, lo, 1e-6F, m);
    }
}
