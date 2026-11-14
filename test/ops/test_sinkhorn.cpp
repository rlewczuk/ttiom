// SPDX-License-Identifier: Apache-2.0

// ttiom::ops::split_sinkhorn on the device, against the golden kernel set kernels/sinkhorn/rows1024
// (DeepSeek's kernel on the RTX 5090) and against a host double reference of kernel.py's math, which is
// itself checked against rows1024 first. The outputs are at the column pitch of 32 (sinkhorn.hpp): read() maps
// them back to 4, 4 and 16 columns. The `partition: …` cases are host only (dense_op_sinkhorn_host): the deal of
// sinkhorn_partition on several grids.

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/program_cache.hpp>
#include <tt-metalium/work_split.hpp>
#include <ttnn/device.hpp>
#include <ttnn/operations/trace.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <ttnn/types.hpp>

#include "dense/hc.hpp"
#include "device_fixture.hpp"
#include "golden.hpp"
#include "ops/sinkhorn/partition.hpp"
#include "ops/sinkhorn/sinkhorn_detail.hpp"
#include "ref_dump.hpp"
#include "ttiom/ops/sinkhorn.hpp"

// ---- partition (host) ----------------------------------------------------------------------------------------------

using ttiom::ops::detail::sinkhorn_partition;
using ttiom::ops::detail::SinkhornCore;
using ttiom::ops::detail::SinkhornPartition;

namespace {

constexpr std::pair<std::uint32_t, std::uint32_t> kGrids[] = {{11, 10}, {8, 8}, {1, 1}};
constexpr std::uint32_t kCoresPerTile[] = {1, 2, 3, 5, 9, 17};

// The mixes columns plane p's values depend on (sinkhorn.hpp): pre j on column j, post j on 4 + j, every comb value
// on all of columns 8-23.
std::pair<std::uint32_t, std::uint32_t> columns_of(std::uint32_t plane) {
    return plane < 8 ? std::pair{plane, plane + 1} : std::pair{8U, 24U};
}

// Every (tile, plane) written by exactly one core, which reads every column it depends on and computes its part;
// the tiles of a core contiguous.
void check_partition(const SinkhornPartition& p, std::uint32_t tiles, std::uint32_t grid) {
    CHECK(p.tiles == tiles);
    REQUIRE(p.cores.size() <= grid);
    std::vector<int> written(std::size_t{tiles} * 24, 0);
    for (const SinkhornCore& c : p.cores) {
        CHECK(c.tiles >= 1);
        CHECK(c.first_tile + c.tiles <= tiles);
        CHECK(c.plane_begin < c.plane_end);
        CHECK(c.plane_end <= 24);
        for (std::uint32_t t = c.first_tile; t < c.first_tile + c.tiles; ++t) {
            for (std::uint32_t q = c.plane_begin; q < c.plane_end; ++q) {
                ++written[(std::size_t{t} * 24) + q];
                const auto [lo, hi] = columns_of(q);
                CHECK(c.column_begin <= lo);
                CHECK(c.column_end >= hi);
                CHECK((q < 8 ? c.pre_post : c.comb));
            }
        }
    }
    CHECK(std::ranges::all_of(written, [](int n) { return n == 1; }));
}

}  // namespace

TEST_CASE("partition: every plane once, its columns read, one unit a core when split") {
    for (const auto& [gx, gy] : kGrids) {
        for (const std::uint32_t rows : {32U, 64U, 1024U, 2048U, 4096U}) {
            const std::uint32_t tiles = rows / 32;
            const std::uint32_t grid = gx * gy;
            CAPTURE(gx);
            CAPTURE(gy);
            CAPTURE(rows);
            const SinkhornPartition d = sinkhorn_partition(tiles, gx, gy);
            check_partition(d, tiles, grid);
            // The default: the largest of 9, 5, 3, 2 with tiles · S <= cores, else 1.
            std::uint32_t want = 1;
            for (const std::uint32_t s : {9U, 5U, 3U, 2U}) {
                if (tiles * s <= grid) {
                    want = s;
                    break;
                }
            }
            CHECK(d.cores_per_tile == want);
            for (const std::uint32_t s : kCoresPerTile) {
                CAPTURE(s);
                if (s > 1 && tiles * s > grid) {
                    CHECK_THROWS_AS(sinkhorn_partition(tiles, gx, gy, s), std::invalid_argument);
                    continue;
                }
                const SinkhornPartition p = sinkhorn_partition(tiles, gx, gy, s);
                CHECK(p.cores_per_tile == s);
                check_partition(p, tiles, grid);
                if (s > 1) {
                    CHECK(p.cores.size() == tiles * s);
                    for (const SinkhornCore& c : p.cores) {
                        CHECK(c.tiles == 1);
                        CHECK(c.pre_post != c.comb);  // one part a core
                    }
                }
            }
        }
    }
    // The p150a's 110 cores.
    CHECK(sinkhorn_partition(1, 11, 10).cores_per_tile == 9);
    CHECK(sinkhorn_partition(32, 11, 10).cores_per_tile == 3);
    CHECK(sinkhorn_partition(64, 11, 10).cores_per_tile == 1);
    const SinkhornPartition r32 = sinkhorn_partition(1, 11, 10);
    REQUIRE(r32.cores.size() == 9);
    CHECK(r32.cores[0].plane_end == 8);
    CHECK(r32.cores[0].column_end == 8);
    CHECK(r32.cores[1].column_begin == 8);
    CHECK(r32.cores[1].plane_begin == 8);
    CHECK(r32.cores[1].plane_end == 10);
}

TEST_CASE("partition: one core a tile deals as split_work_to_cores") {
    for (const auto& [gx, gy] : kGrids) {
        for (const std::uint32_t tiles : {1U, 2U, 32U, 64U, 128U, 200U}) {
            CAPTURE(gx);
            CAPTURE(gy);
            CAPTURE(tiles);
            const tt::tt_metal::CoreCoord grid{gx, gy};
            const auto [n, all, group1, group2, per1, per2] = tt::tt_metal::split_work_to_cores(grid, tiles);
            const SinkhornPartition p = sinkhorn_partition(tiles, gx, gy, 1);
            REQUIRE(p.cores.size() == n);
            std::uint32_t done = 0;
            for (std::uint32_t i = 0; i < n; ++i) {
                const tt::tt_metal::CoreCoord core{i / gy, i % gy};
                CHECK(all.contains(core));
                const std::uint32_t want = group1.contains(core) ? per1 : per2;
                CHECK(p.cores[i].tiles == want);
                CHECK(p.cores[i].first_tile == done);
                CHECK(p.cores[i].column_begin == 0);
                CHECK(p.cores[i].column_end == 24);
                CHECK(p.cores[i].plane_begin == 0);
                CHECK(p.cores[i].plane_end == 24);
                done += want;
            }
        }
    }
}

TEST_CASE("partition: invalid inputs throw") {
    CHECK_THROWS_AS(sinkhorn_partition(0, 11, 10), std::invalid_argument);
    for (const std::uint32_t s : {4U, 6U, 8U, 10U, 16U, 18U}) {
        CAPTURE(s);
        CHECK_THROWS_AS(sinkhorn_partition(1, 11, 10, s), std::invalid_argument);
    }
    CHECK_THROWS_AS(sinkhorn_partition(7, 11, 10, 17), std::invalid_argument);  // 119 cores
    CHECK_NOTHROW(sinkhorn_partition(6, 11, 10, 17));
}

// ---- device --------------------------------------------------------------------------------------------------------

using ttiom::ops::SinkhornParams;
using ttiom::ops::split_sinkhorn;
using ttiom::test::RefDump;
using ttiom::test::dense::device;

namespace {

using tt::tt_metal::BufferType;
using tt::tt_metal::MemoryConfig;
using tt::tt_metal::TensorMemoryLayout;
using tt::tt_metal::TensorSpec;
using ttnn::DataType;
using Floats = std::vector<float>;

constexpr std::uint32_t mix_width = 24;
constexpr std::uint32_t pitch = ttiom::dense::hc::kColumnPitch;
constexpr double bound = 1e-4;  // acceptance.md: max abs against golden and against the host reference

const MemoryConfig dram{};
const MemoryConfig l1{TensorMemoryLayout::INTERLEAVED, BufferType::L1};

TensorSpec spec(
    std::uint32_t rows,
    std::uint32_t width,
    const MemoryConfig& memory = dram,
    DataType dtype = DataType::FLOAT32,
    ttnn::Layout layout = ttnn::Layout::TILE) {
    return TensorSpec(
        ttnn::Shape({1, 1, rows, width}), tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(layout), memory));
}

// The golden set: mixes [1024, 24], the parameters at 20 iterations and eps 1e-6, and the three outputs.
struct Golden {
    Floats mixes, pre, post, comb;
    SinkhornParams params{};
};

template <class T>
std::vector<T> copy(const RefDump& d, const std::string& name) {
    const auto s = d.data<T>(name);
    return {s.begin(), s.end()};
}

const Golden& golden() {
    static const Golden g = [] {
        const RefDump d = RefDump::open(ttiom::test::dense::refdata_dir() / "kernels/sinkhorn/rows1024.safetensors");
        Golden out{
            .mixes = copy<float>(d, "mixes"),
            .pre = copy<float>(d, "pre"),
            .post = copy<float>(d, "post"),
            .comb = copy<float>(d, "comb"),
        };
        const Floats scale = copy<float>(d, "hc_scale");
        const Floats base = copy<float>(d, "hc_base");
        REQUIRE(scale.size() == 3);
        REQUIRE(base.size() == mix_width);
        std::copy(scale.begin(), scale.end(), out.params.scale.begin());
        std::copy(base.begin(), base.end(), out.params.base.begin());
        out.params.iters = 20;
        out.params.eps = 1e-6F;
        return out;
    }();
    return g;
}

constexpr std::uint32_t golden_rows = 1024;

// The outputs of R rows, row-major: pre and post 4 per row, comb 16 per row (column 4i + k).
struct Outputs {
    std::vector<double> pre, post, comb;
};

// kernel.py's hc_split_sinkhorn (406-474) in double, in its order.
Outputs reference(std::span<const float> mixes, const SinkhornParams& p) {
    const std::size_t rows = mixes.size() / mix_width;
    const double eps = p.eps;
    const auto sigmoid = [](double x) { return 1.0 / (1.0 + std::exp(-x)); };
    Outputs o{std::vector<double>(rows * 4), std::vector<double>(rows * 4), std::vector<double>(rows * 16)};
    for (std::size_t r = 0; r < rows; ++r) {
        const float* m = &mixes[r * mix_width];
        for (int j = 0; j < 4; ++j) {
            o.pre[r * 4 + j] = sigmoid(double{m[j]} * p.scale[0] + p.base[j]) + eps;
            o.post[r * 4 + j] = 2 * sigmoid(double{m[4 + j]} * p.scale[1] + p.base[4 + j]);
        }
        double c[4][4];
        for (int i = 0; i < 4; ++i) {
            for (int k = 0; k < 4; ++k) {
                c[i][k] = double{m[8 + 4 * i + k]} * p.scale[2] + p.base[8 + 4 * i + k];
            }
        }
        const auto rows_by = [&](double add) {
            for (auto& row : c) {
                const double s = row[0] + row[1] + row[2] + row[3] + add;
                for (double& v : row) {
                    v /= s;
                }
            }
        };
        const auto cols_by = [&](double add) {
            for (int k = 0; k < 4; ++k) {
                const double s = c[0][k] + c[1][k] + c[2][k] + c[3][k] + add;
                for (auto& row : c) {
                    row[k] /= s;
                }
            }
        };
        for (auto& row : c) {
            const double mx = std::max({row[0], row[1], row[2], row[3]});
            for (double& v : row) {
                v = std::exp(v - mx);
            }
        }
        rows_by(0);
        for (auto& row : c) {
            for (double& v : row) {
                v += eps;
            }
        }
        cols_by(eps);
        for (std::uint32_t it = 1; it < p.iters; ++it) {
            rows_by(eps);
            cols_by(eps);
        }
        for (std::size_t i = 0; i < 4; ++i) {
            for (std::size_t k = 0; k < 4; ++k) {
                o.comb[(static_cast<std::size_t>(r) * 16) + (4 * i) + k] = c[i][k];
            }
        }
    }
    return o;
}

struct Error {
    double max_abs = 0;
    double rel_l2 = 0;
    bool finite = true;
};

template <class A, class B>
Error error(const std::vector<A>& got, const std::vector<B>& want) {
    REQUIRE(got.size() == want.size());
    Error e;
    double diff2 = 0;
    double want2 = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double g = got[i];
        const double w = want[i];
        e.finite = e.finite && std::isfinite(g);
        e.max_abs = std::max(e.max_abs, std::abs(g - w));
        diff2 += (g - w) * (g - w);
        want2 += w * w;
    }
    e.rel_l2 = std::sqrt(diff2 / want2);
    return e;
}

// The device tensors of one call site: its mixes and its three outputs.
struct Site {
    std::uint32_t rows;
    ttnn::Tensor mixes, pre, post, comb;

    Site(const Floats& m, const MemoryConfig& memory = dram) :
        rows(static_cast<std::uint32_t>(m.size() / mix_width)),
        mixes(ttnn::Tensor::from_vector(m, spec(rows, mix_width, memory), &device())),
        pre(ttnn::create_device_tensor(spec(rows, 4 * pitch, memory), &device())),
        post(ttnn::create_device_tensor(spec(rows, 4 * pitch, memory), &device())),
        comb(ttnn::create_device_tensor(spec(rows, 16 * pitch, memory), &device())) {}

    void call(const SinkhornParams& p) const { split_sinkhorn(mixes, p, pre, post, comb); }
};

struct Read {
    Floats pre, post, comb;
};

Read read(const Site& s) {
    using ttiom::dense::hc::from_columns;
    return {
        from_columns(s.pre.to_vector<float>(), 4),
        from_columns(s.post.to_vector<float>(), 4),
        from_columns(s.comb.to_vector<float>(), 16)};
}

// Every element of the three outputs off the column pitch is +0, bit for bit.
void check_zeros_off_columns(const Site& s) {
    const std::pair<const char*, const ttnn::Tensor*> outputs[] = {
        {"pre", &s.pre}, {"post", &s.post}, {"comb", &s.comb}};
    for (const auto& [name, t] : outputs) {
        const Floats v = t->to_vector<float>();
        std::size_t nonzero = 0;
        for (std::size_t i = 0; i < v.size(); ++i) {
            nonzero += static_cast<std::size_t>(i % pitch != 0 && std::bit_cast<std::uint32_t>(v[i]) != 0);
        }
        CHECK_MESSAGE(
            nonzero == 0, std::string(name), " at R = ", s.rows, ": ", nonzero, " nonzero elements off the columns");
    }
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
    // Uniform in [lo, hi).
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * static_cast<float>(static_cast<double>(next() >> 11) * 0x1p-53);
    }
};

// Other parameters of the golden set's kind: scale in [0, 1), base in [-2, 2), 20 iterations, eps 1e-6.
SinkhornParams other_params(std::uint64_t seed) {
    Random rng{seed};
    SinkhornParams p{.scale = {}, .base = {}, .iters = 20, .eps = 1e-6F};
    for (float& s : p.scale) {
        s = rng.uniform(0, 1);
    }
    for (float& b : p.base) {
        b = rng.uniform(-2, 2);
    }
    return p;
}

// mixes of n rows, standard-normal-like (uniform in [-2, 2)).
Floats random_mixes(std::uint32_t n, std::uint64_t seed) {
    Random rng{seed};
    Floats m(std::size_t{n} * mix_width);
    for (float& v : m) {
        v = rng.uniform(-2, 2);
    }
    return m;
}

void write_mixes(Site& s, const Floats& m) {
    ttnn::copy_to_device(ttnn::Tensor::from_vector(m, spec(s.rows, mix_width)), s.mixes, ttnn::QueueId(0));
}

// Rows [first, first + n) of each output of got equal those of want from row 0, bit for bit.
bool rows_equal(const Read& got, std::size_t first, const Read& want, std::size_t n) {
    const auto same = [&](const Floats& g, const Floats& w, std::size_t width) {
        return std::memcmp(&g[first * width], w.data(), n * width * sizeof(float)) == 0;
    };
    return same(got.pre, want.pre, 4) && same(got.post, want.post, 4) && same(got.comb, want.comb, 16);
}

// Checks each output within `bound` of want, printing max abs and rel. L2.
template <class W>
void check_within(const std::string& what, const Read& got, const W& want) {
    const std::pair<std::string, Error> errors[] = {
        {"pre", error(got.pre, want.pre)}, {"post", error(got.post, want.post)}, {"comb", error(got.comb, want.comb)}};
    for (const auto& [name, e] : errors) {
        MESSAGE(what, " ", name, ": max abs ", e.max_abs, ", rel. L2 ", e.rel_l2);
        CHECK_MESSAGE(e.finite, what, " ", name, " has a non-finite value");
        CHECK_MESSAGE(e.max_abs <= bound, what, " ", name, ": max abs ", e.max_abs);
    }
}

// The golden rows [first, first + n).
Floats golden_rows_of(const Floats& all, std::size_t width, std::size_t first, std::size_t n) {
    return {
        all.begin() + static_cast<std::ptrdiff_t>(first * width),
        all.begin() + static_cast<std::ptrdiff_t>((first + n) * width)};
}

Golden golden_slice(std::size_t first, std::size_t n) {
    const Golden& g = golden();
    return {
        .mixes = golden_rows_of(g.mixes, mix_width, first, n),
        .pre = golden_rows_of(g.pre, 4, first, n),
        .post = golden_rows_of(g.post, 4, first, n),
        .comb = golden_rows_of(g.comb, 16, first, n),
        .params = g.params,
    };
}

// Times `batches` batches of `calls` host-dispatched calls, each with a wall clock up to Synchronize, prints the
// best, median and worst batch mean and returns the best, in us per call. CPU contention only adds time, and a
// short batch (~1 ms) often runs between two preemptions, so the best batch is closest to the op's own cost.
double best_us_per_call(const Site& site, const SinkhornParams& p, int batches, int calls) {
    std::vector<double> means;
    means.reserve(static_cast<std::size_t>(batches));
    for (int b = 0; b < batches; ++b) {
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < calls; ++i) {
            site.call(p);
        }
        tt::tt_metal::distributed::Synchronize(device(), std::nullopt);
        const std::chrono::duration<double, std::micro> took = std::chrono::steady_clock::now() - start;
        means.push_back(took.count() / calls);
    }
    std::ranges::sort(means);
    const double median = means[means.size() / 2];
    MESSAGE("R = ", site.rows, ": best ", means.front(), ", median ", median, ", worst ", means.back(), " us/call");
    return means.front();
}

}  // namespace

TEST_CASE("invalid calls throw") {
    const SinkhornParams& p = golden().params;
    const Site site(golden_slice(0, 32).mixes);
    CHECK_NOTHROW(site.call(p));

    const auto tensor = [](std::uint32_t rows, std::uint32_t width, DataType dtype, ttnn::Layout layout) {
        return ttnn::create_device_tensor(spec(rows, width, dram, dtype, layout), &device());
    };
    const ttnn::Tensor row_major = tensor(32, mix_width, DataType::FLOAT32, ttnn::Layout::ROW_MAJOR);
    const ttnn::Tensor bf16 = tensor(32, mix_width, DataType::BFLOAT16, ttnn::Layout::TILE);
    const ttnn::Tensor pre64 = tensor(64, 4 * pitch, DataType::FLOAT32, ttnn::Layout::TILE);
    const ttnn::Tensor wide = tensor(32, 32, DataType::FLOAT32, ttnn::Layout::TILE);
    CHECK_THROWS_WITH(
        split_sinkhorn(row_major, p, site.pre, site.post, site.comb), doctest::Contains("not in TILE layout"));
    CHECK_THROWS_WITH(split_sinkhorn(bf16, p, site.pre, site.post, site.comb), doctest::Contains("not FLOAT32"));
    CHECK_THROWS_WITH(split_sinkhorn(site.mixes, p, pre64, site.post, site.comb), doctest::Contains("pre has shape"));
    CHECK_THROWS_WITH(split_sinkhorn(wide, p, site.pre, site.post, site.comb), doctest::Contains("mixes has shape"));
    for (const std::uint32_t rows : {16U, 48U}) {  // R below 32, and R not a multiple of 32
        CAPTURE(rows);
        const auto t = [&](std::uint32_t width) { return tensor(rows, width, DataType::FLOAT32, ttnn::Layout::TILE); };
        CHECK_THROWS_WITH(
            split_sinkhorn(t(mix_width), p, t(4 * pitch), t(4 * pitch), t(16 * pitch)),
            doctest::Contains("mixes has shape"));
    }
    // The widths before the column pitch.
    const auto narrow = [&](std::uint32_t width) { return tensor(32, width, DataType::FLOAT32, ttnn::Layout::TILE); };
    CHECK_THROWS_WITH(
        split_sinkhorn(site.mixes, p, narrow(4), site.post, site.comb), doctest::Contains("pre has shape"));
    CHECK_THROWS_WITH(
        split_sinkhorn(site.mixes, p, site.pre, narrow(4), site.comb), doctest::Contains("post has shape"));
    CHECK_THROWS_WITH(
        split_sinkhorn(site.mixes, p, site.pre, site.post, narrow(16)), doctest::Contains("comb has shape"));
    CHECK_THROWS_WITH(
        split_sinkhorn(site.mixes, p, site.mixes, site.post, site.comb),
        doctest::Contains("mixes and pre are the same buffer"));
    SinkhornParams no_iters = p;
    no_iters.iters = 0;
    CHECK_THROWS_WITH(split_sinkhorn(site.mixes, no_iters, site.pre, site.post, site.comb), doctest::Contains("iters"));
}

TEST_CASE("the host reference matches rows1024") {
    const Golden& g = golden();
    const Outputs want = reference(g.mixes, g.params);
    const std::pair<std::string, Error> errors[] = {
        {"pre", error(want.pre, g.pre)}, {"post", error(want.post, g.post)}, {"comb", error(want.comb, g.comb)}};
    for (const auto& [name, e] : errors) {
        MESSAGE("reference ", name, ": max abs ", e.max_abs, ", rel. L2 ", e.rel_l2);
        CHECK(e.max_abs <= 1e-6);
    }
}

TEST_CASE("rows1024 at R = 1024") {
    const Golden& g = golden();
    const Site site(g.mixes);
    site.call(g.params);
    const Read got = read(site);
    check_within("rows1024", got, g);
    check_within("rows1024 against the reference", got, reference(g.mixes, g.params));
    check_zeros_off_columns(site);
}

TEST_CASE("R = 32 in L1, R = 2048 and 4096, with the repeated rows bitwise equal") {
    const Golden g32 = golden_slice(0, 32);
    const Site small(g32.mixes, l1);
    small.call(g32.params);
    check_within("R = 32 (L1)", read(small), g32);
    check_zeros_off_columns(small);

    // R = 4096 is 128 tiles on the 110-core grid, so some cores run two tiles (the second work group).
    const Golden& g = golden();
    for (const std::size_t copies : {2U, 4U}) {
        const std::size_t rows = copies * golden_rows;
        CAPTURE(rows);
        Floats repeated;
        for (std::size_t i = 0; i < copies; ++i) {
            repeated.insert(repeated.end(), g.mixes.begin(), g.mixes.end());
        }
        const Site big(repeated);
        big.call(g.params);
        const Read got = read(big);
        const Read first{
            golden_rows_of(got.pre, 4, 0, golden_rows),
            golden_rows_of(got.post, 4, 0, golden_rows),
            golden_rows_of(got.comb, 16, 0, golden_rows)};
        check_within("R = " + std::to_string(rows) + ", rows 0-1023", first, g);
        for (std::size_t i = 1; i < copies; ++i) {
            CHECK_MESSAGE(
                rows_equal(got, i * golden_rows, first, golden_rows), "copy ", i, " differs from rows 0-1023");
        }
    }
}

TEST_CASE("junk in rows 1-31 leaves row 0 bitwise unchanged") {
    const Golden g32 = golden_slice(0, 32);
    const Site clean(g32.mixes);
    clean.call(g32.params);
    Floats junk = g32.mixes;
    Random rng{11};
    for (std::size_t i = mix_width; i < junk.size(); ++i) {
        junk[i] = rng.uniform(-1e4F, 1e4F);
    }
    const Site dirty(junk);
    dirty.call(g32.params);
    CHECK(rows_equal(read(dirty), 0, read(clean), 1));
}

// Row independence (docs/architecture.md § 8.2.7 row 4): every 16th golden row copied into all 32 rows at R = 32 and
// all 64 at R = 64 gives every output row row 0's bits at R = 32.
TEST_CASE("rows: a real row copied into 32 rows gives every row the same bits, and R = 64 the same") {
    const Golden& g = golden();
    Site r32(Floats(std::size_t{32} * mix_width)), r64(Floats(std::size_t{64} * mix_width));
    std::size_t sources = 0, failing = 0;
    for (std::size_t src = 0; src < golden_rows; src += 16) {
        Floats one = golden_rows_of(g.mixes, mix_width, src, 1), many;
        for (int i = 0; i < 64; ++i) {
            many.insert(many.end(), one.begin(), one.end());
        }
        write_mixes(r32, golden_rows_of(many, mix_width, 0, 32));
        r32.call(g.params);
        write_mixes(r64, many);
        r64.call(g.params);
        const Read a = read(r32), b = read(r64);
        bool same = true;
        for (std::size_t r = 0; r < 64; ++r) {
            same = same && (r >= 32 || rows_equal(a, r, a, 1)) && rows_equal(b, r, a, 1);
        }
        ++sources;
        if (!same) {
            ++failing;
            MESSAGE("golden row ", src, ": some rows differ from row 0");
        }
    }
    CHECK_MESSAGE(failing == 0, failing, " of ", sources, " source rows give row-dependent bits");
}

TEST_CASE("comb logits up to +-200") {
    // Rows 0-31 with each row's comb logits scaled so that the largest |logit| of the 32 rows is 200.
    Golden g = golden_slice(0, 32);
    const SinkhornParams& p = g.params;
    double largest = 0;
    for (std::size_t r = 0; r < 32; ++r) {
        for (int j = 8; j < 24; ++j) {
            largest = std::max(largest, std::abs(double{g.mixes[r * mix_width + j]} * p.scale[2] + p.base[j]));
        }
    }
    for (std::size_t r = 0; r < 32; ++r) {
        for (int j = 8; j < 24; ++j) {
            float& m = g.mixes[r * mix_width + j];
            const double logit = (double{m} * p.scale[2] + p.base[j]) * (200 / largest);
            m = static_cast<float>((logit - p.base[j]) / p.scale[2]);
        }
    }
    const Site site(g.mixes);
    site.call(p);
    check_within("logits up to +-200", read(site), reference(g.mixes, p));
}

TEST_CASE("every cores_per_tile gives the bits of one core a tile") {
    // Outputs prefilled with junk, so a page some S leaves unwritten shows; R = 64 checks the second tile's cores.
    const SinkhornParams p = other_params(70);
    for (const std::uint32_t rows : {32U, 64U}) {
        const Floats m = random_mixes(rows, 71 + rows);
        const auto run = [&](std::uint32_t s) {
            Site site(m);
            for (ttnn::Tensor* t : {&site.pre, &site.post, &site.comb}) {
                const Floats junk(t->logical_volume(), 12345.0F);
                const ttnn::Tensor host = ttnn::Tensor::from_vector(junk, spec(rows, t->logical_shape()[-1]));
                ttnn::copy_to_device(host, *t, ttnn::QueueId(0));
            }
            ttiom::ops::detail::split_sinkhorn(site.mixes, p, site.pre, site.post, site.comb, s);
            return std::array{site.pre.to_vector<float>(), site.post.to_vector<float>(), site.comb.to_vector<float>()};
        };
        const auto want = run(1);
        for (const std::uint32_t s : kCoresPerTile) {
            CAPTURE(rows);
            CAPTURE(s);
            const auto got = run(s);
            for (std::size_t i = 0; i < 3; ++i) {
                CAPTURE(i);
                REQUIRE(got[i].size() == want[i].size());
                CHECK(std::memcmp(got[i].data(), want[i].data(), got[i].size() * sizeof(float)) == 0);
            }
        }
        // And S = 1 against the reference.
        Site one(m);
        ttiom::ops::detail::split_sinkhorn(one.mixes, p, one.pre, one.post, one.comb, 1);
        check_within("S = 1 at R = " + std::to_string(rows), read(one), reference(m, p));
        check_zeros_off_columns(one);
    }
}

TEST_CASE("calls on other tensors with other scale and base reuse the cached program") {
    // R = 2048 runs on 64 cores, so every core's patched addresses are checked, not only core 0's.
    for (const std::uint32_t rows : {32U, 2048U}) {
        CAPTURE(rows);
        const Site first(random_mixes(rows, 20 + rows));
        first.call(golden().params);
        const std::size_t entries = device().get_program_cache().num_entries();
        const SinkhornParams p = other_params(21 + rows);
        const Floats m = random_mixes(rows, 22 + rows);
        const Site second(m);
        second.call(p);
        check_within("cache hit at R = " + std::to_string(rows), read(second), reference(m, p));
        CHECK(device().get_program_cache().num_entries() == entries);
    }
}

TEST_CASE("one trace holds two call sites and replays with new mixes") {
    ttnn::MeshDevice* mesh = &device();
    const SinkhornParams params[] = {golden().params, other_params(31)};
    Floats mixes[] = {golden_slice(0, 32).mixes, random_mixes(32, 32)};
    Site sites[] = {Site(mixes[0]), Site(mixes[1])};
    const auto both = [&] {
        for (std::size_t i = 0; i < 2; ++i) {
            sites[i].call(params[i]);
        }
    };
    both();  // compiled before the capture
    const auto trace = ttnn::operations::trace::begin_trace_capture(mesh, ttnn::QueueId(0));
    both();
    ttnn::operations::trace::end_trace_capture(mesh, trace, ttnn::QueueId(0));
    for (int replay = 1; replay <= 3; ++replay) {
        CAPTURE(replay);
        for (std::size_t i = 0; i < 2; ++i) {
            mixes[i] = random_mixes(32, (100 * static_cast<std::uint64_t>(replay)) + i);
            write_mixes(sites[i], mixes[i]);
        }
        ttnn::operations::trace::execute_trace(mesh, trace, ttnn::QueueId(0), false);
        for (std::size_t i = 0; i < 2; ++i) {
            check_within(
                "replay " + std::to_string(replay) + " site " + std::to_string(i),
                read(sites[i]),
                reference(mixes[i], params[i]));
        }
    }
    ttnn::operations::trace::release_trace(mesh, trace);
}

TEST_CASE("calls allocate no device memory") {
    const Site site(random_mixes(2048, 41));
    const SinkhornParams& p = golden().params;
    for (int i = 0; i < 3; ++i) {
        site.call(p);
    }
    tt::tt_metal::distributed::Synchronize(device(), std::nullopt);
    const auto& allocator = device().allocator();
    const std::size_t dram_bytes = allocator->get_statistics(BufferType::DRAM).total_allocated_bytes;
    const std::size_t l1_bytes = allocator->get_statistics(BufferType::L1).total_allocated_bytes;
    for (int i = 0; i < 100; ++i) {
        site.call(p);
    }
    tt::tt_metal::distributed::Synchronize(device(), std::nullopt);
    CHECK(allocator->get_statistics(BufferType::DRAM).total_allocated_bytes == dram_bytes);
    CHECK(allocator->get_statistics(BufferType::L1).total_allocated_bytes == l1_bytes);
}

TEST_CASE("time per call and trace bytes") {
    const SinkhornParams& p = golden().params;
    for (const std::uint32_t rows : {32U, 2048U}) {
        const Site site(random_mixes(rows, 50 + rows));
        for (int i = 0; i < 10; ++i) {
            site.call(p);
        }
        tt::tt_metal::distributed::Synchronize(device(), std::nullopt);
        const double best = best_us_per_call(site, p, 50, 20);
        if (rows == 32) {
            // acceptance.md (OP-SINKHORN): 80 calls per decode step stay <= 8 ms; the best of 50 short batches
            // filters CPU contention (with every hardware thread busy it is ~57 us, quiet ~36 us)
            CHECK(best <= 100);
        }
    }

    ttnn::MeshDevice* mesh = &device();
    const Site site(random_mixes(32, 60));
    site.call(p);
    const std::uint32_t before = mesh->get_trace_buffers_size();
    const auto trace = ttnn::operations::trace::begin_trace_capture(mesh, ttnn::QueueId(0));
    site.call(p);
    ttnn::operations::trace::end_trace_capture(mesh, trace, ttnn::QueueId(0));
    const std::uint32_t bytes = mesh->get_trace_buffers_size() - before;
    MESSAGE("one captured call at R = 32: ", bytes, " trace bytes");
    CHECK(bytes <= 64 * 1024);  // acceptance.md: 80 calls then take <= 5 MiB of the trace region
    ttnn::operations::trace::release_trace(mesh, trace);
}
