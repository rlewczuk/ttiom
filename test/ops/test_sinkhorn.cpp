// SPDX-License-Identifier: Apache-2.0

// ttiom::ops::split_sinkhorn on the device, against the golden kernel set kernels/sinkhorn/rows1024
// (DeepSeek's kernel on the RTX 5090) and against a host double reference of kernel.py's math, which is
// itself checked against rows1024 first. The outputs are at the column pitch of 32 (sinkhorn.hpp): read() maps
// them back to 4, 4 and 16 columns.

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
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/program_cache.hpp>
#include <ttnn/device.hpp>
#include <ttnn/operations/trace.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <ttnn/types.hpp>

#include "dense/hc.hpp"
#include "device_fixture.hpp"
#include "golden.hpp"
#include "ref_dump.hpp"
#include "ttiom/ops/sinkhorn.hpp"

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
