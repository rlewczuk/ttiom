// SPDX-License-Identifier: Apache-2.0

// ttiom::ops::hc_pre on the device, bit for bit against hc_reference::pre (the composite it replaced) on the same
// device tensors, and within 1e-6 · Σ|terms| of a host double reference. Inputs from fixed seeds: full-mantissa fp32
// streams of both signs across exponents with zeros of both signs, and the mix columns placed by hc::to_columns, its
// other elements junk unless a case says otherwise.

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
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
#include "hc_reference.hpp"
#include "ttiom/ops/hc_pre.hpp"

using ttiom::ops::hc_pre;
using ttiom::test::dense::device;

namespace {

using tt::tt_metal::BufferType;
using tt::tt_metal::MemoryConfig;
using tt::tt_metal::TensorMemoryLayout;
using tt::tt_metal::TensorSpec;
using ttnn::DataType;
using Floats = std::vector<float>;

constexpr std::uint32_t W = 5120;
constexpr std::uint32_t pitch = ttiom::dense::hc::kColumnPitch;
constexpr std::uint32_t mix_width = 4 * pitch;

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

// splitmix64
struct Random {
    std::uint64_t state;
    std::uint64_t next() {
        std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    // Uniform in [lo, hi), all 24 significand bits used.
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * static_cast<float>(static_cast<double>(next() >> 11) * 0x1p-53);
    }
};

// The host values of one call: the mix at the column pitch, its other elements junk (junk_seed) or 0.
struct Host {
    std::uint32_t rows;
    Floats streams, mix;
};

Host make_host(std::uint32_t rows, std::uint64_t seed, std::optional<std::uint64_t> junk_seed = 11) {
    Random rng{seed};
    Host h{rows, Floats(std::size_t{rows} * 4 * W), {}};
    for (float& v : h.streams) {
        // Both signs, magnitudes over 2^-12 .. 2^12, one in 64 a zero of either sign.
        const std::uint64_t r = rng.next();
        const float sign = (r & 1U) != 0 ? -1.0F : 1.0F;
        v = (r >> 1) % 64 == 0 ? sign * 0.0F
                               : sign * std::ldexp(rng.uniform(1, 2), static_cast<int>((r >> 8) % 25) - 12);
    }
    Floats columns(std::size_t{rows} * 4);
    for (float& v : columns) {
        v = rng.uniform(0, 1);
    }
    h.mix = ttiom::dense::hc::to_columns(columns, 4);
    if (junk_seed) {
        Random junk{*junk_seed};
        for (std::size_t i = 0; i < h.mix.size(); ++i) {
            const float j = junk.uniform(-1e4F, 1e4F);
            h.mix[i] = i % pitch == 0 ? h.mix[i] : j;
        }
    }
    return h;
}

// The device tensors of one call site.
struct Site {
    std::uint32_t rows;
    ttnn::Tensor streams, mix, out;

    explicit Site(const Host& h, const MemoryConfig& out_memory = dram) :
        rows(h.rows),
        streams(ttnn::Tensor::from_vector(h.streams, spec(rows, 4 * W), &device())),
        mix(ttnn::Tensor::from_vector(h.mix, spec(rows, mix_width), &device())),
        out(ttnn::create_device_tensor(spec(rows, W, DataType::FLOAT32, out_memory), &device())) {}

    void call() const { hc_pre(streams, mix, out); }
    // hc_reference::pre on the same inputs, into a new tensor.
    Floats today() const {
        const ttnn::Tensor want = ttnn::create_device_tensor(spec(rows, W), &device());
        ttiom::test::hc_reference::pre(streams, mix, want);
        return want.to_vector<float>();
    }
    void write(const Host& h) {
        const auto put = [](const Floats& v, ttnn::Tensor& t) {
            ttnn::copy_to_device(ttnn::Tensor::from_vector(v, t.tensor_spec()), t, ttnn::QueueId(0));
        };
        put(h.streams, streams);
        put(h.mix, mix);
    }
};

// The largest |got − want| / Σ|terms| against the host double reference.
double worst_rel(const Host& h, const Floats& got) {
    REQUIRE(got.size() == std::size_t{h.rows} * W);
    double worst = 0;
    for (std::size_t r = 0; r < h.rows; ++r) {
        double m[4];
        for (std::size_t s = 0; s < 4; ++s) {
            m[s] = h.mix[(r * mix_width) + (pitch * s)];
        }
        for (std::size_t col = 0; col < W; ++col) {
            double want = 0, scale = 0;
            for (std::size_t s = 0; s < 4; ++s) {
                const double t = m[s] * h.streams[(r * 4 * W) + (s * W) + col];
                want += t;
                scale += std::abs(t);
            }
            const double g = got[(r * W) + col];
            if (!std::isfinite(g)) {
                return INFINITY;
            }
            worst = scale > 0 ? std::max(worst, std::abs(g - want) / scale) : std::max(worst, std::abs(g));
        }
    }
    return worst;
}

void check_bound(const std::string& what, const Host& h, const Floats& got) {
    const double worst = worst_rel(h, got);
    MESSAGE(what, ": largest |error| / sum |terms| ", worst);
    CHECK_MESSAGE(worst <= 1e-6, what, ": off by ", worst, " of its terms");
}

// The values whose bits differ, the largest distance in ulps, the first such index, and whether all of them are
// zeros of either sign.
struct Diff {
    std::size_t count = 0, first = 0;
    std::int64_t max_ulp = 0;
    bool zeros_only = true;
};

std::int64_t ordered(float v) {
    const auto b = std::bit_cast<std::uint32_t>(v);
    return (b >> 31) != 0 ? -std::int64_t{b & 0x7FFFFFFFU} : std::int64_t{b};
}

Diff diff(const Floats& got, const Floats& want) {
    REQUIRE(got.size() == want.size());
    Diff d;
    for (std::size_t i = 0; i < got.size(); ++i) {
        if (std::bit_cast<std::uint32_t>(got[i]) != std::bit_cast<std::uint32_t>(want[i])) {
            d.first = d.count == 0 ? i : d.first;
            ++d.count;
            d.max_ulp = std::max(d.max_ulp, std::abs(ordered(got[i]) - ordered(want[i])));
            d.zeros_only = d.zeros_only && got[i] == 0 && want[i] == 0;
        }
    }
    return d;
}

void check_bitwise(const std::string& what, const Floats& got, const Floats& want) {
    const Diff d = diff(got, want);
    CHECK_MESSAGE(
        d.count == 0,
        what,
        ": ",
        d.count,
        " values differ from hc_reference::pre, largest ",
        d.max_ulp,
        " ulp, first at ",
        d.first,
        (d.zeros_only ? " (zeros of either sign only)" : ""),
        d.count > 0 ? " got " + std::to_string(got[d.first]) + " want " + std::to_string(want[d.first]) : "");
}

// Row r of a [rows × width] matrix copied `times` times.
Floats copies(const Floats& v, std::size_t r, std::size_t width, std::size_t times) {
    Floats out;
    out.reserve(width * times);
    for (std::size_t i = 0; i < times; ++i) {
        out.insert(
            out.end(),
            v.begin() + static_cast<std::ptrdiff_t>(r * width),
            v.begin() + static_cast<std::ptrdiff_t>((r + 1) * width));
    }
    return out;
}

// The rows of got32 (R = 32) and got64 (R = 64) whose bits differ from got32's row 0: "5" is row 5 at R = 32,
// "R64:5" row 5 at R = 64; empty when none does.
std::string rows_differing(const Floats& got32, const Floats& got64, std::size_t width) {
    std::string differ;
    for (std::size_t r = 1; r < 32; ++r) {
        if (std::memcmp(&got32[r * width], got32.data(), width * sizeof(float)) != 0) {
            differ += " " + std::to_string(r);
        }
    }
    for (std::size_t r = 0; r < 64; ++r) {
        if (std::memcmp(&got64[r * width], got32.data(), width * sizeof(float)) != 0) {
            differ += " R64:" + std::to_string(r);
        }
    }
    return differ;
}

}  // namespace

TEST_CASE("smoke: R = 32 against the host reference") {
    const Host h = make_host(32, 1);
    const Site site(h);
    site.call();
    check_bound("smoke", h, site.out.to_vector<float>());
}

TEST_CASE("bitwise equal to the composite hc_reference::pre at R = 32, out in DRAM and in L1") {
    const Host h = make_host(32, 2);
    for (const MemoryConfig* memory : {&dram, &l1}) {
        const Site site(h, *memory);
        const Floats want = site.today();
        site.call();
        check_bitwise(memory == &l1 ? "out L1" : "out DRAM", site.out.to_vector<float>(), want);
    }
}

TEST_CASE("within 1e-6 of the terms at R = 32, 64 and 2048") {
    for (const std::uint32_t rows : {32U, 64U, 2048U}) {
        const Host h = make_host(rows, 10 + rows);
        const Site site(h);
        site.call();
        check_bound("R = " + std::to_string(rows), h, site.out.to_vector<float>());
    }
}

TEST_CASE("junk in the unread mix elements leaves the output bitwise unchanged") {
    const Site zeros(make_host(32, 4, std::nullopt));
    const Site junk_a(make_host(32, 4, 5));
    const Site junk_b(make_host(32, 4, 6));
    zeros.call();
    junk_a.call();
    junk_b.call();
    const Floats want = zeros.out.to_vector<float>();
    check_bitwise("junk A", junk_a.out.to_vector<float>(), want);
    check_bitwise("junk B", junk_b.out.to_vector<float>(), want);
}

TEST_CASE("two calls on other buffers add one cached program") {
    // R = 96 is used by no other case, so the first call compiles.
    const std::size_t before = device().get_program_cache().num_entries();
    const Site first(make_host(96, 6)), second(make_host(96, 7));
    first.call();
    second.call();
    const std::size_t after = device().get_program_cache().num_entries();
    check_bitwise("first", first.out.to_vector<float>(), first.today());
    check_bitwise("second", second.out.to_vector<float>(), second.today());
    CHECK(after == before + 1);
}

TEST_CASE("a trace replayed after the inputs are rewritten in place gives an eager call's bits") {
    ttnn::MeshDevice* mesh = &device();
    Site site(make_host(32, 8));
    site.call();  // compiled before the capture
    const auto trace = ttnn::operations::trace::begin_trace_capture(mesh, ttnn::QueueId(0));
    site.call();
    ttnn::operations::trace::end_trace_capture(mesh, trace, ttnn::QueueId(0));
    const Host fresh = make_host(32, 9, 12);
    site.write(fresh);
    ttnn::operations::trace::execute_trace(mesh, trace, ttnn::QueueId(0), true);
    const Floats replayed = site.out.to_vector<float>();
    ttnn::operations::trace::release_trace(mesh, trace);
    const Site eager(fresh);
    eager.call();
    check_bitwise("replay", replayed, eager.out.to_vector<float>());
}

TEST_CASE("calls allocate no device memory") {
    const Site site(make_host(32, 13));
    for (int i = 0; i < 3; ++i) {
        site.call();
    }
    tt::tt_metal::distributed::Synchronize(device(), std::nullopt);
    const auto& allocator = device().allocator();
    const std::size_t dram_bytes = allocator->get_statistics(BufferType::DRAM).total_allocated_bytes;
    const std::size_t l1_bytes = allocator->get_statistics(BufferType::L1).total_allocated_bytes;
    for (int i = 0; i < 100; ++i) {
        site.call();
    }
    tt::tt_metal::distributed::Synchronize(device(), std::nullopt);
    CHECK(allocator->get_statistics(BufferType::DRAM).total_allocated_bytes == dram_bytes);
    CHECK(allocator->get_statistics(BufferType::L1).total_allocated_bytes == l1_bytes);
}

// Row independence (docs/architecture.md § 8.2.7 row 4): each golden s2 row of layers 0-1 (`in` with attn.mix.pre, the
// post-attention streams with ffn.mix.pre) copied into all 32 rows at R = 32 and all 64 at R = 64 gives every output
// row row 0's bits at R = 32.
TEST_CASE("rows: a real row copied into 32 rows gives every row the same bits, and R = 64 the same") {
    static const ttiom::test::dense::Golden g = ttiom::test::dense::Golden::open("s2");
    Site r32(Host{32, Floats(std::size_t{32} * 4 * W), Floats(std::size_t{32} * mix_width)});
    Site r64(Host{64, Floats(std::size_t{64} * 4 * W), Floats(std::size_t{64} * mix_width)});
    std::size_t sources = 0, failing = 0;
    for (const int layer : {0, 1}) {
        for (const std::string sub : {"attn", "ffn"}) {
            const Floats streams =
                sub == "attn" ? g.rows(layer, "in", 0, 32).data : g.post_attn_streams(layer, 0, 32).data;
            const Floats mix = g.rows(layer, sub + ".mix.pre", 0, 32).data;
            REQUIRE(streams.size() == std::size_t{32} * 4 * W);
            REQUIRE(mix.size() == std::size_t{32} * 4);
            for (std::size_t src = 0; src < 32; ++src) {
                Floats got[2];
                for (int i = 0; i < 2; ++i) {
                    Site& site = i == 0 ? r32 : r64;
                    const std::size_t n = site.rows;
                    site.write(Host{
                        site.rows,
                        copies(streams, src, std::size_t{4} * W, n),
                        ttiom::dense::hc::to_columns(copies(mix, src, 4, n), 4)});
                    site.call();
                    got[i] = site.out.to_vector<float>();
                }
                const std::string differ = rows_differing(got[0], got[1], W);
                ++sources;
                if (!differ.empty()) {
                    ++failing;
                    MESSAGE("layer ", layer, " ", sub, " row ", src, ": rows differing from row 0:", differ);
                }
            }
        }
    }
    CHECK_MESSAGE(failing == 0, failing, " of ", sources, " source rows give row-dependent bits");
}

TEST_CASE("invalid calls throw, naming the tensor") {
    const Site s(make_host(32, 14));
    CHECK_NOTHROW(hc_pre(s.streams, s.mix, s.out));
    const auto t = [](std::uint32_t rows,
                      std::uint32_t width,
                      DataType dtype = DataType::FLOAT32,
                      ttnn::Layout layout = ttnn::Layout::TILE,
                      const MemoryConfig& memory = dram) {
        return ttnn::create_device_tensor(spec(rows, width, dtype, memory, layout), &device());
    };
    using doctest::Contains;
    CHECK_THROWS_WITH(hc_pre(t(16, 4 * W), t(16, mix_width), t(16, W)), Contains("out has shape"));  // R < 32
    CHECK_THROWS_WITH(hc_pre(t(48, 4 * W), t(48, mix_width), t(48, W)), Contains("out has shape"));  // R % 32
    CHECK_THROWS_WITH(hc_pre(t(64, 4 * W), s.mix, s.out), Contains("streams has shape"));            // R differs
    CHECK_THROWS_WITH(hc_pre(s.streams, t(64, mix_width), s.out), Contains("pre_mix has shape"));
    CHECK_THROWS_WITH(hc_pre(t(32, 4 * 5000), s.mix, t(32, 5000)), Contains("out has shape"));  // W % 32
    CHECK_THROWS_WITH(hc_pre(s.streams, s.mix, t(32, W - 32)), Contains("streams has shape"));  // out width ≠ W
    CHECK_THROWS_WITH(hc_pre(s.streams, t(32, 96), s.out), Contains("pre_mix has shape"));
    CHECK_THROWS_WITH(hc_pre(t(32, 4 * W, DataType::BFLOAT16), s.mix, s.out), Contains("streams is"));
    CHECK_THROWS_WITH(hc_pre(s.streams, t(32, mix_width, DataType::BFLOAT16), s.out), Contains("pre_mix is"));
    CHECK_THROWS_WITH(hc_pre(s.streams, s.mix, t(32, W, DataType::BFLOAT16)), Contains("out is"));
    CHECK_THROWS_WITH(
        hc_pre(s.streams, s.mix, t(32, W, DataType::FLOAT32, ttnn::Layout::ROW_MAJOR)),
        Contains("out is not in TILE layout"));
    const MemoryConfig sharded(
        TensorMemoryLayout::WIDTH_SHARDED,
        BufferType::L1,
        tt::tt_metal::ShardSpec(
            tt::tt_metal::num_cores_to_corerangeset(10, device().compute_with_storage_grid_size(), true),
            {32, W / 10},
            tt::tt_metal::ShardOrientation::ROW_MAJOR));
    CHECK_THROWS_WITH(
        hc_pre(s.streams, s.mix, t(32, W, DataType::FLOAT32, ttnn::Layout::TILE, sharded)),
        Contains("out is not interleaved"));
    CHECK_THROWS_WITH(hc_pre(s.streams, s.streams, s.out), Contains("streams and pre_mix are the same buffer"));
    CHECK_THROWS_WITH(hc_pre(s.streams, s.mix, s.streams), Contains("streams and out are the same buffer"));
    CHECK_THROWS_WITH(hc_pre(s.streams, s.mix, s.mix), Contains("pre_mix and out are the same buffer"));
}

// Under TT_METAL_MOCK_CLUSTER_DESC_PATH (no device): the program is built and its kernels JIT-compiled. Not
// registered; a kernel edit's compile check.
TEST_CASE("mock: the kernels compile") {
    for (const std::uint32_t rows : {32U, 2048U}) {
        const ttnn::Tensor streams = ttnn::create_device_tensor(spec(rows, 4 * W), &device());
        const ttnn::Tensor mix = ttnn::create_device_tensor(spec(rows, mix_width), &device());
        const ttnn::Tensor out = ttnn::create_device_tensor(spec(rows, W), &device());
        hc_pre(streams, mix, out);
    }
}
