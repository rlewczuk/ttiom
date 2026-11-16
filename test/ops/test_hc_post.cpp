// SPDX-License-Identifier: Apache-2.0

// ttiom::ops::hc_post on the device, bit for bit against hc_reference::post (the composite it replaced) on the same
// device tensors, and within 1e-6 · Σ|terms| of a host double reference. Inputs from fixed seeds: full-mantissa fp32
// residual and mix columns at the column pitch, the mixes' other elements junk unless a case says otherwise; x bf16
// (host-rounded) or fp32.

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cstdlib>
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
#include "ttiom/ops/hc_post.hpp"

using ttiom::ops::hc_post;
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
constexpr std::uint32_t post_width = 4 * pitch, comb_width = 16 * pitch;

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

// v rounded to bf16, nearest even (finite values).
float to_bf16(float v) {
    const std::uint32_t b = std::bit_cast<std::uint32_t>(v);
    return std::bit_cast<float>((b + 0x7FFFU + ((b >> 16) & 1U)) & 0xFFFF0000U);
}

// The host values of one call: the mixes at the column pitch, their other elements junk (junk_seed) or 0.
struct Host {
    std::uint32_t rows;
    bool bf16;
    Floats x, residual, post, comb;
};

Host make_host(std::uint32_t rows, bool bf16, std::uint64_t seed, std::optional<std::uint64_t> junk_seed = 11) {
    Random rng{seed};
    Host h{rows, bf16, Floats(std::size_t{rows} * W), Floats(std::size_t{rows} * 4 * W), {}, {}};
    for (float& v : h.x) {
        v = bf16 ? to_bf16(rng.uniform(-4, 4)) : rng.uniform(-4, 4);
    }
    for (float& v : h.residual) {
        v = rng.uniform(-4, 4);
    }
    Random junk{junk_seed.value_or(0)};
    const auto mix = [&](std::uint32_t width, float hi) {
        Floats m(std::size_t{rows} * width);
        for (std::size_t i = 0; i < m.size(); ++i) {
            const float j = junk.uniform(-1e4F, 1e4F);
            m[i] = i % pitch == 0 ? rng.uniform(0, hi) : junk_seed ? j : 0.0F;
        }
        return m;
    };
    h.post = mix(post_width, 2);
    h.comb = mix(comb_width, 1);
    return h;
}

// The device tensors of one call site.
struct Site {
    std::uint32_t rows;
    ttnn::Tensor x, residual, post, comb, out;

    explicit Site(const Host& h, const MemoryConfig& memory = dram) :
        rows(h.rows),
        x(ttnn::Tensor::from_vector(
            h.x, spec(rows, W, h.bf16 ? DataType::BFLOAT16 : DataType::FLOAT32, memory), &device())),
        residual(ttnn::Tensor::from_vector(h.residual, spec(rows, 4 * W, DataType::FLOAT32, memory), &device())),
        post(ttnn::Tensor::from_vector(h.post, spec(rows, post_width, DataType::FLOAT32, memory), &device())),
        comb(ttnn::Tensor::from_vector(h.comb, spec(rows, comb_width, DataType::FLOAT32, memory), &device())),
        out(ttnn::create_device_tensor(spec(rows, 4 * W, DataType::FLOAT32, memory), &device())) {}

    void call() const { hc_post(x, residual, post, comb, out); }
    // hc_reference::post on the same inputs, into a new tensor.
    Floats today() const {
        const ttnn::Tensor want = ttnn::create_device_tensor(spec(rows, 4 * W), &device());
        ttiom::test::hc_reference::post(x, residual, post, comb, want);
        return want.to_vector<float>();
    }
    void write(const Host& h) {
        const auto put = [](const Floats& v, ttnn::Tensor& t) {
            ttnn::copy_to_device(ttnn::Tensor::from_vector(v, t.tensor_spec()), t, ttnn::QueueId(0));
        };
        put(h.x, x);
        put(h.residual, residual);
        put(h.post, post);
        put(h.comb, comb);
    }
};

// The largest |got − want| / Σ|terms| against the host double reference, in hc_reference::post's order of terms.
double worst_rel(const Host& h, const Floats& got) {
    REQUIRE(got.size() == h.residual.size());
    double worst = 0;
    for (std::size_t r = 0; r < h.rows; ++r) {
        for (std::size_t j = 0; j < 4; ++j) {
            const double p = h.post[(r * post_width) + (pitch * j)];
            double c[4];
            for (std::size_t i = 0; i < 4; ++i) {
                c[i] = h.comb[(r * comb_width) + (pitch * ((4 * i) + j))];
            }
            for (std::size_t col = 0; col < W; ++col) {
                const double t0 = p * h.x[(r * W) + col];
                double want = t0, scale = std::abs(t0);
                for (std::size_t i = 0; i < 4; ++i) {
                    const double t = c[i] * h.residual[(r * 4 * W) + (i * W) + col];
                    want += t;
                    scale += std::abs(t);
                }
                const double g = got[(r * 4 * W) + (j * W) + col];
                if (!std::isfinite(g)) {
                    return INFINITY;
                }
                if (scale > 0) {
                    worst = std::max(worst, std::abs(g - want) / scale);
                }
            }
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
        " values differ from hc_reference::post, largest ",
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

TEST_CASE("smoke: R = 32, x bf16, against the host reference") {
    const Host h = make_host(32, true, 1);
    const Site site(h);
    hc_post(site.x, site.residual, site.post, site.comb, site.out);
    check_bound("smoke", h, site.out.to_vector<float>());
}

TEST_CASE("bitwise equal to the composite hc_reference::post at R = 32, x bf16 and fp32, in DRAM and in L1") {
    for (const bool bf16 : {true, false}) {
        const Host h = make_host(32, bf16, bf16 ? 2 : 3);
        for (const MemoryConfig* memory : {&dram, &l1}) {
            const Site site(h, *memory);
            const Floats want = site.today();
            site.call();
            check_bitwise(
                std::string(bf16 ? "x bf16" : "x fp32") + (memory == &l1 ? ", L1" : ", DRAM"),
                site.out.to_vector<float>(),
                want);
        }
    }
}

TEST_CASE("within 1e-6 of the terms at R = 32, 64 and 2048") {
    for (const std::uint32_t rows : {32U, 64U, 2048U}) {
        const Host h = make_host(rows, true, 10 + rows);
        const Site site(h);
        site.call();
        check_bound("R = " + std::to_string(rows), h, site.out.to_vector<float>());
    }
}

TEST_CASE("junk in the unread mix elements leaves the output bitwise unchanged") {
    const Site zeros(make_host(32, true, 4, std::nullopt));
    const Site junk(make_host(32, true, 4, 5));
    zeros.call();
    junk.call();
    check_bitwise("junk", junk.out.to_vector<float>(), zeros.out.to_vector<float>());
}

TEST_CASE("two calls on other buffers add one cached program per x dtype") {
    // R = 96 is used by no other case, so the first call compiles.
    for (const bool bf16 : {true, false}) {
        CAPTURE(bf16);
        const std::size_t before = device().get_program_cache().num_entries();
        const Host a = make_host(96, bf16, 6), b = make_host(96, bf16, 7);
        const Site first(a), second(b);
        first.call();
        second.call();
        CHECK(device().get_program_cache().num_entries() == before + 1);
        check_bitwise("first", first.out.to_vector<float>(), first.today());
        check_bitwise("second", second.out.to_vector<float>(), second.today());
    }
}

TEST_CASE("a trace replayed after the inputs are rewritten in place gives an eager call's bits") {
    ttnn::MeshDevice* mesh = &device();
    Site site(make_host(32, true, 8));
    site.call();  // compiled before the capture
    const auto trace = ttnn::operations::trace::begin_trace_capture(mesh, ttnn::QueueId(0));
    site.call();
    ttnn::operations::trace::end_trace_capture(mesh, trace, ttnn::QueueId(0));
    const Host fresh = make_host(32, true, 9, 12);
    site.write(fresh);
    ttnn::operations::trace::execute_trace(mesh, trace, ttnn::QueueId(0), true);
    const Floats replayed = site.out.to_vector<float>();
    ttnn::operations::trace::release_trace(mesh, trace);
    const Site eager(fresh);
    eager.call();
    check_bitwise("replay", replayed, eager.out.to_vector<float>());
}

TEST_CASE("calls allocate no device memory") {
    const Site site(make_host(32, true, 13));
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

// Row independence (docs/architecture.md § 8.2.7 row 4): each golden s2 row of layers 0-1 (attn: attn.out on `in`
// with attn.mix.post and .comb; ffn: ffn.out on the post-attention streams with ffn.mix.*) copied into all 32 rows at
// R = 32 and all 64 at R = 64 gives every output row row 0's bits at R = 32.
TEST_CASE("rows: a real row copied into 32 rows gives every row the same bits, and R = 64 the same") {
    static const ttiom::test::dense::Golden g = ttiom::test::dense::Golden::open("s2");
    const auto host = [](std::uint32_t rows) {
        return Host{
            rows,
            true,
            Floats(std::size_t{rows} * W),
            Floats(std::size_t{rows} * 4 * W),
            Floats(std::size_t{rows} * post_width),
            Floats(std::size_t{rows} * comb_width)};
    };
    Site r32(host(32)), r64(host(64));
    std::size_t sources = 0, failing = 0;
    for (const int layer : {0, 1}) {
        for (const std::string sub : {"attn", "ffn"}) {
            const Floats x = g.rows(layer, sub + ".out", 0, 32).data;
            const Floats residual =
                sub == "attn" ? g.rows(layer, "in", 0, 32).data : g.post_attn_streams(layer, 0, 32).data;
            const Floats post = g.rows(layer, sub + ".mix.post", 0, 32).data;
            const Floats comb = g.rows(layer, sub + ".mix.comb", 0, 32).data;
            REQUIRE(x.size() == std::size_t{32} * W);
            REQUIRE(residual.size() == std::size_t{32} * 4 * W);
            REQUIRE(post.size() == std::size_t{32} * 4);
            REQUIRE(comb.size() == std::size_t{32} * 16);
            for (std::size_t src = 0; src < 32; ++src) {
                Floats got[2];
                for (int i = 0; i < 2; ++i) {
                    Site& site = i == 0 ? r32 : r64;
                    const std::size_t n = site.rows;
                    site.write(Host{
                        site.rows,
                        true,
                        copies(x, src, W, n),
                        copies(residual, src, std::size_t{4} * W, n),
                        ttiom::dense::hc::to_columns(copies(post, src, 4, n), 4),
                        ttiom::dense::hc::to_columns(copies(comb, src, 16, n), 16)});
                    site.call();
                    got[i] = site.out.to_vector<float>();
                }
                const std::string differ = rows_differing(got[0], got[1], std::size_t{4} * W);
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
    const Site s(make_host(32, true, 14));
    CHECK_NOTHROW(hc_post(s.x, s.residual, s.post, s.comb, s.out));
    const auto t = [](std::uint32_t rows,
                      std::uint32_t width,
                      DataType dtype = DataType::FLOAT32,
                      ttnn::Layout layout = ttnn::Layout::TILE,
                      const MemoryConfig& memory = dram) {
        return ttnn::create_device_tensor(spec(rows, width, dtype, memory, layout), &device());
    };
    using doctest::Contains;
    for (const std::uint32_t rows : {16U, 48U}) {  // R below 32, and R not a multiple of 32
        CAPTURE(rows);
        CHECK_THROWS_WITH(
            hc_post(
                t(rows, W, DataType::BFLOAT16),
                t(rows, 4 * W),
                t(rows, post_width),
                t(rows, comb_width),
                t(rows, 4 * W)),
            Contains("x has shape"));
    }
    CHECK_THROWS_WITH(hc_post(t(32, 5000), s.residual, s.post, s.comb, s.out), Contains("x has shape"));
    CHECK_THROWS_WITH(hc_post(s.x, t(32, 4 * W - 32), s.post, s.comb, s.out), Contains("residual has shape"));
    CHECK_THROWS_WITH(hc_post(s.x, s.residual, s.post, s.comb, t(32, 4 * W + 32)), Contains("out has shape"));
    CHECK_THROWS_WITH(hc_post(s.x, s.residual, t(32, 96), s.comb, s.out), Contains("post_mix has shape"));
    CHECK_THROWS_WITH(hc_post(s.x, s.residual, s.post, t(32, 480), s.out), Contains("comb has shape"));
    CHECK_THROWS_WITH(hc_post(t(32, W, DataType::INT32), s.residual, s.post, s.comb, s.out), Contains("x is"));
    CHECK_THROWS_WITH(hc_post(s.x, t(32, 4 * W, DataType::BFLOAT16), s.post, s.comb, s.out), Contains("residual is"));
    CHECK_THROWS_WITH(
        hc_post(s.x, s.residual, s.post, s.comb, t(32, 4 * W, DataType::FLOAT32, ttnn::Layout::ROW_MAJOR)),
        Contains("out is not in TILE layout"));
    const MemoryConfig sharded(
        TensorMemoryLayout::WIDTH_SHARDED,
        BufferType::L1,
        tt::tt_metal::ShardSpec(
            tt::tt_metal::num_cores_to_corerangeset(10, device().compute_with_storage_grid_size(), true),
            {32, W / 10},
            tt::tt_metal::ShardOrientation::ROW_MAJOR));
    CHECK_THROWS_WITH(
        hc_post(t(32, W, DataType::BFLOAT16, ttnn::Layout::TILE, sharded), s.residual, s.post, s.comb, s.out),
        Contains("x is not interleaved"));
    CHECK_THROWS_WITH(
        hc_post(s.x, s.residual, s.post, s.comb, s.residual), Contains("residual and out are the same buffer"));
    CHECK_THROWS_WITH(
        hc_post(s.x, s.residual, s.comb, s.comb, s.out), Contains("post_mix and comb are the same buffer"));
}
