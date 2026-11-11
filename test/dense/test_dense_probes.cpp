// SPDX-License-Identifier: Apache-2.0

// PROBES on the device: EagerMode on the test's own tensors (driven through the PointSink calls directly), then
// through a LayerStack with identity stages on the real Model Directory, then the state access. Expected values
// are the test's own inputs, an independent bf16 round-to-nearest-even, the Pack's embedding rows and
// docs/architecture.md § 3.3's state layout. Without a Model Directory the binary exits 77 before it opens the
// device: an exit after the device fixture opened it crashes in static teardown.

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <tt-metalium/allocator.hpp>
#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/buffer_types.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <ttnn/types.hpp>

#include "dense/eager_mode.hpp"
#include "dense/kv_state.hpp"
#include "dense/layer_table.hpp"
#include "dense/step_tables.hpp"
#include "dense/testing.hpp"
#include "device_fixture.hpp"
#include "test_paths.hpp"
#include "ttiom/dense/layer_stack.hpp"
#include "ttiom/loader/device_pack.hpp"
#include "ttiom/loader/io.hpp"
#include "ttiom/loader/model_dir.hpp"

using ttiom::DevicePack;
using ttiom::ModelDir;
using ttiom::PackTensor;
using ttiom::dense::Config;
using ttiom::dense::Context;
using ttiom::dense::EagerMode;
using ttiom::dense::EngramHook;
using ttiom::dense::LayerStack;
using ttiom::dense::Logits;
using ttiom::dense::Mode;
using ttiom::dense::MoeDeviceInput;
using ttiom::dense::MoeHook;
using ttiom::dense::MoeInput;
using ttiom::dense::PointMap;
using ttiom::dense::Step;
using ttiom::test::dense::before_device_close;
namespace testing = ttiom::dense::testing;
using State = testing::State;

namespace {

const ModelDir& model_dir();

// The fixture's device, opened only after model_dir(): its exit 77 after the device opened would crash in static
// teardown.
ttnn::MeshDevice& device() {
    (void)model_dir();
    return ttiom::test::dense::device();
}

// ---- The test's own tensors ----

constexpr std::uint32_t kR = 32;
constexpr int kValid = 5;

struct Kind {
    const char* label;
    ttnn::DataType dtype;
    ttnn::Layout layout;
    std::uint32_t width;
};

const std::vector<Kind> kKinds{
    {"fp32 TILE", ttnn::DataType::FLOAT32, ttnn::Layout::TILE, 64},
    {"bf16 TILE", ttnn::DataType::BFLOAT16, ttnn::Layout::TILE, 64},
    {"bf16 ROW_MAJOR", ttnn::DataType::BFLOAT16, ttnn::Layout::ROW_MAJOR, 64},
    {"u32 ROW_MAJOR", ttnn::DataType::UINT32, ttnn::Layout::ROW_MAJOR, 640},
};

bool is_float(const Kind& k) { return k.dtype != ttnn::DataType::UINT32; }

tt::tt_metal::TensorSpec spec(const Kind& k) {
    return {
        ttnn::Shape({1, 1, kR, k.width}),
        tt::tt_metal::TensorLayout(k.dtype, tt::tt_metal::PageConfig(k.layout), tt::tt_metal::MemoryConfig{})};
}

// Bitwise round to nearest even, ties to even (no NaN in the test's values).
std::uint16_t bf16_rne(float f) {
    const std::uint32_t u = std::bit_cast<std::uint32_t>(f);
    return static_cast<std::uint16_t>((u + 0x7FFFU + ((u >> 16) & 1U)) >> 16);
}

float widen(std::uint16_t bits) { return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16); }

// Varied values, most of them not bf16-representable.
float float_value(std::size_t i, std::uint32_t seed) {
    const float m = 1.0f + static_cast<float>(((i * 7'919) + (std::size_t{seed} * 104'729)) % 1'000'003) * 1e-6f;
    return std::ldexp(m, static_cast<int>((i + seed) % 9) - 4) * ((i % 3 == 0) ? -1.0f : 1.0f);
}

// Varied int32 values with kSentinel (-1) among them.
std::int32_t int_value(std::size_t i, std::uint32_t seed) {
    return (i + seed) % 11 == 0 ? -1 : static_cast<std::int32_t>((i * 2'654'435'761U + seed) % 200'000);
}

// A device tensor of `k` holding element i = float_value(i, seed) (bf16-rounded for bf16) or int_value(i, seed).
ttnn::Tensor make(const Kind& k, std::uint32_t seed) {
    const std::size_t n = std::size_t{kR} * k.width;
    switch (k.dtype) {
        case ttnn::DataType::FLOAT32: {
            std::vector<float> v(n);
            for (std::size_t i = 0; i < n; ++i) {
                v[i] = float_value(i, seed);
            }
            return ttnn::Tensor::from_vector(v, spec(k), &device());
        }
        case ttnn::DataType::BFLOAT16: {
            std::vector<bfloat16> v(n);
            for (std::size_t i = 0; i < n; ++i) {
                v[i] = std::bit_cast<bfloat16>(bf16_rne(float_value(i, seed)));
            }
            return ttnn::Tensor::from_vector(v, spec(k), &device());
        }
        default: {
            std::vector<std::uint32_t> v(n);
            for (std::size_t i = 0; i < n; ++i) {
                v[i] = std::bit_cast<std::uint32_t>(int_value(i, seed));
            }
            return ttnn::Tensor::from_vector(v, spec(k), &device());
        }
    }
}

// The tensor's elements as 32-bit patterns: fp32 and u32 as stored, bf16 widened.
std::vector<std::uint32_t> bits(const ttnn::Tensor& t) {
    std::vector<std::uint32_t> out;
    if (t.dtype() == ttnn::DataType::FLOAT32) {
        for (float v : t.to_vector<float>()) {
            out.push_back(std::bit_cast<std::uint32_t>(v));
        }
    } else if (t.dtype() == ttnn::DataType::BFLOAT16) {
        for (bfloat16 v : t.to_vector<bfloat16>()) {
            out.push_back(std::uint32_t{std::bit_cast<std::uint16_t>(v)} << 16);
        }
    } else {
        out = t.to_vector<std::uint32_t>();
    }
    return out;
}

std::vector<std::uint32_t> bits(std::span<const float> v) {
    std::vector<std::uint32_t> out(v.size());
    std::transform(v.begin(), v.end(), out.begin(), [](float f) { return std::bit_cast<std::uint32_t>(f); });
    return out;
}

const std::vector<std::int32_t> kStepTokens(kValid, 1);
const Step kStep{.mode = Mode::Score, .tokens = kStepTokens, .start_pos = 0, .logits = Logits::None};

std::size_t dram_allocated() {
    return device().allocator()->get_statistics(tt::tt_metal::BufferType::DRAM).total_allocated_bytes;
}

void finish() { tt::tt_metal::distributed::Finish(device().mesh_command_queue(0)); }

}  // namespace

TEST_CASE("Probes over 5 valid rows of 32 return the written values exactly; kSentinel reads as -1") {
    for (const Kind& k : kKinds) {
        CAPTURE(k.label);
        ttnn::Tensor t = make(k, 1);
        const std::size_t n = std::size_t{kValid} * k.width;
        EagerMode m;
        m.probe("p", 2);
        m.step_begin(kStep);
        m.at_point("p", 2, t, kValid, nullptr);
        m.step_end();
        if (is_float(k)) {
            const auto got = m.probed("p", 2);
            REQUIRE(got.size() == n);
            std::vector<std::uint32_t> expected(n);  // as make wrote them
            for (std::size_t i = 0; i < n; ++i) {
                const float v = float_value(i, 1);
                expected[i] = k.dtype == ttnn::DataType::FLOAT32 ? std::bit_cast<std::uint32_t>(v)
                                                                 : std::uint32_t{bf16_rne(v)} << 16;
            }
            CHECK(bits(got) == expected);
            CHECK_THROWS_AS((void)m.probed_indices("p", 2), std::out_of_range);
        } else {
            const auto got = m.probed_indices("p", 2);
            REQUIRE(got.size() == n);
            std::vector<std::int32_t> expected(n);
            for (std::size_t i = 0; i < n; ++i) {
                expected[i] = int_value(i, 1);
            }
            CHECK(std::vector<std::int32_t>(got.begin(), got.end()) == expected);
            CHECK(std::count(got.begin(), got.end(), -1) > 0);
            CHECK_THROWS_AS((void)m.probed("p", 2), std::out_of_range);
        }
    }
}

TEST_CASE("An override rewrites the valid rows, bf16 by round to nearest even; padding rows keep their bits") {
    for (const Kind& k : kKinds) {
        CAPTURE(k.label);
        ttnn::Tensor t = make(k, 2);
        const auto before = bits(t);
        const std::size_t n = std::size_t{kValid} * k.width;
        EagerMode m;
        std::vector<std::uint32_t> expected = before;
        if (is_float(k)) {
            std::vector<float> v(n);
            for (std::size_t i = 0; i < n; ++i) {
                v[i] = float_value(i, 3);
            }
            // A tie to even down, a tie to even up, and a value where truncation would differ.
            v[0] = 1.0f + 0x1p-8f;
            v[1] = 1.0f + 3 * 0x1p-8f;
            v[2] = 1.0f + 3 * 0x1p-9f;
            for (std::size_t i = 0; i < n; ++i) {
                expected[i] = k.dtype == ttnn::DataType::FLOAT32 ? std::bit_cast<std::uint32_t>(v[i])
                                                                 : std::uint32_t{bf16_rne(v[i])} << 16;
            }
            if (k.dtype == ttnn::DataType::BFLOAT16) {
                CHECK(widen(static_cast<std::uint16_t>(expected[0] >> 16)) == 1.0f);
                CHECK(widen(static_cast<std::uint16_t>(expected[1] >> 16)) == 1.0f + 0x1p-6f);
                CHECK(widen(static_cast<std::uint16_t>(expected[2] >> 16)) == 1.0f + 0x1p-7f);
            }
            m.override("p", 2, v);
        } else {
            std::vector<std::int32_t> v(n);
            for (std::size_t i = 0; i < n; ++i) {
                v[i] = int_value(i, 4);
                expected[i] = std::bit_cast<std::uint32_t>(v[i]);
            }
            REQUIRE(std::count(v.begin(), v.end(), -1) > 0);
            m.override("p", 2, v);
        }
        finish();
        const std::size_t dram = dram_allocated();
        m.step_begin(kStep);
        m.at_point("p", 2, t, kValid, nullptr);
        CHECK_NOTHROW(m.step_end());
        finish();
        CHECK(dram_allocated() == dram);
        const auto after = bits(t);
        CHECK(std::equal(after.begin(), after.begin() + n, expected.begin()));
        CHECK(std::equal(after.begin() + n, after.end(), before.begin() + n));  // rows 5-31
    }
}

TEST_CASE("A PointMap: the probe returns the golden form, the override stores the device form") {
    // The int32 index list (attn.topk) through its functions, then a floating mix at a column pitch.
    const Kind& k = kKinds[3];
    constexpr int kGolden = 640;
    const PointMap map{
        .golden_width = kGolden,
        .to_golden =
            [](std::span<const std::int32_t> d, std::span<std::int32_t> g) {
                std::transform(d.begin(), d.end(), g.begin(), [](std::int32_t v) { return v + 7; });
            },
        .from_golden =
            [](std::span<const std::int32_t> g, std::span<std::int32_t> d) {
                std::transform(g.begin(), g.end(), d.begin(), [](std::int32_t v) { return v - 7; });
            },
    };
    ttnn::Tensor t = make(k, 5);
    const auto before = bits(t);
    const std::size_t n = std::size_t{kValid} * kGolden;
    std::vector<std::int32_t> golden(n);
    for (std::size_t i = 0; i < n; ++i) {
        golden[i] = int_value(i, 6) + 100;
    }
    EagerMode m;
    m.probe("attn.topk", 4);
    m.override("attn.topk", 4, golden);
    m.step_begin(kStep);
    m.at_point("attn.topk", 4, t, kValid, &map);
    m.step_end();

    const auto probed = m.probed_indices("attn.topk", 4);
    REQUIRE(probed.size() == n);
    bool plus7 = true;
    for (std::size_t i = 0; i < n; ++i) {
        plus7 = plus7 && probed[i] == int_value(i, 5) + 7;
    }
    CHECK(plus7);
    const auto after = bits(t);
    bool minus7 = true;
    for (std::size_t i = 0; i < n; ++i) {
        minus7 = minus7 && std::bit_cast<std::int32_t>(after[i]) == golden[i] - 7;
    }
    CHECK(minus7);
    CHECK(std::equal(after.begin() + n, after.end(), before.begin() + n));

    // A floating point at the mixes' column pitch: golden column c is device column 32c.
    const Kind mix{"fp32 TILE mix", ttnn::DataType::FLOAT32, ttnn::Layout::TILE, 4 * 32};
    const PointMap pitched{.golden_width = 4, .to_golden = {}, .from_golden = {}, .column_pitch = 32};
    ttnn::Tensor f = make(mix, 7);
    const auto f_before = bits(f);
    std::vector<float> f_golden(std::size_t{kValid} * 4);
    for (std::size_t i = 0; i < f_golden.size(); ++i) {
        f_golden[i] = float_value(i, 8);
    }
    m.probe("attn.mix.pre", 4);
    m.override("attn.mix.pre", 4, f_golden);
    m.step_begin(kStep);
    m.at_point("attn.mix.pre", 4, f, kValid, &pitched);
    m.step_end();
    const auto f_probed = m.probed("attn.mix.pre", 4);
    REQUIRE(f_probed.size() == f_golden.size());
    bool columns = true;
    for (std::size_t i = 0; i < f_golden.size(); ++i) {
        columns = columns && std::bit_cast<std::uint32_t>(f_probed[i]) == f_before[i * 32];
    }
    CHECK(columns);
    const auto f_after = bits(f);
    const std::size_t f_n = std::size_t{kValid} * mix.width;
    bool device_form = true;
    for (std::size_t i = 0; i < f_n; ++i) {
        const std::uint32_t want = i % 32 == 0 ? std::bit_cast<std::uint32_t>(f_golden[i / 32]) : 0U;
        device_form = device_form && f_after[i] == want;
    }
    CHECK(device_form);
    CHECK(std::equal(f_after.begin() + f_n, f_after.end(), f_before.begin() + f_n));  // rows 5-31

    // A pitch map on an integer point, a function map on a floating point, a width off the pitch: refused.
    m.probe("q", 4);
    m.step_begin(kStep);
    CHECK_THROWS_AS(m.at_point("q", 4, t, kValid, &pitched), std::invalid_argument);
    CHECK_THROWS_AS(m.at_point("q", 4, f, kValid, &map), std::invalid_argument);
    const PointMap sixteen{.golden_width = 16, .to_golden = {}, .from_golden = {}, .column_pitch = 32};
    CHECK_THROWS_AS(m.at_point("q", 4, f, kValid, &sixteen), std::invalid_argument);
    m.step_end();
}

TEST_CASE("A point reached twice in one step: the probe keeps the first read, the override writes at both") {
    const Kind& k = kKinds[0];
    const std::size_t n = std::size_t{kValid} * k.width;
    ttnn::Tensor t = make(k, 7);
    const auto first = bits(t);
    const ttnn::Tensor other = make(k, 8);
    const auto second = bits(other);

    EagerMode m;
    m.probe("p", 0);
    m.step_begin(kStep);
    m.at_point("p", 0, t, kValid, nullptr);
    ttnn::copy_to_device(other.cpu(), t);  // a device write between the reaches
    m.at_point("p", 0, t, kValid, nullptr);
    m.step_end();
    CHECK(bits(m.probed("p", 0)) == std::vector<std::uint32_t>(first.begin(), first.begin() + n));

    std::vector<float> v(n);
    for (std::size_t i = 0; i < n; ++i) {
        v[i] = float_value(i, 9);
    }
    m.clear();
    m.override("p", 0, v);
    m.step_begin(kStep);
    m.at_point("p", 0, t, kValid, nullptr);
    CHECK(std::equal(v.begin(), v.end(), t.to_vector<float>().begin()));
    ttnn::copy_to_device(other.cpu(), t);
    m.at_point("p", 0, t, kValid, nullptr);
    m.step_end();
    const auto after = bits(t);
    CHECK(std::equal(after.begin(), after.begin() + n, bits(v).begin()));
    CHECK(std::equal(after.begin() + n, after.end(), second.begin() + n));
}

TEST_CASE("Errors: override size, unreached required overrides, probes never read, value kinds") {
    const Kind& k = kKinds[1];
    const std::size_t n = std::size_t{kValid} * k.width;
    ttnn::Tensor t = make(k, 10);
    const auto before = bits(t);
    EagerMode m;

    SUBCASE("not a multiple of the rows: at step_begin") {
        m.override("p", 0, std::vector<float>(n + 1, 1.0f));
        CHECK_THROWS_AS(m.step_begin(kStep), std::invalid_argument);
        m.clear();
        m.override("p", 0, std::vector<float>{});
        CHECK_THROWS_AS(m.step_begin(kStep), std::invalid_argument);
    }
    SUBCASE("rows × another width: at the point, before any write") {
        m.override("p", 0, std::vector<float>(std::size_t{kValid} * 65, 1.0f));
        m.step_begin(kStep);
        CHECK_THROWS_AS(m.at_point("p", 0, t, kValid, nullptr), std::invalid_argument);
        CHECK(bits(t) == before);
        m.step_begin(kStep);  // the failed run's overrides are gone
        CHECK_NOTHROW(m.step_end());
    }
    SUBCASE("a run that throws outside a point: its overrides do not apply to the next run") {
        m.override("p", 0, std::vector<float>(n, 1.0f));
        m.step_begin(kStep);
        m.at_point("p", 0, t, kValid, nullptr);  // reached; the run then throws before step_end
        ttnn::Tensor u = make(k, 11);
        const auto fresh = bits(u);
        m.step_begin(kStep);
        m.at_point("p", 0, u, kValid, nullptr);
        CHECK_NOTHROW(m.step_end());
        CHECK(bits(u) == fresh);
    }
    SUBCASE("int32 values for a floating tensor") {
        m.override("p", 0, std::vector<std::int32_t>(n, 1));
        m.step_begin(kStep);
        CHECK_THROWS_AS(m.at_point("p", 0, t, kValid, nullptr), std::invalid_argument);
        CHECK(bits(t) == before);
    }
    SUBCASE("a required override no point reached: at step_end, naming it; the next step starts clean") {
        m.override("attn.pre_mix", 6, std::vector<float>(n, 1.0f));
        m.step_begin(kStep);
        m.at_point("p", 0, t, kValid, nullptr);
        try {
            m.step_end();
            FAIL("step_end did not throw");
        } catch (const std::logic_error& e) {
            CHECK(std::string(e.what()).find("attn.pre_mix") != std::string::npos);
        }
        m.step_begin(kStep);
        CHECK_NOTHROW(m.step_end());
    }
    SUBCASE("required false: dropped silently") {
        m.override("attn.topk", 6, std::vector<std::int32_t>(std::size_t{kValid} * 640, 0), false);
        m.step_begin(kStep);
        CHECK_NOTHROW(m.step_end());
    }
    SUBCASE("probed of a point never read") {
        m.probe("p", 0);
        m.step_begin(kStep);
        m.at_point("p", 1, t, kValid, nullptr);
        m.step_end();
        CHECK_THROWS_AS((void)m.probed("p", 0), std::out_of_range);
        CHECK_THROWS_AS((void)m.probed("p", 1), std::out_of_range);
        CHECK_THROWS_AS((void)m.probed_indices("q", 0), std::out_of_range);
    }
}

// ---- Through the LayerStack ----

namespace {

constexpr int kLayers = 40;
constexpr int kDim = 5120;
constexpr int kVocab = 129'280;
constexpr std::size_t kStreamsWidth = std::size_t{4} * kDim;
constexpr int kScoreRows = 16;

// $TTIOM_MODEL_DIR, opened once, or exit 77 (ctest's skip) while it holds no manifest.json.
const ModelDir& model_dir() {
    static const ModelDir dir = [] {
        const auto path = ttiom::test::require_path("TTIOM_MODEL_DIR");
        if (!std::filesystem::exists(path / "manifest.json")) {
            std::cerr << "skipped: no " << (path / "manifest.json").string()
                      << "; the Model Directory is built by 002-ENGINE/CONVERT\n";
            std::exit(77);
        }
        return ModelDir::open(path);
    }();
    return dir;
}

// The step's rows of embed.weight, read from the Pack by offset: rows × 5120 bf16 bits.
std::vector<std::uint16_t> embedding_rows(std::span<const std::int32_t> tokens) {
    const DevicePack& pack = model_dir().device_pack();
    const PackTensor& embed = model_dir().embedding();
    const std::size_t row = std::size_t{kDim} * 2;
    std::vector<std::uint16_t> out(tokens.size() * kDim);
    ttiom::io::AlignedBuffer buf;
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        const auto bytes =
            pack.read({.file = embed.bytes.file, .offset = embed.bytes.offset + (tokens[i] * row), .size = row}, buf);
        std::memcpy(out.data() + (i * kDim), bytes.data(), row);
    }
    return out;
}

std::vector<std::int32_t> tokens(int rows, std::uint32_t seed) {
    std::vector<std::int32_t> t(rows);
    std::uint32_t s = seed;
    for (auto& v : t) {
        s = (s * 1'664'525U) + 1'013'904'223U;
        v = static_cast<std::int32_t>(s % kVocab);
    }
    return t;
}

// Every phase call by name, and on request x_host() of every layer at route, as bf16 bits.
struct Calls {
    std::map<std::string, int> count;
    bool keep_x = false;
    std::map<int, std::vector<std::uint16_t>> x;
};

// combine copies a prepared constant 0.5 of the shape into out.
class ConstantMoeHook : public MoeHook {
public:
    explicit ConstantMoeHook(Calls& c) : c_(c) {}

    void prepare(const Context& ctx) override {
        for (std::uint32_t R : {std::uint32_t{32}, static_cast<std::uint32_t>(ctx.chunk_tokens)}) {
            const tt::tt_metal::TensorSpec spec(
                ttnn::Shape({1, 1, R, kDim}),
                tt::tt_metal::TensorLayout(
                    ttnn::DataType::FLOAT32,
                    tt::tt_metal::PageConfig(ttnn::Layout::TILE),
                    tt::tt_metal::MemoryConfig{}));
            constant_.emplace(
                R, ttnn::Tensor::from_vector(std::vector<float>(std::size_t{R} * kDim, 0.5f), spec, &ctx.device));
        }
    }
    void begin(const Step&) override { ++c_.count["moe.begin"]; }
    void end(const Step&) override { ++c_.count["moe.end"]; }
    void route(const MoeInput& in) override {
        ++c_.count["moe.route"];
        if (c_.keep_x) {
            const auto x = in.x_host();
            auto& kept = c_.x[in.layer];
            kept.resize(x.size());
            std::memcpy(kept.data(), x.data(), x.size_bytes());
        }
    }
    void hot(const MoeDeviceInput&) override { ++c_.count["moe.hot"]; }
    void cold(const MoeInput&) override { ++c_.count["moe.cold"]; }
    void combine(const MoeDeviceInput&, ttnn::Tensor& out) override {
        ++c_.count["moe.combine"];
        ttnn::copy(constant_.at(out.logical_shape()[-2]), out);
    }

private:
    Calls& c_;
    std::map<std::uint32_t, ttnn::Tensor> constant_;
};

class NoopEngramHook : public EngramHook {
public:
    explicit NoopEngramHook(Calls& c) : c_(c) {}
    void prepare(const Context&) override {}
    void begin(const Step&) override { ++c_.count["engram.begin"]; }
    void end(const Step&) override { ++c_.count["engram.end"]; }
    void upload(const Step&, int) override { ++c_.count["engram.upload"]; }
    void add(int, ttnn::Tensor&) override { ++c_.count["engram.add"]; }

private:
    Calls& c_;
};

// One step's phase calls (RUNTIME spec § Run); the Engram layers are 1 and 14.
const std::map<std::string, int> kStepCalls{
    {"engram.begin", 1},
    {"engram.upload", 2},
    {"engram.add", 2},
    {"engram.end", 1},
    {"moe.begin", 1},
    {"moe.route", kLayers},
    {"moe.hot", kLayers},
    {"moe.cold", kLayers},
    {"moe.combine", kLayers},
    {"moe.end", 1},
};

struct Shared {
    Calls calls;
    ConstantMoeHook moe{calls};
    NoopEngramHook engram{calls};
    std::unique_ptr<LayerStack> stack;
};

std::unique_ptr<Shared> shared_state;

// Context 4,096, chunk 2,048, no weights, identity stages; opened once.
Shared& shared() {
    if (!shared_state) {
        auto s = std::make_unique<Shared>();
        s->stack = testing::open(
            device(),
            model_dir(),
            Config{.context_length = 4'096, .chunk_tokens = 2'048},
            s->moe,
            &s->engram,
            testing::OpenOptions{.weight_layers = std::vector<int>{}, .top_weights = false});
        shared_state = std::move(s);
        before_device_close([] { shared_state.reset(); });  // its traces go before the device
    }
    return *shared_state;
}

// A Score Window of 16 rows from position 0, its phase calls counted and x_host() kept per layer.
void run_score(Shared& s, std::span<const std::int32_t> t) {
    s.calls.count.clear();
    s.calls.x.clear();
    s.calls.keep_x = true;
    s.stack->run(Step{.mode = Mode::Score, .tokens = t, .start_pos = 0, .logits = Logits::None});
    s.calls.keep_x = false;
}

// Distinct bf16-representable stream values, rows × 4 × 5120, unlike any embedding row.
std::vector<float> stream_values(int rows, std::uint32_t seed) {
    std::vector<float> v(static_cast<std::size_t>(rows) * kStreamsWidth);
    for (std::size_t i = 0; i < v.size(); ++i) {
        v[i] = widen(bf16_rne(static_cast<float>(((i * 31) + seed) % 4'093) * 0x1p-5f - 60.0f));
    }
    return v;
}

// Stream 0 of rows of streams, as bf16 bits (the identity hc_ffn's x).
std::vector<std::uint16_t> stream0(std::span<const float> streams, int rows) {
    std::vector<std::uint16_t> out(static_cast<std::size_t>(rows) * kDim);
    for (std::size_t r = 0; r < static_cast<std::size_t>(rows); ++r) {
        for (std::size_t c = 0; c < kDim; ++c) {
            out[(r * kDim) + c] = bf16_rne(streams[(r * kStreamsWidth) + c]);
        }
    }
    return out;
}

// The embedding rows widened to fp32 bits, ×4 for the streams.
std::vector<std::uint32_t> widened(const std::vector<std::uint16_t>& e, int copies) {
    const std::size_t rows = e.size() / kDim;
    std::vector<std::uint32_t> out;
    out.reserve(e.size() * copies);
    for (std::size_t r = 0; r < rows; ++r) {
        for (int s = 0; s < copies; ++s) {
            for (std::size_t c = 0; c < kDim; ++c) {
                out.push_back(std::uint32_t{e[(r * kDim) + c]} << 16);
            }
        }
    }
    return out;
}

// RAII: eager mode set for one scope.
struct Eager {
    Eager(LayerStack& stack, EagerMode& m) : stack(stack) { testing::set_eager(stack, &m); }
    ~Eager() { testing::set_eager(stack, nullptr); }
    Eager(const Eager&) = delete;
    Eager& operator=(const Eager&) = delete;
    LayerStack& stack;
};

}  // namespace

TEST_CASE("LayerStack probes of embed, in, out and routed.out in a 16-row Score Window") {
    Shared& s = shared();
    const auto t = tokens(kScoreRows, 1);
    const auto e = embedding_rows(t);
    EagerMode m;
    m.probe("embed", -1);
    for (int L : {0, 1, 39}) {
        m.probe("in", L);
        m.probe("out", L);
    }
    m.probe("routed.out", 0);
    m.probe("routed.out", 39);
    {
        Eager eager(*s.stack, m);
        run_score(s, t);
    }
    CHECK(s.calls.count == kStepCalls);
    CHECK(bits(m.probed("embed", -1)) == widened(e, 1));
    const auto streams = widened(e, 4);
    for (int L : {0, 1, 39}) {
        CAPTURE(L);
        CHECK(bits(m.probed("in", L)) == streams);
        CHECK(bits(m.probed("out", L)) == streams);
    }
    for (int L : {0, 39}) {
        CAPTURE(L);
        const auto r = m.probed("routed.out", L);
        CHECK(r.size() == std::size_t{kScoreRows} * kDim);
        CHECK(std::all_of(r.begin(), r.end(), [](float v) { return v == 0.5f; }));
    }
}

TEST_CASE("Override in at layer 3 and engram.in at layer 14: the next points and x_host() see them") {
    Shared& s = shared();
    const auto t = tokens(kScoreRows, 2);
    const auto e = embedding_rows(t);
    const auto v = stream_values(kScoreRows, 3);
    const auto w = stream_values(kScoreRows, 4);
    EagerMode m;
    m.override("in", 3, v);
    m.override("engram.in", 14, w);
    m.probe("in", 3);
    m.probe("out", 3);
    m.probe("engram.in", 14);
    m.probe("in", 14);
    {
        Eager eager(*s.stack, m);
        run_score(s, t);
    }
    CHECK(s.calls.count == kStepCalls);
    CHECK(bits(m.probed("in", 3)) == widened(e, 4));  // the device's own value, read before the override
    CHECK(bits(m.probed("out", 3)) == bits(v));
    CHECK(s.calls.x.at(2) == e);
    CHECK(s.calls.x.at(3) == stream0(v, kScoreRows));
    CHECK(bits(m.probed("engram.in", 14)) == bits(v));
    CHECK(bits(m.probed("in", 14)) == bits(w));  // the test's Engram add is a no-op
    CHECK(s.calls.x.at(14) == stream0(w, kScoreRows));
}

TEST_CASE("only_layer(5): the other layers' stages pass the streams through; every hook call happens") {
    Shared& s = shared();
    const auto t = tokens(kScoreRows, 5);
    const auto w = stream_values(kScoreRows, 6);
    const auto v = stream_values(kScoreRows, 7);
    EagerMode m;
    m.override("in", 0, w);
    {
        Eager eager(*s.stack, m);
        run_score(s, t);
        const auto previous = s.calls.x.at(39);
        REQUIRE(previous == stream0(w, kScoreRows));

        m.only_layer(5);
        m.override("in", 5, v);
        run_score(s, t);
        CHECK(s.calls.count == kStepCalls);
        for (int L = 0; L < kLayers; ++L) {
            CAPTURE(L);
            CHECK(s.calls.x.at(L) == (L < 5 ? previous : stream0(v, kScoreRows)));
        }
    }
}

TEST_CASE("After set_eager(nullptr) the same step gives the same x_host() as before eager mode was set") {
    Shared& s = shared();
    const auto t = tokens(kScoreRows, 8);
    run_score(s, t);
    const auto normal = s.calls.x;
    REQUIRE(normal.size() == std::size_t{kLayers});
    EagerMode m;
    m.only_layer(7);
    m.override("in", 7, stream_values(kScoreRows, 9));
    {
        Eager eager(*s.stack, m);
        run_score(s, t);
        REQUIRE(s.calls.x.at(7) != normal.at(7));
    }
    run_score(s, t);
    CHECK(s.calls.x == normal);
}

namespace {

constexpr std::int64_t kS = 2'176;  // ring slots at chunk 2,048: 128 + 2,048

// bf16-exact values, rows × width.
std::vector<float> state_values(std::int64_t rows, int width, std::uint32_t seed) {
    std::vector<float> v(static_cast<std::size_t>(rows) * width);
    for (std::size_t i = 0; i < v.size(); ++i) {
        v[i] = widen(bf16_rne(float_value(i, seed)));
    }
    return v;
}

// Rows [row, row + count) of a ROW_MAJOR state tensor, read whole, as fp32.
std::vector<float> raw_rows(const ttnn::Tensor& t, std::int64_t row, std::int64_t count) {
    const std::size_t width = t.logical_shape()[-1];
    std::vector<float> all;
    if (t.dtype() == ttnn::DataType::FLOAT32) {
        all = t.to_vector<float>();
    } else {
        const auto v = t.to_vector<bfloat16>();
        all.assign(v.begin(), v.end());
    }
    const auto begin = all.begin() + static_cast<std::ptrdiff_t>(row * width);
    return {begin, begin + static_cast<std::ptrdiff_t>(count * width)};
}

std::vector<float> slice(const std::vector<float>& v, std::int64_t row, std::int64_t count, int width) {
    const auto begin = v.begin() + static_cast<std::ptrdiff_t>(row * width);
    return {begin, begin + static_cast<std::ptrdiff_t>(count * width)};
}

}  // namespace

// Two prefills of 2,048 and 1,000 rows and 8 decode steps wrap the ring (about 1.3 s).
TEST_CASE("write_state then read_state round-trip each state at its rows of the raw state tensors") {
    Shared& s = shared();
    LayerStack& stack = *s.stack;
    stack.run(Step{.mode = Mode::Prefill, .tokens = tokens(2'048, 10), .start_pos = 0, .logits = Logits::None});
    stack.run(Step{.mode = Mode::Prefill, .tokens = tokens(1'000, 11), .start_pos = 2'048, .logits = Logits::None});
    for (int i = 0; i < 8; ++i) {
        stack.run(Step{
            .mode = Mode::Decode, .tokens = tokens(1, 12 + i), .start_pos = stack.position(), .logits = Logits::None});
    }
    REQUIRE(stack.position() == 3'056);
    const ttiom::dense::KvState& kv = testing::kv_state(stack);

    {  // window: positions [880, 3056) at ring_base + q mod 2,176, wrapping the ring
        // docs/architecture.md § 3.3: layer -> (KV Group, ring base); groups {0,1}, {2-7}, .., {20-39}.
        const std::map<int, std::pair<int, std::int64_t>> rings{{0, {0, 0}}, {2, {1, 0}}, {20, {4, 0}}, {21, {4, kS}}};
        std::map<int, std::vector<float>> written;
        for (const auto& [layer, ring] : rings) {
            written[layer] = state_values(kS, 512, 20 + layer);
            testing::write_state(stack, State::window, layer, 880, written[layer]);
        }
        for (const auto& [layer, ring] : rings) {
            CAPTURE(layer);
            const auto& v = written[layer];
            CHECK(testing::read_state(stack, State::window, layer, 880, kS) == v);
            CHECK(testing::read_state(stack, State::window, layer, 2'100, 200) == slice(v, 2'100 - 880, 200, 512));
            const auto raw = raw_rows(kv.kv_group.at(ring.first), ring.second, kS);
            bool landed = true;
            for (std::int64_t q = 880; q < 3'056; ++q) {
                landed = landed && slice(raw, q % kS, 1, 512) == slice(v, q - 880, 1, 512);
            }
            CHECK(landed);
        }
        CHECK_THROWS_AS(testing::read_state(stack, State::window, 0, 879, 1), std::out_of_range);
        CHECK_THROWS_AS(testing::read_state(stack, State::window, 0, 3'056, 1), std::out_of_range);
        CHECK_THROWS_AS(testing::read_state(stack, State::window, 0, 880, kS + 1), std::out_of_range);
        CHECK_THROWS_AS(
            testing::write_state(stack, State::window, 0, 880, std::vector<float>(513, 0.0f)), std::invalid_argument);
    }
    {  // compressed and index_key: layer 3 addresses layer 2's rows; layer 20 its own
        // Group {2-7}: compressed base 6 × 2,176, 2,048 rows; group {20-39}: base 20 × 2,176, 4,096 rows.
        for (const auto& [state, width] : {std::pair{State::compressed, 512}, std::pair{State::index_key, 128}}) {
            CAPTURE(static_cast<int>(state));
            const bool kv_rows = state == State::compressed;
            const auto a = state_values(10, width, 40);
            const auto b = state_values(10, width, 41);
            const auto c = state_values(6, width, 42);
            testing::write_state(stack, state, 2, 10, a);
            testing::write_state(stack, state, 3, 20, b);
            testing::write_state(stack, state, 20, 4'090, c);
            auto ab = a;
            ab.insert(ab.end(), b.begin(), b.end());
            CHECK(testing::read_state(stack, state, 2, 10, 20) == ab);
            CHECK(testing::read_state(stack, state, 3, 10, 20) == ab);
            CHECK(testing::read_state(stack, state, 20, 4'090, 6) == c);
            const ttnn::Tensor& t2 = kv_rows ? kv.kv_group.at(1) : kv.index_keys.at(2);
            const ttnn::Tensor& t20 = kv_rows ? kv.kv_group.at(4) : kv.index_keys.at(20);
            CHECK(raw_rows(t2, (kv_rows ? 6 * kS : 0) + 10, 20) == ab);
            CHECK(raw_rows(t20, (kv_rows ? 20 * kS : 0) + 4'090, 6) == c);
            CHECK_THROWS_AS(testing::read_state(stack, state, 2, 2'048, 1), std::out_of_range);
            CHECK_THROWS_AS(testing::read_state(stack, state, 20, 4'090, 7), std::out_of_range);
            CHECK_THROWS_AS(testing::read_state(stack, state, 0, 0, 1), std::invalid_argument);
        }
    }
    {  // compressor: slots 0-1 of layer 8, kv ‖ score
        const auto v = state_values(2, 1'024, 50);
        testing::write_state(stack, State::compressor, 8, 0, v);
        CHECK(testing::read_state(stack, State::compressor, 8, 0, 2) == v);
        CHECK(raw_rows(kv.compressor_state.at(8), 0, 2) == v);
        CHECK(testing::read_state(stack, State::compressor, 8, 1, 1) == slice(v, 1, 1, 1'024));
        CHECK_THROWS_AS(testing::read_state(stack, State::compressor, 8, 1, 2), std::out_of_range);
        CHECK_THROWS_AS(testing::read_state(stack, State::compressor, 9, 0, 1), std::invalid_argument);
        CHECK_THROWS_AS(testing::read_state(stack, State::compressor, 20, 0, 1), std::invalid_argument);
    }
}
