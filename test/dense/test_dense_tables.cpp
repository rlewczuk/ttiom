// SPDX-License-Identifier: Apache-2.0

// TABLES on the device, on its own tensors with no Model Directory: the step tables after a write, the KV
// state after allocation, and the four state writes against a host mirror of their destinations.

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <bit>
#include <cstddef>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <ttnn/types.hpp>

#include "dense/kv_state.hpp"
#include "dense/kv_write.hpp"
#include "dense/layer_table.hpp"
#include "dense/model_args.hpp"
#include "dense/step_tables.hpp"
#include "dense_model_config.hpp"
#include "device_fixture.hpp"

using ttiom::dense::allocate_kv_state;
using ttiom::dense::compute_step_tables;
using ttiom::dense::HostStepTables;
using ttiom::dense::kSentinel;
using ttiom::dense::KvState;
using ttiom::dense::KvWrite;
using ttiom::dense::LayerTable;
using ttiom::dense::Logits;
using ttiom::dense::Mode;
using ttiom::dense::ModelArgs;
using ttiom::dense::reset_compressor_state;
using ttiom::dense::Step;
using ttiom::dense::StepTables;
using ttiom::test::dense::device;
using ttiom::test::dense::kModelConfigJson;

namespace {

LayerTable layer_table(std::int64_t context_length) {
    return LayerTable::build(ModelArgs::parse(kModelConfigJson), context_length, 2'048);
}

void check_table(
    const char* name,
    const ttnn::Tensor& t,
    const std::vector<std::uint32_t>& shape,
    const std::vector<std::uint32_t>& expected) {
    CAPTURE(name);
    CHECK(t.dtype() == ttnn::DataType::UINT32);
    CHECK(t.layout() == ttnn::Layout::ROW_MAJOR);
    CHECK(t.logical_shape() == ttnn::Shape(shape));
    CHECK(t.to_vector<std::uint32_t>() == expected);
}

void check_tables(const StepTables& d, const HostStepTables& h) {
    const auto R = static_cast<std::uint32_t>(h.R);
    check_table("positions", d.positions(), {1, R}, h.positions);
    check_table("group_pos2", d.group_pos2(), {1, R}, h.group_pos2);
    check_table("window_slots", d.window_slots(), {1, 1, R, 128}, h.window_slots);
    check_table("visible2", d.visible2(), {R}, h.visible2);
    check_table("visible1", d.visible1(), {R}, h.visible1);
    check_table("valid_len2", d.valid_len2(), {1, 1}, h.valid_len2);
    check_table("valid_len1", d.valid_len1(), {1, 1}, h.valid_len1);
    check_table("window_rows", d.window_rows(), {R}, h.window_rows);
    check_table("compressed_rows2", d.compressed_rows2(), {R}, h.compressed_rows2);
    check_table("compressed_rows1", d.compressed_rows1(), {R}, h.compressed_rows1);
    check_table("state_rows2", d.state_rows2(), {R}, h.state_rows2);
    check_table("candidate_pin", d.candidate_pin(), {R}, h.candidate_pin);
    check_table("head_row", d.head_row(), {R}, h.head_row);
    check_table("index_perm0", d.index_perm(0), {1, 1, R, 640}, h.index_perm0);
    check_table("index_perm1", d.index_perm(1), {1, 1, R, 640}, h.index_perm1);
    check_table("index_perm2", d.index_perm(2), {1, 1, R, 640}, h.index_perm2);
    CHECK(d.start_pos() == h.start_pos);
}

// The raw 16-bit patterns of a bf16 tensor.
std::vector<std::uint16_t> bf16_bits(const ttnn::Tensor& t) {
    const auto v = t.to_vector<bfloat16>();
    std::vector<std::uint16_t> bits(v.size());
    std::memcpy(bits.data(), v.data(), bits.size() * sizeof(std::uint16_t));
    return bits;
}

void check_spec(const ttnn::Tensor& t, ttnn::DataType dtype, const std::vector<std::uint32_t>& shape) {
    CHECK(t.dtype() == dtype);
    CHECK(t.layout() == ttnn::Layout::ROW_MAJOR);
    CHECK(t.logical_shape() == ttnn::Shape(shape));
    CHECK(t.memory_config().buffer_type() == tt::tt_metal::BufferType::DRAM);
    CHECK(t.memory_config().memory_layout() == tt::tt_metal::TensorMemoryLayout::INTERLEAVED);
}

bool all_zero(const ttnn::Tensor& t) {
    const auto bits = bf16_bits(t);
    return std::all_of(bits.begin(), bits.end(), [](std::uint16_t b) { return b == 0; });
}

// kv columns 0-511 are +0, score columns 512-1023 are -inf (model.py 453-456).
bool reset_state(const ttnn::Tensor& t) {
    const auto v = t.to_vector<float>();
    for (std::size_t i = 0; i < v.size(); ++i) {
        const bool score = i % 1'024 >= 512;
        if (score ? v[i] != -std::numeric_limits<float>::infinity() : std::bit_cast<std::uint32_t>(v[i]) != 0) {
            return false;
        }
    }
    return v.size() == std::size_t{2} * 1'024;
}

}  // namespace

TEST_CASE("allocate_kv_state at context 4,096: shapes, zero fill, compressor reset") {
    const LayerTable table = layer_table(4'096);  // S = 2,176
    KvState state = allocate_kv_state(device(), table, ttnn::DataType::BFLOAT16);
    using ttnn::DataType;

    const std::vector<std::uint32_t> group_rows{4'352, 15'104, 15'104, 15'104, 47'616};  // rings + ceil(4096 / r)
    REQUIRE(state.kv_group.size() == group_rows.size());
    for (std::size_t g = 0; g < group_rows.size(); ++g) {
        CAPTURE(g);
        check_spec(state.kv_group[g], DataType::BFLOAT16, {1, 1, group_rows[g], 512});
        CHECK(all_zero(state.kv_group[g]));
    }
    const std::map<int, std::uint32_t> index_rows{{2, 2'048}, {8, 2'048}, {14, 2'048}, {20, 4'096}};
    REQUIRE(state.index_keys.size() == index_rows.size());
    for (const auto& [layer, rows] : index_rows) {
        CAPTURE(layer);
        REQUIRE(state.index_keys.contains(layer));
        check_spec(state.index_keys.at(layer), DataType::BFLOAT16, {1, 1, rows, 128});
        CHECK(all_zero(state.index_keys.at(layer)));
    }
    REQUIRE(state.compressor_state.size() == 3);
    for (int layer : {2, 8, 14}) {
        CAPTURE(layer);
        REQUIRE(state.compressor_state.contains(layer));
        check_spec(state.compressor_state.at(layer), DataType::FLOAT32, {1, 1, 2, 1'024});
        CHECK(reset_state(state.compressor_state.at(layer)));
    }

    // A write into every compressor state, then the reset restores kv 0 and score -inf.
    const std::vector<float> junk(std::size_t{2} * 1'024, 1.5f);
    for (auto& [layer, t] : state.compressor_state) {
        ttnn::copy_to_device(device().mesh_command_queue(0), reinterpret_cast<const std::byte*>(junk.data()), t);
        CHECK_FALSE(reset_state(t));
    }
    reset_compressor_state(state);
    for (auto& [layer, t] : state.compressor_state) {
        CAPTURE(layer);
        CHECK(reset_state(t));
    }
}

TEST_CASE("StepTables::write: every table reads back as computed") {
    const LayerTable table = layer_table(131'072);
    SUBCASE("R = 32, a decode step") {
        StepTables d(device(), 32);
        const HostStepTables h = compute_step_tables(table, 2'200, 1, 32);
        d.write(h);
        check_tables(d, h);
    }
    SUBCASE("R = 2,048, a 1,000-row chunk, then a decode step") {
        StepTables d(device(), 2'048);
        const HostStepTables chunk = compute_step_tables(table, 2'048, 1'000, 2'048);
        d.write(chunk);
        check_tables(d, chunk);
        const HostStepTables decode = compute_step_tables(table, 3'048, 1, 2'048);
        d.write(decode);
        check_tables(d, decode);
    }
    SUBCASE("R = 32 at 4 Sessions: kv_start of a step of Sessions 2 and 3") {
        // C 4,096: stride_2 2,048, stride_1 4,096, so the start is Session 2's region.
        const LayerTable four = LayerTable::build(ModelArgs::parse(kModelConfigJson), 4'096, 2'048, 4);
        StepTables d(device(), 32, 4);
        const std::vector<std::int32_t> tokens(2, 7), sessions{2, 3};
        const std::vector<std::int64_t> positions{1'000, 4'000};
        const std::vector<Mode> modes(2, Mode::Decode);
        const HostStepTables h =
            compute_step_tables(four, Step{Mode::Decode, tokens, 1'000, Logits::All, sessions, positions, modes}, 32);
        d.write(h);
        check_tables(d, h);
        check_table("kv_start2", d.kv_start(2), {1, 1}, {4'096});
        check_table("kv_start1", d.kv_start(1), {1, 1}, {8'192});
        CHECK_THROWS_AS(StepTables(device(), 32).kv_start(1), std::logic_error);
    }
    SUBCASE("tables of another shape are refused") {
        StepTables d(device(), 32);
        CHECK_THROWS_AS(d.write(compute_step_tables(table, 0, 1, 2'048)), std::invalid_argument);
    }
}

namespace {

using Bytes = std::vector<std::uint8_t>;

template <typename E>
Bytes bytes_as(const ttnn::Tensor& t) {
    const auto v = t.to_vector<E>();
    Bytes b(v.size() * sizeof(E));
    std::memcpy(b.data(), v.data(), b.size());
    return b;
}

Bytes bytes_of(const ttnn::Tensor& t) {
    return t.dtype() == ttnn::DataType::FLOAT32 ? bytes_as<float>(t) : bytes_as<bfloat16>(t);
}

std::size_t row_bytes(const ttnn::Tensor& t) {
    return std::size_t{t.logical_shape()[-1]} * (t.dtype() == ttnn::DataType::FLOAT32 ? 4 : 2);
}

// A device tensor of t's spec over raw bytes.
ttnn::Tensor tensor_of(const Bytes& b, const tt::tt_metal::TensorSpec& spec) {
    if (spec.data_type() == ttnn::DataType::FLOAT32) {
        std::vector<float> v(b.size() / 4);
        std::memcpy(v.data(), b.data(), b.size());
        return ttnn::Tensor::from_vector(std::move(v), spec, &device());
    }
    std::vector<bfloat16> v(b.size() / 2);
    std::memcpy(v.data(), b.data(), b.size());
    return ttnn::Tensor::from_vector(std::move(v), spec, &device());
}

tt::tt_metal::TensorSpec rows_spec(ttnn::DataType dtype, std::uint32_t rows, std::uint32_t width) {
    return tt::tt_metal::TensorSpec(
        ttnn::Shape({1, 1, rows, width}),
        tt::tt_metal::TensorLayout(
            dtype, tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR), tt::tt_metal::MemoryConfig{}));
}

// Every 16-bit word of row r: word 0 the row id, word 1 `tag` (0 for the prefilled pattern, the call id + 1
// for source rows), the rest a mix of both, so that every row of every call is distinct.
Bytes pattern(std::size_t rows, std::size_t row_bytes, std::uint16_t tag) {
    Bytes b(rows * row_bytes);
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t w = 0; w < row_bytes / 2; ++w) {
            std::uint16_t v = 0;
            if (w == 0) {
                v = static_cast<std::uint16_t>(r);
            } else if (w == 1) {
                v = tag;
            } else {
                v = static_cast<std::uint16_t>((r * 40'503u) ^ (w * 977u) ^ (std::size_t{tag} * 2'654'435'761u));
            }
            std::memcpy(&b[(r * row_bytes / 2 + w) * 2], &v, 2);
        }
    }
    return b;
}

enum class Fn : std::uint8_t { window, compressed, index_keys, compressor_state };

const char* name(Fn fn) {
    switch (fn) {
        case Fn::window: return "write_window_rows";
        case Fn::compressed: return "write_compressed_rows";
        case Fn::index_keys: return "write_index_key_rows";
        case Fn::compressor_state: return "write_compressor_state";
    }
    return "";
}

// A KvState prefilled with a pattern and its host mirror.
class Mirror {
public:
    explicit Mirror(KvState& state) : state_(state) {
        for (auto& t : state.kv_group) {
            prefill(t);
        }
        for (auto& [layer, t] : state.index_keys) {
            prefill(t);
        }
        for (auto& [layer, t] : state.compressor_state) {
            prefill(t);
        }
    }

    // Scatters src rows into the mirror of dst at targets + offset, then compares dst whole.
    void expect(
        const ttnn::Tensor& dst, const Bytes& src, const std::vector<std::uint32_t>& targets, std::int64_t offset) {
        Bytes& m = mirror_.at(&dst);
        const std::size_t rb = row_bytes(dst);
        for (std::size_t r = 0; r < targets.size(); ++r) {
            if (targets[r] != kSentinel) {
                const std::size_t to = (targets[r] + offset) * rb;
                REQUIRE(to + rb <= m.size());
                std::memcpy(&m[to], &src[r * rb], rb);
            }
        }
        check(dst);
    }

    void check_all() {
        for (auto& t : state_.kv_group) {
            check(t);
        }
        for (auto& [layer, t] : state_.index_keys) {
            check(t);
        }
        for (auto& [layer, t] : state_.compressor_state) {
            check(t);
        }
    }

private:
    void prefill(ttnn::Tensor& t) {
        const std::size_t rb = row_bytes(t);
        Bytes b = pattern(t.logical_shape()[-2], rb, 0);
        ttnn::copy_to_device(device().mesh_command_queue(0), reinterpret_cast<const std::byte*>(b.data()), t);
        mirror_.emplace(&t, std::move(b));
    }

    void check(const ttnn::Tensor& t) {
        const Bytes got = bytes_of(t);
        const Bytes& want = mirror_.at(&t);
        REQUIRE(got.size() == want.size());
        const std::size_t rb = row_bytes(t);
        std::size_t wrong = 0;
        std::size_t first = 0;
        for (std::size_t r = 0; r * rb < got.size(); ++r) {
            if (std::memcmp(&got[r * rb], &want[r * rb], rb) != 0 && wrong++ == 0) {
                first = r;
            }
        }
        CAPTURE(first);
        CHECK(wrong == 0);
    }

    KvState& state_;
    std::map<const ttnn::Tensor*, Bytes> mirror_;
};

}  // namespace

TEST_CASE("state writes land at their targets plus offset, nowhere else") {
    const LayerTable table = layer_table(4'096);
    KvState state = allocate_kv_state(device(), table, ttnn::DataType::BFLOAT16);
    Mirror mirror(state);
    StepTables tables32(device(), 32);
    StepTables tables2048(device(), 2'048);

    struct StepCase {
        const char* name;
        std::int64_t start_pos;
        int rows;
    };
    const std::vector<StepCase> steps{
        {"one row at 2,176 (slot 0 again)", 2'176, 1},
        {"a score window across the wrap", 2'170, 16},
        {"1,000 valid rows of a 2,048-row chunk", 2'048, 1'000},
        {"5 rows ending on the even 3,004", 3'000, 5},
    };
    // Window rings: layer 1 (group {0,1}, j = 1), 7 (the last ring of {2-7}), 39 (the last of {20-39}).
    const std::vector<std::pair<Fn, int>> writes{
        {Fn::window, 1},
        {Fn::window, 7},
        {Fn::window, 39},
        {Fn::compressed, 2},
        {Fn::compressed, 20},
        {Fn::index_keys, 2},
        {Fn::index_keys, 20},
        {Fn::compressor_state, 2},
    };

    std::uint16_t call = 0;
    for (const StepCase& step : steps) {
        for (StepTables* tables : {&tables32, &tables2048}) {
            const int R = tables->R();
            if (step.rows > R) {
                continue;
            }
            CAPTURE(step.name);
            CAPTURE(R);
            const HostStepTables h = compute_step_tables(table, step.start_pos, step.rows, R);
            tables->write(h);
            const KvWrite kv{.layers = table, .state = state, .tables = *tables};
            for (const auto& [fn, layer] : writes) {
                CAPTURE(name(fn));
                CAPTURE(layer);
                const auto& info = table[layer];
                const auto r = static_cast<std::uint32_t>(R);
                const auto& compressed_targets = info.compress_ratio == 2 ? h.compressed_rows2 : h.compressed_rows1;
                const auto& group = table.groups()[info.kv_group];
                ++call;
                switch (fn) {
                    case Fn::window: {
                        const Bytes src = pattern(R, 1'024, call);
                        write_window_rows(kv, layer, tensor_of(src, rows_spec(ttnn::DataType::BFLOAT16, r, 512)));
                        mirror.expect(state.kv_group[info.kv_group], src, h.window_rows, info.ring_base);
                        break;
                    }
                    case Fn::compressed: {
                        const Bytes src = pattern(R, 1'024, call);
                        write_compressed_rows(kv, layer, tensor_of(src, rows_spec(ttnn::DataType::BFLOAT16, r, 512)));
                        mirror.expect(state.kv_group[info.kv_group], src, compressed_targets, group.compressed_base);
                        break;
                    }
                    case Fn::index_keys: {
                        const Bytes src = pattern(R, 256, call);
                        write_index_key_rows(kv, layer, tensor_of(src, rows_spec(ttnn::DataType::BFLOAT16, r, 128)));
                        mirror.expect(state.index_keys.at(layer), src, compressed_targets, 0);
                        break;
                    }
                    case Fn::compressor_state: {
                        const Bytes src = pattern(R, 4'096, call);
                        write_compressor_state(kv, layer, tensor_of(src, rows_spec(ttnn::DataType::FLOAT32, r, 1'024)));
                        mirror.expect(state.compressor_state.at(layer), src, h.state_rows2, 0);
                        break;
                    }
                }
            }
        }
    }
    CHECK(call == 7 * 8);
    mirror.check_all();
}

TEST_CASE("state writes refuse layers that do not own the state") {
    const LayerTable table = layer_table(4'096);
    KvState state = allocate_kv_state(device(), table, ttnn::DataType::BFLOAT16);
    StepTables tables(device(), 32);
    const KvWrite kv{.layers = table, .state = state, .tables = tables};
    const ttnn::Tensor kv_src = tensor_of(pattern(32, 1'024, 1), rows_spec(ttnn::DataType::BFLOAT16, 32, 512));
    const ttnn::Tensor index_src = tensor_of(pattern(32, 256, 1), rows_spec(ttnn::DataType::BFLOAT16, 32, 128));
    const ttnn::Tensor state_src = tensor_of(pattern(32, 4'096, 1), rows_spec(ttnn::DataType::FLOAT32, 32, 1'024));
    CHECK_THROWS_AS(write_compressed_rows(kv, 3, kv_src), std::invalid_argument);
    CHECK_THROWS_AS(write_compressed_rows(kv, 0, kv_src), std::invalid_argument);
    CHECK_THROWS_AS(write_index_key_rows(kv, 24, index_src), std::invalid_argument);
    CHECK_THROWS_AS(write_compressor_state(kv, 20, state_src), std::invalid_argument);
    CHECK_THROWS_AS(write_compressor_state(kv, 3, state_src), std::invalid_argument);
}
