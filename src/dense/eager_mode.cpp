// SPDX-License-Identifier: Apache-2.0

#include "dense/eager_mode.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <stdexcept>
#include <utility>

#include <tt-metalium/bfloat16.hpp>
#include <tt-metalium/buffer.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "dense/hc.hpp"
#include "dense/stages/attention/indexer.hpp"
#include "dense/testing.hpp"

namespace ttiom::dense {

namespace {

std::string label(std::string_view name, int layer) { return std::string(name) + " at layer " + std::to_string(layer); }

bool is_floating(ttnn::DataType d) { return d == ttnn::DataType::FLOAT32 || d == ttnn::DataType::BFLOAT16; }
bool is_integer(ttnn::DataType d) { return d == ttnn::DataType::UINT32 || d == ttnn::DataType::INT32; }

void finish(ttnn::Tensor& t) { tt::tt_metal::distributed::Finish(t.device()->mesh_command_queue(0)); }

// A whole point tensor on the host, row-major and untilized, as fp32 or int32: the valid rows come first.
// Writing it back converts the first n values to the tensor's dtype (bf16 round to nearest even) and layout, into
// the same buffer; the rest keep their bits.
struct HostCopy {
    std::vector<float> floats;
    std::vector<std::int32_t> ints;
    std::vector<bfloat16> bf16;  // a bf16 tensor's own values

    static HostCopy read(const ttnn::Tensor& t) {
        HostCopy c;
        switch (t.dtype()) {
            case ttnn::DataType::FLOAT32: c.floats = t.to_vector<float>(); break;
            case ttnn::DataType::BFLOAT16: {
                c.bf16 = t.to_vector<bfloat16>();
                c.floats.assign(c.bf16.begin(), c.bf16.end());
                break;
            }
            case ttnn::DataType::UINT32: {
                const auto v = t.to_vector<std::uint32_t>();
                c.ints.resize(v.size());
                std::transform(v.begin(), v.end(), c.ints.begin(), [](std::uint32_t u) {
                    return std::bit_cast<std::int32_t>(u);  // kSentinel reads as -1
                });
                break;
            }
            case ttnn::DataType::INT32: c.ints = t.to_vector<std::int32_t>(); break;
            default: throw std::invalid_argument("EagerMode: a point of a dtype other than fp32, bf16, u32, int32");
        }
        return c;
    }

    void write(ttnn::Tensor& t, std::size_t n) const {
        const auto& spec = t.tensor_spec();
        ttnn::Tensor host;
        switch (t.dtype()) {
            case ttnn::DataType::FLOAT32: host = ttnn::Tensor::from_vector(floats, spec); break;
            case ttnn::DataType::BFLOAT16: {
                std::vector<bfloat16> v = bf16;
                std::copy_n(floats.begin(), n, v.begin());  // bfloat16(float) rounds to nearest even
                host = ttnn::Tensor::from_vector(std::move(v), spec);
                break;
            }
            case ttnn::DataType::UINT32: {
                std::vector<std::uint32_t> v(ints.size());
                std::transform(ints.begin(), ints.end(), v.begin(), [](std::int32_t i) {
                    return std::bit_cast<std::uint32_t>(i);
                });
                host = ttnn::Tensor::from_vector(std::move(v), spec);
                break;
            }
            default: host = ttnn::Tensor::from_vector(ints, spec); break;
        }
        ttnn::copy_to_device(host, t);
        finish(t);  // the host tensor dies at return
    }
};

}  // namespace

void EagerMode::probe(std::string name, int layer) { probes_.emplace(std::move(name), layer); }

void EagerMode::override(std::string name, int layer, std::vector<float> values, bool required) {
    pending_.insert_or_assign(Key{std::move(name), layer}, Override{.values = std::move(values), .required = required});
}

void EagerMode::override(std::string name, int layer, std::vector<std::int32_t> values, bool required) {
    pending_.insert_or_assign(Key{std::move(name), layer}, Override{.values = std::move(values), .required = required});
}

void EagerMode::only_layer(std::optional<int> layer) { only_layer_ = layer; }

std::span<const float> EagerMode::probed(std::string_view name, int layer) const {
    const auto it = results_.find(Key{std::string(name), layer});
    if (it == results_.end() || !std::holds_alternative<std::vector<float>>(it->second)) {
        throw std::out_of_range("EagerMode::probed: " + label(name, layer) + " was not read as floats");
    }
    return std::get<std::vector<float>>(it->second);
}

std::span<const std::int32_t> EagerMode::probed_indices(std::string_view name, int layer) const {
    const auto it = results_.find(Key{std::string(name), layer});
    if (it == results_.end() || !std::holds_alternative<std::vector<std::int32_t>>(it->second)) {
        throw std::out_of_range("EagerMode::probed_indices: " + label(name, layer) + " was not read as indices");
    }
    return std::get<std::vector<std::int32_t>>(it->second);
}

void EagerMode::clear() {
    probes_.clear();
    pending_.clear();
    active_.clear();
    results_.clear();
    only_layer_.reset();
}

void EagerMode::step_begin(const Step& step) {
    results_.clear();
    chunk_reads_.clear();
    sweep_ = false;
    first_row_ = 0;
    active_ = std::exchange(pending_, {});
    const std::size_t rows = step.tokens.size();
    step_rows_ = rows;
    for (const auto& [key, o] : active_) {
        const std::size_t n = std::visit([](const auto& v) { return v.size(); }, o.values);
        if (n == 0 || rows == 0 || n % rows != 0) {
            throw std::invalid_argument(
                "EagerMode: the override of " + label(key.first, key.second) + " has " + std::to_string(n) +
                " values, not a multiple of " + std::to_string(rows) + " rows");
        }
    }
}

bool EagerMode::runs_layer(int layer) const { return !only_layer_ || layer == *only_layer_; }

void EagerMode::chunk_begin(int first_row) {
    sweep_ = true;
    first_row_ = first_row;
}

void EagerMode::at_point(std::string_view name, int layer, ttnn::Tensor& t, int rows, const PointMap* map) {
    const Key key{std::string(name), layer};
    // A probe keeps the first read, in a sweep the first of each chunk.
    const bool probing =
        probes_.contains(key) && (sweep_ ? !chunk_reads_.contains({key, first_row_}) : !results_.contains(key));
    const auto o = active_.find(key);
    if (!probing && o == active_.end()) {
        return;
    }
    const auto& shape = t.logical_shape();
    const std::size_t width = shape[-1];
    if (shape.rank() < 2 || shape.volume() != std::size_t{shape[-2]} * width || std::cmp_greater(rows, shape[-2])) {
        throw std::invalid_argument("EagerMode: " + label(name, layer) + " is not a [.., R, W] tensor of R >= rows");
    }
    const bool pitched = map != nullptr && map->column_pitch > 0;
    if (map != nullptr && pitched == is_integer(t.dtype())) {
        throw std::invalid_argument(
            std::string("EagerMode: a PointMap ") + (pitched ? "with" : "without") + " a column pitch for " +
            label(name, layer));
    }
    if (pitched && (map->column_pitch != hc::kColumnPitch ||
                    width != static_cast<std::size_t>(map->golden_width) * hc::kColumnPitch)) {
        throw std::invalid_argument(
            "EagerMode: " + label(name, layer) + " is not golden_width columns at hc::kColumnPitch");
    }
    const std::size_t n = static_cast<std::size_t>(rows) * width;
    const auto valid = static_cast<std::ptrdiff_t>(n);
    HostCopy c = HostCopy::read(t);  // one readback serves the probe and the override

    if (probing) {
        Values got;
        if (pitched) {
            got = hc::from_columns(std::span(c.floats).first(n), map->golden_width);
        } else if (!c.floats.empty()) {
            got = std::vector<float>(c.floats.begin(), c.floats.begin() + valid);
        } else if (map == nullptr) {
            got = std::vector<std::int32_t>(c.ints.begin(), c.ints.begin() + valid);
        } else {
            const auto gw = static_cast<std::size_t>(map->golden_width);
            std::vector<std::int32_t> golden(rows * gw);
            for (std::size_t r = 0; r < static_cast<std::size_t>(rows); ++r) {
                map->to_golden(
                    std::span<const std::int32_t>(c.ints).subspan(r * width, width),
                    std::span(golden).subspan(r * gw, gw));
            }
            got = std::move(golden);
        }
        const auto it = results_.find(key);
        if (it == results_.end()) {
            results_.emplace(key, std::move(got));
        } else {  // a later chunk of a sweep: its rows after the earlier chunks'
            std::visit(
                [&](auto& into) {
                    auto& more = std::get<std::decay_t<decltype(into)>>(got);
                    into.insert(into.end(), more.begin(), more.end());
                },
                it->second);
        }
        if (sweep_) {
            chunk_reads_.insert({key, first_row_});
        }
    }
    if (o == active_.end()) {
        return;
    }
    Override& ov = o->second;
    const std::size_t per_row = map != nullptr ? static_cast<std::size_t>(map->golden_width) : width;
    const std::size_t expected = static_cast<std::size_t>(rows) * per_row;
    // In a sweep, an override of the step's rows gives this chunk its rows of it.
    const std::size_t given = std::visit([](const auto& v) { return v.size(); }, ov.values);
    const bool slice = sweep_ && given == step_rows_ * per_row && given != expected;
    const std::size_t from = slice ? static_cast<std::size_t>(first_row_) * per_row : 0;
    const std::size_t count = slice ? expected : given;
    if (const auto* all = std::get_if<std::vector<float>>(&ov.values)) {
        const std::span<const float> f = std::span<const float>(*all).subspan(from, count);
        if (!is_floating(t.dtype())) {
            throw std::invalid_argument("EagerMode: float override of the integer point " + label(name, layer));
        }
        if (f.size() != expected) {
            throw std::invalid_argument(
                "EagerMode: the override of " + label(name, layer) + " has " + std::to_string(f.size()) +
                " values, not " + std::to_string(expected));
        }
        if (pitched) {
            const std::vector<float> wide = hc::to_columns(f, map->golden_width);
            std::copy(wide.begin(), wide.end(), c.floats.begin());
        } else {
            std::copy(f.begin(), f.end(), c.floats.begin());
        }
    } else {
        const std::span<const std::int32_t> v =
            std::span<const std::int32_t>(std::get<std::vector<std::int32_t>>(ov.values)).subspan(from, count);
        if (!is_integer(t.dtype())) {
            throw std::invalid_argument("EagerMode: int32 override of the floating point " + label(name, layer));
        }
        if (v.size() != expected) {
            throw std::invalid_argument(
                "EagerMode: the override of " + label(name, layer) + " has " + std::to_string(v.size()) +
                " values, not " + std::to_string(expected));
        }
        if (map == nullptr) {
            std::copy(v.begin(), v.end(), c.ints.begin());
        } else {
            const auto gw = static_cast<std::size_t>(map->golden_width);
            for (std::size_t r = 0; r < static_cast<std::size_t>(rows); ++r) {
                map->from_golden(v.subspan(r * gw, gw), std::span(c.ints).subspan(r * width, width));
            }
        }
    }
    c.write(t, n);
    ov.reached = true;
}

void EagerMode::step_end() {
    std::string missing;
    for (const auto& [key, o] : active_) {
        if (o.required && !o.reached) {
            missing += (missing.empty() ? "" : ", ") + label(key.first, key.second);
        }
    }
    active_.clear();
    if (!missing.empty()) {
        throw std::logic_error("EagerMode: no point reached the required override of " + missing);
    }
}

namespace testing {

void set_eager(LayerStack& stack, EagerMode* mode) { set_point_sink(stack, mode); }

namespace {

// Where a state's rows live: up to two runs of consecutive tensor rows (a window range may wrap the ring).
struct StateRows {
    ttnn::Tensor& tensor;
    std::size_t width, element;                               // values per row; bytes per value
    std::vector<std::pair<std::int64_t, std::int64_t>> runs;  // (first tensor row, rows)
};

const char* state_name(State s) {
    switch (s) {
        case State::window: return "window";
        case State::compressed: return "compressed";
        case State::index_key: return "index_key";
        default: return "compressor";
    }
}

StateRows locate(LayerStack& stack, State state, int layer, std::int64_t first, std::int64_t count) {
    const LayerTable& table = layer_table(stack);
    KvState& kv = kv_state(stack);
    const std::string what = std::string("state ") + state_name(state) + " of layer " + std::to_string(layer);
    if (layer < 0 || layer >= table.num_layers()) {
        throw std::invalid_argument(what + ": no such layer");
    }
    const LayerInfo& info = table[layer];
    ttnn::Tensor* tensor = nullptr;
    std::int64_t base = 0;        // the tensor row of index 0
    std::int64_t lo = 0, hi = 0;  // the valid indices [lo, hi)
    if (state == State::window) {
        tensor = &kv.kv_group.at(info.kv_group);
        hi = stack.position();
        lo = std::max<std::int64_t>(0, hi - table.session_ring_slots());
    } else if (state == State::compressor) {
        const auto it = kv.compressor_state.find(layer);
        if (it == kv.compressor_state.end()) {
            throw std::invalid_argument(what + ": the layer is no ratio-2 KV source");
        }
        tensor = &it->second;
        hi = 2;  // Session 0's slots
    } else {
        if (info.kv_source < 0) {
            throw std::invalid_argument(what + ": the layer has no KV source");
        }
        const KvGroup& group = table.groups()[info.kv_group];
        hi = group.stride;  // Session 0's region
        if (state == State::compressed) {
            tensor = &kv.kv_group.at(info.kv_group);
            base = group.compressed_base;
        } else {
            tensor = &kv.index_keys.at(info.kv_source);
        }
    }
    if (count < 0 || (count > 0 && (first < lo || first + count > hi))) {
        throw std::out_of_range(
            what + ": [" + std::to_string(first) + ", " + std::to_string(first + count) + ") is outside [" +
            std::to_string(lo) + ", " + std::to_string(hi) + ")");
    }
    const ttnn::DataType dtype = tensor->dtype();
    if (dtype != ttnn::DataType::FLOAT32 && dtype != ttnn::DataType::BFLOAT16) {
        throw std::invalid_argument(what + ": a dtype other than fp32 or bf16");
    }
    StateRows rows{
        .tensor = *tensor,
        .width = tensor->logical_shape()[-1],
        .element = dtype == ttnn::DataType::FLOAT32 ? sizeof(float) : sizeof(bfloat16),
        .runs = {}};
    if (count == 0) {
        return rows;
    }
    if (state == State::window) {  // position q at row ring_base + q mod S, Session 0's ring
        const std::int64_t S = table.session_ring_slots();
        const std::int64_t slot = first % S;
        const std::int64_t head = std::min(count, S - slot);
        rows.runs.emplace_back(info.ring_base + slot, head);
        if (count > head) {
            rows.runs.emplace_back(info.ring_base, count - head);
        }
    } else {
        rows.runs.emplace_back(base + first, count);
    }
    return rows;
}

tt::tt_metal::BufferRegion region(const StateRows& r, std::int64_t row, std::int64_t rows) {
    const std::size_t row_bytes = r.width * r.element;  // a ROW_MAJOR page is one row
    return {static_cast<std::size_t>(row) * row_bytes, static_cast<std::size_t>(rows) * row_bytes};
}

}  // namespace

std::vector<float> read_state(LayerStack& stack, State state, int layer, std::int64_t first, std::int64_t count) {
    const StateRows r = locate(stack, state, layer, first, count);
    const std::size_t n = static_cast<std::size_t>(count) * r.width;
    auto read = [&](std::byte* dst) {
        auto& queue = r.tensor.device()->mesh_command_queue(0);
        std::size_t at = 0;
        for (const auto& [row, rows] : r.runs) {
            const auto reg = region(r, row, rows);
            ttnn::copy_to_host(queue, r.tensor, dst + at, reg);
            at += reg.size;
        }
    };
    std::vector<float> out(n);
    if (r.element == sizeof(float)) {
        read(reinterpret_cast<std::byte*>(out.data()));
    } else {
        std::vector<bfloat16> bf(n);
        read(reinterpret_cast<std::byte*>(bf.data()));
        std::copy(bf.begin(), bf.end(), out.begin());
    }
    return out;
}

void write_state(LayerStack& stack, State state, int layer, std::int64_t first, std::span<const float> values) {
    const auto width = static_cast<std::int64_t>(locate(stack, state, layer, 0, 0).width);
    if (values.size() % static_cast<std::size_t>(width) != 0) {
        throw std::invalid_argument(
            std::string("write_state: ") + std::to_string(values.size()) + " values are not rows of " +
            std::to_string(width));
    }
    const StateRows r = locate(stack, state, layer, first, static_cast<std::int64_t>(values.size()) / width);
    std::vector<bfloat16> bf;  // bfloat16(float) rounds to nearest even
    if (r.element != sizeof(float)) {
        bf.assign(values.begin(), values.end());
    }
    const auto* src = r.element == sizeof(float) ? reinterpret_cast<const std::byte*>(values.data())
                                                 : reinterpret_cast<const std::byte*>(bf.data());
    auto& queue = r.tensor.device()->mesh_command_queue(0);
    std::size_t at = 0;
    for (const auto& [row, rows] : r.runs) {
        const auto reg = region(r, row, rows);
        ttnn::copy_to_device(queue, src + at, r.tensor, reg);
        at += reg.size;
    }
    if (state == State::index_key) {  // keep the indexer's TILE copy equal to the keys
        const int source = layer_table(stack)[layer].kv_source;
        KvState& kv = kv_state(stack);
        attn::tile_index_keys(
            kv.index_keys.at(source), shared(stack).at("attn.indexer.zero_keys"), kv.index_key_tiles.at(source));
    }
    tt::tt_metal::distributed::Finish(queue);  // bf dies at return
}

}  // namespace testing

}  // namespace ttiom::dense
