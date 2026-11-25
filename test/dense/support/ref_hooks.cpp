// SPDX-License-Identifier: Apache-2.0

#include "ref_hooks.hpp"

#include <doctest/doctest.h>

#include <tt-metalium/buffer.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/tilize_utils.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include <algorithm>
#include <functional>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ttiom::test::dense {

HostTensor<float> engram_contribution(const Golden& golden, int layer, std::int64_t first, std::int64_t count) {
    const HostTensor<float> gate = golden.rows(layer, "engram.gate", first, count);  // [count, 4] fp32
    const HostTensor<float> kv = golden.rows(layer, "engram.kv", first, count);      // [count, 25600] bf16: key ‖ value
    const std::int64_t value_at = std::int64_t{kHc} * kDim;
    if (gate.row_size() != kHc || kv.row_size() != value_at + kDim) {
        throw std::runtime_error(
            golden.set() + " L" + std::to_string(layer) + ": engram.gate or engram.kv is not [T, 4] and [T, 25600]");
    }
    const std::int64_t width = std::int64_t{kHc} * kDim;
    HostTensor<float> out{{count, width}, std::vector<float>(static_cast<std::size_t>(count * width))};
    for (std::int64_t r = 0; r < count; ++r) {
        const auto g = gate.row(r);
        const auto value = kv.row(r).subspan(static_cast<std::size_t>(value_at));
        float* y = out.data.data() + (r * width);
        for (std::size_t s = 0; s < kHc; ++s) {
            for (std::size_t c = 0; c < kDim; ++c) {
                y[(s * kDim) + c] = g[s] * value[c];
            }
        }
    }
    return out;
}

namespace {

using ttiom::dense::Context;
using ttiom::dense::MoeDeviceInput;
using ttiom::dense::MoeInput;
using ttiom::dense::Step;

TensorInfo info(const ttnn::Tensor& t) { return {t.logical_shape(), t.dtype(), t.layout()}; }

int rows_of(const ttnn::Tensor& t) { return static_cast<int>(t.logical_shape()[-2]); }

HookCall host_call(char hook, HookPhase phase, int layer, int rows) {
    return HookCall{.hook = hook, .phase = phase, .layer = layer, .rows = rows};
}

HookCall device_call(char hook, HookPhase phase, int layer, int R, std::vector<TensorInfo> tensors) {
    return HookCall{.hook = hook, .phase = phase, .layer = layer, .R = R, .tensors = std::move(tensors)};
}

HookCall moe_host_call(HookPhase phase, int layer, int rows, int k, std::size_t x_host) {
    HookCall c = host_call('M', phase, layer, rows);
    c.k = k;
    c.picks = c.weights = static_cast<std::size_t>(rows) * k;
    c.x_host = x_host;
    return c;
}

HookCall moe_host_call(HookPhase phase, const MoeInput& in) {
    HookCall c = host_call('M', phase, in.layer, in.rows);
    c.k = in.k;
    c.picks = in.picks.size();
    c.weights = in.weights.size();
    c.x_host = in.x_host().size();
    return c;
}

TensorInfo tile(int R, int width, ttnn::DataType dtype) {
    return {
        ttnn::Shape({1, 1, static_cast<std::uint32_t>(R), static_cast<std::uint32_t>(width)}),
        dtype,
        ttnn::Layout::TILE};
}

const char* phase_name(HookPhase p) {
    switch (p) {
        case HookPhase::Prepare: return "Prepare";
        case HookPhase::Begin: return "Begin";
        case HookPhase::Upload: return "Upload";
        case HookPhase::Add: return "Add";
        case HookPhase::Route: return "Route";
        case HookPhase::Hot: return "Hot";
        case HookPhase::Cold: return "Cold";
        case HookPhase::Combine: return "Combine";
        case HookPhase::End: return "End";
        case HookPhase::ColdSum: return "ColdSum";
        case HookPhase::UploadRows: return "UploadRows";
    }
    return "?";
}

std::string describe(const HookCall& c) {
    return std::string(1, c.hook) + " " + phase_name(c.phase) + " layer " + std::to_string(c.layer);
}

std::string describe(const std::vector<TensorInfo>& tensors) {
    std::ostringstream out;
    out << "[";
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        out << (i ? ", " : "") << tensors[i].shape << " dtype " << static_cast<int>(tensors[i].dtype) << " layout "
            << static_cast<int>(tensors[i].layout);
    }
    out << "]";
    return out.str();
}

constexpr int kDecodeRows = 32;

// The shape a step of `rows` runs in (check_step's rule).
std::uint32_t shape_rows(int rows, int chunk_tokens) {
    return static_cast<std::uint32_t>(rows <= kDecodeRows ? kDecodeRows : chunk_tokens);
}

// [1,1,R,width] fp32 TILE zeros in DRAM, the spec of RUNTIME's moe_out and streams.
ttnn::Tensor zeros(ttnn::MeshDevice& device, std::uint32_t R, int width) {
    return ttnn::zeros(
        ttnn::Shape({1, 1, R, static_cast<std::uint32_t>(width)}),
        ttnn::DataType::FLOAT32,
        ttnn::Layout::TILE,
        std::ref(device),
        tt::tt_metal::MemoryConfig{});
}

std::uint32_t ceil_tile(std::uint32_t rows) { return (rows + 31) / 32 * 32; }

}  // namespace

std::map<std::uint32_t, HostRows> per_shape(const Context& ctx, int width) {
    std::map<std::uint32_t, HostRows> out;
    for (int R : {ctx.decode_rows, ctx.chunk_tokens}) {
        const auto r = static_cast<std::uint32_t>(R);
        if (!out.contains(r)) {
            out.emplace(r, HostRows{.tensor = zeros(ctx.device, r, width)});
        }
    }
    return out;
}

// Whole tensors cost ~1.5 s per 2,048-row step at 40 layers, hence only the rows written. RUNTIME's blocking staging
// readback comes between two writes of a hook, so `keep` may be reused by the next write.
void write_rows(HostRows& dst, std::vector<float>& keep, std::vector<float> host) {
    const std::uint32_t width = dst.tensor.logical_shape()[-1];
    const auto rows = static_cast<std::uint32_t>(host.size() / width);
    const std::uint32_t n = std::max(ceil_tile(rows), dst.written);
    host.resize(static_cast<std::size_t>(n) * width, 0.0f);
    keep = convert_layout<float>(
        ttsl::Span<const float>(host.data(), host.size()),
        PhysicalSize{n, width},
        TensorLayoutType::LIN_ROW_MAJOR,
        TensorLayoutType::TILED_NFACES);
    ttnn::copy_to_device(
        dst.tensor.device()->mesh_command_queue(0),
        reinterpret_cast<const std::byte*>(keep.data()),
        dst.tensor,
        tt::tt_metal::BufferRegion(0, keep.size() * sizeof(float)));
    dst.written = ceil_tile(rows);
}

namespace {

const Golden& bound(const Golden* golden, const char* hook) {
    if (golden == nullptr) {
        throw std::logic_error(std::string(hook) + ": a host phase before use()");
    }
    return *golden;
}

bool same(const TensorInfo& a, const TensorInfo& b) {
    return a.shape == b.shape && a.dtype == b.dtype && a.layout == b.layout;
}

}  // namespace

void RefMoeHook::use(const Golden& golden) { golden_ = &golden; }

void RefMoeHook::prepare(const Context& ctx) {
    chunk_tokens_ = ctx.chunk_tokens;
    sweep_tokens_ = ctx.sweep_tokens;
    routed_ = per_shape(ctx, kDim);
}

void RefMoeHook::only_layers(std::optional<std::set<int>> layers) { only_ = std::move(layers); }

void RefMoeHook::cold(const MoeInput& in) {
    const Golden& g = bound(golden_, "RefMoeHook");
    if (in.chunks > 1 || (only_ && !only_->contains(in.layer))) {
        return;
    }
    write_rows(
        routed_.at(shape_rows(in.rows, chunk_tokens_)), host_, g.routed_out(in.layer, in.step.start_pos, in.rows).data);
}

void RefMoeHook::cold_sum(const MoeInput& in) {
    const Golden& g = bound(golden_, "RefMoeHook");
    if (only_ && !only_->contains(in.layer)) {
        return;
    }
    // A sweep's chunk runs at the chunk shape, however few its rows.
    write_rows(
        routed_.at(static_cast<std::uint32_t>(chunk_tokens_)),
        host_,
        g.routed_out(in.layer, in.step.start_pos + in.first_row, in.rows).data);
}

void RefMoeHook::combine(const MoeDeviceInput&, ttnn::Tensor& out) {
    ttnn::copy(routed_.at(out.logical_shape()[-2]).tensor, out);
}

void RefEngramHook::use(const Golden& golden) { golden_ = &golden; }

void RefEngramHook::prepare(const Context& ctx) {
    chunk_tokens_ = ctx.chunk_tokens;
    delta_ = per_shape(ctx, kHc * kDim);
}

void RefEngramHook::upload(const Step& step, int layer) {
    const Golden& g = bound(golden_, "RefEngramHook");
    const int rows = static_cast<int>(step.tokens.size());
    write_rows(
        delta_.at(shape_rows(rows, chunk_tokens_)), host_, engram_contribution(g, layer, step.start_pos, rows).data);
}

void RefEngramHook::upload_rows(const Step& step, int layer, int first_row, int rows) {
    const Golden& g = bound(golden_, "RefEngramHook");
    write_rows(
        delta_.at(static_cast<std::uint32_t>(chunk_tokens_)),
        host_,
        engram_contribution(g, layer, step.start_pos + first_row, rows).data);
}

void RefEngramHook::add(int, ttnn::Tensor& streams) {
    ttnn::add(streams, delta_.at(streams.logical_shape()[-2]).tensor, std::nullopt, std::nullopt, streams);
}

RecordingMoeHook::RecordingMoeHook(CallLog& log, ttiom::dense::MoeHook* inner) : log_(log), inner_(inner) {}

void RecordingMoeHook::prepare(const Context& ctx) {
    log_.calls.push_back(HookCall{.hook = 'M', .phase = HookPhase::Prepare});
    if (inner_ != nullptr) {
        inner_->prepare(ctx);
    }
}

void RecordingMoeHook::begin(const Step& step) {
    log_.calls.push_back(host_call('M', HookPhase::Begin, -1, static_cast<int>(step.tokens.size())));
    if (inner_ != nullptr) {
        inner_->begin(step);
    }
}

void RecordingMoeHook::end(const Step& step) {
    log_.calls.push_back(host_call('M', HookPhase::End, -1, static_cast<int>(step.tokens.size())));
    if (inner_ != nullptr) {
        inner_->end(step);
    }
}

void RecordingMoeHook::route(const MoeInput& in) {
    log_.calls.push_back(moe_host_call(HookPhase::Route, in));
    if (inner_ != nullptr) {
        inner_->route(in);
    }
}

void RecordingMoeHook::hot(const MoeDeviceInput& in) {
    log_.calls.push_back(device_call('M', HookPhase::Hot, in.layer, rows_of(in.x_fp8), {info(in.x_fp8)}));
    if (inner_ != nullptr) {
        inner_->hot(in);
    }
}

void RecordingMoeHook::cold(const MoeInput& in) {
    log_.calls.push_back(moe_host_call(HookPhase::Cold, in));
    if (inner_ != nullptr) {
        inner_->cold(in);
    }
}

void RecordingMoeHook::cold_sum(const MoeInput& in) {
    log_.calls.push_back(host_call('M', HookPhase::ColdSum, in.layer, in.rows));  // x_host is empty here
    if (inner_ != nullptr) {
        inner_->cold_sum(in);
    }
}

void RecordingMoeHook::combine(const MoeDeviceInput& in, ttnn::Tensor& out) {
    log_.calls.push_back(device_call('M', HookPhase::Combine, in.layer, rows_of(out), {info(in.x_fp8), info(out)}));
    if (inner_ != nullptr) {
        inner_->combine(in, out);
    }
}

RecordingEngramHook::RecordingEngramHook(CallLog& log, ttiom::dense::EngramHook* inner) : log_(log), inner_(inner) {}

void RecordingEngramHook::prepare(const Context& ctx) {
    log_.calls.push_back(HookCall{.hook = 'E', .phase = HookPhase::Prepare});
    if (inner_ != nullptr) {
        inner_->prepare(ctx);
    }
}

void RecordingEngramHook::begin(const Step& step) {
    log_.calls.push_back(host_call('E', HookPhase::Begin, -1, static_cast<int>(step.tokens.size())));
    if (inner_ != nullptr) {
        inner_->begin(step);
    }
}

void RecordingEngramHook::end(const Step& step) {
    log_.calls.push_back(host_call('E', HookPhase::End, -1, static_cast<int>(step.tokens.size())));
    if (inner_ != nullptr) {
        inner_->end(step);
    }
}

void RecordingEngramHook::upload(const Step& step, int layer) {
    log_.calls.push_back(host_call('E', HookPhase::Upload, layer, static_cast<int>(step.tokens.size())));
    if (inner_ != nullptr) {
        inner_->upload(step, layer);
    }
}

void RecordingEngramHook::upload_rows(const Step& step, int layer, int first_row, int rows) {
    log_.calls.push_back(host_call('E', HookPhase::UploadRows, layer, rows));
    if (inner_ != nullptr) {
        inner_->upload(step, layer, first_row, rows);
    }
}

void RecordingEngramHook::add(int layer, ttnn::Tensor& streams) {
    log_.calls.push_back(device_call('E', HookPhase::Add, layer, rows_of(streams), {info(streams)}));
    if (inner_ != nullptr) {
        inner_->add(layer, streams);
    }
}

std::vector<HookCall> expected_calls(const Step& step, int R, bool engram, bool device_phases) {
    const int rows = static_cast<int>(step.tokens.size());
    const TensorInfo x_fp8 = tile(R, kDim, ttnn::DataType::BFLOAT16);
    const TensorInfo out = tile(R, kDim, ttnn::DataType::FLOAT32);
    const TensorInfo streams = tile(R, kHc * kDim, ttnn::DataType::FLOAT32);
    const auto engram_at = [&](int layer) { return engram && is_engram_layer(layer); };
    std::vector<HookCall> calls;
    if (engram) {
        calls.push_back(host_call('E', HookPhase::Begin, -1, rows));
    }
    calls.push_back(host_call('M', HookPhase::Begin, -1, rows));
    for (int layer = 0; layer < kLayers; ++layer) {
        if (engram_at(layer)) {
            calls.push_back(host_call('E', HookPhase::Upload, layer, rows));
        }
        if (device_phases && layer > 0) {
            calls.push_back(device_call('M', HookPhase::Combine, layer - 1, R, {x_fp8, out}));
        }
        if (device_phases && engram_at(layer)) {
            calls.push_back(device_call('E', HookPhase::Add, layer, R, {streams}));
        }
        calls.push_back(moe_host_call(HookPhase::Route, layer, rows, kPicks, static_cast<std::size_t>(rows) * kDim));
        if (device_phases) {
            calls.push_back(device_call('M', HookPhase::Hot, layer, R, {x_fp8}));
        }
        calls.push_back(moe_host_call(HookPhase::Cold, layer, rows, kPicks, static_cast<std::size_t>(rows) * kDim));
    }
    if (device_phases) {
        calls.push_back(device_call('M', HookPhase::Combine, kLayers - 1, R, {x_fp8, out}));
    }
    if (engram) {
        calls.push_back(host_call('E', HookPhase::End, -1, rows));
    }
    calls.push_back(host_call('M', HookPhase::End, -1, rows));
    return calls;
}

std::string first_difference(std::span<const HookCall> got, std::span<const HookCall> want) {
    for (std::size_t i = 0; i < std::max(got.size(), want.size()); ++i) {
        const std::string at = "call " + std::to_string(i) + ": ";
        if (i >= got.size()) {
            return at + "missing, want " + describe(want[i]);
        }
        if (i >= want.size()) {
            return at + "extra " + describe(got[i]);
        }
        const HookCall& g = got[i];
        const HookCall& w = want[i];
        const auto field = [&](const char* name, auto a, auto b) -> std::string {
            if (a == b) {
                return {};
            }
            std::ostringstream s;
            s << at << name << " got " << a << " want " << b << " (want " << describe(w) << ")";
            return s.str();
        };
        for (const std::string& d :
             {field("hook", g.hook, w.hook),
              field("phase", std::string_view(phase_name(g.phase)), std::string_view(phase_name(w.phase))),
              field("layer", g.layer, w.layer),
              field("rows", g.rows, w.rows),
              field("R", g.R, w.R),
              field("k", g.k, w.k),
              field("picks", g.picks, w.picks),
              field("weights", g.weights, w.weights),
              field("x_host", g.x_host, w.x_host)}) {
            if (!d.empty()) {
                return d;
            }
        }
        if (!std::equal(g.tensors.begin(), g.tensors.end(), w.tensors.begin(), w.tensors.end(), same)) {
            return at + "tensors got " + describe(g.tensors) + " want " + describe(w.tensors) + " (" + describe(w) +
                   ")";
        }
    }
    return {};
}

void expect_calls(std::span<const HookCall> got, std::span<const HookCall> want) {
    const std::string d = first_difference(got, want);
    CHECK_MESSAGE(d.empty(), d);
}

}  // namespace ttiom::test::dense
