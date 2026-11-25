// SPDX-License-Identifier: Apache-2.0
//
// The golden hooks: the Routed Experts and the Engram injected from a golden set, and hooks that record every phase
// call (docs/architecture.md § 1.5).

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <vector>

#include <ttnn/tensor/tensor.hpp>

#include "golden.hpp"
#include "host_tensor.hpp"
#include "ttiom/dense/layer_stack.hpp"

namespace ttiom::test::dense {

inline constexpr std::array<int, 2> kEngramLayers = {1, 14};  // the config's engram_layer_ids

constexpr bool is_engram_layer(int layer) {
    return std::find(kEngramLayers.begin(), kEngramLayers.end(), layer) != kEngramLayers.end();
}

// A hook's [1,1,R,W] fp32 TILE device tensor that its host phases write from row 0; rows from `written` on are 0.
struct HostRows {
    ttnn::Tensor tensor;
    std::uint32_t written = 0;
};

// [1,1,R,width] fp32 TILE zeros in DRAM, the spec of RUNTIME's moe_out and streams, for R = decode_rows and
// chunk_tokens.
std::map<std::uint32_t, HostRows> per_shape(const ttiom::dense::Context&, int width);
// A non-blocking write of `host`'s rows (row-major fp32) from row 0, then zeros up to the rows an earlier write left
// nonzero, in whole tile rows: the region's tiles are the first pages of the interleaved TILE tensor, in tile-row
// order. `keep` holds the tiled rows the write reads, until the queue has run it.
void write_rows(HostRows& dst, std::vector<float>& keep, std::vector<float> host);

// The Routed Experts from a golden set: `out` is Golden::routed_out, bitwise. Host phases need use() first
// (std::logic_error otherwise); device phases do not.
class RefMoeHook : public ttiom::dense::MoeHook {
public:
    void use(const Golden&);                            // the set it injects from; before the first run() on that set
    int chunk_tokens() const { return chunk_tokens_; }  // Context::chunk_tokens, saved by prepare
    int sweep_tokens() const { return sweep_tokens_; }  // Context::sweep_tokens, saved by prepare
    // fp32 TILE [1,1,R,5120] `routed` for R = decode_rows and chunk_tokens, zero-filled, of moe_out's spec, so that
    // combine's ttnn::copy is a page copy.
    void prepare(const ttiom::dense::Context&) override;
    void route(const ttiom::dense::MoeInput&) override {}
    void hot(const ttiom::dense::MoeDeviceInput&) override {}
    // While set, cold writes only these layers; at the others `routed` keeps what it holds, so their routed.out is
    // not golden. Suits a driver whose other layers' stages are skipped and unprobed. nullopt (the default): every
    // layer. RefEngramHook has none: its add runs at layers 1 and 14 whichever layers run.
    void only_layers(std::optional<std::set<int>>);
    const std::optional<std::set<int>>& only_layers() const { return only_; }
    // Writes `routed`: valid row r = routed_out(layer, start_pos + r), padding 0. In a Prefill Sweep (chunks > 1)
    // nothing: cold_sum writes each chunk's rows.
    void cold(const ttiom::dense::MoeInput&) override;
    // A sweep's chunk: `routed` of R, valid row r = routed_out(layer, start_pos + first_row + r), padding 0.
    void cold_sum(const ttiom::dense::MoeInput&) override;
    void combine(const ttiom::dense::MoeDeviceInput&, ttnn::Tensor& out) override;  // ttnn::copy(routed of R, out)

private:
    const Golden* golden_ = nullptr;
    int chunk_tokens_ = 0, sweep_tokens_ = 0;
    std::optional<std::set<int>> only_;
    std::map<std::uint32_t, HostRows> routed_;  // by R
    std::vector<float> host_;                   // the last write's source, alive until the next write
};

// RAII: the MoE hook injects only `layers` for one scope, then every layer again.
class InjectOnly {
public:
    InjectOnly(RefMoeHook& moe, const std::set<int>& layers) : moe_(moe) { moe_.only_layers(layers); }
    ~InjectOnly() { moe_.only_layers(std::nullopt); }
    InjectOnly(const InjectOnly&) = delete;
    InjectOnly& operator=(const InjectOnly&) = delete;

private:
    RefMoeHook& moe_;
};

// The Engram from a golden set: adds engram_contribution to whatever streams arrive, as a perfect Engram would.
class RefEngramHook : public ttiom::dense::EngramHook {
public:
    void use(const Golden&);
    void prepare(const ttiom::dense::Context&) override;  // fp32 TILE [1,1,R,4*5120] `delta` per shape, zero-filled
    // Writes `delta`: engram_contribution of the valid rows, padding 0.
    void upload(const ttiom::dense::Step&, int layer) override;
    void add(int layer, ttnn::Tensor& streams) override;  // ttnn::add(streams, delta, output = streams)

protected:
    // A sweep's chunk: `delta` of R, engram_contribution of the Step's rows first_row .. first_row + rows − 1.
    void upload_rows(const ttiom::dense::Step&, int layer, int first_row, int rows) override;

private:
    const Golden* golden_ = nullptr;
    int chunk_tokens_ = 0;
    std::map<std::uint32_t, HostRows> delta_;
    std::vector<float> host_;
};

// [count, 4*5120] fp32: column s*5120 + c = engram.gate[p, s] * float(engram.kv[p, 20480 + c]), p = first + row.
HostTensor<float> engram_contribution(const Golden&, int layer, std::int64_t first, std::int64_t count);

// NOLINTNEXTLINE(performance-enum-size): the Spec's declaration
enum class HookPhase { Prepare, Begin, Upload, Add, Route, Hot, Cold, Combine, End, ColdSum, UploadRows };
struct TensorInfo {
    ttnn::Shape shape;
    ttnn::DataType dtype;
    ttnn::Layout layout;
};
// Host phases (Begin, End, Upload, Route, Cold) record rows; device phases (Hot, Combine, Add) R and tensors;
// Prepare only hook and phase.
struct HookCall {
    char hook;  // 'M' or 'E'
    HookPhase phase;
    int layer = -1;  // -1 for Prepare, Begin, End
    int rows = -1;   // host phases: the step's valid rows
    int R = -1;      // device phases: rows of the tensors passed
    int k = -1;      // Route, Cold: MoeInput's sizes (x_host in elements)
    std::size_t picks = 0, weights = 0, x_host = 0;
    std::vector<TensorInfo> tensors{};  // device phases: x_fp8 then out, or streams
};
struct CallLog {
    std::vector<HookCall> calls;
};

// Records each call, then forwards it to inner if any.
class RecordingMoeHook : public ttiom::dense::MoeHook {
public:
    explicit RecordingMoeHook(CallLog&, ttiom::dense::MoeHook* inner = nullptr);
    void prepare(const ttiom::dense::Context&) override;
    void begin(const ttiom::dense::Step&) override;
    void end(const ttiom::dense::Step&) override;
    void route(const ttiom::dense::MoeInput&) override;
    void hot(const ttiom::dense::MoeDeviceInput&) override;
    void cold(const ttiom::dense::MoeInput&) override;
    void cold_sum(const ttiom::dense::MoeInput&) override;  // recorded (layer, rows), forwarded
    void combine(const ttiom::dense::MoeDeviceInput&, ttnn::Tensor& out) override;

private:
    CallLog& log_;
    ttiom::dense::MoeHook* inner_;
};

class RecordingEngramHook : public ttiom::dense::EngramHook {
public:
    explicit RecordingEngramHook(CallLog&, ttiom::dense::EngramHook* inner = nullptr);
    void prepare(const ttiom::dense::Context&) override;
    void begin(const ttiom::dense::Step&) override;
    void end(const ttiom::dense::Step&) override;
    void upload(const ttiom::dense::Step&, int layer) override;
    void add(int layer, ttnn::Tensor& streams) override;

protected:
    void upload_rows(const ttiom::dense::Step&, int layer, int first_row, int rows) override;  // recorded, forwarded

private:
    CallLog& log_;
    ttiom::dense::EngramHook* inner_;
};

// One run(step)'s calls in the Epic spec's § Interfaces order (RUNTIME § Run), the tensors as that spec gives them;
// device phases only if device_phases (eager steps; once TRACE is in, a replayed step has none).
std::vector<HookCall> expected_calls(const ttiom::dense::Step&, int R, bool engram, bool device_phases);
// "" when equal, else "call <i>: <field> got <a> want <b>" for the first difference (a missing or extra call too).
std::string first_difference(std::span<const HookCall> got, std::span<const HookCall> want);
// A doctest CHECK that reports first_difference.
void expect_calls(std::span<const HookCall> got, std::span<const HookCall> want);

}  // namespace ttiom::test::dense
