// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <ttnn/device.hpp>

#include "dense/buffers.hpp"
#include "dense/embedding.hpp"
#include "dense/kv_state.hpp"
#include "dense/layer_table.hpp"
#include "dense/memory_report.hpp"
#include "dense/model_args.hpp"
#include "dense/points.hpp"
#include "dense/trace.hpp"
#include "dense/weights.hpp"
#include "ttiom/dense/layer_stack.hpp"

// The LayerStack's internals for DENSE's tests and test-only modes; defined in layer_stack.cpp.
namespace ttiom::dense::testing {

struct OpenOptions {
    std::optional<std::vector<int>> weight_layers;              // default: all
    bool top_weights = true;                                    // head.weight, norm.weight
    bool identity_stages = false;                               // true: every stage identity, weights or not
    std::shared_ptr<const EmbeddingTable> embedding = nullptr;  // null: open reads embed.weight itself
    // Null: open uploads weight_layers and top_weights. Otherwise open uses these, uploaded on the same device and
    // released before it closes; weight_layers and top_weights are then unused, and MemoryReport::weights counts what
    // this open allocated (0).
    std::shared_ptr<const Weights> weights = nullptr;
};

std::unique_ptr<LayerStack> open(
    ttnn::MeshDevice&, const ModelDir&, const Config&, MoeHook&, EngramHook*, const OpenOptions&);
Buffers& buffers(LayerStack&, int R);  // std::out_of_range for a shape the stack lacks
const LayerTable& layer_table(const LayerStack&);
KvState& kv_state(LayerStack&);                                               // every Session's
const std::map<std::string, ttnn::Tensor, std::less<>>& shared(LayerStack&);  // StageEnv::shared
const MemoryReport& memory_report(const LayerStack&);
void set_point_sink(LayerStack&, PointSink*);  // null: no points
const Weights& weights(const LayerStack&);
void set_breakdown(LayerStack&, perf::Breakdown*);  // Config::breakdown after open; null: none
void set_replay(LayerStack&, bool);  // on (the default): steps at R = 32 replay; off: every step runs eagerly
void warm_kv_io(LayerStack&);        // open's kv_io warm-up again: a row read and write-back, a retile of Session 0
const TraceStats& trace_stats(const LayerStack&);                    // the captures of open
const std::vector<ttnn::MeshTraceId>& trace_ids(const LayerStack&);  // theirs, in segment_order()

// open's first check: std::invalid_argument for a Config or model DENSE does not run (chunk_tokens: a multiple of 32
// of at least 32, and of 256 when over 256; sessions in [1, kMaxSessions]; sweep_tokens 0 or a multiple of
// chunk_tokens of at least it, and above it only with chunk_tokens over 32 and up to context_length).
void check_open(const Config&, const ModelArgs&);

}  // namespace ttiom::dense::testing
