// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "dense/buffers.hpp"
#include "dense/kv_write.hpp"
#include "dense/layer_table.hpp"
#include "dense/model_args.hpp"
#include "dense/points.hpp"
#include "dense/sampling.hpp"
#include "dense/step_tables.hpp"
#include "dense/weights.hpp"
#include "ttiom/dense/layer_stack.hpp"

namespace ttiom::dense {

// Which stages run real (BLOCKS-ENTRY spec § Identity fallback): a layer's eight stage calls where its weights were
// uploaded, the head where head.weight and norm.weight were; identity elsewhere, and everywhere under
// OpenOptions::identity_stages. Fixed at open.
struct StageChoice {
    std::vector<bool> layers;  // by layer
    bool head = false;

    bool layer(int L) const { return layers.at(static_cast<std::size_t>(L)); }
};

// What a shape's stages see: one per shape, living as long as the LayerStack.
struct StageEnv {
    ttnn::MeshDevice& device;
    const ModelArgs& args;
    const Weights& weights;
    const LayerTable& layers;
    Buffers& buffers;
    const StepTables& tables;  // this shape's
    KvWrite kv;                // the session's state through this shape's tables
    int R;
    const StageChoice& real;  // a real factory builds per-layer data for these layers only
    // Tensors both shapes' stages read (e.g. the RoPE tables), built by the first factory that needs them; owned
    // by the LayerStack, which outlives every stage.
    std::map<std::string, ttnn::Tensor, std::less<>>& shared;
    int rows = 0;                          // the current step's valid rows
    std::uint64_t step = 0;                // Runtime::run's count of this shape's steps; traced replays skip Stage::run
    PointSink* points = nullptr;           // null in normal runs
    perf::Breakdown* breakdown = nullptr;  // Config::breakdown

    // The per-row op forms of several Sessions (docs/architecture.md § 8.2.3), fixed at open: the 32-row shape at
    // sessions > 1, where StepTables allocates the range tables. Every other call is v1's.
    bool per_row() const { return R == 32 && layers.sessions() > 1; }

    void point(std::string_view name, int layer, ttnn::Tensor& t, const PointMap* map = nullptr) const {
        if (points != nullptr) {
            points->at_point(name, layer, t, rows, map);
        }
    }
};

// Device work on CQ0 only: no host read or write and no allocation. At R = 32, the same ops on the same buffers
// at every call. Each factory allocates the stage's own scratch.
class Stage {
public:
    virtual ~Stage() = default;
    virtual void run(int layer) = 0;
};

class RouterStage : public Stage {
public:
    // Host: from staging_rows (rows × (dim/2 + 384) fp32, the readback), picks and weights, rows × k each, and
    // rows × A alternates with their weights (route_rows; empty spans: none).
    virtual void pick(
        int layer,
        std::span<const float> staging_rows,
        int rows,
        std::span<std::int32_t> picks,
        std::span<float> weights,
        std::span<std::int32_t> alternates,
        std::span<float> alternate_weights) = 0;
};

class HeadStage : public Stage {
public:
    // Host, after segment H finished: rows × vocab for Logits::All, vocab for Last, none for None.
    virtual std::span<const float> logits(const Step&) = 0;
    // Host, after segment H finished: out[i] for entries[i] by `reads` (plan_sample_reads of the same entries), with
    // the rows argmax enqueued eagerly first when reads asks for it.
    virtual void sample(std::span<const RowSample> entries, const SampleReads& reads, std::span<std::int32_t> out) = 0;
    // Once at open, after the captures: compiles the eager ops sample may enqueue, so no step compiles one.
    virtual void warm() {}
};

// In ARCH § 3.2's order; ffn_add and ffn_hc_post of layer L run in segment A_{L+1} (H for layer 39).
std::unique_ptr<Stage> make_ffn_add(StageEnv&);
std::unique_ptr<Stage> make_ffn_hc_post(StageEnv&);
std::unique_ptr<Stage> make_hc_attn(StageEnv&);
std::unique_ptr<Stage> make_attention(StageEnv&);
std::unique_ptr<Stage> make_hc_ffn(StageEnv&);
std::unique_ptr<RouterStage> make_router(StageEnv&);
std::unique_ptr<Stage> make_shared_expert(StageEnv&);
std::unique_ptr<HeadStage> make_head(StageEnv&);

}  // namespace ttiom::dense
