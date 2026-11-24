// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

#include <tt-metalium/bfloat16.hpp>
#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "ttiom/dense/device.hpp"
#include "ttiom/dense/memory_report.hpp"
#include "ttiom/dense/step.hpp"
#include "ttiom/loader/model_dir.hpp"

namespace ttiom::dense {

struct Context {  // given to hooks once, after the dense weights are uploaded
    ttnn::MeshDevice& device;
    const ttiom::ModelDir& model_dir;
    int decode_rows;                                            // 32
    int chunk_tokens;                                           // Config::chunk_tokens
    std::function<ttnn::Tensor(std::string_view name)> upload;  // a Device Pack tensor, pages unchanged
    // A Device Pack tensor of ds's width-sharded table (src/dense/dram_sharded.hpp), as Weights loads one: its chunk
    // tensors. std::invalid_argument for any other tensor.
    std::function<std::vector<ttnn::Tensor>(std::string_view name)> upload_sharded;
    // The most rows of a run(): Config::sweep_tokens resolved, chunk_tokens without sweeps (docs/architecture.md
    // § 3.2 Prefill Sweep). A sweep has up to sweep_tokens / chunk_tokens chunks.
    int sweep_tokens = chunk_tokens;
};

class Hook {
public:
    virtual ~Hook() = default;
    virtual void prepare(const Context&) {}  // allocate every device buffer here
    virtual void begin(const Step&) {}       // before the embedding upload
    virtual void end(const Step&) {}         // after segment H is enqueued
};

struct MoeInput {  // host phases: one layer of one step
    const Step& step;
    int layer;                       // 0..39
    int rows;                        // valid rows
    int k;                           // experts per row, from the model (6)
    std::span<const int32_t> picks;  // rows×k expert ids, biased score descending, ties to the lower id
    std::span<const float> weights;  // rows×k gate weights (unbiased, normalized, ×1.5)
    std::function<std::span<const bfloat16>()> x_host;  // rows×5120, from the staging readback
    // The router's alternates for the skip rule's stand-ins (OFFLINE-SKIP), rows × (M − k): ranks k+1 … M in
    // biased-score order (ties to the lower id), and their unbiased scores over the picks' sum, ×1.5. Empty unless
    // Config::alternates > 0.
    std::span<const int32_t> alternates{};
    std::span<const float> alternate_weights{};
    // A Prefill Sweep's chunk (docs/architecture.md § 3.2): chunk c of `chunks`, its rows the Step's rows first_row ..
    // first_row + rows − 1. A chunk step is chunk 0 of 1. In a sweep `cold` gets the last chunk's input, and
    // `cold_sum` gets step, layer, rows, k and the chunk with empty picks, weights, x_host and alternates.
    int chunk = 0;
    int chunks = 1;
    int first_row = 0;
};

struct MoeDeviceInput {  // device phases: device tensors only
    int layer;
    const ttnn::Tensor& x_fp8;  // [1,1,R,5120] bf16 TILE: ffn_norm output after FP8 rounding
    int chunk = 0;              // a Prefill Sweep's chunk (MoeInput::chunk); 0 in a chunk step
};

class MoeHook : public Hook {
public:
    virtual void route(const MoeInput&) = 0;      // host: Hot/Cold split, write the Hot pick tables
    virtual void hot(const MoeDeviceInput&) = 0;  // device: the Hot Experts into the hook's Hot sum
    // host: the Cold Experts, write their sum; in a Prefill Sweep (chunks > 1) once per layer, after every chunk's
    // `hot`, and it writes no sum
    virtual void cold(const MoeInput&) = 0;
    // host, Prefill Sweeps only: chunk `chunk`'s rows of the layer's Cold sum into the sum `combine` adds, before that
    // chunk's segment A of the next layer (or segment H after layer 39). The default throws std::logic_error: a hook
    // that never sweeps need not override it.
    virtual void cold_sum(const MoeInput&);
    // device: out = Hot + Cold ([1,1,R,5120] fp32 TILE, DENSE's buffer); padding rows ignored
    virtual void combine(const MoeDeviceInput&, ttnn::Tensor& out) = 0;
};

class EngramHook : public Hook {
public:
    virtual void upload(const Step&, int layer) = 0;  // host: wait for the layer's rows, write them
    // host: the Step's rows first_row .. first_row + rows − 1 into the staging's rows 0 .. rows − 1, a Prefill
    // Sweep's chunk (docs/architecture.md § 3.2); upload_rows. Not virtual, so a hook overriding only
    // upload(step, layer) hides no overload.
    void upload(const Step& step, int layer, int first_row, int rows) { upload_rows(step, layer, first_row, rows); }
    // device, before block `layer` (1 or 14): streams += gate · value, in place.
    // `streams` is [1,1,R,4*5120] fp32 TILE, stream s in columns s*5120 .. s*5120+5119.
    virtual void add(int layer, ttnn::Tensor& streams) = 0;

protected:
    // The default: upload(step, layer) for the whole Step, std::logic_error for any other range.
    virtual void upload_rows(const Step&, int layer, int first_row, int rows);
};

struct Sampling {  // temperature 0: greedy; top_k 0: off
    float temperature = 1.0f;
    float top_p = 1.0f;
    int top_k = 0;
    uint64_t seed = 0;
};

struct RowSample {  // one row of the last step to sample
    int row;        // 0 .. rows-1 of that step; after a prefill chunk (> 32 rows) only rows-1
    Sampling sampling;
    int64_t position;  // the sampled token's position: the draw's key with sampling.seed
    // Vocab bits as engine::SampleRow::allowed (id i allowed iff bit i % 64 of word i / 64), empty = unconstrained;
    // valid during sample. A masked row reads its logits back and is sampled (or argmaxed) on the host.
    std::span<const uint64_t> allowed = {};
};

namespace detail {
struct Runtime;
struct Access;  // src/dense/testing.hpp
}  // namespace detail

class LayerStack {
public:
    static std::unique_ptr<LayerStack> open(
        ttnn::MeshDevice&, const ttiom::ModelDir&, const Config&, MoeHook&, EngramHook*);
    ~LayerStack();  // clears the device's program cache: no other LayerStack or trace may be alive on the device
    LayerStack(const LayerStack&) = delete;
    LayerStack& operator=(const LayerStack&) = delete;

    // embedding, blocks 0..39, head.
    void run(const Step&);
    // host fp32, 1 or rows × 129280, as Step::logits asked; with Logits::All and logit_rows the marked rows only, in
    // row order
    std::span<const float> logits();
    // One id per entry, in order, each as if sampled alone (docs/architecture.md § 3.6). std::logic_error before any
    // step; std::invalid_argument, before any readback, for a mask of other than ⌈vocab / 64⌉ words, a row outside
    // [0, rows), a chunk's row other than rows-1, or invalid settings.
    std::vector<int32_t> sample(std::span<const RowSample>);
    // sample({{rows-1, s, position(the last row's Session), allowed}})[0]
    int32_t sample(const Sampling&, std::span<const uint64_t> allowed = {});
    // Session `session`'s empty sequence: its compressor state and position (its KV rows are hidden by the counts).
    // std::invalid_argument for a session outside [0, sessions).
    void reset(int session);
    void reset();                         // reset(0)
    int64_t position(int session) const;  // the Session's next start_pos; std::invalid_argument as reset
    int64_t position() const;             // position(0)
    const MemoryReport& memory() const;   // what open allocated; the KV per Session and in all
    ttnn::MeshDevice& device();

private:
    explicit LayerStack(std::unique_ptr<detail::Runtime>);
    friend struct detail::Access;
    std::unique_ptr<detail::Runtime> runtime_;
};

}  // namespace ttiom::dense
