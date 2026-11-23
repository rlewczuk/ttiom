// SPDX-License-Identifier: Apache-2.0

// The model's head in segment H after ffn_hc_post of layer 39 (HEAD spec § Head; model.py 1272-1273, 999-1019): the
// final hc_pre with block 39's FFN pre-mix, the fp32-statistic norm and fp32 logits at 32 rows, then the greedy
// argmax of the step's last valid row only, which write_rows copies into a one-row buffer by head_row. A prefill chunk
// runs the hc_pre and the norm over its R rows and moves the norm's last valid row into row 0 of that path, the other
// rows zero, so its programs depend on R only; its argmax row is row 0. The host methods read rows back (no device
// allocation) and sample on the host (sampling.hpp) except an unconstrained greedy row; a constrained row (with a mask)
// reads its logits and is sampled or argmaxed on the host with its mask. An unconstrained greedy row other than the
// step's head row takes its id from the rows argmax over all 32 rows of logits_rm, an eager op outside segment H: it
// costs ≈ 1.5 ms against 50 µs for one row, which every one-session step would pay inside H (docs/architecture.md
// § 3.6).

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include <tt-metalium/buffer.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/operations/data_movement/pad/pad.hpp>
#include <ttnn/operations/data_movement/slice/slice.hpp>
#include <ttnn/operations/data_movement/untilize/untilize.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/operations/reduction/argmax/argmax.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "dense/dram_sharded.hpp"
#include "dense/hc.hpp"
#include "dense/sampling.hpp"
#include "dense/stages/hc_shared.hpp"
#include "dense/stages/identity.hpp"
#include "dense/stages/stage.hpp"
#include "ttiom/ops/block_norm.hpp"
#include "ttiom/ops/row_write.hpp"
#include "ttiom/ops/tile_row_write.hpp"

namespace ttiom::dense {

namespace {

constexpr int kHeadRows = 32;  // the head path's rows in both shapes
constexpr int kTopLayer = -1;  // the eager points' layer of top.safetensors

ttnn::Tensor zeros(
    StageEnv& env, int width, ttnn::DataType dtype, ttnn::Layout layout, std::uint32_t rows = kHeadRows) {
    return ttnn::zeros(
        ttnn::Shape({1, 1, rows, static_cast<std::uint32_t>(width)}),
        dtype,
        layout,
        std::ref(env.device),
        tt::tt_metal::MemoryConfig{});
}

ttnn::Tensor& added(Buffers& b, const char* name, ttnn::Tensor t) {
    b.add(name, std::move(t));
    return b.get(name);
}

// A chunk's head row table: row 0 of the 32-row path to row 0, the others skipped.
ttnn::Tensor chunk_row_table(StageEnv& env) {
    std::vector<std::uint32_t> rows(kHeadRows, ops::skip_row);
    rows[0] = 0;
    const tt::tt_metal::TensorSpec spec(
        ttnn::Shape({kHeadRows}),
        tt::tt_metal::TensorLayout(
            ttnn::DataType::UINT32, tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR), tt::tt_metal::MemoryConfig{}));
    return ttnn::Tensor::from_vector(std::move(rows), spec, &env.device);
}

class Head : public HeadStage {
public:
    explicit Head(StageEnv& env) :
        env_(env),
        hc_(hc_buffers(env)),
        vocab_(static_cast<std::size_t>(env.args.vocab_size)),
        norm_eps_(static_cast<float>(env.args.norm_eps)),
        head_in_(added(env.buffers, "head_in", zeros(env, env.args.dim, ttnn::DataType::FLOAT32, ttnn::Layout::TILE))),
        head_x_(added(env.buffers, "head_x", zeros(env, env.args.dim, ttnn::DataType::BFLOAT16, ttnn::Layout::TILE))),
        logits_rm_(added(
            env.buffers,
            "logits_rm",
            zeros(env, env.args.vocab_size, ttnn::DataType::FLOAT32, ttnn::Layout::ROW_MAJOR))),
        head_logits_(added(
            env.buffers,
            "head_logits",
            zeros(env, env.args.vocab_size, ttnn::DataType::FLOAT32, ttnn::Layout::ROW_MAJOR, 1))),
        argmax_out_(
            added(env.buffers, "argmax_out", zeros(env, 1, ttnn::DataType::UINT32, ttnn::Layout::ROW_MAJOR, 1))),
        argmax_rows_(
            env.R == kHeadRows
                ? added(env.buffers, "argmax_rows", zeros(env, 1, ttnn::DataType::UINT32, ttnn::Layout::ROW_MAJOR))
                : ttnn::Tensor()),
        chunk_row_(env.R == kHeadRows ? ttnn::Tensor() : chunk_row_table(env)),
        host_(static_cast<std::size_t>(env.R == kHeadRows ? kHeadRows : 1) * vocab_),
        chunks_(env.weights.top_chunks("head.weight")),
        matmul_(
            ds::Linear::of(env.device, "head.weight", chunks_.front(), kHeadRows, tt::tt_metal::MathFidelity::HiFi4)) {}

    void run(int layer) override {
        Buffers& b = env_.buffers;
        // As HC's consumers publish their inputs.
        env_.point("ffn.mix.pre", layer, hc_.pre_mix, mix_point_map(kStreams));
        if (env_.R == kHeadRows) {
            hc::pre(b.streams, hc_.pre_mix, head_in_);
            top_point("final.x", head_in_);
            ops::block_norm(head_in_, env_.weights.top("norm.weight"), norm_eps_, head_x_);
        } else {
            // Over all R rows, on HC's scratch and attn_in (idle in segment H), then the norm of the last valid row
            // into row 0 by head_row; rows 1-31 stay zero from the allocation. No program sees the valid rows.
            hc::pre(b.streams, hc_.pre_mix, hc_.hc_pre_out);
            if (env_.points != nullptr) {
                // Eager probes only, so the slice may compile per count; an override of final.x misses the head.
                ttnn::copy(last_row_padded(hc_.hc_pre_out), head_in_);
                top_point("final.x", head_in_);
            }
            ops::block_norm(hc_.hc_pre_out, env_.weights.top("norm.weight"), norm_eps_, b.attn_in);
            ops::write_tile_rows(ttnn::untilize(b.attn_in), env_.tables.head_row(), head_x_);
        }
        top_point("final.norm", head_x_);
        {
            // The chunks' outputs go into page views of one padded logits tensor (chunk c at tile column c · chunk,
            // the padding last), so the vocabulary is its first pages: no slice, no concat.
            const std::uint32_t chunk = matmul_.plan().chunk_tiles * 32;
            const ttnn::Tensor logits = ttnn::create_device_tensor(
                tt::tt_metal::TensorSpec(
                    ttnn::Shape({1, 1, kHeadRows, chunk * static_cast<std::uint32_t>(chunks_.size())}),
                    tt::tt_metal::TensorLayout(
                        ttnn::DataType::FLOAT32,
                        tt::tt_metal::PageConfig(ttnn::Layout::TILE),
                        tt::tt_metal::MemoryConfig{})),
                &env_.device);
            std::vector<ttnn::Tensor> outs;
            outs.reserve(chunks_.size());
            for (std::size_t c = 0; c < chunks_.size(); ++c) {
                outs.push_back(
                    hc::page_view(logits, ttnn::Shape({1, 1, kHeadRows, chunk}), c * matmul_.plan().chunk_tiles));
            }
            matmul_.run(head_x_, chunks_, outs);
            const auto vocab = static_cast<std::uint32_t>(vocab_);
            ttnn::copy(ttnn::untilize(hc::page_view(logits, ttnn::Shape({1, 1, kHeadRows, vocab}))), logits_rm_);
        }
        top_point("logits", logits_rm_);
        ops::write_rows(logits_rm_, env_.R == kHeadRows ? env_.tables.head_row() : chunk_row_, head_logits_, 0);
        ttnn::argmax(head_logits_, -1, true, std::nullopt, std::nullopt, argmax_out_);
        top_point("argmax", argmax_out_, 1);
    }

    std::span<const float> logits(const Step& step) override {
        const auto rows = static_cast<int>(step.tokens.size());
        switch (step.logits) {
            case Logits::None: return {};
            case Logits::Last: read_rows(last_row(rows), 1); return std::span<const float>(host_).first(vocab_);
            case Logits::All: return step.logit_rows.empty() ? all_rows(rows) : marked_rows(step.logit_rows);
        }
        return {};
    }

    void sample(std::span<const RowSample> entries, const SampleReads& reads, std::span<std::int32_t> out) override {
        if (reads.rows_argmax) {
            const perf::Scope dispatch(env_.breakdown, perf::Part::dispatch);
            rows_argmax();
        }
        if (reads.ids_from != SampleReads::From::none) {
            const bool rows = reads.ids_from == SampleReads::From::argmax_rows;
            perf::count_readback(env_.breakdown);
            const perf::Scope read(env_.breakdown, perf::Part::sync);
            ttnn::copy_to_host(
                env_.device.mesh_command_queue(0),
                rows ? argmax_rows_ : argmax_out_,
                reinterpret_cast<std::byte*>(ids_.data()),
                tt::tt_metal::BufferRegion(
                    rows ? static_cast<std::size_t>(reads.id_first) * sizeof(std::uint32_t) : 0, reads.id_bytes()));
        }
        std::span<const float> logits;
        if (reads.logit_count > 0) {
            const int first = reads.logit_first - reads.device_offset;  // device rows of logits_rm
            if (read_step_ != env_.step || first < read_first_ ||
                first + reads.logit_count > read_first_ + read_rows_) {
                read_rows(first, reads.logit_count);
            }
            logits = std::span<const float>(host_).subspan(
                static_cast<std::size_t>(first - read_first_) * vocab_,
                static_cast<std::size_t>(reads.logit_count) * vocab_);
        }
        const perf::Scope host(env_.breakdown, perf::Part::sampling);
        sample_rows(
            entries,
            std::span<const std::uint32_t>(ids_).first(static_cast<std::size_t>(reads.id_count)),
            reads.id_first,
            logits,
            reads.logit_first,
            out,
            vocab_);
    }

    void warm() override {
        if (env_.R == kHeadRows) {
            rows_argmax();
        }
    }

private:
    // The argmax of every row of logits_rm, ties to the lower id (the multicore reader's reduction).
    void rows_argmax() { ttnn::argmax(logits_rm_, -1, true, std::nullopt, std::nullopt, argmax_rows_); }

    // Row env_.rows - 1 of t into row 0 of 32, the other rows zero.
    ttnn::Tensor last_row_padded(const ttnn::Tensor& t) const {
        const auto last = static_cast<std::uint32_t>(env_.rows - 1);
        const std::uint32_t w = t.logical_shape()[-1];
        const ttsl::SmallVector<std::uint32_t> begins{0, 0, last, 0}, ends{1, 1, last + 1, w}, step{1, 1, 1, 1};
        const ttsl::SmallVector<std::array<std::uint32_t, 2>> pad{{0, 0}, {0, 0}, {0, kHeadRows - 1}, {0, 0}};
        return ttnn::pad(ttnn::slice(t, begins, ends, step), pad, 0.0f);
    }

    std::span<const float> all_rows(int rows) {
        read_rows(0, rows);
        return std::span<const float>(host_).first(rows * vocab_);
    }

    // One readback of the span from the first marked row to the last, then the marked rows moved to the front in row
    // order; sample() must not reuse the compacted rows.
    std::span<const float> marked_rows(std::span<const std::uint8_t> marked) {
        const auto on = [](std::uint8_t m) { return m != 0; };
        const auto first = std::find_if(marked.begin(), marked.end(), on);
        if (first == marked.end()) {
            return {};
        }
        const auto last = std::find_if(marked.rbegin(), marked.rend(), on).base() - 1;
        const auto f = static_cast<int>(first - marked.begin());
        read_rows(f, static_cast<int>(last - first) + 1);
        std::size_t n = 0;
        for (auto it = first; it <= last; ++it) {
            if (*it != 0) {
                const auto row = static_cast<std::size_t>(it - first);
                if (row != n) {
                    std::memmove(&host_[n * vocab_], &host_[row * vocab_], vocab_ * sizeof(float));
                }
                ++n;
            }
        }
        read_rows_ = 0;
        return std::span<const float>(host_).first(n * vocab_);
    }

    // R = 32: the step's last valid row; a chunk: row 0.
    int last_row(int rows) const { return env_.R == kHeadRows ? rows - 1 : 0; }

    // Rows [first, first + n) of logits_rm into host_ from its start, remembered for this step.
    void read_rows(int first, int n) {
        perf::count_readback(env_.breakdown);
        const perf::Scope read(env_.breakdown, perf::Part::sync);
        const std::size_t row_bytes = vocab_ * sizeof(float);
        ttnn::copy_to_host(
            env_.device.mesh_command_queue(0),
            logits_rm_,
            reinterpret_cast<std::byte*>(host_.data()),
            tt::tt_metal::BufferRegion(
                static_cast<std::size_t>(first) * row_bytes, static_cast<std::size_t>(n) * row_bytes));
        read_step_ = env_.step;
        read_first_ = first;
        read_rows_ = n;
    }

    // The top points carry the step's rows at R = 32, one row in a chunk, or `rows`.
    void top_point(const char* name, ttnn::Tensor& t, std::optional<int> rows = std::nullopt) const {
        if (env_.points != nullptr) {
            env_.points->at_point(name, kTopLayer, t, rows.value_or(env_.R == kHeadRows ? env_.rows : 1), nullptr);
        }
    }

    StageEnv& env_;
    HcBuffers hc_;
    std::size_t vocab_;
    float norm_eps_;
    ttnn::Tensor& head_in_;      // [1,1,32,5120] fp32 TILE: the final hc_pre (a chunk's: eager probes only)
    ttnn::Tensor& head_x_;       // [1,1,32,5120] bf16 TILE: the norm
    ttnn::Tensor& logits_rm_;    // [1,1,32,129280] fp32 ROW_MAJOR
    ttnn::Tensor& head_logits_;  // [1,1,1,129280] fp32 ROW_MAJOR: the step's last valid row of logits_rm
    ttnn::Tensor& argmax_out_;   // [1,1,1,1] u32 ROW_MAJOR: its argmax
    ttnn::Tensor argmax_rows_;   // [1,1,32,1] u32 ROW_MAJOR: rows_argmax's; R = 32 only (in env.buffers)
    std::array<std::uint32_t, kHeadRows> ids_{};  // read-back ids
    ttnn::Tensor chunk_row_;                // [32] u32: a chunk's head row table (chunk_row_table); empty at R = 32
    std::vector<float> host_;               // read-back rows, valid until the next run
    std::span<const ttnn::Tensor> chunks_;  // head.weight in ds's chunks
    ds::Linear matmul_;
    std::uint64_t read_step_ = 0;
    int read_first_ = 0, read_rows_ = 0;
};

}  // namespace

// The real head only where head.weight and norm.weight were uploaded: its buffers (≈ 17 MB a shape) exist only then.
std::unique_ptr<HeadStage> make_head(StageEnv& env) {
    if (!env.real.head) {
        return make_identity_head(env);
    }
    return std::make_unique<Head>(env);
}

}  // namespace ttiom::dense
