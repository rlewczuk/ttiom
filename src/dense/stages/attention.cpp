// SPDX-License-Identifier: Apache-2.0

// The attention stage after attn_norm (ATTN spec § Computation; model.py 681-791): q and kv LoRA paths, RoPE, the
// window ring write, at the KV sources the compressor (its latent, compressed rows and state) and the index keys,
// at the index sources the indexer's top-512, the index list, sparse_sdpa with the sink, inverse RoPE and the
// grouped output projection. Compressed layers (2-39) take the compressed-layer RoPE and a list of window plus
// compressed rows: the top-512 of the KV Group's latest index source.

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/data_movement/permute/permute.hpp>
#include <ttnn/operations/data_movement/untilize/untilize.hpp>
#include <ttnn/operations/experimental/transformer/nlp_create_qkv_heads/nlp_create_qkv_heads.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/operations/transformer/concatenate_heads/concatenate_heads.hpp>
#include <ttnn/types.hpp>

#include "dense/dram_sharded.hpp"
#include "dense/eager_mode.hpp"
#include "dense/hc.hpp"
#include "dense/stages/attention/common.hpp"
#include "dense/stages/attention/compressor.hpp"
#include "dense/stages/attention/index_list.hpp"
#include "dense/stages/attention/indexer.hpp"
#include "dense/stages/attention/output.hpp"
#include "dense/stages/attention/rope.hpp"
#include "dense/stages/stage.hpp"
#include "ttiom/ops/block_norm.hpp"
#include "ttiom/ops/rounding.hpp"

namespace ttiom::dense {

namespace {

using attn::kHeadDim;
using attn::kHeads;
using attn::probe_copy;
using attn::split_heads;
using tt::tt_metal::MathFidelity;

ttnn::Tensor zeros(ttnn::MeshDevice& device, int R, int width, ttnn::DataType dtype, ttnn::Layout layout) {
    return ttnn::zeros(
        ttnn::Shape({1, 1, static_cast<std::uint32_t>(R), static_cast<std::uint32_t>(width)}),
        dtype,
        layout,
        std::ref(device),
        tt::tt_metal::MemoryConfig{});
}

// [B,H,R,D] TILE → [1,B,R,H·D] TILE. nlp_concat_heads buffers 2 × H·D/32 tiles per core: at most 8 heads of 1,024
// (1 MiB) fit L1, 64 of 512 (4 MiB) do not.
ttnn::Tensor concat_heads(const ttnn::Tensor& x) {
    const auto& s = x.logical_shape();
    return ttnn::reshape(ttnn::transformer::concatenate_heads(x), ttnn::Shape({1, s[0], s[2], s[1] * s[3]}));
}

// The stage's shapes are constants (kHeads, kHeadDim, kRopeDim); a config that differs is refused at open.
void check(const StageEnv& env) {
    const ModelArgs& a = env.args;
    if (a.n_heads != kHeads || a.head_dim != kHeadDim || a.rope_head_dim != attn::kRopeDim || a.o_groups < 1 ||
        kHeads % a.o_groups != 0) {
        throw std::invalid_argument(
            "attention: n_heads " + std::to_string(a.n_heads) + ", head_dim " + std::to_string(a.head_dim) +
            ", rope_head_dim " + std::to_string(a.rope_head_dim) + ", o_groups " + std::to_string(a.o_groups) +
            "; the stage runs 64 heads of 512 with 64 RoPE dims");
    }
}

class Attention : public Stage {
public:
    explicit Attention(StageEnv& env) :
        env_((check(env), env)),
        window_(attn::rope_tables(env, attn::RopeKind::Window)),
        compressed_(attn::rope_tables(env, attn::RopeKind::Compressed)),
        trans_(attn::trans_mat(env, false)),
        trans_inv_(attn::trans_mat(env, true)),
        eps_(static_cast<float>(env.args.norm_eps)),
        compressor_(env),
        indexer_(env) {
        const ttnn::DataType bf16 = ttnn::DataType::BFLOAT16;
        const ttnn::Layout tile = ttnn::Layout::TILE;
        const int R = env.R;
        Buffers& b = env.buffers;
        b.add("attn.x8", zeros(env.device, R, env.args.dim, bf16, tile));
        b.add("attn.qr_fp8", zeros(env.device, R, env.args.q_lora_rank, bf16, tile));
        b.add("attn.cos", zeros(env.device, R, attn::kRopeDim, bf16, tile));
        b.add("attn.sin", zeros(env.device, R, attn::kRopeDim, bf16, tile));
        b.add("attn.list", zeros(env.device, R, kListWidth, ttnn::DataType::UINT32, ttnn::Layout::ROW_MAJOR));
        qa_ = zeros(env.device, R, env.args.q_lora_rank, bf16, tile);
        q_flat_ = zeros(env.device, R, kHeads * kHeadDim, bf16, tile);  // wq_b's output
        kv_a_ = zeros(env.device, R, env.args.head_dim, bf16, tile);
        const auto r = static_cast<std::uint32_t>(R);
        const ttnn::Shape heads({1, kHeads, r, kHeadDim});
        q_heads_ = R == 32 ? hc::page_view(q_flat_, heads)
                           : ttnn::zeros(heads, bf16, tile, std::ref(env.device), tt::tt_metal::MemoryConfig{});
        heads_rope_ = attn::rope_scratch(env.device, kHeads, r);  // q's and o's
        kv_rope_ = attn::rope_scratch(env.device, 1, r);
        oa_heads_ = ttnn::zeros(
            ttnn::Shape(
                {1,
                 static_cast<std::uint32_t>(env.args.o_groups),
                 r,
                 static_cast<std::uint32_t>(env.args.o_lora_rank)}),
            bf16,
            tile,
            std::ref(env.device),
            tt::tt_metal::MemoryConfig{});
        qa32_ = zeros(env.device, R, env.args.q_lora_rank, ttnn::DataType::FLOAT32, tile);
        kv32_ = zeros(env.device, R, env.args.head_dim, ttnn::DataType::FLOAT32, tile);
        for (int L = 0; L < env.layers.num_layers(); ++L) {
            topk_maps_.push_back(attn::topk_point_map(env, L));
            if (!env.real.layer(L)) {
                continue;
            }
            const std::vector<float> sink = env.weights.at(L, "attn.attn_sink").to_vector<float>();
            sinks_.emplace(L, attn::scaled_sink(env.device, sink));
            const ttnn::Tensor& wo_a = env.weights.at(L, "attn.wo_a.weight");  // [8, 4096, 1024]
            const auto& s = wo_a.logical_shape();
            const ttnn::Tensor& view =
                wo_a_.emplace(L, ttnn::reshape(wo_a, ttnn::Shape({1, s[0], s[1], s[2]}))).first->second;
            if (view.buffer()->address() != wo_a.buffer()->address()) {
                throw std::logic_error("attention: wo_a's [1, G, K, N] reshape is not a view");
            }
            if (!wq_a_) {  // every layer's weights have these shapes
                const auto R = static_cast<std::uint32_t>(env.R);
                const auto ds = [&](const char* name) {
                    return ds::Linear::of(env.device, name, env.weights.at(L, name), R, MathFidelity::LoFi);
                };
                wq_a_.emplace(ds("attn.wq_a.weight"));
                wkv_.emplace(ds("attn.wkv.weight"));
                wq_b_.emplace(ds("attn.wq_b.weight"));
                wo_b_.emplace(ds("attn.wo_b.weight"));
                wo_a_ds_.emplace(ds::BatchedLinear::of(env.device, "attn.wo_a.weight", view, R, MathFidelity::LoFi));
            }
        }
    }

    void run(int L) override {
        if (!wq_a_ || !wkv_ || !wq_b_ || !wo_b_ || !wo_a_ds_) {
            throw std::logic_error("attention: run at layer " + std::to_string(L) + ", not a real layer");
        }
        Buffers& b = env_.buffers;
        const Weights& w = env_.weights;
        const LayerInfo& info = env_.layers[L];
        ttnn::Tensor& x8 = b.get("attn.x8");
        ttnn::Tensor& qr8 = b.get("attn.qr_fp8");
        ttnn::Tensor& cos = b.get("attn.cos");
        ttnn::Tensor& sin = b.get("attn.sin");
        ttnn::Tensor& list = b.get("attn.list");
        const auto R = static_cast<std::uint32_t>(env_.R);

        env_.point("attn.x", L, b.attn_in);
        ops::round_fp8_e4m3(b.attn_in, x8);
        attn::gather_cos_sin(info.compress_ratio == 0 ? window_ : compressed_, env_.tables.positions(), cos, sin);

        // q: wq_a, q_norm, FP8, wq_b, heads, RoPE; to ROW_MAJOR for sparse_sdpa.
        wq_a_->run(x8, w.at(L, "attn.wq_a.weight"), qa_);
        norm(qa_, qa32_, w.at(L, "attn.q_norm.weight"));  // qa_ is attn.qr from here
        env_.point("attn.qr", L, qa_);
        ops::round_fp8_e4m3(qa_, qr8);
        wq_b_->run(qr8, w.at(L, "attn.wq_b.weight"), q_flat_);
        ttnn::Tensor q_rm;
        {
            if (R != 32) {  // at R = 32 q_heads_ is a page view of q_flat_
                split_heads(q_flat_, kHeads, q_heads_);
            }
            attn::rope(q_heads_, cos, sin, trans_, heads_rope_);
            q_rm = ttnn::untilize(q_heads_);
            if (env_.points != nullptr) {
                ttnn::Tensor flat = probe_copy(q_rm);
                env_.point("attn.q", L, flat);
            }
        }

        // kv: wkv, kv_norm, RoPE, into the ring (no FP8 rounding: ARCH § 3.9).
        wkv_->run(x8, w.at(L, "attn.wkv.weight"), kv_a_);
        {
            norm(kv_a_, kv32_, w.at(L, "attn.kv_norm.weight"));
            attn::rope(kv_a_, cos, sin, trans_, kv_rope_);
            env_.point("attn.kv", L, kv_a_);
            write_window_rows(env_.kv, L, ttnn::untilize(kv_a_));
        }

        // Before the list: rows completed earlier in the step are visible to its later rows.
        if (info.owns_kv && info.compress_ratio != 0) {
            compressor_.run(L, cos, sin, kv_rope_);
            indexer_.keys(L, compressor_.rope_cos(), compressor_.rope_sin());
        }
        if (info.computes_topk) {
            indexer_.run(L, qr8, cos, sin);
        }
        attn::build_index_list(env_, L, info.compress_ratio != 0 ? &indexer_.picks(L) : nullptr, list);
        env_.point("attn.topk", L, list, &topk_maps_.at(L));

        ttnn::Tensor o;
        {
            ttnn::Tensor o_rm = attn::attend(q_rm, env_.kv.state.kv_group.at(info.kv_group), list, sinks_.at(L));
            q_rm.deallocate();
            // At R = 32 o (2 MiB) in L1: the tilize and its readers (RoPE, rounding, wo_a) run faster (PERF.md).
            o = R == 32 ? ttnn::to_layout(o_rm, ttnn::Layout::TILE, std::nullopt, ttnn::L1_MEMORY_CONFIG)
                        : ttnn::to_layout(o_rm, ttnn::Layout::TILE);
            o_rm.deallocate();
            attn::rope(o, cos, sin, trans_inv_, heads_rope_);
        }
        if (env_.points != nullptr) {
            ttnn::Tensor flat = probe_copy(o);
            env_.point("attn.o", L, flat);
        }
        ops::round_fp8_e4m3(o, o);  // per 32 along a head's 512 dims: the blocks of the flat [R, 32768]

        // Grouped wo_a: heads 8g .. 8g+7 are group g, [1,8,R,4096]; then FP8 and wo_b. At R = 32 (one tile row) the
        // groups and the flat o_a are page views of o and oa_heads_: the same pages in the same order.
        ttnn::Tensor o_a;
        {
            const auto G = static_cast<std::uint32_t>(env_.args.o_groups);
            if (R == 32) {
                wo_a_ds_->run(hc::page_view(o, ttnn::Shape({1, G, R, kHeads / G * kHeadDim})), wo_a_.at(L), oa_heads_);
                o.deallocate();  // after wo_a: its input viewed o's pages
                o_a = hc::page_view(oa_heads_, ttnn::Shape({1, 1, R, G * oa_heads_.logical_shape()[3]}));
            } else {
                const ttnn::Tensor groups = concat_heads(ttnn::reshape(o, ttnn::Shape({G, kHeads / G, R, kHeadDim})));
                o.deallocate();
                wo_a_ds_->run(groups, wo_a_.at(L), oa_heads_);
                o_a = concat_heads(oa_heads_);
            }
        }
        env_.point("attn.o_a", L, o_a);
        ops::round_fp8_e4m3(o_a, o_a);
        wo_b_->run(o_a, w.at(L, "attn.wo_b.weight"), b.attn_out);
        env_.point("attn.out", L, b.attn_out);
    }

private:
    // RMSNorm (model.py 284-293) in place on a bf16 matmul output, as torch computes it: an fp32 copy, mean(x²) and
    // x · rsqrt(· + eps) · weight in fp32 on the SFPU, one bf16 rounding (ops::block_norm). ttnn::rms_norm, even on
    // fp32 input, missed an fp32 host norm of its own input by 2.2e-3 rel. L2 at q_norm (research/attn-bounds.md).
    void norm(ttnn::Tensor& x, const ttnn::Tensor& x32, const ttnn::Tensor& gamma) const {
        ttnn::typecast(x, ttnn::DataType::FLOAT32, std::nullopt, x32);
        ops::block_norm(x32, gamma, eps_, x);
    }

    StageEnv& env_;
    attn::RopeTables window_, compressed_;
    ttnn::Tensor trans_, trans_inv_;
    float eps_;
    attn::Compressor compressor_;
    attn::Indexer indexer_;
    ttnn::Tensor qa_, q_flat_, kv_a_, q_heads_, oa_heads_, qa32_, kv32_;  // the shape's scratch
    attn::RopeScratch heads_rope_, kv_rope_;
    std::vector<PointMap> topk_maps_;    // by layer
    std::map<int, ttnn::Tensor> sinks_;  // real layers: attn_sink / scale, [1,1,1,64] bf16 ROW_MAJOR
    std::map<int, ttnn::Tensor> wo_a_;   // real layers: wo_a viewed as [1,8,4096,1024]
    // The FP8-class matmuls (ARCH § 3.9: LoFi on FP8-rounded input) on the DRAM-sharded weights; unset without a
    // real layer. wo_a_ runs interleaved where its groups do not divide over the banks.
    std::optional<ds::Linear> wq_a_, wkv_, wq_b_, wo_b_;
    std::optional<ds::BatchedLinear> wo_a_ds_;
};

}  // namespace

std::unique_ptr<Stage> make_attention(StageEnv& env) { return std::make_unique<Attention>(env); }

}  // namespace ttiom::dense
