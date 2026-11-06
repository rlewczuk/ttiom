// SPDX-License-Identifier: Apache-2.0

// The attention stage after attn_norm (ATTN spec § Computation; model.py 681-791): q and kv LoRA paths, RoPE, the
// window ring write, at the KV sources the compressor (its latent, compressed rows and state), the index list,
// sparse_sdpa with the sink, inverse RoPE and the grouped output projection. Compressed layers (2-39) take the
// compressed-layer RoPE and a list of window plus compressed rows: every visible compressed row (the first 512 of
// attn.compressed_iota) until INDEXER picks them.

#include <cstdint>
#include <map>
#include <memory>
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

#include "dense/eager_mode.hpp"
#include "dense/stages/attention/common.hpp"
#include "dense/stages/attention/compressor.hpp"
#include "dense/stages/attention/index_list.hpp"
#include "dense/stages/attention/output.hpp"
#include "dense/stages/attention/rope.hpp"
#include "dense/stages/hc_shared.hpp"
#include "dense/stages/stage.hpp"
#include "ttiom/ops/rounding.hpp"

namespace ttiom::dense {

namespace {

using attn::kHeadDim;
using attn::kHeads;
using tt::tt_metal::MathFidelity;

ttnn::Tensor zeros(ttnn::MeshDevice& device, int R, int width, ttnn::DataType dtype, ttnn::Layout layout) {
    return ttnn::zeros(
        ttnn::Shape({1, 1, static_cast<std::uint32_t>(R), static_cast<std::uint32_t>(width)}),
        dtype,
        layout,
        std::ref(device),
        tt::tt_metal::MemoryConfig{});
}

// [1,1,R,H·D] bf16 TILE → `out` [1,H,R,D] TILE, heads in column order. Q only (no K or V heads): the op still takes
// three outputs, and writes none but the first.
void split_heads(const ttnn::Tensor& x, int heads, const ttnn::Tensor& out) {
    ttnn::experimental::nlp_create_qkv_heads(
        x, std::nullopt, heads, 0, false, false, std::nullopt, std::vector<std::optional<ttnn::Tensor>>{out, out, out});
}

// [B,H,R,D] TILE → [1,B,R,H·D] TILE. nlp_concat_heads buffers 2 × H·D/32 tiles per core: at most 8 heads of 1,024
// (1 MiB) fit L1, 64 of 512 (4 MiB) do not.
ttnn::Tensor concat_heads(const ttnn::Tensor& x) {
    const auto& s = x.logical_shape();
    return ttnn::reshape(ttnn::transformer::concatenate_heads(x), ttnn::Shape({1, s[0], s[2], s[1] * s[3]}));
}

// A head-major [1,H,R,D] tensor as the golden [1,1,R,H·D] ROW_MAJOR, for a probe only (plan.md Decision 5). In
// ROW_MAJOR: a TILE permute and reshape at R = 2,048 cost ~18 s of host work on their first call.
ttnn::Tensor probe_copy(const ttnn::Tensor& x) {
    const auto& s = x.logical_shape();
    const ttnn::Tensor rm = x.layout() == ttnn::Layout::ROW_MAJOR ? x : ttnn::untilize(x);
    return ttnn::reshape(
        ttnn::permute(rm, ttsl::SmallVector<int64_t>{0, 2, 1, 3}), ttnn::Shape({1, 1, s[2], s[1] * s[3]}));
}

// The stage's shapes are constants (kHeads, kHeadDim, kRopeDim); a config that differs is refused at open.
const StageEnv& checked(const StageEnv& env) {
    const ModelArgs& a = env.args;
    if (a.n_heads != kHeads || a.head_dim != kHeadDim || a.rope_head_dim != attn::kRopeDim || a.o_groups < 1 ||
        kHeads % a.o_groups != 0) {
        throw std::invalid_argument(
            "attention: n_heads " + std::to_string(a.n_heads) + ", head_dim " + std::to_string(a.head_dim) +
            ", rope_head_dim " + std::to_string(a.rope_head_dim) + ", o_groups " + std::to_string(a.o_groups) +
            "; the stage runs 64 heads of 512 with 64 RoPE dims");
    }
    return env;
}

class Attention : public Stage {
public:
    explicit Attention(StageEnv& env) :
        env_((checked(env), env)),
        window_(attn::rope_tables(env, attn::RopeKind::Window)),
        compressed_(attn::rope_tables(env, attn::RopeKind::Compressed)),
        trans_(attn::trans_mat(env, false)),
        trans_inv_(attn::trans_mat(env, true)),
        lofi_(attn::compute_config(MathFidelity::LoFi)),
        eps_(static_cast<float>(env.args.norm_eps)),
        compressor_(env) {
        const ttnn::DataType bf16 = ttnn::DataType::BFLOAT16;
        const ttnn::Layout tile = ttnn::Layout::TILE;
        const int R = env.R;
        Buffers& b = env.buffers;
        b.add("attn.x8", zeros(env.device, R, env.args.dim, bf16, tile));
        b.add("attn.qr_fp8", zeros(env.device, R, env.args.q_lora_rank, bf16, tile));
        b.add("attn.cos", zeros(env.device, R, attn::kRopeDim, bf16, tile));
        b.add("attn.sin", zeros(env.device, R, attn::kRopeDim, bf16, tile));
        b.add("attn.list", zeros(env.device, R, kListWidth, ttnn::DataType::UINT32, ttnn::Layout::ROW_MAJOR));
        attn::add_index_list_buffers(env);
        qa_ = zeros(env.device, R, env.args.q_lora_rank, bf16, tile);
        q_flat_ = zeros(env.device, R, kHeads * kHeadDim, bf16, tile);  // wq_b's output
        kv_a_ = zeros(env.device, R, env.args.head_dim, bf16, tile);
        const auto r = static_cast<std::uint32_t>(R);
        q_heads_ = ttnn::zeros(
            ttnn::Shape({1, kHeads, r, kHeadDim}), bf16, tile, std::ref(env.device), tt::tt_metal::MemoryConfig{});
        heads_rope_ = attn::rope_scratch(env.device, kHeads, r, kHeadDim);  // q's and o's
        kv_rope_ = attn::rope_scratch(env.device, 1, r, kHeadDim);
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
            wo_a_.emplace(L, ttnn::reshape(wo_a, ttnn::Shape({1, s[0], s[1], s[2]})));
        }
    }

    void run(int L) override {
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
        linear(x8, w.at(L, "attn.wq_a.weight"), qa_);
        norm(qa_, qa32_, w.at(L, "attn.q_norm.weight"));  // qa_ is attn.qr from here
        env_.point("attn.qr", L, qa_);
        ops::round_fp8_e4m3(qa_, qr8);
        linear(qr8, w.at(L, "attn.wq_b.weight"), q_flat_);
        ttnn::Tensor q_rm;
        {
            split_heads(q_flat_, kHeads, q_heads_);
            const ttnn::Tensor q = attn::rope(q_heads_, cos, sin, trans_, heads_rope_);
            q_rm = ttnn::untilize(q);
            if (env_.points != nullptr) {
                ttnn::Tensor flat = probe_copy(q_rm);
                env_.point("attn.q", L, flat);
            }
        }

        // kv: wkv, kv_norm, RoPE, into the ring (no FP8 rounding: ARCH § 3.9).
        linear(x8, w.at(L, "attn.wkv.weight"), kv_a_);
        {
            norm(kv_a_, kv32_, w.at(L, "attn.kv_norm.weight"));
            ttnn::Tensor kv = attn::rope(kv_a_, cos, sin, trans_, kv_rope_);
            env_.point("attn.kv", L, kv);
            write_window_rows(env_.kv, L, ttnn::untilize(kv));
        }

        // Before the list: rows completed earlier in the step are visible to its later rows.
        if (info.owns_kv && info.compress_ratio != 0) {
            compressor_.run(L, cos, sin, kv_rope_);
        }
        attn::build_index_list(env_, L, info.compress_ratio != 0 ? &b.get("attn.compressed_iota") : nullptr, list);
        env_.point("attn.topk", L, list, &topk_maps_.at(L));

        ttnn::Tensor o;
        {
            ttnn::Tensor o_rm = attn::attend(q_rm, env_.kv.state.kv_group.at(info.kv_group), list, sinks_.at(L));
            q_rm.deallocate();
            o = ttnn::to_layout(o_rm, ttnn::Layout::TILE);
            o_rm.deallocate();
            o = attn::rope(o, cos, sin, trans_inv_, heads_rope_);
        }
        if (env_.points != nullptr) {
            ttnn::Tensor flat = probe_copy(o);
            env_.point("attn.o", L, flat);
        }
        ops::round_fp8_e4m3(o, o);  // per 32 along a head's 512 dims: the blocks of the flat [R, 32768]

        // Grouped wo_a: heads 8g .. 8g+7 are group g, [1,8,R,4096]; then FP8 and wo_b.
        ttnn::Tensor o_a;
        {
            const int G = env_.args.o_groups;
            const ttnn::Tensor groups = concat_heads(ttnn::reshape(
                o, ttnn::Shape({static_cast<std::uint32_t>(G), static_cast<std::uint32_t>(kHeads / G), R, kHeadDim})));
            o.deallocate();
            ttnn::matmul(
                groups,
                wo_a_.at(L),
                false,
                false,
                std::nullopt,
                std::nullopt,
                std::nullopt,
                std::nullopt,
                lofi_,
                std::nullopt,
                std::nullopt,
                oa_heads_);
            o_a = concat_heads(oa_heads_);
        }
        env_.point("attn.o_a", L, o_a);
        ops::round_fp8_e4m3(o_a, o_a);
        linear(o_a, w.at(L, "attn.wo_b.weight"), b.attn_out);
        env_.point("attn.out", L, b.attn_out);
    }

private:
    // An FP8-class matmul (ARCH § 3.9): LoFi on FP8-rounded input, into a preallocated output.
    void linear(const ttnn::Tensor& x, const ttnn::Tensor& weight, ttnn::Tensor& out) const {
        ttnn::linear(
            x,
            weight,
            std::nullopt,
            false,
            false,
            std::nullopt,
            std::nullopt,
            std::nullopt,
            std::nullopt,
            lofi_,
            std::nullopt,
            std::nullopt,
            out);
    }

    // RMSNorm (model.py 284-293) in place on a bf16 matmul output, as torch computes it: an fp32 copy, mean(x²) and
    // x · rsqrt(· + eps) · weight in fp32 on the SFPU, one bf16 rounding (HC's block_norm). ttnn::rms_norm, even on
    // fp32 input, missed an fp32 host norm of its own input by 2.2e-3 rel. L2 at q_norm (research/attn-bounds.md).
    void norm(ttnn::Tensor& x, const ttnn::Tensor& x32, const ttnn::Tensor& gamma) const {
        ttnn::typecast(x, ttnn::DataType::FLOAT32, std::nullopt, x32);
        block_norm(x32, gamma, eps_, x);
    }

    StageEnv& env_;
    attn::RopeTables window_, compressed_;
    ttnn::Tensor trans_, trans_inv_;
    ttnn::ComputeKernelConfig lofi_;
    float eps_;
    attn::Compressor compressor_;
    ttnn::Tensor qa_, q_flat_, kv_a_, q_heads_, oa_heads_, qa32_, kv32_;  // the shape's scratch
    attn::RopeScratch heads_rope_, kv_rope_;
    std::vector<PointMap> topk_maps_;    // by layer
    std::map<int, ttnn::Tensor> sinks_;  // real layers: attn_sink / scale, [1,1,1,64] bf16 ROW_MAJOR
    std::map<int, ttnn::Tensor> wo_a_;   // real layers: wo_a viewed as [1,8,4096,1024]
};

}  // namespace

std::unique_ptr<Stage> make_attention(StageEnv& env) { return std::make_unique<Attention>(env); }

}  // namespace ttiom::dense
