// SPDX-License-Identifier: Apache-2.0

// The attention's hyper-connection, in A_L after the Engram add (model.py 970-978; HC spec § Stages): the attention
// mixes of the streams into attn_mix_*, hc_pre with the lagged pre-mix (block L−1's FFN pre, the one-hot at block 0),
// attn_norm into attn_in. x's halves for the mixes sit on streams_mid, idle until hc_ffn's hc_post writes it.

#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "dense/hc.hpp"
#include "dense/stages/hc_shared.hpp"
#include "dense/stages/stage.hpp"

namespace ttiom::dense {

namespace {

class HcAttn : public Stage {
public:
    explicit HcAttn(StageEnv& env) :
        env_(env),
        hc_(hc_buffers(env)),
        halves_(hc::halves_view(env.buffers.streams_mid)),
        norm_eps_(static_cast<float>(env.args.norm_eps)),
        layers_(hc_sublayers(env, "hc_attn", "attn_norm.weight")) {}

    void run(int layer) override {
        Buffers& b = env_.buffers;
        const std::optional<HcSublayer>& sublayer = layers_.at(static_cast<std::size_t>(layer));
        if (!sublayer) {
            throw std::logic_error("hc_attn: run at layer " + std::to_string(layer) + ", not a real layer");
        }
        const HcSublayer& w = *sublayer;
        ttnn::Tensor& mix = layer == 0 ? hc_.one_hot_pre_mix : hc_.pre_mix;
        env_.point("attn.pre_mix", layer, mix, mix_point_map(kStreams));
        hc::mixes(
            b.streams,
            {.fn_hi = *w.fn_hi, .fn_lo = *w.fn_lo, .sinkhorn = w.sinkhorn},
            {.x_hi = halves_.first, .x_lo = halves_.second, .mixes = hc_.hc_mixes},
            norm_eps_,
            hc_.attn_mix_pre,
            hc_.attn_mix_post,
            hc_.attn_mix_comb);
        env_.point("attn.mix.pre", layer, hc_.attn_mix_pre, mix_point_map(kStreams));
        env_.point("attn.mix.post", layer, hc_.attn_mix_post, mix_point_map(kStreams));
        env_.point("attn.mix.comb", layer, hc_.attn_mix_comb, mix_point_map(kStreams * kStreams));
        hc::pre(b.streams, mix, hc_.hc_pre_out);
        block_norm(hc_.hc_pre_out, *w.norm, norm_eps_, b.attn_in);
        env_.point("attn.x", layer, b.attn_in);
    }

private:
    StageEnv& env_;
    HcBuffers hc_;
    std::pair<ttnn::Tensor, ttnn::Tensor> halves_;  // x_hi, x_lo on streams_mid
    float norm_eps_;
    std::vector<std::optional<HcSublayer>> layers_;  // by layer; empty at identity layers
};

}  // namespace

std::unique_ptr<Stage> make_hc_attn(StageEnv& env) { return std::make_unique<HcAttn>(env); }

}  // namespace ttiom::dense
