// SPDX-License-Identifier: Apache-2.0

// Between the attention and the FFN, in A_L after `attention` (model.py 979-990; HC spec § Stages): the attention's
// hc_post into streams_mid, the FFN mixes of streams_mid (their pre into pre_mix: block L+1's attention pre-mix and
// HEAD's), hc_pre with the attention's own pre, ffn_norm into x. x's halves for the mixes sit on streams, idle from
// the hc_post above until ffn_hc_post writes it. x_fp8 is the router's (FFN).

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

class HcFfn : public Stage {
public:
    explicit HcFfn(StageEnv& env) :
        env_(env),
        hc_(hc_buffers(env)),
        halves_(hc::halves_view(env.buffers.streams)),
        norm_eps_(static_cast<float>(env.args.norm_eps)),
        layers_(hc_sublayers(env, "hc_ffn", "ffn_norm.weight")) {}

    void run(int layer) override {
        Buffers& b = env_.buffers;
        const std::optional<HcSublayer>& sublayer = layers_.at(static_cast<std::size_t>(layer));
        if (!sublayer) {
            throw std::logic_error("hc_ffn: run at layer " + std::to_string(layer) + ", not a real layer");
        }
        const HcSublayer& w = *sublayer;
        env_.point("attn.out", layer, b.attn_out);
        hc::post(b.attn_out, b.streams, hc_.attn_mix_post, hc_.attn_mix_comb, b.streams_mid);
        env_.point("attn.stream", layer, b.streams_mid);
        hc::mixes(
            b.streams_mid,
            {.fn_hi = *w.fn_hi, .fn_lo = *w.fn_lo, .sinkhorn = w.sinkhorn},
            {.x_hi = halves_.first, .x_lo = halves_.second, .mixes = hc_.hc_mixes},
            norm_eps_,
            hc_.pre_mix,
            hc_.ffn_mix_post,
            hc_.ffn_mix_comb);
        env_.point("ffn.mix.pre", layer, hc_.pre_mix, mix_point_map(kStreams));
        env_.point("ffn.mix.post", layer, hc_.ffn_mix_post, mix_point_map(kStreams));
        env_.point("ffn.mix.comb", layer, hc_.ffn_mix_comb, mix_point_map(kStreams * kStreams));
        hc::pre(b.streams_mid, hc_.attn_mix_pre, hc_.hc_pre_out);
        block_norm(hc_.hc_pre_out, *w.norm, norm_eps_, b.x);
        env_.point("ffn.x", layer, b.x);
    }

private:
    StageEnv& env_;
    HcBuffers hc_;
    std::pair<ttnn::Tensor, ttnn::Tensor> halves_;  // x_hi, x_lo on streams
    float norm_eps_;
    std::vector<std::optional<HcSublayer>> layers_;  // by layer; empty at identity layers
};

}  // namespace

std::unique_ptr<Stage> make_hc_ffn(StageEnv& env) { return std::make_unique<HcFfn>(env); }

}  // namespace ttiom::dense
