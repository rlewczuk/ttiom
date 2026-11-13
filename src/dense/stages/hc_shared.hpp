// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <string_view>
#include <vector>

#include <ttnn/tensor/tensor.hpp>

#include "dense/eager_mode.hpp"
#include "dense/hc.hpp"
#include "dense/stages/stage.hpp"

// What the three HC stages (hc_attn, hc_ffn, ffn_hc_post) share (HC spec § Interfaces).
namespace ttiom::dense {

// HC's tensors in Buffers, added by whichever HC factory runs first (zero-filled; one_hot_pre_mix's rows [1,0,0,0]),
// the mixes at hc::kColumnPitch ([1,1,R,128], comb [1,1,R,512]),
// plus the scratch hc_pre_out ([1,1,R,5120] fp32, the norms' input) and hc_mixes ([1,1,R,24] fp32, the projection).
// The mixes and hc_mixes are L1-interleaved at R = 32 and DRAM-interleaved otherwise; hc_pre_out is always in DRAM.
struct HcBuffers {
    ttnn::Tensor &attn_mix_pre, &attn_mix_post, &attn_mix_comb;
    ttnn::Tensor &ffn_mix_post, &ffn_mix_comb;
    ttnn::Tensor &pre_mix, &one_hot_pre_mix;
    ttnn::Tensor &hc_pre_out, &hc_mixes;
};
// std::invalid_argument unless ModelArgs::hc_mult is kStreams.
HcBuffers hc_buffers(StageEnv&);

// The probe points' map of a mix of golden width 4 or 16 (attn.pre_mix, attn.mix.*, ffn.mix.*): its columns at
// hc::kColumnPitch. A static map; std::invalid_argument for another width.
const PointMap* mix_point_map(int golden_width);

// One sublayer's data at a real layer: hc_*_fn's halves, its Sinkhorn split's parameters and its norm's weight.
struct HcSublayer {
    const ttnn::Tensor* fn_hi;
    const ttnn::Tensor* fn_lo;
    ops::SinkhornParams sinkhorn;
    const ttnn::Tensor* norm;
};
// By layer, for StageEnv::real's layers only: prefix "hc_attn" or "hc_ffn", norm "attn_norm.weight" or
// "ffn_norm.weight".
std::vector<std::optional<HcSublayer>> hc_sublayers(StageEnv&, std::string_view prefix, std::string_view norm);

// An RMSNorm (model.py 281-293) as a composite of TTNN ops: out bf16 = bf16(weight · (in · rsqrt(mean(in²) + eps))),
// in fp32 [1,1,R,W] and weight the Pack's bf16 [1,W], everything before the rounding (to nearest even) in fp32. No
// stage calls it: every norm runs on ttiom::ops::block_norm. Kept as the composite that op replaced, the reference of
// test_block_norm and of opbench's block_norm/today-*.
void block_norm(const ttnn::Tensor& in, const ttnn::Tensor& weight, float eps, const ttnn::Tensor& out);

}  // namespace ttiom::dense
