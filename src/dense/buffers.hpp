// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <functional>
#include <map>
#include <string>
#include <string_view>

#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "dense/kv_state.hpp"

namespace ttiom::dense {

inline constexpr int kStreams = 4;         // hc_mult
inline constexpr int kRouterScores = 384;  // n_routed_experts: staging's columns after x

// One shape's role buffers (RUNTIME spec § Buffers), zero-filled, and a reference to the session's KvState.
// W = ModelArgs::dim.
class Buffers {
public:
    Buffers(ttnn::MeshDevice&, int R, int W, KvState&);

    int R() const { return R_; }
    KvState& kv;
    ttnn::Tensor embed_rows;                                // [1,1,R,W] bf16 ROW_MAJOR
    ttnn::Tensor streams;                                   // [1,1,R,4W] fp32 TILE; stream s in columns s·W ..
    ttnn::Tensor streams_mid, attn_in, attn_out, x, x_fp8;  // streams' shape; the rest [1,1,R,W] bf16 TILE
    ttnn::Tensor staging;                                   // [1,1,R,W+384] fp32 ROW_MAJOR: x ‖ router scores
    ttnn::Tensor moe_out;                                   // [1,1,R,W] fp32 TILE
    ttnn::Tensor ffn_out;                                   // [1,1,R,W] bf16 TILE

    void add(std::string name, ttnn::Tensor);  // tensors shared by one part's stages; std::invalid_argument if taken
    ttnn::Tensor& get(std::string_view name);  // std::out_of_range if absent

private:
    int R_;
    std::map<std::string, ttnn::Tensor, std::less<>> shared_;
};

}  // namespace ttiom::dense
