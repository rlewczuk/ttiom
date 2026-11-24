// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <functional>
#include <map>
#include <string>
#include <string_view>
#include <vector>

#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "dense/kv_state.hpp"

namespace ttiom::dense {

inline constexpr int kStreams = 4;         // hc_mult
inline constexpr int kRouterScores = 384;  // n_routed_experts: staging's columns after x

// The staging's width in fp32 columns, W/2 + 384: x in bf16 fills the first W/2 fp32 columns' bytes, the scores the
// rest. The scores start at fp32 column W/2.
constexpr int staging_width(int W) { return (W / 2) + kRouterScores; }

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
    ttnn::Tensor staging;    // [1,1,R,W/2+384] fp32 ROW_MAJOR: x (bf16 bytes) ‖ router scores (fp32)
    ttnn::Tensor staging_x;  // staging's pages as [1,1,R,W+768] bf16 ROW_MAJOR; x in columns [0, W)
    ttnn::Tensor moe_out;    // [1,1,R,W] fp32 TILE
    ttnn::Tensor ffn_out;    // [1,1,R,W] bf16 TILE

    void add(std::string name, ttnn::Tensor);  // tensors shared by one part's stages; std::invalid_argument if taken
    ttnn::Tensor& get(std::string_view name);  // std::out_of_range if absent

    // A Prefill Sweep's per-chunk tensor sets (docs/architecture.md § 4.4): the entries as allocated are set 0;
    // `extra` more sets of streams_mid, x_fp8, ffn_mix_post, ffn_mix_comb, pre_mix, shared_out, one top-512 that
    // every attn.topk512.<g> binds to, and attn.candidates where present, each of set 0's spec and contents (copied
    // on CQ0). After the stages are made, once; std::logic_error otherwise.
    void add_chunk_sets(int extra);
    int chunk_sets() const { return static_cast<int>(sets_.size()); }  // 1 + extra; 1 before add_chunk_sets
    // Assigns set c's tensors to the entries; a stage holding a reference to an entry sees them. bind_chunk(0) is
    // the entries as allocated. std::out_of_range for c outside [0, chunk_sets()).
    void bind_chunk(int c);
    // Set c's tensors, one per bound entry (the top-512 names of an extra set share one); std::out_of_range as
    // bind_chunk.
    const std::vector<ttnn::Tensor>& chunk_set(int c) const { return sets_.at(static_cast<std::size_t>(c)); }

private:
    int R_;
    std::map<std::string, ttnn::Tensor, std::less<>> shared_;
    std::vector<ttnn::Tensor*> roles_;             // the entries bind_chunk assigns
    std::vector<std::vector<ttnn::Tensor>> sets_;  // sets_[c][i] binds to roles_[i]
    int bound_ = 0;
};

}  // namespace ttiom::dense
