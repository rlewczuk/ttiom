// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <span>

#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>

// The attention itself: sparse_sdpa over a KV Group's rows with the layer's sink (model.py 781, kernel.py 310-403).
namespace ttiom::dense::attn {

inline constexpr int kHeads = 64, kHeadDim = 512;
inline constexpr float kScale = 0.044194173824159216f;  // softmax_scale = head_dim ** -0.5

// The sink sparse_sdpa takes, [1,1,1,64] bf16 ROW_MAJOR: attn_sink / scale, since the op multiplies it by scale and
// adds exp(sink · scale) to the denominator only.
ttnn::Tensor scaled_sink(ttnn::MeshDevice&, std::span<const float> attn_sink);

// q [1,64,R,512] bf16 ROW_MAJOR, kv [1,1,T,512] bf16 ROW_MAJOR, list [1,1,R,K] u32 ROW_MAJOR (valid entries first,
// each < T, then kSentinel; at least one valid per row). Returns o [1,64,R,512] bf16 ROW_MAJOR, which the op
// allocates (a transient, docs/architecture.md § 4.3). HiFi4, fp32 accumulation, exact exp, k_chunk_size 128.
ttnn::Tensor attend(const ttnn::Tensor& q, const ttnn::Tensor& kv, const ttnn::Tensor& list, const ttnn::Tensor& sink);

}  // namespace ttiom::dense::attn
