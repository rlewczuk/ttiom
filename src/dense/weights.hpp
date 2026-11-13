// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <functional>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "ttiom/loader/device_pack.hpp"

namespace ttiom::dense {

// A DRAM-interleaved TILE tensor of the Pack's dtype and logical shape [R, C] ([B, R, C] when B > 1), its
// payload written as raw pages (the Pack's tile order is the device page order, docs/formats.md § Layout).
// Throws std::invalid_argument for a row-major tensor or one whose device buffer differs from its payload.
ttnn::Tensor upload_pack_tensor(ttnn::MeshDevice&, const DevicePack&, const PackTensor&);

// upload_pack_tensor of each, in input order, with every check made before the first upload. The next piece is
// read, across tensor boundaries, while one is copied to the device.
std::vector<ttnn::Tensor> upload_pack_tensors(ttnn::MeshDevice&, const DevicePack&, std::span<const PackTensor* const>);
// An fp32 tiled tensor as two bf16 TILE tensors of its logical shape, hi and lo of hc::split_bf16, made from its
// pages (an fp32 tile and a bf16 tile hold their elements in the same order). std::invalid_argument for another
// format or shape.
std::pair<ttnn::Tensor, ttnn::Tensor> upload_pack_tensor_split(ttnn::MeshDevice&, const DevicePack&, const PackTensor&);

// A Pack tensor of ds's width-sharded table (by its name without "layers.L.") as Weights loads one: its chunk tensors,
// [K, chunk_tiles·32] each, width-sharded over the DRAM banks. std::invalid_argument for any other tensor.
std::vector<ttnn::Tensor> upload_sharded(ttnn::MeshDevice&, const DevicePack&, const PackTensor&);

// Dense device tensors by checkpoint name: every Pack tensor layers.L.* but ffn.experts.* and engram.*, plus
// head.weight and norm.weight. The weights of ds's table are loaded DRAM-sharded (src/dense/dram_sharded.hpp), the
// Pack's pages in logical order; a padded one ([K, N] with N padded) has its padded logical shape and zero pages in
// the padding, and the head is ds's chunks, top_chunks("head.weight"). layers.L.hc_attn_fn and hc_ffn_fn are uploaded
// as their bf16 halves only, hc_*_fn.hi and hc_*_fn.lo (hc::split_bf16 of the Pack's fp32 pages, element for element;
// docs/architecture.md § 3.9), so the fp32 tensor never reaches the device.
class Weights {
public:
    // layers: only these layers' tensors (default all); top: head and norm.
    Weights(ttnn::MeshDevice&, const DevicePack&, const std::optional<std::vector<int>>& layers, bool top);

    const ttnn::Tensor& at(int layer, std::string_view name) const;  // "attn.wq_a.weight"; std::out_of_range if absent
    const ttnn::Tensor& top(std::string_view name) const;            // "norm.weight"; throws for a chunked name
    std::span<const ttnn::Tensor> top_chunks(std::string_view name) const;  // "head.weight": [K, chunk] each
    std::size_t size() const { return tensors_.size() + chunks_.size(); }   // names
    bool has_layer(int layer) const;  // the Pack has layers.L.* tensors to upload, and every one was uploaded
    bool has_top() const;             // head.weight and norm.weight were uploaded

    // The Pack names open uploads by default; the layer of a layers.L.* name, -1 for head and norm.
    static std::optional<int> uploaded_layer(std::string_view name);

private:
    const ttnn::Tensor& find(const std::string& name) const;
    std::map<std::string, ttnn::Tensor, std::less<>> tensors_;
    std::map<std::string, std::vector<ttnn::Tensor>, std::less<>> chunks_;
    std::map<int, std::pair<int, int>> layer_counts_;  // by layer: the Pack's uploadable tensors, those uploaded
};

}  // namespace ttiom::dense
