// SPDX-License-Identifier: Apache-2.0

#pragma once

// ttnn::experimental::indexer_score_dsa and topk_large_indices are exported by _ttnncpp.so, but their installed
// headers include files the packages do not ship (transformer/sdpa/device/block_cyclic_layout.hpp,
// topk_large_indices' kernels/ headers; docs/architecture.md § Open issues, TTMETAL-DEV-HEADERS). The declarations of
// the installed commit's (670c211f1e) indexer_score_device_operation{,_types}.hpp and
// topk_large_indices_device_operation.hpp, down to what ttiom calls; drop this file once the headers build. Only the
// 16-parameter indexer_score_dsa and the 10-parameter topk_large_indices are declared: _ttnncpp.so also exports the
// shorter ones, and two declarations with defaults would make every call ambiguous.

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include <tt-metalium/kernel_types.hpp>
#include <tt-metalium/sub_device_types.hpp>
#include <ttnn/operations/core/compute_kernel/compute_kernel_config.hpp>
#include <ttnn/types.hpp>

namespace ttnn::operations::experimental::indexer_score {

// One unit = q_chunk rows x k_chunk keys; heads stream in head_group blocks (0 = all).
struct IndexerScoreProgramConfig {
    std::size_t q_chunk_size = 32;
    std::size_t k_chunk_size = 32;
    std::size_t head_group_size = 1;
};

}  // namespace ttnn::operations::experimental::indexer_score

namespace ttnn::experimental {

// score[0, 0, s, t] = sum_h relu(q[0,h,s,:] . k[0,0,t,:]) * weights[0,0,s,h]; q [1,H,Sq,D], k [1,1,T,D] TILE,
// weights [1,1,Sq,H] bf16 TILE -> [1,1,Sq,T] bf16 ROW_MAJOR, the op's causal mask (t visible to s iff
// t < (chunk_start_idx + s + 1) / ratio) at -inf. kv_len_tensor (1 u32, ROW_MAJOR, DRAM; excludes kv_len) is read on
// the device at each dispatch, so a trace replays it: only the prefix min(ceil32(value), T) is scored, with work
// proportional to it, and the columns past it stay unwritten (as past kv_len). row_kv_len_tensor (Sq u32; needs
// kv_len_tensor): -inf at t >= row_kv_len[s] within that prefix. kv_start_tensor (1 u32, as kv_len_tensor; needs
// it): only the columns [floor32(value), prefix) are scored, with work proportional to that span, the columns below
// unwritten.
Tensor indexer_score_dsa(
    const Tensor& q,
    const Tensor& k,
    const Tensor& weights,
    std::optional<uint32_t> chunk_start_idx = std::nullopt,
    uint32_t key_compression_ratio = 1,
    const ttnn::operations::experimental::indexer_score::IndexerScoreProgramConfig& program_config = {},
    const std::optional<ttnn::ComputeKernelConfig>& compute_kernel_config = std::nullopt,
    std::optional<uint32_t> cache_batch_idx = std::nullopt,
    std::optional<uint32_t> kv_len = std::nullopt,
    const std::optional<std::vector<uint32_t>>& seq_shard_axes = std::nullopt,
    std::optional<uint32_t> block_cyclic_sp_axis = std::nullopt,
    std::optional<uint32_t> block_cyclic_chunk_local = std::nullopt,
    bool block_cyclic_cache_tp_sharded = false,
    const std::optional<Tensor>& kv_len_tensor = std::nullopt,
    const std::optional<Tensor>& row_kv_len_tensor = std::nullopt,
    const std::optional<Tensor>& kv_start_tensor = std::nullopt);

// The k largest of each row of a bf16 ROW_MAJOR input: [.., k] u32 ROW_MAJOR indices, score descending, -inf lanes
// 0xFFFFFFFF; with valid_length_tensor (one u32, all rows) the columns from it on are not read.
// row_range_tensor: per-row search windows, an [R, 2] UINT32 row-major DRAM tensor, R = the flattened row count, row
// r holding (start_r, length_r). Row r searches columns [start_r, start_r + length_r) only, clamped to the row, and
// its ids are absolute column ids. start_r must be a multiple of 8; length 0 gives k sentinels. Read on the device at
// each dispatch (trace-safe). Excludes valid_length, valid_length_tensor, valid_length_offset and valid_end_tensor.
Tensor topk_large_indices(
    const Tensor& input_tensor,
    uint32_t k,
    std::optional<uint32_t> valid_length = std::nullopt,
    const std::optional<Tensor>& valid_length_tensor = std::nullopt,
    uint32_t valid_length_offset = 0,
    const std::optional<tt::tt_metal::SubDeviceId>& subdevice_id = std::nullopt,
    const std::optional<CoreRangeSet>& sub_core_grid = std::nullopt,
    const std::optional<Tensor>& valid_end_tensor = std::nullopt,
    std::optional<tt::tt_metal::NOC> dram_read_noc = std::nullopt,
    const std::optional<Tensor>& row_range_tensor = std::nullopt);

}  // namespace ttnn::experimental
