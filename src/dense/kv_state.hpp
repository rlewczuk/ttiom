// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <map>
#include <optional>
#include <vector>

#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/types.hpp>

#include "dense/layer_table.hpp"

namespace ttiom::dense {

// Every Session's attention state, laid out as docs/architecture.md § 8.2.2 says, and § 8.2.1's step and copy
// buffers; every tensor ROW_MAJOR, DRAM interleaved, but the TILE copies.
struct KvState {
    std::vector<ttnn::Tensor> kv_group;            // per KvGroup: [1,1,rows,512] kv_dtype
    std::map<int, ttnn::Tensor> index_keys;        // per KV source: [1,1,index_key_rows,128] kv_dtype
    std::map<int, ttnn::Tensor> index_key_tiles;   // per KV source: [1,1,tile_copy_rows,128] bfp8_b TILE (Indexer)
    std::map<int, ttnn::Tensor> compressor_state;  // per ratio-2 KV source: [1,1,state_slots,1024] fp32, kv ‖ score
    // sessions > 1 only: the ratio-2 partner [1,1,32,1024] fp32, the ring-copy scratch [1,1,160,512] kv_dtype, its
    // row tables [160] u32 (all160 = 0..159, the others skip_row until CHUNK-RING writes them) and out_rows [S] u32.
    std::optional<ttnn::Tensor> partner, ring_scratch, all160, in160, back160, out_rows;
};

// Zero-filled on the device (tt-metal does not clear DRAM), then reset_compressor_state. The TILE copies come last;
// tile_bytes, when given, receives the allocator bytes they take.
KvState allocate_kv_state(
    ttnn::MeshDevice&, const LayerTable&, tt::tt_metal::DataType kv_dtype, std::size_t* tile_bytes = nullptr);

// kv 0, score -inf (model.py 453-456) in every slot: one host write per tensor, on CQ0.
void reset_compressor_state(KvState&);

// The same for Session s's slots 2s and 2s + 1 only: one region write per tensor, on CQ0. s is not checked.
void reset_session_state(KvState&, int s);

// One Session's bytes of bf16 KV, from the layout: rows × row bytes of its ring, compressed rows, index keys, TILE
// copy rows (136 B: 128 bfp8_b values) and compressor slots (docs/architecture.md § 8.2.1).
std::size_t kv_session_bytes(const LayerTable&);

}  // namespace ttiom::dense
