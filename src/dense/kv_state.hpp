// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <map>
#include <vector>

#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/types.hpp>

#include "dense/layer_table.hpp"

namespace ttiom::dense {

// One session's shared attention state; every tensor ROW_MAJOR, DRAM interleaved.
struct KvState {
    std::vector<ttnn::Tensor> kv_group;            // per KvGroup: [1,1,rows,512] kv_dtype
    std::map<int, ttnn::Tensor> index_keys;        // per KV source: [1,1,compressed_rows,128] kv_dtype
    std::map<int, ttnn::Tensor> compressor_state;  // per ratio-2 KV source: [1,1,2,1024] fp32, kv ‖ score
};

// Zero-filled on the device (tt-metal does not clear DRAM), then reset_compressor_state.
KvState allocate_kv_state(ttnn::MeshDevice&, const LayerTable&, tt::tt_metal::DataType kv_dtype);

// kv 0, score -inf (model.py 453-456): one host write per tensor, on CQ0.
void reset_compressor_state(KvState&);

}  // namespace ttiom::dense
