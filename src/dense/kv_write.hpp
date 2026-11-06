// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ttnn/tensor/tensor.hpp>

#include "dense/kv_state.hpp"
#include "dense/layer_table.hpp"
#include "dense/step_tables.hpp"

namespace ttiom::dense {

// The step's state writes. Source row i belongs to step row i; each function is one write_rows (or write_tile_rows)
// call on CQ0, with the step's targets from `tables` and the layer's offset from `layers` (TABLES spec § KV state).
struct KvWrite {
    const LayerTable& layers;
    KvState& state;
    const StepTables& tables;
};

// src [1,1,R,512] kv_dtype ROW_MAJOR into the layer's ring.
void write_window_rows(const KvWrite&, int layer, const ttnn::Tensor& src);
// Same shape, into its KV Group's compressed rows; layers with owns_kv.
void write_compressed_rows(const KvWrite&, int layer, const ttnn::Tensor& src);
// src [1,1,R,128] kv_dtype ROW_MAJOR; layers with owns_kv.
void write_index_key_rows(const KvWrite&, int layer, const ttnn::Tensor& src);
// The same rows into the index keys' TILE copy [1,1,C+32,128] bfp8_b (Indexer), one write_tile_rows call.
void write_index_key_tile_rows(const KvWrite&, int layer, const ttnn::Tensor& src, const ttnn::Tensor& copy);
// src [1,1,R,1024] fp32 ROW_MAJOR, kv ‖ score; ratio-2 layers with owns_kv.
void write_compressor_state(const KvWrite&, int layer, const ttnn::Tensor& src);

}  // namespace ttiom::dense
