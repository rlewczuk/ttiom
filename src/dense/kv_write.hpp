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
    // A prefill chunk's Session at sessions > 1, whose tables are relative to it (docs/architecture.md § 8.2.3's chunk
    // row); -1 for every other step, whose writes are v1's or carry absolute targets.
    int chunk_session = -1;
};

// The Session scalars of a chunk of Session cs (cs = -1: v1's values, as at every other step), added to the
// relative table entries. The layer's ring rows: ring_base, plus chunk_ring_offset() for cs >= 0.
std::int64_t ring_rows_base(const LayerTable&, int layer, int cs);
// Its KV Group's compressed rows (past the rings of a window-only group), plus cs · stride.
std::int64_t compressed_rows_base(const LayerTable&, int layer, int cs);
// The layer's index-key and TILE-copy rows: cs · stride of its group (0 for -1).
std::int64_t session_key_rows(const LayerTable&, int layer, int cs);
// The ratio-2 compressor state's first slot: 2 · cs (0 for -1).
inline int state_slot(int cs) { return cs < 0 ? 0 : 2 * cs; }

// The TILE copy of KV source `source` that the step reads and writes: the whole tensor, or for a chunk the view
// [1, 1, stride + 32, 128] from row cs · stride, so chunk_start_idx = stride and every Session sees v1's widths.
ttnn::Tensor tile_copy(const KvWrite&, int source);

// src [1,1,R,512] kv_dtype ROW_MAJOR into the layer's ring.
void write_window_rows(const KvWrite&, int layer, const ttnn::Tensor& src);
// Same shape, into its KV Group's compressed rows; layers with owns_kv.
void write_compressed_rows(const KvWrite&, int layer, const ttnn::Tensor& src);
// src [1,1,R,128] kv_dtype ROW_MAJOR; layers with owns_kv.
void write_index_key_rows(const KvWrite&, int layer, const ttnn::Tensor& src);
// The same rows into the layer's TILE copy (KvState::index_key_tiles), one write_tile_rows call.
void write_index_key_tile_rows(const KvWrite&, int layer, const ttnn::Tensor& src);
// src [1,1,R,1024] fp32 ROW_MAJOR, kv ‖ score; ratio-2 layers with owns_kv.
void write_compressor_state(const KvWrite&, int layer, const ttnn::Tensor& src);

}  // namespace ttiom::dense
