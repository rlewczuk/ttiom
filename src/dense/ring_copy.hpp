// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <vector>

#include "dense/kv_state.hpp"
#include "dense/layer_table.hpp"

namespace ttiom::dense {

// The row tables of a prefill chunk's ring copies at several Sessions (docs/architecture.md § 8.2.1, "Ring size per
// Session"), for a chunk of `rows` rows from position p on a chunk ring of S slots; e = p + rows:
// in160[q mod 160] = q mod S for q in [p - min(127, p), p); out_rows[q mod S] = q mod 160 and back160[q mod 160] =
// q mod 160 for q in [max(0, e - 128), e); every other entry skip_row.
struct RingCopyTables {
    std::vector<std::uint32_t> in160, out_rows, back160;  // [160], [S], [160]
};

// Throws std::invalid_argument for p < 0, rows < 0 or S < 160.
RingCopyTables ring_copy_tables(std::int64_t p, std::int64_t rows, int S);

// KvState's in160, out_rows and back160 from `t`: three non-blocking writes on CQ0, so `t` must live until a later
// blocking call. std::invalid_argument when a table's size differs.
void write_ring_copy_tables(KvState&, const RingCopyTables& t);

// Every layer's window KV of Session s, through ring_scratch: from its ring of 160 into the chunk ring by in160
// (copy_into), and back by out_rows and back160 (copy_out). Two write_rows a layer on CQ0, all layers; nothing is
// allocated.
void copy_into_chunk_ring(const LayerTable&, KvState&, int s);
void copy_out_of_chunk_ring(const LayerTable&, KvState&, int s);

}  // namespace ttiom::dense
