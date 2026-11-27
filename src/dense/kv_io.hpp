// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "dense/kv_state.hpp"
#include "dense/layer_table.hpp"
#include "ttiom/dense/layer_stack.hpp"

// A Session's KV as plain host bytes (006-CACHE/KV-IO § Byte layout): raw device bytes, little-endian, no conversion.
// Every copy is on CQ0 by ttnn::copy_to_host / copy_to_device with BufferRegions of whole ROW_MAJOR pages (a page is
// a row), at Session s's offsets (docs/architecture.md § 8.2.2). Reads end when the bytes are on the host; writes end
// with Finish, so the caller's buffer is not kept. Between steps only; the caller knows the ring reaches R.
namespace ttiom::dense::kv_io {

inline constexpr int kRingPositions = kWindow - 1;  // a row at R reads R − 127 .. R (window_slots)
inline constexpr std::size_t kKvRowBytes = 1'024;   // bf16 [512]
inline constexpr std::size_t kKeyRowBytes = 256;    // bf16 [128], FP4-rounded values
inline constexpr std::size_t kStateBytes = 4'096;   // fp32 [1024], kv ‖ score

struct Source {
    int layer, ratio;  // a KV source: one compressed row and one index key per `ratio` positions
};
std::vector<Source> sources(const LayerTable&);  // in layer order: 2, 8, 14 (ratio 2), 20 (ratio 1)

// The bytes of rows [first, end): Σ over sources of (⌊end / r⌋ − first / r) · (1,024 + 256).
std::size_t rows_bytes(const LayerTable&, std::int64_t first, std::int64_t end);
std::size_t ring_bytes(const LayerTable&);   // every layer × 127 × 1,024
std::size_t state_bytes(const LayerTable&);  // one slot per ratio-2 source
// A point at R: the ring, then iff R is odd every ratio-2 source's state slot 2s.
std::size_t point_bytes(const LayerTable&, std::int64_t R);

// Rows [first, end) of Session s: per source in order, its kv rows [first / r, ⌊end / r⌋), then its index-key rows
// over the same range, one region per tensor. std::invalid_argument for s outside [0, N), first < 0, end < first,
// end past context_length, or a buffer of other than rows_bytes.
void read_rows(const LayerTable&, KvState&, int s, std::int64_t first, std::int64_t end, std::span<std::byte> out);
// The inverse of read_rows; the TILE copy of the keys (KvState::index_key_tiles) is left as it was. Same errors.
void write_rows(
    const LayerTable&, KvState&, int s, std::int64_t first, std::int64_t end, std::span<const std::byte> in);

// Session s's whole TILE region [s · stride, (s + 1) · stride) of every source from its keys (to_layout, typecast):
// exactly the region's rows, never the next Session's. Enqueued, not waited for; allocates a transient TILE bf16 copy
// of the largest region (context_length × 256 B).
void retile_region(const LayerTable&, KvState&, int s);

// Positions R − 127 .. R − 1 of every layer 0 .. 39, oldest first, from slot q mod S of the ring; zeros for positions
// < 0. At most 2 regions a layer (split at the wrap). std::invalid_argument for s outside [0, N), R outside
// [0, context_length] or a buffer of other than ring_bytes.
void read_ring(
    const LayerTable&, KvState&, int s, std::int64_t R, std::span<std::byte> out, KvRingSel ring = KvRingSel::own);
// Into Session s's own ring at q mod S; positions < 0 are skipped. Same errors.
void write_ring(const LayerTable&, KvState&, int s, std::int64_t R, std::span<const std::byte> in);

// Slot 2s of every ratio-2 source, in order.
void read_state_slot(const LayerTable&, KvState&, int s, std::span<std::byte> out);
void write_state_slot(const LayerTable&, KvState&, int s, std::span<const std::byte> in);

// read_ring, then iff R is odd read_state_slot; write_point the inverse (into the own ring).
void read_point(
    const LayerTable&, KvState&, int s, std::int64_t R, std::span<std::byte> out, KvRingSel ring = KvRingSel::own);
void write_point(const LayerTable&, KvState&, int s, std::int64_t R, std::span<const std::byte> in);

}  // namespace ttiom::dense::kv_io
