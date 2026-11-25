// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "dense/model_args.hpp"
#include "ttiom/dense/step.hpp"

namespace ttiom::dense {

// Window list entries per row: sparse_sdpa's list width and model.py's window_size, the only one supported.
inline constexpr int kWindow = 128;

// At several Sessions (docs/architecture.md § 8.2.2): each Session's window ring, and the row multiple of a
// Session's compressed region (a DRAM page of bank 0 in the TILE copy).
inline constexpr int kSessionRing = kWindow + 32;  // 160
inline constexpr int kStrideRows = 64;

enum class Candidates : std::uint8_t { none, computes, applies };

// One layer's place in the shared attention state (docs/architecture.md § 3.3). -1 = none.
struct LayerInfo {
    int compress_ratio, kv_group;
    std::int64_t ring_base;  // the first row of the layer's ring in its group's tensor
    int kv_source;           // the latest KV source at or before the layer
    bool owns_kv;            // the layer is a KV source: it writes compressed KV and index keys
    int index_source;        // the latest index source at or before the layer
    bool computes_topk;      // the layer is an index source
    Candidates candidates;
};

// The window rings and compressed rows that share one KV tensor [1, 1, rows, head_dim]: the rings first,
// one block per layer, then the compressed rows, one region of `stride` rows per Session (§ 8.2.2).
struct KvGroup {
    int source;  // -1 for the window-only group
    int ratio;
    std::vector<int> layers;
    std::int64_t compressed_base, compressed_rows, rows;  // compressed_base -1 for the window-only group
    std::int64_t stride = 0;  // one Session's compressed rows: ceil(C / ratio), rounded up to 64 at N > 1; 0 for none
};

class LayerTable {
public:
    // Throws std::invalid_argument for a window_size other than kWindow, a compress ratio other than 0, 1
    // or 2, a compressed layer with no KV source before it, one whose ratio differs from its source's, or
    // sessions outside [1, kMaxSessions]. N = sessions; N = 1 is v1's layout.
    static LayerTable build(const ModelArgs&, std::int64_t context_length, int chunk_tokens, int sessions = 1);

    const LayerInfo& operator[](int layer) const { return layers_.at(layer); }
    std::span<const KvGroup> groups() const { return groups_; }
    int ring_slots() const { return ring_slots_; }  // S = kWindow + max(32, chunk_tokens)
    int sessions() const { return sessions_; }      // N
    // Session s's ring: S at N = 1 (v1's ring), kSessionRing at N > 1.
    int session_ring_slots() const { return sessions_ == 1 ? ring_slots_ : kSessionRing; }
    // From the layer's ring_base: s · 160 at N > 1, 0 at N = 1. Throws std::invalid_argument for s outside [0, N).
    std::int64_t session_ring_offset(int s) const;
    // From the layer's ring_base: N · 160 at N > 1; 0 at N = 1, where a chunk runs on Session 0's ring.
    std::int64_t chunk_ring_offset() const { return sessions_ == 1 ? 0 : std::int64_t{sessions_} * kSessionRing; }
    // A KV source's index keys: its group's compressed_rows. Throws std::invalid_argument for another layer.
    std::int64_t index_key_rows(int source) const;
    // A KV source's TILE copy: index_key_rows + the 32 zero rows at the end.
    std::int64_t tile_copy_rows(int source) const { return index_key_rows(source) + 32; }
    int state_slots() const { return 2 * sessions_; }  // Session s owns ratio-2 compressor slots 2s and 2s + 1
    int num_layers() const { return static_cast<int>(layers_.size()); }
    const ModelArgs& args() const { return args_; }
    std::int64_t context_length() const { return context_length_; }

private:
    ModelArgs args_;
    std::int64_t context_length_ = 0;
    int ring_slots_ = 0;
    int sessions_ = 1;
    std::vector<LayerInfo> layers_;
    std::vector<KvGroup> groups_;
};

// The prefill layer-skip's layout (LAYER-SKIP-CHECK findings § 10 rule 1): S, the first layer with compress
// ratio 1, and T, the prompt rows before a prompt's end that must run every layer. A row before P − T needs from
// the layers after S nothing, and from S only its attention part (docs/architecture.md § 3.1).
struct SkipLayout {
    int source;         // S
    std::int64_t tail;  // T = (n_layers − 1 − S)(window_size − 1) + 1
};

// Throws std::invalid_argument, its message starting "prefill.layer_skip needs ", unless S exists, lies
// before the last layer, is a KV source and the candidate source, no later layer is a KV source (only KV sources
// write compressed KV and index keys), and no Engram layer lies after S.
SkipLayout skip_layout(const ModelArgs&);

}  // namespace ttiom::dense
