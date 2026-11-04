// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "dense/model_args.hpp"

namespace ttiom::dense {

// Window list entries per row: sparse_sdpa's list width and model.py's window_size, the only one supported.
inline constexpr int kWindow = 128;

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
// one per layer, then the compressed rows.
struct KvGroup {
    int source;  // -1 for the window-only group
    int ratio;
    std::vector<int> layers;
    std::int64_t compressed_base, compressed_rows, rows;  // compressed_base -1 for the window-only group
};

class LayerTable {
public:
    // Throws std::invalid_argument for a window_size other than kWindow, a compress ratio other than 0, 1
    // or 2, a compressed layer with no KV source before it, or one whose ratio differs from its source's.
    static LayerTable build(const ModelArgs&, std::int64_t context_length, int chunk_tokens);

    const LayerInfo& operator[](int layer) const { return layers_.at(layer); }
    std::span<const KvGroup> groups() const { return groups_; }
    int ring_slots() const { return ring_slots_; }  // S = kWindow + max(32, chunk_tokens)
    int num_layers() const { return static_cast<int>(layers_.size()); }
    const ModelArgs& args() const { return args_; }
    std::int64_t context_length() const { return context_length_; }

private:
    ModelArgs args_;
    std::int64_t context_length_ = 0;
    int ring_slots_ = 0;
    std::vector<LayerInfo> layers_;
    std::vector<KvGroup> groups_;
};

}  // namespace ttiom::dense
