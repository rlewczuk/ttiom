// SPDX-License-Identifier: Apache-2.0

#include "dense/layer_table.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace ttiom::dense {

namespace {

// The latest entry of `sources` at or before `layer`, or -1.
int latest(const std::vector<int>& sources, int layer) {
    int found = -1;
    for (int s : sources) {
        if (s <= layer) {
            found = std::max(found, s);
        }
    }
    return found;
}

std::invalid_argument error(int layer, const std::string& what) {
    return std::invalid_argument("layer table: layer " + std::to_string(layer) + " " + what);
}

}  // namespace

LayerTable LayerTable::build(const ModelArgs& args, std::int64_t context_length, int chunk_tokens) {
    if (context_length < 1 || chunk_tokens < 1) {
        throw std::invalid_argument("layer table: context_length and chunk_tokens must be positive");
    }
    if (args.window_size != kWindow) {
        throw std::invalid_argument(
            "layer table: window_size " + std::to_string(args.window_size) + ", not " + std::to_string(kWindow));
    }
    LayerTable t;
    t.args_ = args;
    t.context_length_ = context_length;
    // A step writes all its rows into the ring before attention: S >= rows + kWindow - 1.
    t.ring_slots_ = kWindow + std::max(32, chunk_tokens);

    const auto& ratios = args.compress_ratios;
    if (std::find(ratios.begin(), ratios.end(), 0) != ratios.end()) {
        t.groups_.push_back(
            {.source = -1, .ratio = 0, .layers = {}, .compressed_base = -1, .compressed_rows = 0, .rows = 0});
    }
    std::vector<int> sources = args.kv_source_layers;
    std::sort(sources.begin(), sources.end());
    for (int source : sources) {
        if (source < 0 || source >= args.n_layers || ratios[source] == 0) {
            throw error(source, "is a KV source without a compressed KV");
        }
        t.groups_.push_back(
            {.source = source,
             .ratio = ratios[source],
             .layers = {},
             .compressed_base = 0,
             .compressed_rows = 0,
             .rows = 0});
    }

    for (int layer = 0; layer < args.n_layers; ++layer) {
        const int ratio = ratios[layer];
        if (ratio < 0 || ratio > 2) {
            throw error(layer, "has compress ratio " + std::to_string(ratio));
        }
        LayerInfo info{
            .compress_ratio = ratio,
            .kv_group = 0,
            .ring_base = 0,
            .kv_source = -1,
            .owns_kv = false,
            .index_source = -1,
            .computes_topk = false,
            .candidates = Candidates::none,
        };
        if (ratio > 0) {
            info.kv_source = latest(sources, layer);
            if (info.kv_source < 0) {
                throw error(layer, "compresses but has no KV source");
            }
            if (ratios[info.kv_source] != ratio) {
                throw error(layer, "has a compress ratio other than its KV source's");
            }
            info.owns_kv = info.kv_source == layer;
            info.index_source = latest(args.index_source_layers, layer);
            info.computes_topk = info.index_source == layer;
            if (layer == args.candidate_source_layer) {
                info.candidates = Candidates::computes;
            } else if (info.computes_topk && 0 <= args.candidate_source_layer && args.candidate_source_layer < layer) {
                info.candidates = Candidates::applies;  // model.py 503
            }
            const auto it = std::find_if(
                t.groups_.begin(), t.groups_.end(), [&](const KvGroup& g) { return g.source == info.kv_source; });
            info.kv_group = static_cast<int>(it - t.groups_.begin());
        }
        KvGroup& group = t.groups_[info.kv_group];
        info.ring_base = static_cast<std::int64_t>(group.layers.size()) * t.ring_slots_;
        group.layers.push_back(layer);
        t.layers_.push_back(info);
    }

    for (KvGroup& g : t.groups_) {
        const std::int64_t rings = static_cast<std::int64_t>(g.layers.size()) * t.ring_slots_;
        if (g.ratio > 0) {
            g.compressed_base = rings;
            g.compressed_rows = (context_length + g.ratio - 1) / g.ratio;
        }
        g.rows = rings + g.compressed_rows;
    }
    return t;
}

}  // namespace ttiom::dense
