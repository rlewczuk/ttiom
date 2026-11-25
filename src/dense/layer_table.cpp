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

LayerTable LayerTable::build(const ModelArgs& args, std::int64_t context_length, int chunk_tokens, int sessions) {
    if (sessions < 1 || sessions > kMaxSessions) {
        throw std::invalid_argument(
            "layer table: sessions " + std::to_string(sessions) + " is outside [1, " + std::to_string(kMaxSessions) +
            "]");
    }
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
    t.sessions_ = sessions;
    // A layer's block: N Session rings, then the chunk ring at N > 1; v1's one ring at N = 1.
    const std::int64_t block = sessions == 1 ? t.ring_slots_ : std::int64_t{sessions} * kSessionRing + t.ring_slots_;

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
        info.ring_base = static_cast<std::int64_t>(group.layers.size()) * block;
        group.layers.push_back(layer);
        t.layers_.push_back(info);
    }

    for (KvGroup& g : t.groups_) {
        const std::int64_t rings = static_cast<std::int64_t>(g.layers.size()) * block;
        if (g.ratio > 0) {
            g.stride = (context_length + g.ratio - 1) / g.ratio;
            if (sessions > 1) {
                g.stride = (g.stride + kStrideRows - 1) / kStrideRows * kStrideRows;
            }
            g.compressed_base = rings;
            g.compressed_rows = sessions * g.stride;
        }
        g.rows = rings + g.compressed_rows;
    }
    return t;
}

std::int64_t LayerTable::session_ring_offset(int s) const {
    if (s < 0 || s >= sessions_) {
        throw std::invalid_argument(
            "layer table: session " + std::to_string(s) + " is outside [0, " + std::to_string(sessions_) + ")");
    }
    return sessions_ == 1 ? 0 : std::int64_t{s} * kSessionRing;
}

std::int64_t LayerTable::index_key_rows(int source) const {
    for (const KvGroup& g : groups_) {
        if (g.source >= 0 && g.source == source) {
            return g.compressed_rows;
        }
    }
    throw std::invalid_argument("layer table: layer " + std::to_string(source) + " is not a KV source");
}

SkipLayout skip_layout(const ModelArgs& args) {
    const auto refuse = [](const std::string& what) {
        return std::invalid_argument("prefill.layer_skip needs " + what);
    };
    const auto& ratios = args.compress_ratios;
    const auto first = std::find(ratios.begin(), ratios.begin() + args.n_layers, 1);
    if (first == ratios.begin() + args.n_layers) {
        throw refuse("a layer with compress ratio 1; the model has no layer with compress ratio 1");
    }
    const auto source = static_cast<int>(first - ratios.begin());
    const std::string s = "its source layer " + std::to_string(source) + " (the first with compress ratio 1)";
    if (source >= args.n_layers - 1) {
        throw refuse("layers after " + s + "; there is no layer after it");
    }
    const auto& kv = args.kv_source_layers;
    if (std::find(kv.begin(), kv.end(), source) == kv.end()) {
        throw refuse(s + " to be a KV source; kv_source_layers does not list layer " + std::to_string(source));
    }
    if (args.candidate_source_layer != source) {
        throw refuse(
            s + " to be the candidate source; candidate_source_layer " + std::to_string(args.candidate_source_layer) +
            " differs");
    }
    for (int layer : kv) {
        if (layer > source) {
            throw refuse(
                "no KV source after " + s + "; layer " + std::to_string(layer) +
                " writes compressed KV and index keys");
        }
    }
    for (int layer : args.engram_layer_ids) {
        if (layer > source) {
            throw refuse("no Engram layer after " + s + "; engram layer " + std::to_string(layer) + " lies after it");
        }
    }
    return {.source = source, .tail = (std::int64_t{args.n_layers} - 1 - source) * (args.window_size - 1) + 1};
}

}  // namespace ttiom::dense
