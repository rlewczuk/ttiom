// SPDX-License-Identifier: Apache-2.0

#include "dense/kv_write.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>

#include "ttiom/ops/row_write.hpp"
#include "ttiom/ops/tile_row_write.hpp"

namespace ttiom::dense {

namespace {

const LayerInfo& owner(const KvWrite& kv, int layer, const char* what) {
    const LayerInfo& info = kv.layers[layer];
    if (!info.owns_kv) {
        throw std::invalid_argument(std::string(what) + ": layer " + std::to_string(layer) + " owns no KV");
    }
    return info;
}

const ttnn::Tensor& compressed_targets(const KvWrite& kv, const LayerInfo& info) {
    return info.compress_ratio == 2 ? kv.tables.compressed_rows2() : kv.tables.compressed_rows1();
}

}  // namespace

void write_window_rows(const KvWrite& kv, int layer, const ttnn::Tensor& src) {
    const LayerInfo& info = kv.layers[layer];
    ops::write_rows(
        src, kv.tables.window_rows(), kv.state.kv_group.at(info.kv_group), static_cast<std::uint32_t>(info.ring_base));
}

void write_compressed_rows(const KvWrite& kv, int layer, const ttnn::Tensor& src) {
    const LayerInfo& info = owner(kv, layer, "write_compressed_rows");
    const KvGroup& group = kv.layers.groups()[info.kv_group];
    ops::write_rows(
        src,
        compressed_targets(kv, info),
        kv.state.kv_group.at(info.kv_group),
        static_cast<std::uint32_t>(group.compressed_base));
}

void write_index_key_rows(const KvWrite& kv, int layer, const ttnn::Tensor& src) {
    const LayerInfo& info = owner(kv, layer, "write_index_key_rows");
    ops::write_rows(src, compressed_targets(kv, info), kv.state.index_keys.at(layer), 0);
}

void write_index_key_tile_rows(const KvWrite& kv, int layer, const ttnn::Tensor& src) {
    const LayerInfo& info = owner(kv, layer, "write_index_key_tile_rows");
    ops::write_tile_rows(src, compressed_targets(kv, info), kv.state.index_key_tiles.at(layer));
}

void write_compressor_state(const KvWrite& kv, int layer, const ttnn::Tensor& src) {
    const LayerInfo& info = owner(kv, layer, "write_compressor_state");
    if (info.compress_ratio != 2) {
        throw std::invalid_argument(
            "write_compressor_state: layer " + std::to_string(layer) + " has no ratio-2 compressor");
    }
    ops::write_rows(src, kv.tables.state_rows2(), kv.state.compressor_state.at(layer), 0);
}

}  // namespace ttiom::dense
