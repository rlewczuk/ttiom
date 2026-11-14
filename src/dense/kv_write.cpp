// SPDX-License-Identifier: Apache-2.0

#include "dense/kv_write.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>

#include "dense/hc.hpp"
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

std::uint32_t u32(std::int64_t v) { return static_cast<std::uint32_t>(v); }

}  // namespace

std::int64_t ring_rows_base(const LayerTable& table, int layer, int cs) {
    return table[layer].ring_base + (cs < 0 ? 0 : table.chunk_ring_offset());
}

std::int64_t compressed_rows_base(const LayerTable& table, int layer, int cs) {
    const KvGroup& g = table.groups()[table[layer].kv_group];
    return (g.compressed_base < 0 ? g.rows : g.compressed_base) + session_key_rows(table, layer, cs);
}

std::int64_t session_key_rows(const LayerTable& table, int layer, int cs) {
    return cs < 0 ? 0 : cs * table.groups()[table[layer].kv_group].stride;
}

ttnn::Tensor tile_copy(const KvWrite& kv, int source) {
    const ttnn::Tensor& t = kv.state.index_key_tiles.at(source);
    if (kv.chunk_session < 0) {
        return t;
    }
    const std::int64_t stride = kv.layers.groups()[kv.layers[source].kv_group].stride;
    // A tile row of 128 bfp8_b values is 4 pages, and stride a multiple of 64: the first page sits in bank 0.
    return hc::page_view(
        t,
        ttnn::Shape({1, 1, u32(stride + 32), t.logical_shape()[-1]}),
        static_cast<std::uint64_t>(session_key_rows(kv.layers, source, kv.chunk_session) / 8));
}

void write_window_rows(const KvWrite& kv, int layer, const ttnn::Tensor& src) {
    const LayerInfo& info = kv.layers[layer];
    ops::write_rows(
        src,
        kv.tables.window_rows(),
        kv.state.kv_group.at(info.kv_group),
        u32(ring_rows_base(kv.layers, layer, kv.chunk_session)));
}

void write_compressed_rows(const KvWrite& kv, int layer, const ttnn::Tensor& src) {
    const LayerInfo& info = owner(kv, layer, "write_compressed_rows");
    ops::write_rows(
        src,
        compressed_targets(kv, info),
        kv.state.kv_group.at(info.kv_group),
        u32(compressed_rows_base(kv.layers, layer, kv.chunk_session)));
}

void write_index_key_rows(const KvWrite& kv, int layer, const ttnn::Tensor& src) {
    const LayerInfo& info = owner(kv, layer, "write_index_key_rows");
    ops::write_rows(
        src,
        compressed_targets(kv, info),
        kv.state.index_keys.at(layer),
        u32(session_key_rows(kv.layers, layer, kv.chunk_session)));
}

void write_index_key_tile_rows(const KvWrite& kv, int layer, const ttnn::Tensor& src) {
    const LayerInfo& info = owner(kv, layer, "write_index_key_tile_rows");
    ops::write_tile_rows(src, compressed_targets(kv, info), tile_copy(kv, layer));
}

void write_compressor_state(const KvWrite& kv, int layer, const ttnn::Tensor& src) {
    const LayerInfo& info = owner(kv, layer, "write_compressor_state");
    if (info.compress_ratio != 2) {
        throw std::invalid_argument(
            "write_compressor_state: layer " + std::to_string(layer) + " has no ratio-2 compressor");
    }
    ops::write_rows(
        src, kv.tables.state_rows2(), kv.state.compressor_state.at(layer), u32(state_slot(kv.chunk_session)));
}

}  // namespace ttiom::dense
