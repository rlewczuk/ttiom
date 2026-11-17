// SPDX-License-Identifier: Apache-2.0

#include "cache/expert_table.hpp"

#include <stdexcept>
#include <utility>

#include <tt-metalium/tensor/tensor_types.hpp>

namespace ttiom::cache::detail {

namespace {

const char* const matrix_names[3] = {"gate", "up", "down"};

std::uint64_t matrix_bytes(const PackTensor& t) {
    const auto& p = t.padded_shape;
    return std::uint64_t{p[0]} * (p[1] / 32) * (p[2] / 32) * tile_bytes(t.format);
}

void differs(int layer, int matrix, const std::string& name, const std::string& first) {
    throw std::runtime_error(
        "Expert Cache: layer " + std::to_string(layer) + " " + matrix_names[matrix] + ": " + name +
        " differs in format, padded shape or size from " + first);
}

// The table's layers, experts and sources from the pack's expert records.
template <class Pack>
ExpertTable sources(const Pack& pack, ExpertForm form, std::string pack_name) {
    ExpertTable table{
        .form = form,
        .pack_name = std::move(pack_name),
        .path = pack.reader(0).path(),
        .layers = pack.layers(),
        .experts = pack.experts(),
        .kinds = {},
        .sources = {}};
    table.sources.reserve(static_cast<std::size_t>(table.layers) * table.experts);
    for (int l = 0; l < table.layers; ++l) {
        for (int e = 0; e < table.experts; ++e) {
            ExpertSource source;
            for (int m = 0; m < 3; ++m) {
                const auto& t = pack.expert(l, e).matrices[m];
                source.matrices[m] = {t.name, t.bytes, t.checksum};
            }
            table.sources.push_back(std::move(source));
        }
    }
    return table;
}

}  // namespace

ExpertTable make_table(const DevicePack& pack) {
    ExpertTable table = sources(pack, ExpertForm::native, "Device Pack");
    for (int l = 0; l < pack.layers(); ++l) {
        std::array<MatrixKind, 3> layer;
        for (int m = 0; m < 3; ++m) {
            const PackTensor& first = pack.expert(l, 0).matrices[m];
            layer[m] = {
                .page_bytes = tile_bytes(first.format),
                .bytes = matrix_bytes(first),
                .dtype = to_data_type(first.format),
                .layout = ttnn::Layout::TILE,
                .dims = {first.padded_shape[1], first.padded_shape[2]},
                .format = first.format};
            for (int e = 0; e < pack.experts(); ++e) {
                const PackTensor& t = pack.expert(l, e).matrices[m];
                if (t.format != first.format || t.padded_shape != first.padded_shape ||
                    t.bytes.size != layer[m].bytes) {
                    differs(l, m, t.name, first.name);
                }
            }
        }
        table.kinds.push_back(layer);
    }
    return table;
}

ExpertTable make_table(const CodedPack& pack) {
    ExpertTable table = sources(pack, ExpertForm::coded, "Coded Pack");
    constexpr std::uint32_t words = CodedPack::page_bytes / 4;  // 272 u32 per ROW_MAJOR page
    for (int l = 0; l < pack.layers(); ++l) {
        std::array<MatrixKind, 3> layer;
        for (int m = 0; m < 3; ++m) {
            const CodedMatrix& first = pack.expert(l, 0).matrices[m];
            layer[m] = {
                .page_bytes = CodedPack::page_bytes,
                .bytes = first.pages * CodedPack::page_bytes,
                .dtype = tt::tt_metal::DataType::UINT32,
                .layout = ttnn::Layout::ROW_MAJOR,
                .dims = {static_cast<std::uint32_t>(first.pages), words}};
            for (int e = 0; e < pack.experts(); ++e) {
                const CodedMatrix& t = pack.expert(l, e).matrices[m];
                if (t.pages != first.pages || t.bytes.size != layer[m].bytes) {
                    differs(l, m, t.name, first.name);
                }
            }
        }
        table.kinds.push_back(layer);
    }
    return table;
}

}  // namespace ttiom::cache::detail
