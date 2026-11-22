// SPDX-License-Identifier: Apache-2.0

#include "cache/expert_table.hpp"

#include <stdexcept>
#include <utility>

namespace ttiom::cache::detail {

namespace {

const char* const matrix_names[3] = {"gate", "up", "down"};

void differs(int layer, int matrix, const std::string& name, const std::string& first) {
    throw std::runtime_error(
        "Expert Cache: layer " + std::to_string(layer) + " " + matrix_names[matrix] + ": " + name +
        " differs in page count or size from " + first);
}

}  // namespace

ExpertTable make_table(const CodedPack& pack) {
    ExpertTable table{
        .path = pack.reader(0).path(), .layers = pack.layers(), .experts = pack.experts(), .kinds = {}, .sources = {}};
    table.sources.reserve(static_cast<std::size_t>(table.layers) * table.experts);
    for (int l = 0; l < table.layers; ++l) {
        std::array<MatrixKind, 3> layer;
        for (int m = 0; m < 3; ++m) {
            const CodedMatrix& first = pack.expert(l, 0).matrices[m];
            layer[m] = {.pages = static_cast<std::uint32_t>(first.pages)};
            for (int e = 0; e < table.experts; ++e) {
                const CodedMatrix& t = pack.expert(l, e).matrices[m];
                if (t.pages != first.pages || t.bytes.size != layer[m].bytes()) {
                    differs(l, m, t.name, first.name);
                }
            }
        }
        table.kinds.push_back(layer);
        for (int e = 0; e < table.experts; ++e) {
            ExpertSource source;
            for (int m = 0; m < 3; ++m) {
                const CodedMatrix& t = pack.expert(l, e).matrices[m];
                source.matrices[m] = {t.name, t.bytes, t.checksum};
            }
            source.region = pack.expert(l, e).bytes;
            table.sources.push_back(std::move(source));
        }
    }
    return table;
}

}  // namespace ttiom::cache::detail
