// SPDX-License-Identifier: Apache-2.0

// The Expert Cache's one internal table (docs/architecture.md § 5.3, From the Coded Pack):
// what the cache needs of either pack. Pipeline, the I/O lanes, the slot tensor allocation and
// the default ExpertReader read only this, so none of them branches on the form.

#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include <ttnn/tensor/types.hpp>

#include "ttiom/cache/expert_cache.hpp"
#include "ttiom/loader/checksum.hpp"
#include "ttiom/loader/coded_pack.hpp"
#include "ttiom/loader/device_pack.hpp"
#include "ttiom/loader/io.hpp"

namespace ttiom::cache::detail {

struct MatrixSource {
    std::string name;
    FileRange bytes;  // in the pack's file 0
    Checksum checksum;
};

struct ExpertSource {
    std::array<MatrixSource, 3> matrices;  // gate, up, down
};

// One (layer, matrix)'s slot, the same for every expert of the layer.
struct MatrixKind {
    std::uint32_t page_bytes;  // the unit of reads and write calls: a tile, or a Coded Form page
    std::uint64_t bytes;       // one slot's
    tt::tt_metal::DataType dtype;
    ttnn::Layout layout;
    std::array<std::uint32_t, 2> dims;   // the slot tensor's last two: [R, C] padded, or [P, 272]
    std::optional<TensixFormat> format;  // Native Form only
};

struct ExpertTable {
    ExpertForm form;
    std::string pack_name;  // "Device Pack" or "Coded Pack", for messages
    std::filesystem::path path;
    int layers = 0, experts = 0;
    std::vector<std::array<MatrixKind, 3>> kinds;  // per layer
    std::vector<ExpertSource> sources;             // layer * experts + expert

    const ExpertSource& expert(int layer, int expert) const {
        return sources[static_cast<std::size_t>(layer) * experts + expert];
    }
};

// Throw std::runtime_error when a (layer, matrix) mixes formats, shapes or sizes.
ExpertTable make_table(const DevicePack&);
ExpertTable make_table(const CodedPack&);

}  // namespace ttiom::cache::detail
