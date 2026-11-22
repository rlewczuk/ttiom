// SPDX-License-Identifier: Apache-2.0

// The Expert Cache's one internal table (docs/architecture.md § 5.3, From the Coded Pack): the
// cache's checked per-layer view of the Coded Pack. Pipeline and the slot tensor allocation
// read only this.

#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "ttiom/loader/checksum.hpp"
#include "ttiom/loader/coded_pack.hpp"
#include "ttiom/loader/io.hpp"

namespace ttiom::cache::detail {

struct MatrixSource {
    std::string name;
    FileRange bytes;  // in the pack's file 0
    Checksum checksum;
};

struct ExpertSource {
    std::array<MatrixSource, 3> matrices;  // gate, up, down
    FileRange region;                      // gate's start to down's payload end: what a HostCopy holds
};

// One (layer, matrix)'s slot, the same for every expert of the layer: P pages of
// CodedPack::page_bytes, the unit of reads and write calls.
struct MatrixKind {
    std::uint32_t pages;

    std::uint64_t bytes() const { return std::uint64_t{pages} * CodedPack::page_bytes; }
};

struct ExpertTable {
    std::filesystem::path path;
    int layers = 0, experts = 0;
    std::vector<std::array<MatrixKind, 3>> kinds;  // per layer
    std::vector<ExpertSource> sources;             // layer * experts + expert

    const ExpertSource& expert(int layer, int expert) const {
        return sources[static_cast<std::size_t>(layer) * experts + expert];
    }
};

// Throws std::runtime_error when a (layer, matrix)'s experts differ in page count or size.
ExpertTable make_table(const CodedPack&);

}  // namespace ttiom::cache::detail
