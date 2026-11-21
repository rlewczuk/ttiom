// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "ttiom/loader/checksum.hpp"
#include "ttiom/loader/device_pack.hpp"
#include "ttiom/loader/gguf.hpp"
#include "ttiom/loader/io.hpp"

namespace ttiom {

// docs/formats.md § Host Pack, Records: bytes(T), rec(L) and off(L, E) from the layer types alone.
struct HostLayout {
    int experts = 0;
    std::vector<std::array<std::uint64_t, 3>> matrix_bytes;  // per layer: gate, up, down
    std::vector<std::uint64_t> rec;                          // per layer
    std::vector<std::uint64_t> layer_start;                  // per layer: off(L, 0), absolute
    std::uint64_t file_bytes = 0;                            // D + experts · Σ pad(rec)
    // Absolute; std::out_of_range outside the grid.
    std::uint64_t off(int layer, int expert) const;
};

// Throws std::invalid_argument naming the layer on a type outside IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, or gate and up of
// different types.
HostLayout host_layout(
    std::span<const std::array<gguf::Type, 3>> layer_types,
    int experts,
    std::uint32_t hidden,
    std::uint32_t intermediate);

// The Host Pack, host-pack.gguf (docs/formats.md § Host Pack): one IQ2_XS record per Routed Expert, its gate, up and
// down slices of the ISTA shards back to back. Move-only; immutable and thread-safe after open. References it hands
// out survive a move.
class HostPack {
public:
    static constexpr std::uint64_t data_offset = std::uint64_t{16} * 1024 * 1024;  // D

    // Quick check step 3 for the Host Pack (docs/formats.md § Quick check) but its manifest parts: header, version,
    // alignment, D, the same-model check's Device Pack half, the record count, the arrays' lengths, block_count,
    // layer.types, then the records' names, offsets and shapes. Reads no record. Throws LoadError naming the path and
    // the key or record, with found and expected values.
    static HostPack open(
        const std::filesystem::path& path,
        const DevicePack& device_pack,
        std::uint32_t hidden,
        std::uint32_t intermediate);

    HostPack(HostPack&&) noexcept;
    HostPack& operator=(HostPack&&) noexcept;
    ~HostPack();

    const gguf::Reader& metadata() const;
    int layers() const;                                      // ttiom-host.expert.layers
    int experts() const;                                     // ttiom-host.expert.count
    std::uint32_t block_count() const;                       // ttiom-host.block_count
    std::uint32_t expert_used_count() const;                 // ttiom-host.expert_used_count
    std::span<const float> swiglu_clamp_exp() const;         // layers() entries
    std::array<gguf::Type, 3> layer_types(int layer) const;  // gate, up, down
    const HostLayout& layout() const;
    std::uint64_t rec(int layer) const;
    std::uint64_t off(int layer, int expert) const;
    // The record's rec(L) bytes, {0, off, rec}; std::out_of_range outside the grid.
    FileRange record(int layer, int expert) const;
    const std::string& name(int layer, int expert) const;  // blk.L.ffn_exps.E
    const Checksum& checksum(int layer, int expert) const;
    std::span<const std::string> source_files() const;         // the 4 shard names
    std::span<const Checksum> source_checksums() const;        // the fingerprint
    const io::DirectReader& reader(std::uint32_t file) const;  // file 0 only, else std::out_of_range
    // The range's bytes as stored, inside buf; they start 4096-aligned for a record.
    std::span<const std::byte> read(const FileRange& range, io::AlignedBuffer& buf) const;
    // The record's rec(L) bytes, read from the file, against its checksum.
    bool verify(int layer, int expert) const;

private:
    struct State;
    explicit HostPack(std::unique_ptr<State> state);
    std::unique_ptr<State> state_;
};

}  // namespace ttiom
