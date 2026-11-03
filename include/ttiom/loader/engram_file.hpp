// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

#include "ttiom/loader/gguf.hpp"
#include "ttiom/loader/io.hpp"

namespace ttiom {

// docs/formats.md § Engram File: the data offset D and the row layout.
inline constexpr std::uint64_t engram_data_offset = 65536;
inline constexpr std::size_t engram_row_bytes = 264, engram_rows_per_block = 15, engram_block_bytes = 4096;

// engram.gguf: its Engram rows, read one 4 KiB block per row, and the hash
// tables, loaded at open. A layer argument is a model layer id, one of layers();
// a layer not in layers() or a row >= rows(layer) throws std::out_of_range.
// Immutable after open; every const member may run concurrently. Move-only.
class EngramFile {
public:
    // The Engram File's part of docs/formats.md § Quick check step 3; throws
    // LoadError (gguf::Error included) naming the file and the failed check.
    static EngramFile open(const std::filesystem::path& path);

    EngramFile(EngramFile&&) noexcept = default;
    EngramFile& operator=(EngramFile&&) noexcept = default;
    EngramFile(const EngramFile&) = delete;
    EngramFile& operator=(const EngramFile&) = delete;
    ~EngramFile() = default;

    const gguf::Reader& metadata() const { return metadata_; }
    const std::filesystem::path& path() const { return metadata_.path(); }
    std::span<const int> layers() const { return layer_ids_; }  // {1, 14}
    std::uint64_t rows(int layer) const;
    std::uint64_t row_offset(int layer, std::uint64_t row) const;  // absolute file offset
    // One read of the row's 4 KiB block into a thread_local buffer, then its 264 B to dst.
    void read_row(int layer, std::uint64_t row, std::span<std::byte, engram_row_bytes> dst) const;

    std::span<const std::int32_t> token_map() const { return token_map_; }
    std::int64_t pad_id() const { return pad_id_; }  // token_map()[pad_token_id], the compressed id
    std::span<const std::int64_t> primes(int layer) const;
    std::span<const std::int64_t> offsets(int layer) const;
    std::span<const std::int64_t> multipliers(int layer) const;

private:
    static constexpr std::size_t n_tables = 2, n_columns = 24, n_multipliers = 4;

    struct Table {
        std::uint64_t rows;
        std::uint64_t offset;  // absolute: D + the tensor's offset
        std::array<std::int64_t, n_columns> primes, offsets;
        std::array<std::int64_t, n_multipliers> multipliers;
    };

    EngramFile(gguf::Reader metadata, io::DirectReader reader);
    const Table& table(int layer) const;
    const Table& table(int layer, std::uint64_t row) const;  // also checks row < rows

    gguf::Reader metadata_;
    io::DirectReader reader_;
    std::array<int, n_tables> layer_ids_{};
    std::array<Table, n_tables> tables_{};
    std::vector<std::int32_t> token_map_;
    std::int64_t pad_id_ = 0;
};

}  // namespace ttiom
