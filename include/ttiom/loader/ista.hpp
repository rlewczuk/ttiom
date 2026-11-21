// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <vector>

#include "ttiom/loader/gguf.hpp"
#include "ttiom/loader/io.hpp"

namespace ttiom {

enum class Matrix : std::uint8_t { gate, up, down };

// One stacked expert tensor of the ISTA shards: X experts, each an [N, K] slab of
// slice_size bytes, expert e at bytes.offset + e * slice_size.
struct IstaExperts {
    gguf::Type type;                  // IQ2_XXS, IQ2_XS, IQ2_S or IQ3_XXS
    std::array<std::uint64_t, 3> ne;  // GGUF order {K, N, X}
    FileRange bytes;                  // the whole tensor
    std::uint64_t slice_size;
};

// The 4 ISTA IQ2_XS shards (docs/formats.md § Host Variants), checked at open as
// quick check step 4 says, with the dimensions taken from shard 1. File indices
// 0-3 are the shards 00001-00004. Never mapped: the engine's experts come from the
// Host Pack; the shards give the tokenizer's metadata and read() what tests compare.
// Every const member may run concurrently. Move-only; a moved-from IstaGguf may only
// be destroyed or assigned to. A layer, matrix, expert or file index out of range
// throws std::out_of_range.
class IstaGguf {
public:
    static constexpr std::uint32_t shard_count = 4;
    static std::filesystem::path shard_name(std::uint32_t file);  // DeepSeek-…-IQ2_XS-0000<file+1>-of-00004.gguf

    // Throws LoadError (or gguf::Error from a header) naming the file and the reason.
    explicit IstaGguf(const std::filesystem::path& dir);
    IstaGguf(IstaGguf&&) noexcept;
    IstaGguf& operator=(IstaGguf&&) noexcept;
    ~IstaGguf();

    const gguf::Reader& metadata() const;  // shard 1

    const IstaExperts& experts(int layer, Matrix matrix) const;
    FileRange expert_slice(int layer, Matrix matrix, int expert) const;
    const io::DirectReader& reader(std::uint32_t file) const;
    // reader(range.file).read_into(range.offset, range.size, buf).
    std::span<const std::byte> read(const FileRange& range, io::AlignedBuffer& buf) const;

private:
    std::filesystem::path dir_;
    int layers_ = 0;
    int experts_per_tensor_ = 0;
    std::vector<gguf::Reader> headers_;
    std::vector<io::DirectReader> readers_;
    std::vector<IstaExperts> tensors_;  // index 3 * layer + Matrix
};

}  // namespace ttiom
