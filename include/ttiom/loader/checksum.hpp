// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>

#include "ttiom/loader/io.hpp"

namespace ttiom {

// Pieced XXH3-128 (docs/formats.md § Checksum): XXH3-128, seed 0, of each
// 256 MiB piece; more than one piece is the XXH3-128 of their canonical digests.
struct Checksum {
    std::uint64_t lo = 0, hi = 0;  // the fields of XXH128_hash_t; GGUF arrays store lo, hi
    // The canonical digest as 32 lowercase hex digits: hi, then lo.
    std::string hex() const;
    // Exactly 32 hex digits, either case; anything else throws std::invalid_argument.
    static Checksum from_hex(std::string_view hex);
    bool operator==(const Checksum&) const = default;
};

inline constexpr std::uint64_t checksum_piece_bytes = 1ull << 28;

// Plain XXH3-128 of the bytes: one piece, whatever their length.
Checksum xxh3_128(std::span<const std::byte> bytes);
// One digest: itself; two or more: the XXH3-128 of their canonical digests;
// none: std::invalid_argument.
Checksum combine_pieces(std::span<const Checksum> pieces);
// The pieced checksum of bytes in memory.
Checksum checksum(std::span<const std::byte> bytes);
// The pieced checksum of bytes that arrive in parts: digest() after any split of the
// bytes into update() calls equals checksum() of them all.
class ChecksumStream {
public:
    ChecksumStream();
    ~ChecksumStream();
    ChecksumStream(ChecksumStream&&) noexcept;
    ChecksumStream& operator=(ChecksumStream&&) noexcept;
    void update(std::span<const std::byte> bytes);
    // Of the bytes so far; update() may go on after it.
    Checksum digest() const;

private:
    struct State;
    std::unique_ptr<State> state_;
};

// The pieced checksum of [offset, offset + size) of the reader's file, read at
// most 16 MiB at a time into buf. Errors as io::DirectReader::read_into.
Checksum checksum(const io::DirectReader& reader, std::uint64_t offset, std::uint64_t size, io::AlignedBuffer& buf);

}  // namespace ttiom
