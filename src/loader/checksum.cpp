// SPDX-License-Identifier: Apache-2.0

#include "ttiom/loader/checksum.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <vector>

// The only translation unit that compiles xxHash (third_party/xxhash, v0.8.3).
#define XXH_INLINE_ALL
#include <xxhash.h>

namespace ttiom {
namespace {

// The streamed checksum reads this much at a time.
constexpr std::uint64_t chunk_bytes = 1ull << 24;

Checksum from_hash(XXH128_hash_t h) { return {.lo = h.low64, .hi = h.high64}; }

}  // namespace

std::string Checksum::hex() const {
    std::array<char, 33> s{};
    std::snprintf(
        s.data(), s.size(), "%016llx%016llx", static_cast<unsigned long long>(hi), static_cast<unsigned long long>(lo));
    return {s.data(), 32};
}

Checksum Checksum::from_hex(std::string_view hex) {
    if (hex.size() != 32) {
        throw std::invalid_argument(
            "checksum: expected 32 hex digits, got " + std::to_string(hex.size()) + " characters");
    }
    // from_chars on an unsigned type takes no sign and no 0x; it must consume all 16 digits.
    const auto half = [hex](std::size_t pos) {
        std::uint64_t value = 0;
        const char* first = hex.data() + pos;
        const auto [end, ec] = std::from_chars(first, first + 16, value, 16);
        if (ec != std::errc{} || end != first + 16) {
            throw std::invalid_argument("checksum: not 32 hex digits: " + std::string(hex));
        }
        return value;
    };
    return {.lo = half(16), .hi = half(0)};
}

Checksum xxh3_128(std::span<const std::byte> bytes) { return from_hash(XXH3_128bits(bytes.data(), bytes.size())); }

Checksum combine_pieces(std::span<const Checksum> pieces) {
    if (pieces.empty()) {
        throw std::invalid_argument("checksum: combine_pieces needs at least one digest");
    }
    if (pieces.size() == 1) {
        return pieces.front();
    }
    std::vector<XXH128_canonical_t> canonical(pieces.size());
    for (std::size_t i = 0; i < pieces.size(); ++i) {
        XXH128_canonicalFromHash(&canonical[i], {.low64 = pieces[i].lo, .high64 = pieces[i].hi});
    }
    return from_hash(XXH3_128bits(canonical.data(), canonical.size() * sizeof(XXH128_canonical_t)));
}

Checksum checksum(std::span<const std::byte> bytes) {
    if (bytes.size() <= checksum_piece_bytes) {
        return xxh3_128(bytes);
    }
    std::vector<Checksum> pieces;
    for (std::size_t at = 0; at < bytes.size(); at += checksum_piece_bytes) {
        pieces.push_back(xxh3_128(bytes.subspan(at, std::min<std::size_t>(checksum_piece_bytes, bytes.size() - at))));
    }
    return combine_pieces(pieces);
}

struct ChecksumStream::State {
    XXH3_state_t xxh;
    std::uint64_t open = 0;  // bytes in the piece being hashed
    std::vector<Checksum> pieces;
};

ChecksumStream::ChecksumStream() : state_(std::make_unique<State>()) { XXH3_128bits_reset(&state_->xxh); }
ChecksumStream::~ChecksumStream() = default;
ChecksumStream::ChecksumStream(ChecksumStream&&) noexcept = default;
ChecksumStream& ChecksumStream::operator=(ChecksumStream&&) noexcept = default;

void ChecksumStream::update(std::span<const std::byte> bytes) {
    State& s = *state_;
    while (!bytes.empty()) {
        const auto n = static_cast<std::size_t>(std::min<std::uint64_t>(bytes.size(), checksum_piece_bytes - s.open));
        XXH3_128bits_update(&s.xxh, bytes.data(), n);
        s.open += n;
        bytes = bytes.subspan(n);
        if (s.open == checksum_piece_bytes) {
            s.pieces.push_back(from_hash(XXH3_128bits_digest(&s.xxh)));
            XXH3_128bits_reset(&s.xxh);
            s.open = 0;
        }
    }
}

Checksum ChecksumStream::digest() const {
    const State& s = *state_;
    if (s.pieces.empty()) {
        return from_hash(XXH3_128bits_digest(&s.xxh));
    }
    if (s.open == 0) {
        return combine_pieces(s.pieces);
    }
    std::vector<Checksum> pieces = s.pieces;
    pieces.push_back(from_hash(XXH3_128bits_digest(&s.xxh)));
    return combine_pieces(pieces);
}

Checksum checksum(const io::DirectReader& reader, std::uint64_t offset, std::uint64_t size, io::AlignedBuffer& buf) {
    ChecksumStream stream;
    for (std::uint64_t done = 0; done < size;) {
        const auto n = static_cast<std::size_t>(std::min(chunk_bytes, size - done));
        stream.update(reader.read_into(offset + done, n, buf));
        done += n;
    }
    return stream.digest();
}

}  // namespace ttiom
