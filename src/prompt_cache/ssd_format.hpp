// SPDX-License-Identifier: Apache-2.0

// The SSD Tier's file formats (docs/formats.md § Prompt Cache files): object header, Entry file and file names.
// Plain encoding with no I/O, shared by the scan, the writer and fetch.

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "ttiom/prompt_cache/store.hpp"

namespace ttiom::prompt_cache::ssd {

constexpr std::uint64_t page = 4096;
constexpr std::uint32_t format_version = 1;
constexpr std::size_t ids_offset = 96;  // the token ids follow the fixed header fields

constexpr std::uint64_t round_up(std::uint64_t x, std::uint64_t a = page) { return (x + a - 1) / a * a; }

// H = round_up(96 + 4·B, 4096): a header with room for a Block's token ids.
constexpr std::uint64_t header_bytes(std::int32_t block_tokens) {
    return round_up(ids_offset + 4 * static_cast<std::uint64_t>(block_tokens));
}

// An object file's size: the header, then the payload zero-padded to 4 KiB.
constexpr std::uint64_t file_bytes(std::int32_t block_tokens, std::uint64_t payload) {
    return header_bytes(block_tokens) + round_up(payload);
}

struct ObjectHeader {
    ObjectKind kind = ObjectKind::block;
    std::uint32_t header_bytes = 0;
    Key ns, key;
    std::int32_t position = 0, first = 0;  // first token position: a Block's p − B, a point's ⌊R/B⌋·B
    std::uint64_t payload_bytes = 0;
    Key checksum;
    std::vector<std::int32_t> ids;  // [first, position)
};

// Writes h into out (h.header_bytes bytes, h.checksum ignored) with the checksum over it and padded_payload
// (round_up(payload_bytes) bytes).
void encode_header(const ObjectHeader& h, std::span<const std::byte> padded_payload, std::span<std::byte> out);
// The fields of a header (nullopt: bad magic, version, kind, sizes); the checksum is the stored one.
std::optional<ObjectHeader> decode_header(std::span<const std::byte> bytes);
// The checksum the header should carry: XXH3-128 of the header with its checksum zeroed, then the padded payload.
Key object_checksum(std::span<const std::byte> header, std::span<const std::byte> padded_payload);

// File names: <key>-<position>-<payload_bytes>.blk / .pt, entries <XXH3-128(id)>.ent.
struct ObjectName {
    ObjectKind kind = ObjectKind::block;
    Key key;
    std::int32_t position = 0;
    std::uint64_t payload_bytes = 0;
};
std::string object_name(const ObjectName&);
std::optional<ObjectName> parse_object_name(std::string_view name);  // also checks the kind's extension
std::string entry_name(std::string_view id);
const char* kind_dir(ObjectKind);  // "blocks", "points"
bool is_hex32(std::string_view);
std::optional<Key> parse_key(std::string_view hex32);

std::vector<std::byte> encode_entry(const Entry&);
std::optional<Entry> decode_entry(std::span<const std::byte>);  // nullopt: corrupt

}  // namespace ttiom::prompt_cache::ssd
