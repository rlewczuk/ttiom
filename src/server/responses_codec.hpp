// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>

// The Responses `encrypted_content` codec (003-SERVER spec § Chat rendering): reasoning is base64 of a 1-byte format
// tag (0 raw UTF-8, 1 zlib) plus the payload; a compaction summary is plain base64 of its UTF-8 text, no tag.
// Decoding never throws: anything it cannot read back into valid UTF-8 text is none.
namespace ttiom::server::responses {

// The inflated size above which tag 1 is undecodable (limits.body_bytes' default).
inline constexpr std::size_t max_reasoning_bytes = std::size_t{32} << 20;

// Standard alphabet. Decoding is strict: '=' padding optional, anything else outside the alphabet (whitespace too)
// or a length that is 1 mod 4 is none.
std::string base64_encode(std::string_view bytes);
std::optional<std::string> base64_decode(std::string_view text);

// Tag 0 by default; with `compress` tag 1, a zlib stream (compress2 at Z_DEFAULT_COMPRESSION) of the text, even when
// it is not shorter (responses.compress_reasoning).
std::string encode_reasoning(std::string_view text, bool compress = false);
std::optional<std::string> decode_reasoning(std::string_view encrypted);
std::string encode_compaction(std::string_view text);
std::optional<std::string> decode_compaction(std::string_view encrypted);

}  // namespace ttiom::server::responses
