// SPDX-License-Identifier: Apache-2.0

#pragma once

// HTTP/1.1 request framing on bytes in memory (RFC 9112), no I/O: the connection loop reads into a buffer and
// hands it here, so pipelined bytes stay in the buffer and TLS reuses the parser unchanged.

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ttiom::server {

using Headers = std::vector<std::pair<std::string, std::string>>;

namespace http {

inline constexpr std::size_t max_header_bytes = std::size_t{64} * 1024;  // the request line, the fields, the blank line
inline constexpr std::size_t max_header_fields = 100;

bool iequals(std::string_view a, std::string_view b);
std::string_view trim(std::string_view s);  // spaces and tabs (OWS)
// Whether a comma-separated header value holds `token` (case-insensitive), e.g. Connection: keep-alive, close.
bool has_token(std::string_view list, std::string_view token);

// Where the header block at the start of `buf` ends. Leading empty lines (RFC 9112 § 2.2) are skipped (`begin`)
// but count toward `max_header_bytes`, so the buffer a client can fill before `too_large` stays bounded.
struct HeadScan {
    enum class Status : std::uint8_t { incomplete, complete, too_large } status;
    std::size_t begin = 0, end = 0;  // the block is buf[begin, end), the blank line included
};
HeadScan scan_head(std::string_view buf);

struct Head {
    std::string method, target, path, query;
    bool http10 = false;
    Headers headers;
    const std::string* header(std::string_view name) const;  // case-insensitive, first
};

enum class HeadError : std::uint8_t { none, bad, too_large };
// The block of a complete HeadScan: bad (400) for a malformed line, too_large (431) past max_header_fields.
HeadError parse_head(std::string_view block, Head& head);

struct Framing {
    enum class Kind : std::uint8_t { none, length, chunked } kind = Kind::none;
    std::int64_t length = 0;  // Kind::length; saturates at INT64_MAX (then over any body limit)
};
// False (400): Content-Length with Transfer-Encoding, unequal or non-numeric lengths, a coding but chunked.
bool framing_of(const Head& head, Framing& framing);

// Transfer-Encoding: chunked, incrementally: extensions ignored, trailers discarded (and held to the header
// limits).
class ChunkDecoder {
public:
    enum class Result : std::uint8_t { need_more, done, bad, too_large, trailers_too_large };
    // Decodes from in[pos...), advancing pos past what it used and appending data to body; too_large once
    // body would pass limit.
    Result feed(std::string_view in, std::size_t& pos, std::string& body, std::int64_t limit);

private:
    enum class State : std::uint8_t { size, data, data_end, trailers, done } state_ = State::size;
    std::uint64_t left_ = 0;
    std::size_t trailer_bytes_ = 0, trailer_fields_ = 0;
};

// RFC 3629: no overlongs, no surrogates, nothing past U+10FFFF, no truncated sequence.
bool valid_utf8(std::string_view s);

}  // namespace http
}  // namespace ttiom::server
