// SPDX-License-Identifier: Apache-2.0

#include "server/responses_codec.hpp"

#include <zlib.h>

#include <array>
#include <cstdint>
#include <stdexcept>

#include "server/http_parser.hpp"

namespace ttiom::server::responses {

namespace {

constexpr std::string_view alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

constexpr std::array<std::int8_t, 256> decode_table() {
    std::array<std::int8_t, 256> t{};
    t.fill(-1);
    for (std::size_t i = 0; i < alphabet.size(); ++i) {
        t[static_cast<unsigned char>(alphabet[i])] = static_cast<std::int8_t>(i);
    }
    return t;
}
constexpr std::array<std::int8_t, 256> table = decode_table();

// A whole zlib stream inflated, at most `limit` bytes; none on any error, a truncated stream or trailing bytes.
std::optional<std::string> inflate_all(std::string_view in, std::size_t limit) {
    z_stream z{};
    if (inflateInit(&z) != Z_OK) {
        return std::nullopt;
    }
    z.next_in = reinterpret_cast<Bytef*>(const_cast<char*>(in.data()));  // zlib's API is not const
    z.avail_in = static_cast<uInt>(in.size());
    std::string out;
    std::array<char, 65536> buf{};
    int rc = Z_OK;
    while (rc == Z_OK) {
        z.next_out = reinterpret_cast<Bytef*>(buf.data());
        z.avail_out = static_cast<uInt>(buf.size());
        rc = inflate(&z, Z_NO_FLUSH);
        const std::size_t produced = buf.size() - z.avail_out;
        if (out.size() + produced > limit) {
            rc = Z_DATA_ERROR;
            break;
        }
        out.append(buf.data(), produced);
        if (rc == Z_BUF_ERROR && z.avail_in == 0) {
            break;  // truncated: no more input, no stream end
        }
    }
    const bool whole = rc == Z_STREAM_END && z.avail_in == 0;
    inflateEnd(&z);
    if (!whole) {
        return std::nullopt;
    }
    return out;
}

std::optional<std::string> utf8(std::optional<std::string> s) {
    if (s && !http::valid_utf8(*s)) {
        return std::nullopt;
    }
    return s;
}

}  // namespace

std::string base64_encode(std::string_view bytes) {
    std::string out;
    out.reserve((bytes.size() + 2) / 3 * 4);
    std::size_t i = 0;
    const auto byte = [&](std::size_t k) { return static_cast<std::uint32_t>(static_cast<unsigned char>(bytes[k])); };
    for (; i + 3 <= bytes.size(); i += 3) {
        const std::uint32_t v = byte(i) << 16 | byte(i + 1) << 8 | byte(i + 2);
        out += alphabet[v >> 18 & 63];
        out += alphabet[v >> 12 & 63];
        out += alphabet[v >> 6 & 63];
        out += alphabet[v & 63];
    }
    if (const std::size_t rest = bytes.size() - i; rest > 0) {
        const std::uint32_t v = byte(i) << 16 | (rest == 2 ? byte(i + 1) << 8 : 0);
        out += alphabet[v >> 18 & 63];
        out += alphabet[v >> 12 & 63];
        out += rest == 2 ? alphabet[v >> 6 & 63] : '=';
        out += '=';
    }
    return out;
}

std::optional<std::string> base64_decode(std::string_view text) {
    if (text.size() % 4 == 0 && !text.empty()) {  // padding only on a whole last quantum
        const std::size_t pad = text.ends_with("==") ? 2 : text.ends_with('=') ? 1 : 0;
        text.remove_suffix(pad);
    }
    if (text.size() % 4 == 1) {
        return std::nullopt;
    }
    std::string out;
    out.reserve(text.size() / 4 * 3 + 2);
    std::uint32_t acc = 0;
    int bits = 0;
    for (const char c : text) {
        const std::int8_t v = table[static_cast<unsigned char>(c)];
        if (v < 0) {
            return std::nullopt;
        }
        acc = acc << 6 | static_cast<std::uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out += static_cast<char>(acc >> bits & 0xff);
        }
    }
    return out;
}

std::string encode_reasoning(std::string_view text, bool compress) {
    if (!compress) {
        std::string bytes(1, '\0');
        bytes += text;
        return base64_encode(bytes);
    }
    uLongf n = compressBound(static_cast<uLong>(text.size()));
    std::string bytes(1 + n, '\x01');
    const int rc = compress2(
        reinterpret_cast<Bytef*>(bytes.data() + 1),
        &n,
        reinterpret_cast<const Bytef*>(text.data()),
        static_cast<uLong>(text.size()),
        Z_DEFAULT_COMPRESSION);
    if (rc != Z_OK) {  // cannot happen with a compressBound buffer; never write a tag that cannot be read
        throw std::runtime_error("encode_reasoning: compress2 failed");
    }
    bytes.resize(1 + n);
    return base64_encode(bytes);
}

std::optional<std::string> decode_reasoning(std::string_view encrypted) {
    const auto bytes = base64_decode(encrypted);
    if (!bytes || bytes->empty()) {
        return std::nullopt;
    }
    const std::string_view payload = std::string_view(*bytes).substr(1);
    switch ((*bytes)[0]) {
        case 0: return utf8(std::string(payload));
        case 1: return utf8(inflate_all(payload, max_reasoning_bytes));
        default: return std::nullopt;
    }
}

std::string encode_compaction(std::string_view text) { return base64_encode(text); }

std::optional<std::string> decode_compaction(std::string_view encrypted) { return utf8(base64_decode(encrypted)); }

}  // namespace ttiom::server::responses
