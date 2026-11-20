// SPDX-License-Identifier: Apache-2.0

#include "server/http_parser.hpp"

#include <limits>

namespace ttiom::server::http {

namespace {

char lower(char c) { return c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c; }

// RFC 9110 § 5.6.2 tchar.
bool is_tchar(char c) {
    if ((c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) {
        return true;
    }
    return std::string_view("!#$%&'*+-.^_`|~").find(c) != std::string_view::npos;
}

bool is_token(std::string_view s) {
    if (s.empty()) {
        return false;
    }
    for (const char c : s) {
        if (!is_tchar(c)) {
            return false;
        }
    }
    return true;
}

// A field value: visible characters, obs-text, spaces and tabs; no other control character (bare CR, NUL).
bool is_field_value(std::string_view s) {
    for (const char c : s) {
        const auto u = static_cast<unsigned char>(c);
        if ((u < 0x20 && c != '\t') || u == 0x7f) {
            return false;
        }
    }
    return true;
}

// The line at s[pos...) without its LF or CRLF; npos when no LF yet.
std::size_t line_end(std::string_view s, std::size_t pos, std::string_view& line) {
    const std::size_t nl = s.find('\n', pos);
    if (nl == std::string_view::npos) {
        return nl;
    }
    line = s.substr(pos, nl - pos);
    if (!line.empty() && line.back() == '\r') {
        line.remove_suffix(1);
    }
    return nl + 1;
}

bool parse_request_line(std::string_view line, Head& head) {
    const std::size_t sp1 = line.find(' ');
    if (sp1 == std::string_view::npos) {
        return false;
    }
    const std::size_t sp2 = line.find(' ', sp1 + 1);
    if (sp2 == std::string_view::npos || line.find(' ', sp2 + 1) != std::string_view::npos) {
        return false;
    }
    const std::string_view method = line.substr(0, sp1);
    const std::string_view target = line.substr(sp1 + 1, sp2 - sp1 - 1);
    const std::string_view version = line.substr(sp2 + 1);
    if (!is_token(method) || target.empty() || target.front() != '/') {
        return false;  // origin-form only: '*' and absolute-form are 400
    }
    for (const char c : target) {
        const auto u = static_cast<unsigned char>(c);
        if (u <= 0x20 || u >= 0x7f) {
            return false;
        }
    }
    if (version == "HTTP/1.1") {
        head.http10 = false;
    } else if (version == "HTTP/1.0") {
        head.http10 = true;
    } else {
        return false;
    }
    head.method = method;
    head.target = target;
    const std::size_t q = target.find('?');
    head.path = target.substr(0, q);
    head.query = q == std::string_view::npos ? std::string_view() : target.substr(q + 1);
    return true;
}

// A header-style line "name: value" into headers; false when malformed (no ':', space before it, obs-fold).
bool parse_field(std::string_view line, Headers& headers) {
    if (line.front() == ' ' || line.front() == '\t') {
        return false;  // obs-fold (RFC 9112 § 5.2): rejected
    }
    const std::size_t colon = line.find(':');
    if (colon == std::string_view::npos) {
        return false;
    }
    const std::string_view name = line.substr(0, colon);
    const std::string_view value = trim(line.substr(colon + 1));
    if (!is_token(name) || !is_field_value(value)) {
        return false;
    }
    headers.emplace_back(name, value);
    return true;
}

}  // namespace

bool iequals(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (lower(a[i]) != lower(b[i])) {
            return false;
        }
    }
    return true;
}

std::string_view trim(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) {
        s.remove_prefix(1);
    }
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) {
        s.remove_suffix(1);
    }
    return s;
}

bool has_token(std::string_view list, std::string_view token) {
    while (!list.empty()) {
        const std::size_t comma = list.find(',');
        if (iequals(trim(list.substr(0, comma)), token)) {
            return true;
        }
        if (comma == std::string_view::npos) {
            break;
        }
        list.remove_prefix(comma + 1);
    }
    return false;
}

HeadScan scan_head(std::string_view buf) {
    HeadScan scan{HeadScan::Status::incomplete};
    std::size_t pos = 0;
    // Leading empty lines.
    for (;;) {
        if (buf.substr(pos, 2) == "\r\n") {
            pos += 2;
        } else if (buf.substr(pos, 1) == "\n") {
            pos += 1;
        } else {
            break;
        }
    }
    scan.begin = pos;
    // The limit counts from 0, so leading empty lines count toward it: a flood of them stays bounded.
    std::string_view line;
    for (;;) {
        const std::size_t next = line_end(buf, pos, line);
        if (next == std::string_view::npos) {
            if (buf.size() > max_header_bytes) {
                scan.status = HeadScan::Status::too_large;
            }
            return scan;
        }
        if (next > max_header_bytes) {
            scan.status = HeadScan::Status::too_large;
            return scan;
        }
        pos = next;
        if (line.empty()) {
            scan.status = HeadScan::Status::complete;
            scan.end = pos;
            return scan;
        }
    }
}

const std::string* Head::header(std::string_view name) const {
    for (const auto& [n, v] : headers) {
        if (iequals(n, name)) {
            return &v;
        }
    }
    return nullptr;
}

HeadError parse_head(std::string_view block, Head& head) {
    std::string_view line;
    std::size_t pos = line_end(block, 0, line);
    if (pos == std::string_view::npos || line.find('\r') != std::string_view::npos || !parse_request_line(line, head)) {
        return HeadError::bad;
    }
    for (;;) {
        pos = line_end(block, pos, line);
        if (pos == std::string_view::npos) {
            return HeadError::bad;
        }
        if (line.empty()) {
            break;
        }
        if (!parse_field(line, head.headers)) {
            return HeadError::bad;
        }
    }
    return head.headers.size() > max_header_fields ? HeadError::too_large : HeadError::none;
}

bool framing_of(const Head& head, Framing& framing) {
    framing = {};
    int codings = 0;
    bool have_length = false;
    std::string length_text;
    for (const auto& [name, value] : head.headers) {
        if (iequals(name, "Transfer-Encoding")) {
            if (++codings > 1 || !iequals(value, "chunked")) {
                return false;
            }
        } else if (iequals(name, "Content-Length")) {
            if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos) {
                return false;
            }
            if (have_length && value != length_text) {
                return false;
            }
            have_length = true;
            length_text = value;
        }
    }
    if (codings > 0) {
        // Both is request smuggling's ground; HTTP/1.0 has no chunked coding (RFC 9112 § 6.1).
        if (have_length || head.http10) {
            return false;
        }
        framing.kind = Framing::Kind::chunked;
        return true;
    }
    if (have_length) {
        constexpr auto max = std::numeric_limits<std::int64_t>::max();
        std::int64_t n = 0;
        for (const char c : length_text) {
            const int d = c - '0';
            n = n > (max - d) / 10 ? max : n * 10 + d;
        }
        framing.kind = Framing::Kind::length;
        framing.length = n;
    }
    return true;
}

ChunkDecoder::Result ChunkDecoder::feed(std::string_view in, std::size_t& pos, std::string& body, std::int64_t limit) {
    constexpr std::size_t max_size_line = 4096;
    for (;;) {
        switch (state_) {
            case State::size: {
                std::string_view line;
                const std::size_t next = line_end(in, pos, line);
                if (next == std::string_view::npos) {
                    return in.size() - pos > max_size_line ? Result::bad : Result::need_more;
                }
                std::size_t digits = 0;
                std::uint64_t size = 0;
                for (; digits < line.size(); ++digits) {
                    const char c = lower(line[digits]);
                    int d = 0;
                    if (c >= '0' && c <= '9') {
                        d = c - '0';
                    } else if (c >= 'a' && c <= 'f') {
                        d = c - 'a' + 10;
                    } else {
                        break;
                    }
                    size = size * 16 + static_cast<std::uint64_t>(d);
                }
                if (digits == 0 || digits > 15) {
                    return Result::bad;
                }
                const std::string_view rest = line.substr(digits);
                const std::string_view ext = trim(rest);
                if (!ext.empty() && ext.front() != ';') {
                    return Result::bad;
                }
                if (rest.find('\r') != std::string_view::npos) {
                    return Result::bad;
                }
                pos = next;
                if (size == 0) {
                    state_ = State::trailers;
                    break;
                }
                if (static_cast<std::uint64_t>(limit) < body.size() ||
                    size > static_cast<std::uint64_t>(limit) - body.size()) {
                    return Result::too_large;
                }
                left_ = size;
                state_ = State::data;
                break;
            }
            case State::data: {
                const std::size_t take = std::min<std::uint64_t>(left_, in.size() - pos);
                body.append(in.substr(pos, take));
                pos += take;
                left_ -= take;
                if (left_ > 0) {
                    return Result::need_more;
                }
                state_ = State::data_end;
                break;
            }
            case State::data_end:
                if (in.substr(pos, 2) == "\r\n") {
                    pos += 2;
                } else if (in.substr(pos, 1) == "\n") {
                    pos += 1;
                } else if (in.size() - pos < 2 && (pos == in.size() || in[pos] == '\r')) {
                    return Result::need_more;
                } else {
                    return Result::bad;
                }
                state_ = State::size;
                break;
            case State::trailers: {
                std::string_view line;
                const std::size_t next = line_end(in, pos, line);
                if (next == std::string_view::npos) {
                    return trailer_bytes_ + (in.size() - pos) > max_header_bytes ? Result::trailers_too_large
                                                                                 : Result::need_more;
                }
                trailer_bytes_ += next - pos;
                pos = next;
                if (line.empty()) {
                    state_ = State::done;
                    return Result::done;
                }
                Headers discarded;
                if (!parse_field(line, discarded)) {
                    return Result::bad;
                }
                if (trailer_bytes_ > max_header_bytes || ++trailer_fields_ > max_header_fields) {
                    return Result::trailers_too_large;
                }
                break;
            }
            case State::done: return Result::done;
        }
    }
}

bool valid_utf8(std::string_view s) {
    std::size_t i = 0;
    const std::size_t n = s.size();
    while (i < n) {
        const auto c = static_cast<unsigned char>(s[i]);
        if (c < 0x80) {
            ++i;
            continue;
        }
        std::size_t len = 0;
        std::uint32_t cp = 0, min = 0;
        if ((c & 0xE0) == 0xC0) {
            len = 2, cp = c & 0x1F, min = 0x80;
        } else if ((c & 0xF0) == 0xE0) {
            len = 3, cp = c & 0x0F, min = 0x800;
        } else if ((c & 0xF8) == 0xF0) {
            len = 4, cp = c & 0x07, min = 0x10000;
        } else {
            return false;
        }
        if (n - i < len) {
            return false;
        }
        for (std::size_t k = 1; k < len; ++k) {
            const auto cc = static_cast<unsigned char>(s[i + k]);
            if ((cc & 0xC0) != 0x80) {
                return false;
            }
            cp = (cp << 6) | (cc & 0x3F);
        }
        if (cp < min || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) {
            return false;
        }
        i += len;
    }
    return true;
}

}  // namespace ttiom::server::http
