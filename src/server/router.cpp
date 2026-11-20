// SPDX-License-Identifier: Apache-2.0

#include "server/router.hpp"

#include <optional>
#include <stdexcept>
#include <utility>

namespace ttiom::server {

namespace {

int hex_digit(char c) {
    if (c >= '0' && c <= '9') {
        return c - '0';
    }
    if (c >= 'a' && c <= 'f') {
        return c - 'a' + 10;
    }
    if (c >= 'A' && c <= 'F') {
        return c - 'A' + 10;
    }
    return -1;
}

std::optional<std::string> percent_decode(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (std::size_t i = 0; i < s.size(); ++i) {
        if (s[i] != '%') {
            out += s[i];
            continue;
        }
        if (i + 2 >= s.size()) {
            return std::nullopt;
        }
        const int hi = hex_digit(s[i + 1]), lo = hex_digit(s[i + 2]);
        if (hi < 0 || lo < 0) {
            return std::nullopt;
        }
        out += static_cast<char>(hi * 16 + lo);
        i += 2;
    }
    return out;
}

}  // namespace

void Router::add(std::string method, std::string pattern, Handler handler) {
    if (pattern.empty() || pattern.front() != '/') {
        throw std::invalid_argument("Router: a pattern starts with '/': " + pattern);
    }
    Route route{std::move(method), {}, std::move(handler)};
    std::string_view rest = std::string_view(pattern).substr(1);
    for (;;) {
        const std::size_t slash = rest.find('/');
        const std::string_view seg = rest.substr(0, slash);
        Segment s;
        if (seg.size() >= 2 && seg.front() == '{' && seg.back() == '}') {
            s.capture = true;
            s.text = seg.substr(1, seg.size() - 2);
            if (!s.text.empty() && s.text.back() == '*') {
                s.text.pop_back();
                s.rest = true;
                if (slash != std::string_view::npos) {
                    throw std::invalid_argument("Router: {name*} must be the last segment: " + pattern);
                }
            }
        } else {
            s.text = seg;
        }
        route.segments.push_back(std::move(s));
        if (slash == std::string_view::npos) {
            break;
        }
        rest.remove_prefix(slash + 1);
    }
    routes_.push_back(std::move(route));
}

const Handler* Router::match(
    std::string_view method, std::string_view path, std::map<std::string, std::string>& params) const {
    if (path.empty() || path.front() != '/') {
        return nullptr;
    }
    for (const auto& route : routes_) {
        if (route.method != method) {
            continue;
        }
        std::map<std::string, std::string> found;
        std::string_view rest = path.substr(1);
        bool ok = true;
        for (std::size_t i = 0; i < route.segments.size() && ok; ++i) {
            const Segment& s = route.segments[i];
            const bool last = i + 1 == route.segments.size();
            if (s.rest) {
                const auto decoded = percent_decode(rest);
                ok = !rest.empty() && decoded.has_value();
                if (ok) {
                    found[s.text] = *decoded;
                }
                rest = {};
                break;
            }
            const std::size_t slash = rest.find('/');
            const std::string_view seg = rest.substr(0, slash);
            if (s.capture) {
                const auto decoded = percent_decode(seg);
                ok = !seg.empty() && decoded.has_value();
                if (ok) {
                    found[s.text] = *decoded;
                }
            } else {
                ok = seg == s.text;
            }
            if (last) {
                ok = ok && slash == std::string_view::npos;
            } else if (slash == std::string_view::npos) {
                ok = false;
            } else {
                rest.remove_prefix(slash + 1);
            }
        }
        if (ok) {
            params = std::move(found);
            return &route.handler;
        }
    }
    return nullptr;
}

}  // namespace ttiom::server
