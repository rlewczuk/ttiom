// SPDX-License-Identifier: Apache-2.0

#include "chat/python_json.hpp"

#include <charconv>
#include <cmath>
#include <cstdio>
#include <string_view>

namespace ttiom::chat::detail {
namespace {

void put_string(std::string& out, std::string_view s) {
    out += '"';
    for (const char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof buf, "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out += c;
                }
        }
    }
    out += '"';
}

// Python's float repr: the shortest round-trip digits, fixed when the decimal exponent is in [-4, 16), else
// d[.ddd]e±XX.
void put_float(std::string& out, double d) {
    if (std::isnan(d)) {
        out += "NaN";
        return;
    }
    if (std::isinf(d)) {
        out += d < 0 ? "-Infinity" : "Infinity";
        return;
    }
    char buf[64];
    const auto res = std::to_chars(buf, buf + sizeof buf, d, std::chars_format::scientific);
    std::string_view sci(buf, static_cast<std::size_t>(res.ptr - buf));
    const std::size_t e_pos = sci.find('e');
    std::string_view mant = sci.substr(0, e_pos);
    const int exp = std::stoi(std::string(sci.substr(e_pos + 1)));
    if (mant.front() == '-') {
        out += '-';
        mant.remove_prefix(1);
    }
    std::string digits;  // the significant digits, without the point
    for (const char c : mant) {
        if (c != '.') {
            digits += c;
        }
    }
    const int n = static_cast<int>(digits.size());
    if (exp >= -4 && exp < 16) {
        if (exp < 0) {
            out += "0.";
            out.append(static_cast<std::size_t>(-exp - 1), '0');
            out += digits;
        } else if (exp + 1 >= n) {
            out += digits;
            out.append(static_cast<std::size_t>(exp + 1 - n), '0');
            out += ".0";
        } else {
            const int point = exp + 1;  // digits before the decimal point
            out += digits.substr(0, static_cast<std::size_t>(point));
            out += '.';
            out += digits.substr(static_cast<std::size_t>(point));
        }
        return;
    }
    out += digits[0];
    if (n > 1) {
        out += '.';
        out += digits.substr(1);
    }
    char ebuf[16];
    std::snprintf(ebuf, sizeof ebuf, "e%c%02d", exp < 0 ? '-' : '+', exp < 0 ? -exp : exp);
    out += ebuf;
}

void put(std::string& out, const ordered_json& v) {
    switch (v.type()) {
        case ordered_json::value_t::null: out += "null"; break;
        case ordered_json::value_t::boolean: out += v.get<bool>() ? "true" : "false"; break;
        case ordered_json::value_t::number_integer: out += std::to_string(v.get<std::int64_t>()); break;
        case ordered_json::value_t::number_unsigned: out += std::to_string(v.get<std::uint64_t>()); break;
        case ordered_json::value_t::number_float: put_float(out, v.get<double>()); break;
        case ordered_json::value_t::string: put_string(out, v.get_ref<const std::string&>()); break;
        case ordered_json::value_t::array: {
            out += '[';
            bool first = true;
            for (const auto& e : v) {
                if (!first) {
                    out += ", ";
                }
                first = false;
                put(out, e);
            }
            out += ']';
            break;
        }
        case ordered_json::value_t::object: {
            out += '{';
            bool first = true;
            for (const auto& [k, e] : v.items()) {
                if (!first) {
                    out += ", ";
                }
                first = false;
                put_string(out, k);
                out += ": ";
                put(out, e);
            }
            out += '}';
            break;
        }
        default: out += "null"; break;  // binary and discarded never come from JSON text
    }
}

}  // namespace

std::string to_json(const ordered_json& v) {
    std::string out;
    put(out, v);
    return out;
}

}  // namespace ttiom::chat::detail
