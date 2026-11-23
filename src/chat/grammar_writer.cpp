// SPDX-License-Identifier: Apache-2.0

#include "chat/grammar_writer.hpp"

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <utility>

namespace ttiom::chat::detail {

std::string GrammarWriter::rule(const std::string& body, std::vector<Alt> alts) {
    if (const auto it = by_body_.find(body); it != by_body_.end()) {
        return it->second;
    }
    const std::string name = reserve();
    define(name, body, std::move(alts));
    by_body_.emplace(body, name);
    return name;
}

std::string GrammarWriter::named(const std::string& name, const std::string& body, std::vector<Alt> alts) {
    if (!by_name_.contains(name)) {
        by_name_.emplace(name, rules_.size());
        rules_.push_back({name, body, std::move(alts)});
    }
    return name;
}

std::string GrammarWriter::reserve() {
    const std::string name = "r" + std::to_string(next_++);
    by_name_.emplace(name, rules_.size());
    rules_.push_back({name, {}, {}});
    return name;
}

void GrammarWriter::define(const std::string& name, const std::string& body, std::vector<Alt> alts) {
    Rule& r = rules_[index(name)];
    r.body = body;
    r.alts = std::move(alts);
}

std::size_t GrammarWriter::index(const std::string& name) const { return by_name_.at(name); }

std::string GrammarWriter::text(const std::string& root_body) const {
    std::string out = "root ::= " + root_body + "\n";
    for (const Rule& r : rules_) {
        out += r.name;
        out += " ::= ";
        out += r.body;
        out += '\n';
    }
    return out;
}

bool GrammarWriter::unproductive() const {
    // The least fixpoint, as a worklist over the reverse edges: a rule is productive when one alternative needs only
    // productive rules. Linear in the table's size.
    std::vector<std::size_t> missing;  // per alternative: its needs not yet productive
    std::vector<std::size_t> owner;    // per alternative: its rule
    std::vector<std::vector<std::size_t>> users(
        rules_.size());  // per rule: the alternatives that need it, once per need
    std::vector<bool> ok(rules_.size(), false);
    std::vector<std::size_t> work;
    const auto productive = [&](std::size_t r) {
        if (!ok[r]) {
            ok[r] = true;
            work.push_back(r);
        }
    };
    for (std::size_t i = 0; i < rules_.size(); ++i) {
        for (const Alt& a : rules_[i].alts) {
            const std::size_t k = missing.size();
            missing.push_back(a.needs.size());
            owner.push_back(i);
            for (const std::string& n : a.needs) {
                users[index(n)].push_back(k);
            }
            if (a.needs.empty()) {
                productive(i);
            }
        }
    }
    while (!work.empty()) {
        const std::size_t r = work.back();
        work.pop_back();
        for (const std::size_t k : users[r]) {
            if (--missing[k] == 0) {
                productive(owner[k]);
            }
        }
    }
    for (const bool b : ok) {
        if (!b) {
            return true;
        }
    }
    return false;
}

namespace {

// The length of the valid UTF-8 character at s[i], or 0.
std::size_t utf8_length(std::string_view s, std::size_t i) {
    const auto b = [&](std::size_t k) { return static_cast<std::uint8_t>(s[k]); };
    const std::uint8_t c = b(i);
    std::size_t n = 0;
    std::uint32_t cp = 0, min = 0;
    if (c < 0x80) {
        return 1;
    }
    if (c >= 0xC2 && c <= 0xDF) {
        n = 2, cp = c & 0x1F, min = 0x80;
    } else if (c >= 0xE0 && c <= 0xEF) {
        n = 3, cp = c & 0x0F, min = 0x800;
    } else if (c >= 0xF0 && c <= 0xF4) {
        n = 4, cp = c & 0x07, min = 0x10000;
    } else {
        return 0;
    }
    if (i + n > s.size()) {
        return 0;
    }
    for (std::size_t k = 1; k < n; ++k) {
        if ((b(i + k) & 0xC0) != 0x80) {
            return 0;
        }
        cp = (cp << 6) | (b(i + k) & 0x3F);
    }
    if (cp < min || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) {
        return 0;
    }
    return n;
}

}  // namespace

std::string literal(std::string_view s) {
    std::string out = "\"";
    for (std::size_t i = 0; i < s.size();) {
        const std::size_t n = utf8_length(s, i);
        if (n == 0) {
            throw std::invalid_argument("output constraint: a string that is not valid UTF-8");
        }
        const char c = s[i];
        if (c == '"' || c == '\\') {
            out += '\\';
            out += c;
        } else if (c == '\n' || c == '\r' || c == '\t') {
            out += c == '\n' ? "\\n" : c == '\r' ? "\\r" : "\\t";
        } else if (static_cast<std::uint8_t>(c) < 0x20 || c == 0x7F) {
            char hex[8];
            std::snprintf(hex, sizeof hex, "\\x%02X", static_cast<unsigned>(static_cast<std::uint8_t>(c)));
            out += hex;
        } else {
            out.append(s.substr(i, n));
        }
        i += n;
    }
    return out + "\"";
}

}  // namespace ttiom::chat::detail
