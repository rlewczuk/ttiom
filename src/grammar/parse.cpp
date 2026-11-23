// SPDX-License-Identifier: Apache-2.0

#include "grammar/parse.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "grammar/impl.hpp"
#include "grammar/utf8.hpp"
#include "ttiom/grammar/grammar.hpp"

namespace ttiom::grammar::detail {

namespace {

constexpr std::size_t max_text = 1'048'576;
constexpr std::size_t max_rules = 16'384;
constexpr int max_depth = 64;

bool is_name_char(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-';
}

int hex_value(char c) {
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

void append_utf8(std::string& out, std::uint32_t cp) {
    if (cp < 0x80) {
        out += static_cast<char>(cp);
    } else if (cp < 0x800) {
        out += static_cast<char>(0xC0 | (cp >> 6));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        out += static_cast<char>(0xE0 | (cp >> 12));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    } else {
        out += static_cast<char>(0xF0 | (cp >> 18));
        out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    }
}

// Sorted, merged, without surrogates; complemented within U+0000-U+10FFFF when `negate`.
Ranges normalize(Ranges r, bool negate) {
    std::sort(r.begin(), r.end());
    Ranges merged;
    for (const auto& [lo, hi] : r) {
        if (!merged.empty() && lo <= merged.back().second + 1) {
            merged.back().second = std::max(merged.back().second, hi);
        } else {
            merged.emplace_back(lo, hi);
        }
    }
    if (negate) {
        Ranges c;
        std::uint32_t next = 0;
        for (const auto& [lo, hi] : merged) {
            if (lo > next) {
                c.emplace_back(next, lo - 1);
            }
            next = hi + 1;
        }
        if (next <= max_code_point) {
            c.emplace_back(next, max_code_point);
        }
        merged = std::move(c);
    }
    Ranges out;
    for (const auto& [lo, hi] : merged) {
        if (hi < surrogate_lo || lo > surrogate_hi) {
            out.emplace_back(lo, hi);
            continue;
        }
        if (lo < surrogate_lo) {
            out.emplace_back(lo, surrogate_lo - 1);
        }
        if (hi > surrogate_hi) {
            out.emplace_back(surrogate_hi + 1, hi);
        }
    }
    return out;
}

class Parser {
public:
    Parser(std::string_view text, const VocabularyImpl& v) : t_(text), v_(v) {}

    std::vector<RuleDef> run() {
        if (t_.size() > max_text) {
            fail(max_text, "the text is over 1,048,576 bytes");
        }
        std::unordered_map<std::string, std::uint32_t> index;
        std::vector<RuleDef> rules;
        skip_space();
        while (pos_ < t_.size()) {
            if (!at_rule_start()) {
                fail(pos_, "expected a rule 'name ::='");
            }
            RuleDef def;
            def.offset = pos_;
            def.name = std::string(name_at(pos_));
            if (rules.size() == max_rules) {
                fail(def.offset, "over 16,384 rules");
            }
            if (!index.emplace(def.name, static_cast<std::uint32_t>(rules.size())).second) {
                fail(def.offset, "rule '" + def.name + "' defined twice");
            }
            pos_ += def.name.size();
            skip_space();
            pos_ += 3;  // "::="
            def.alts = alternatives(true);
            rules.push_back(std::move(def));
        }
        if (!index.contains("root")) {
            fail(0, "no rule 'root'");
        }
        for (auto& r : rules) {
            resolve(r.alts, index);
        }
        return rules;
    }

private:
    [[noreturn]] static void fail(std::size_t offset, const std::string& message) {
        throw GrammarError(offset, message);
    }

    bool at_end() const { return pos_ >= t_.size(); }
    char peek() const { return t_[pos_]; }

    void skip_space() {
        while (!at_end()) {
            const char c = peek();
            if (c == ' ' || c == '\t' || c == '\n') {
                ++pos_;
            } else if (c == '#') {
                while (!at_end() && peek() != '\n') {
                    ++pos_;
                }
            } else {
                break;
            }
        }
    }

    std::string_view name_at(std::size_t p) const {
        std::size_t e = p;
        while (e < t_.size() && is_name_char(t_[e])) {
            ++e;
        }
        return t_.substr(p, e - p);
    }

    bool at_rule_start() {
        const std::string_view name = name_at(pos_);
        if (name.empty()) {
            return false;
        }
        const std::size_t saved = pos_;
        pos_ += name.size();
        skip_space();
        const bool yes = t_.substr(pos_, 3) == "::=";
        pos_ = saved;
        return yes;
    }

    Alts alternatives(bool top) {
        Alts alts;
        alts.push_back(sequence(top));
        while (!at_end() && peek() == '|') {
            ++pos_;
            alts.push_back(sequence(top));
        }
        return alts;
    }

    Seq sequence(bool top) {
        Seq seq;
        while (true) {
            skip_space();
            if (at_end() || peek() == '|') {
                break;
            }
            if (peek() == ')') {
                if (top) {
                    fail(pos_, "')' without '('");
                }
                break;
            }
            if (top && at_rule_start()) {
                break;
            }
            seq.push_back(item());
        }
        return seq;
    }

    Item item() {
        Item it;
        it.offset = pos_;
        const char c = peek();
        if (c == '"') {
            it.kind = Item::Kind::string;
            it.code_points = string_literal();
        } else if (c == '[') {
            it.kind = Item::Kind::cls;
            it.ranges = char_class();
        } else if (c == '.') {
            ++pos_;
            it.kind = Item::Kind::cls;
            it.ranges = normalize({}, true);
        } else if (c == '<') {
            it.kind = Item::Kind::special;
            it.value = special();
        } else if (c == '(') {
            if (++depth_ > max_depth) {
                fail(pos_, "groups nested over 64 deep");
            }
            ++pos_;
            it.kind = Item::Kind::group;
            it.alts = alternatives(false);
            if (at_end() || peek() != ')') {
                fail(pos_, "expected ')'");
            }
            ++pos_;
            --depth_;
        } else if (is_name_char(c)) {
            it.kind = Item::Kind::ref;
            pos_ += name_at(pos_).size();
        } else if (c == '*' || c == '+' || c == '?') {
            fail(pos_, std::string("'") + c + "' follows no item");
        } else {
            fail(pos_, "unexpected character");
        }
        skip_space();
        if (!at_end() && (peek() == '*' || peek() == '+' || peek() == '?')) {
            it.postfix = peek();
            it.postfix_offset = pos_++;
            skip_space();
            if (!at_end() && (peek() == '*' || peek() == '+' || peek() == '?')) {
                fail(pos_, "a second postfix on one item (use a group)");
            }
        }
        return it;
    }

    std::uint32_t raw_char() {
        Pending p;
        const std::size_t start = pos_;
        while (true) {
            if (at_end()) {
                fail(start, "invalid UTF-8");
            }
            const ByteResult r = step_utf8(p, static_cast<std::uint8_t>(t_[pos_++]));
            if (!r.ok) {
                fail(start, "invalid UTF-8");
            }
            if (r.cp) {
                return *r.cp;
            }
        }
    }

    std::uint32_t escape(bool in_class) {
        const std::size_t start = pos_++;
        if (at_end()) {
            fail(start, "unterminated escape");
        }
        const char c = t_[pos_++];
        int digits = 0;
        switch (c) {
            case '"': return '"';
            case '\\': return '\\';
            case 'n': return '\n';
            case 'r': return '\r';
            case 't': return '\t';
            case 'x': digits = 2; break;
            case 'u': digits = 4; break;
            case 'U': digits = 8; break;
            case ']':
            case '-':
            case '^':
                if (in_class) {
                    return static_cast<std::uint8_t>(c);
                }
                [[fallthrough]];
            default: fail(start, "unknown escape");
        }
        std::uint64_t cp = 0;
        for (int i = 0; i < digits; ++i) {
            const int h = at_end() ? -1 : hex_value(t_[pos_]);
            if (h < 0) {
                fail(start, "escape needs " + std::to_string(digits) + " hex digits");
            }
            cp = cp * 16 + static_cast<std::uint64_t>(h);
            ++pos_;
        }
        if (cp > max_code_point || (cp >= surrogate_lo && cp <= surrogate_hi)) {
            fail(start, "escape outside U+0000-U+10FFFF or a surrogate");
        }
        return static_cast<std::uint32_t>(cp);
    }

    std::vector<std::uint32_t> string_literal() {
        const std::size_t start = pos_++;
        std::vector<std::uint32_t> cps;
        while (true) {
            if (at_end()) {
                fail(start, "unterminated string");
            }
            if (peek() == '"') {
                break;
            }
            cps.push_back(peek() == '\\' ? escape(false) : raw_char());
        }
        ++pos_;
        return cps;
    }

    Ranges char_class() {
        const std::size_t start = pos_++;
        bool negate = false;
        if (!at_end() && peek() == '^') {
            negate = true;
            ++pos_;
        }
        Ranges r;
        while (true) {
            if (at_end()) {
                fail(start, "unterminated class");
            }
            if (peek() == ']') {
                break;
            }
            const std::size_t at = pos_;
            const std::uint32_t lo = class_char();
            std::uint32_t hi = lo;
            if (pos_ + 1 < t_.size() && peek() == '-' && t_[pos_ + 1] != ']') {
                ++pos_;
                hi = class_char();
                if (hi < lo) {
                    fail(at, "reversed range");
                }
            }
            r.emplace_back(lo, hi);
        }
        ++pos_;
        r = normalize(std::move(r), negate);
        if (r.empty()) {
            fail(start, "a class that matches no code point");
        }
        return r;
    }

    std::uint32_t class_char() {
        if (at_end()) {
            fail(pos_, "unterminated class");
        }
        return peek() == '\\' ? escape(true) : raw_char();
    }

    std::uint32_t special() {
        const std::size_t start = pos_++;
        if (at_end() || peek() != '"') {
            fail(pos_, "expected '\"' after '<'");
        }
        std::string text;
        for (const std::uint32_t cp : string_literal()) {
            append_utf8(text, cp);
        }
        if (at_end() || peek() != '>') {
            fail(pos_, "expected '>'");
        }
        ++pos_;
        const auto it = v_.specials.find(text);
        if (it == v_.specials.end()) {
            fail(start, "<\"" + text + "\"> is no special token of the vocabulary");
        }
        if (it->second == v_.eos) {
            fail(start, "<\"" + text + "\"> names EOS");
        }
        return static_cast<std::uint32_t>(it->second);
    }

    void resolve(Alts& alts, const std::unordered_map<std::string, std::uint32_t>& index) {
        for (auto& seq : alts) {
            for (auto& it : seq) {
                if (it.kind == Item::Kind::ref) {
                    const auto name = std::string(name_at(it.offset));
                    const auto found = index.find(name);
                    if (found == index.end()) {
                        fail(it.offset, "undefined rule '" + name + "'");
                    }
                    it.value = found->second;
                } else if (it.kind == Item::Kind::group) {
                    resolve(it.alts, index);
                }
            }
        }
    }

    std::string_view t_;
    const VocabularyImpl& v_;
    std::size_t pos_ = 0;
    int depth_ = 0;
};

}  // namespace

std::vector<RuleDef> parse(std::string_view text, const VocabularyImpl& vocabulary) {
    return Parser(text, vocabulary).run();
}

}  // namespace ttiom::grammar::detail
