// SPDX-License-Identifier: Apache-2.0

#include "chat/json_schema_grammar.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <format>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace ttiom::chat::detail {

namespace {

// Restores the $ref guard on leaving an object or array: below one, a $ref seen again is real recursion.
class GuardReset {
public:
    explicit GuardReset(std::set<std::string>& g) : g_(g), saved_(std::exchange(g, {})) {}
    ~GuardReset() { g_ = std::move(saved_); }
    GuardReset(const GuardReset&) = delete;
    GuardReset& operator=(const GuardReset&) = delete;

private:
    std::set<std::string>& g_;
    std::set<std::string> saved_;
};

// A JSON value's text as nlohmann writes it (UTF-8 kept); invalid UTF-8 is the constraint's error.
std::string json_text(const ordered_json& v) {
    try {
        return v.dump();
    } catch (const nlohmann::json::type_error&) {
        throw std::invalid_argument("output constraint: a string that is not valid UTF-8");
    }
}

bool non_empty_array(const ordered_json* v) { return v && v->is_array() && !v->empty(); }

std::string jnull(GrammarWriter& w) { return w.named("jnull", "\"null\""); }

// The keyword that decides a schema (plan decision 2: const > enum > $ref > anyOf/oneOf > type), for both walkers.
enum class Keyword : std::uint8_t { constant, enumeration, ref, any_of, type, type_array, any };
std::pair<Keyword, const ordered_json*> keyword(const ordered_json& schema) {
    if (const ordered_json* c = member(schema, "const")) {
        return {Keyword::constant, c};
    }
    if (const ordered_json* e = member(schema, "enum"); non_empty_array(e)) {
        return {Keyword::enumeration, e};
    }
    if (const ordered_json* r = member(schema, "$ref"); r && r->is_string()) {
        return {Keyword::ref, r};
    }
    for (const char* k : {"anyOf", "oneOf"}) {
        if (const ordered_json* a = member(schema, k); non_empty_array(a)) {
            return {Keyword::any_of, a};
        }
    }
    const ordered_json* t = member(schema, "type");
    if (t && t->is_string()) {
        return {Keyword::type, t};
    }
    if (non_empty_array(t)) {
        return {Keyword::type_array, t};
    }
    return {Keyword::any, nullptr};
}

bool nullable(const ordered_json& schema) {
    const ordered_json* n = member(schema, "nullable");
    return n && n->is_boolean() && n->get<bool>();
}

// Whether a const or enum value nests deeper than max_schema_depth, which dump() would recurse through. Iterative.
bool too_deep(const ordered_json& v) {
    std::vector<std::pair<const ordered_json*, int>> todo{{&v, 0}};
    while (!todo.empty()) {
        const auto [x, d] = todo.back();
        todo.pop_back();
        if (!x->is_structured()) {
            continue;
        }
        if (d >= max_schema_depth) {
            return true;
        }
        for (const ordered_json& c : *x) {
            todo.emplace_back(&c, d + 1);
        }
    }
    return false;
}

// One code point (or an escape's byte) inside a grammar character class.
std::string class_char(const std::string& c) {
    if (c == "\\" || c == "]" || c == "-" || c == "^" || c == "\"") {
        return "\\" + c;
    }
    return c == "\x7F" ? "\\x7F" : c;
}

// nlohmann's spelling inside a JSON string (dump(), ensure_ascii false) as states: between characters, after a
// backslash, then after \u, \u0, \u00, \u000 and \u001. From a state past the backslash, each step names the bytes
// that lead to its next state; the steps of a state are disjoint. So the escapes are \", \\, \b, \f, \n, \r, \t, and
// \u00XX in lowercase hex only for the controls without a short one: no \/, no \u for any other character.
enum State : std::uint8_t { text, esc, u1, u2, u3, u4a, u4b };
struct Step {
    std::string_view bytes;
    State to;
};
const std::vector<Step>& steps(State s) {
    static const std::array<std::vector<Step>, 7> table{{
        {},
        {{"\"\\bfnrt", text}, {"u", u1}},
        {{"0", u2}},
        {{"0", u3}},
        {{"0", u4a}, {"1", u4b}},
        {{"01234567bef", text}},
        {{"0123456789abcdef", text}},
    }};
    return table[s];
}

// These bytes as a grammar item: a literal for one, else a character class.
std::string byte_class(std::string_view bytes) {
    if (bytes.size() == 1) {
        return literal(bytes);
    }
    std::string cls;
    for (const char c : bytes) {
        cls += class_char(std::string(1, c));
    }
    return "[" + cls + "]";
}

// The rest of an escape from state s, as grammar text ending in no space; empty from text.
std::string tail(State s) {
    std::string body;
    for (const Step& step : steps(s)) {
        body += (body.empty() ? "" : " | ") + byte_class(step.bytes) + (step.to == text ? "" : " " + tail(step.to));
    }
    return steps(s).size() > 1 ? "( " + body + " )" : body;
}

// The rest of a JSON string in nlohmann's spelling after its opening quote, and an escape after its backslash.
std::string jkesc(GrammarWriter& w) { return w.named("jkesc", tail(esc)); }
std::string jkrest(GrammarWriter& w) {
    const std::string e = jkesc(w);
    return w.named("jkrest", R"(( [^"\\\x00-\x1F] | "\\" )" + e + R"( )* "\"")");
}

// The key of an additional member: a JSON string in nlohmann's spelling (`steps`), other than the declared keys,
// since additionalProperties covers only the keys outside properties. (Were it any string, a declared key would
// open two paths, the declared member and an additional one, which a recursive schema multiplies per level of the
// output, and duplicate or mistyped declared members would pass.) Every key has one such spelling, the one dump()
// gives the declared keys, so an escaped spelling of a declared key (`"\u0061"` for `"a"`) is no key at all here.
// A trie over the declared keys' texts, one rule per node. The alternatives of a node start with disjoint
// terminals: the next byte of a declared key, or any other byte the spelling allows there followed by the rest of
// a string, or the closing quote where no declared key ends. So one stack goes through a key.
std::string other_key(GrammarWriter& w, const std::vector<std::string>& keys) {
    struct Node {
        State state = text;
        bool end = false;
        std::map<std::string, std::size_t> next;  // item: a character, or one byte of an escape
    };
    std::vector<Node> nodes(1);
    for (const std::string& key : keys) {
        const std::string_view body = std::string_view(key).substr(1, key.size() - 2);
        std::size_t at = 0;
        for (std::size_t i = 0; i < body.size();) {
            const State state = nodes[at].state;
            std::size_t n = 1;
            State to = text;
            if (state == text) {
                if (body[i] == '\\') {
                    to = esc;
                } else {
                    const auto c = static_cast<std::uint8_t>(body[i]);
                    n = c < 0x80 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4;  // dump() writes valid UTF-8
                }
            } else {
                const auto& ss = steps(state);
                const auto step = std::ranges::find_if(
                    ss, [&](const Step& s) { return s.bytes.find(body[i]) != std::string_view::npos; });
                if (step == ss.end()) {
                    throw std::logic_error("other_key: a declared key not in dump()'s spelling");
                }
                to = step->to;
            }
            const std::string item(body.substr(i, n));
            i += n;
            const auto it = nodes[at].next.find(item);
            if (it != nodes[at].next.end()) {
                at = it->second;
                continue;
            }
            nodes[at].next.emplace(item, nodes.size());
            at = nodes.size();
            nodes.push_back(Node{to, false, {}});
        }
        nodes[at].end = true;
    }
    const std::string rest = jkrest(w), esc_rule = jkesc(w);
    // Children are made after their parents: name them first.
    std::vector<std::string> names(nodes.size());
    for (std::size_t i = nodes.size(); i-- > 0;) {
        const Node& node = nodes[i];
        std::string body;
        const auto alt = [&](const std::string& a) { body += (body.empty() ? "" : " | ") + a; };
        for (const auto& [item, k] : node.next) {
            alt(literal(item) + " " + names[k]);
        }
        if (node.state == text) {
            std::string cls = R"([^"\\\x00-\x1F)";
            for (const auto& [item, k] : node.next) {
                if (item != "\\") {
                    cls += class_char(item);
                }
            }
            alt(std::format("{}] {}", cls, rest));
            if (!node.next.contains("\\")) {
                alt(std::format(R"("\\" {} {})", esc_rule, rest));
            }
            if (!node.end) {
                alt(R"("\"")");
            }
            names[i] = w.rule(body);
            continue;
        }
        for (const Step& step : steps(node.state)) {
            std::string others;
            for (const char c : step.bytes) {
                if (!node.next.contains(std::string(1, c))) {
                    others += c;
                }
            }
            if (!others.empty()) {
                const std::string t = tail(step.to);
                std::string choice = byte_class(others);
                if (!t.empty()) {
                    choice += ' ';
                    choice += t;
                }
                choice += ' ';
                choice += rest;
                alt(choice);
            }
        }
        names[i] = w.rule(body);
    }
    return w.rule(R"("\"" )" + names[0]);
}

// Up to n more digits, nested as optionals ([0-9] ( [0-9] … )? )?) like jws, so that they are one stack.
std::string more_digits(int n) {
    std::string more;
    for (int k = 0; k < n; ++k) {
        more = more.empty() ? std::string("( [0-9] )?") : std::format("( [0-9] {} )?", more);
    }
    return more;
}

// A JSON number's integer part, without its sign: "0", or 1 to json_int_digits digits with no leading zero.
std::string jint_part() { return R"(( "0" | [1-9] )" + more_digits(json_int_digits - 1) + " )"; }

}  // namespace

std::string jws(GrammarWriter& w) {
    std::string spaces;
    for (int k = 0; k < jws_spaces; ++k) {
        spaces = spaces.empty() ? std::string(R"(( [ \t] )?)") : std::format(R"(( [ \t] {} )?)", spaces);
    }
    return w.named("jws", "\"\\n\"? " + spaces);
}

// A \u escape is a code point outside D800-DFFF, or a high surrogate and then a \u low one: nlohmann's parse (the
// server's check of constrained output) refuses a lone surrogate. The alternatives' first bytes are disjoint.
std::string jstr(GrammarWriter& w) {
    const std::string u = std::format(
        R"("u" ( [0-9a-cA-Ce-fE-F] {0} {0} {0} | [dD] ( [0-7] {0} {0} | [89abAB] {0} {0} "\\" "u" [dD] [c-fC-F] {0} {0} ) ))",
        "[0-9a-fA-F]");
    return w.named("jstr", std::format(R"("\"" ( [^"\\\x00-\x1F] | "\\" ( ["\\/bfnrt] | {} ) )* "\"")", u));
}

std::string jany(GrammarWriter& w) {
    const std::string ws = jws(w), s = jstr(w);
    // jany is named before jobj and jarr use it, so the base rules come out in one order.
    w.named(
        "jnum",
        R"("-"? )" + jint_part() + R"( ( "." [0-9]+ )? ( [eE] [+\-]? [0-9] )" + more_digits(json_exp_digits - 1) +
            " )?");
    w.named("jbool", R"("true" | "false")");
    jnull(w);
    w.named("jany", "jobj | jarr | jstr | jnum | jbool | jnull");
    w.named(
        "jobj",
        "\"{\" " + ws + " ( " + s + " " + ws + " \":\" " + ws + " jany " + ws + " ( \",\" " + ws + " " + s + " " + ws +
            " \":\" " + ws + " jany " + ws + " )* )? \"}\"");
    w.named("jarr", "\"[\" " + ws + " ( jany " + ws + " ( \",\" " + ws + " jany " + ws + " )* )? \"]\"");
    return "jany";
}

const ordered_json* member(const ordered_json& schema, const char* key) {
    if (!schema.is_object()) {
        return nullptr;
    }
    const auto it = schema.find(key);
    return it == schema.end() ? nullptr : &*it;
}

std::string SchemaConverter::root_value() { return loose_ ? jany(w_) : ref("#"); }

std::string SchemaConverter::alternatives(const std::vector<std::string>& names) {
    std::vector<std::string> unique;
    std::set<std::string> seen;
    for (const std::string& n : names) {
        if (seen.insert(n).second) {
            unique.push_back(n);
        }
    }
    if (unique.size() == 1) {
        return unique[0];
    }
    std::string body;
    std::vector<Alt> alts;
    for (const std::string& n : unique) {
        body += (body.empty() ? "" : " | ") + n;
        alts.push_back(Alt{{n}});
    }
    return w_.rule(body, std::move(alts));
}

std::string SchemaConverter::value(const ordered_json& schema) {
    if (loose_ || !schema.is_object() || depth_ >= max_schema_depth) {
        return jany(w_);
    }
    const Nested nested(depth_);
    const auto [kw, v] = keyword(schema);
    std::string base;
    switch (kw) {
        case Keyword::constant: base = too_deep(*v) ? jany(w_) : w_.rule(literal(json_text(*v))); break;
        case Keyword::enumeration: {
            if (too_deep(*v)) {
                base = jany(w_);
                break;
            }
            std::set<std::string> texts;
            std::string body;
            for (const ordered_json& x : *v) {
                std::string text = literal(json_text(x));
                if (!texts.contains(text)) {
                    body += (body.empty() ? "" : " | ") + text;
                    texts.insert(std::move(text));
                }
            }
            base = w_.rule(body);
            break;
        }
        case Keyword::ref: base = ref(v->get<std::string>()); break;
        case Keyword::any_of: {
            std::vector<std::string> names;
            for (const ordered_json& s : *v) {
                names.push_back(value(s));
            }
            base = alternatives(names);
            break;
        }
        case Keyword::type: base = type(schema, v->get<std::string>()); break;
        case Keyword::type_array: {
            std::vector<std::string> names;
            for (const ordered_json& x : *v) {
                names.push_back(x.is_string() ? type(schema, x.get<std::string>()) : jany(w_));
            }
            base = alternatives(names);
            break;
        }
        case Keyword::any: base = jany(w_); break;
    }
    return nullable(schema) ? alternatives({base, jnull(w_)}) : base;
}

std::string SchemaConverter::type(const ordered_json& schema, const std::string& t) {
    if (t == "string") {
        return jstr(w_);
    }
    if (t == "number" || t == "boolean" || t == "null") {
        jany(w_);
        return t == "number" ? "jnum" : t == "boolean" ? "jbool" : "jnull";
    }
    if (t == "integer") {
        return w_.named("jint", R"("-"? )" + jint_part());
    }
    if (t == "object" || t == "array") {
        const std::pair key(&schema, t == "object");
        if (const auto it = shapes_.find(key); it != shapes_.end()) {
            return it->second;
        }
        std::string r = key.second ? object(schema) : array(schema);
        shapes_.emplace(key, r);
        return r;
    }
    return jany(w_);
}

std::string SchemaConverter::object(const ordered_json& schema) {
    const GuardReset reset(guard_);
    const std::string ws = jws(w_), s = jstr(w_), any = jany(w_);
    const ordered_json* props = member(schema, "properties");
    const ordered_json* add = member(schema, "additionalProperties");
    const bool has_props = props && props->is_object();
    const bool add_false = add && add->is_boolean() && !add->get<bool>();
    const bool add_true = add && add->is_boolean() && add->get<bool>();
    std::optional<std::string> extra;  // the values' rule of the members after the declared ones
    if (add && add->is_object()) {
        extra = value(*add);
    } else if (add_true || (!has_props && !add_false)) {
        extra = any;
    }
    if (!has_props) {
        if (add_false) {
            return w_.rule("\"{\" " + ws + " \"}\"");
        }
        if (*extra == any) {
            return "jobj";
        }
    }
    // A member's text, from its key to the whitespace after its value: `"key" jws ":" jws V jws`.
    const auto member_text = [&](const std::string& key_text, const std::string& v) {
        return key_text + " " + ws + " \":\" " + ws + " " + v + " " + ws;
    };
    struct Member {
        std::string text, value;
        bool required = false;
    };
    std::vector<Member> members;
    std::vector<std::string> keys;  // the declared keys' texts
    if (has_props) {
        const ordered_json* req = member(schema, "required");
        for (const auto& [key, sub] : props->items()) {
            bool required = false;
            if (req && req->is_array()) {
                for (const ordered_json& x : *req) {
                    required = required || (x.is_string() && x.get<std::string>() == key);
                }
            }
            const std::string v = value(sub);
            keys.push_back(json_text(ordered_json(key)));
            members.push_back({member_text(literal(keys.back()), v), v, required});
        }
    }
    const std::string extra_key = extra && !keys.empty() ? other_key(w_, keys) : s;
    // tail[j]: the members j.. after an earlier one, each `"," jws member`, the optional ones skippable.
    std::vector<std::string> tail(members.size() + 1);
    tail.back() = extra ? w_.rule("( \",\" " + ws + " " + member_text(extra_key, *extra) + " )*") : w_.rule("\"\"");
    for (std::size_t j = members.size(); j-- > 0;) {
        const Member& m = members[j];
        const std::string next = tail[j + 1];
        const std::string one = std::format(R"("," {} {} {})", ws, m.text, next);
        tail[j] = m.required ? w_.rule(one, {Alt{{m.value, next}}})
                             : w_.rule(std::format("{} | {}", one, next), {Alt{{m.value, next}}, Alt{{next}}});
    }
    // The first member: any declared one up to and including the first required one; with none required, also an
    // additional member or no member at all.
    std::string first;
    std::vector<Alt> alts;
    bool any_required = false;
    for (std::size_t i = 0; i < members.size() && !any_required; ++i) {
        first += (first.empty() ? "" : " | ") + members[i].text + " " + tail[i + 1];
        alts.push_back(Alt{{members[i].value, tail[i + 1]}});
        any_required = members[i].required;
    }
    if (!any_required) {
        if (extra) {
            first += (first.empty() ? "" : " | ") + member_text(extra_key, *extra) + " " + tail.back();
            alts.push_back(Alt{{*extra, tail.back()}});
        }
        first += (first.empty() ? "" : " | ") + std::string("\"\"");
        alts.push_back(Alt{});
    }
    const std::string f = w_.rule(first, std::move(alts));
    return w_.rule("\"{\" " + ws + " " + f + " \"}\"", {Alt{{f}}});
}

std::string SchemaConverter::array(const ordered_json& schema) {
    const GuardReset reset(guard_);
    const std::string ws = jws(w_);
    jany(w_);  // named before the items' rules, so the base rules keep their order
    const ordered_json* items = member(schema, "items");
    if (!items || !items->is_object()) {
        return "jarr";
    }
    const std::string i = value(*items);
    return w_.rule("\"[\" " + ws + " ( " + i + " " + ws + " ( \",\" " + ws + " " + i + " " + ws + " )* )? \"]\"");
}

const ordered_json* SchemaConverter::resolve(const std::string& pointer) const {
    if (pointer.empty() || pointer[0] != '#') {
        return nullptr;  // remote
    }
    const ordered_json* at = &root_;
    std::string_view rest = std::string_view(pointer).substr(1);
    if (rest.empty()) {
        return at;
    }
    if (rest[0] != '/') {
        return nullptr;
    }
    while (!rest.empty()) {
        rest.remove_prefix(1);
        const std::size_t end = rest.find('/');
        const std::string_view raw = rest.substr(0, end);
        rest = end == std::string_view::npos ? std::string_view() : rest.substr(end);
        std::string token;
        for (std::size_t k = 0; k < raw.size(); ++k) {
            if (raw[k] == '~' && k + 1 < raw.size() && (raw[k + 1] == '0' || raw[k + 1] == '1')) {
                token += raw[k + 1] == '0' ? '~' : '/';
                ++k;
            } else {
                token += raw[k];
            }
        }
        if (at->is_object()) {
            const auto it = at->find(token);
            if (it == at->end()) {
                return nullptr;
            }
            at = &*it;
        } else if (
            at->is_array() && !token.empty() && token.find_first_not_of("0123456789") == std::string::npos &&
            token.size() < 10 && std::stoul(token) < at->size()) {
            at = &(*at)[std::stoul(token)];
        } else {
            return nullptr;
        }
    }
    return at;
}

std::string SchemaConverter::ref(const std::string& pointer) {
    // A $ref reached again with no object or array in between would be left recursion (refusal 3): any value, as
    // JSON Schema accepts anything there.
    if (guard_.contains(pointer)) {
        return jany(w_);
    }
    if (const auto it = refs_.find(pointer); it != refs_.end()) {
        return it->second;
    }
    const ordered_json* target = resolve(pointer);
    if (!target) {
        return jany(w_);
    }
    const std::string name = w_.reserve();
    refs_.emplace(pointer, name);
    guard_.insert(pointer);
    const std::string v = value(*target);
    guard_.erase(pointer);
    w_.define(name, v, {Alt{{v}}});
    return name;
}

SchemaConverter::Forms SchemaConverter::forms(const ordered_json& schema) {
    Forms both{true, true, std::nullopt};
    if (!schema.is_object() || depth_ >= max_schema_depth) {
        return both;
    }
    const Nested nested(depth_);
    Forms f;
    // Unions: strings stay literal-only while every string-admitting part is.
    bool free_strings = false;
    std::vector<std::string> literals;
    std::set<std::string> seen;
    const auto add = [&](const Forms& g) {
        f.others = f.others || g.others;
        if (g.strings) {
            f.strings = true;
            if (g.string_literals) {
                for (const std::string& l : *g.string_literals) {
                    if (seen.insert(l).second) {
                        literals.push_back(l);
                    }
                }
            } else {
                free_strings = true;
            }
        }
    };
    const auto literal_forms = [](const ordered_json& x) {
        return x.is_string() ? Forms{true, false, std::vector{x.get<std::string>()}} : Forms{false, true, {}};
    };
    const auto type_forms = [&](const ordered_json& x) {
        if (!x.is_string()) {
            return both;
        }
        const std::string s = x.get<std::string>();
        if (s == "string") {
            return Forms{true, false, std::nullopt};
        }
        static constexpr std::string_view others[] = {"number", "integer", "boolean", "null", "object", "array"};
        for (const std::string_view o : others) {
            if (s == o) {
                return Forms{false, true, std::nullopt};
            }
        }
        return both;
    };
    const auto [kw, v] = keyword(schema);
    switch (kw) {
        case Keyword::constant: add(literal_forms(*v)); break;
        case Keyword::enumeration:
            for (const ordered_json& x : *v) {
                add(literal_forms(x));
            }
            break;
        case Keyword::ref: add(ref_forms(v->get<std::string>())); break;
        case Keyword::any_of:
            for (const ordered_json& s : *v) {
                add(forms(s));
            }
            break;
        case Keyword::type: add(type_forms(*v)); break;
        case Keyword::type_array:
            for (const ordered_json& x : *v) {
                add(type_forms(x));
            }
            break;
        case Keyword::any: add(both); break;
    }
    if (nullable(schema)) {
        f.others = true;
    }
    if (f.strings && !free_strings) {
        f.string_literals = std::move(literals);
    }
    return f;
}

SchemaConverter::Forms SchemaConverter::ref_forms(const std::string& pointer) {
    if (const auto it = ref_forms_.find(pointer); it != ref_forms_.end()) {
        return it->second;
    }
    const ordered_json* target = resolve(pointer);
    if (!target || forms_guard_.contains(pointer)) {
        return {true, true, std::nullopt};
    }
    forms_guard_.insert(pointer);
    Forms f = forms(*target);
    forms_guard_.erase(pointer);
    ref_forms_.emplace(pointer, f);
    return f;
}

}  // namespace ttiom::chat::detail
