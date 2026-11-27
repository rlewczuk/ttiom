// SPDX-License-Identifier: Apache-2.0

#include "ttiom/protocol/request.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <nlohmann/json.hpp>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "json_util.hpp"

namespace ttiom::protocol {

namespace {

using nlohmann::json;

template <class... F>
struct Overloaded : F... {
    using F::operator()...;
};

void write_prompt(json& o, const Prompt& p) {
    std::visit(
        Overloaded{
            [&](const Text& t) { o["text"] = t.text; },
            [&](const Tokens& t) { o["tokens"] = t.ids; },
            [&](const Parts& ps) {
                json a = json::array();
                for (const Part& part : ps.parts) {
                    std::visit(
                        Overloaded{
                            [&](const std::string& s) { a.push_back(s); },
                            [&](const Special& s) { a.push_back(json{{"special", s.name}}); }},
                        part);
                }
                o["parts"] = std::move(a);
            }},
        p);
}

template <class T>
void write_optional(json& o, const char* key, const std::optional<T>& v) {
    if (v) {
        o[key] = *v;
    }
}

// An engaged Ttl writes its seconds, an engaged nullopt writes null.
void write_ttl(json& o, const std::optional<Ttl>& ttl) {
    if (ttl) {
        o["ttl_s"] = *ttl ? json(**ttl) : json(nullptr);
    }
}

json to_json(const Segment& s) {
    json o{{"end", s.end}, {"kind", s.kind}};
    write_optional(o, "message", s.message);
    write_optional(o, "tool", s.tool);
    return o;
}

json to_json(const GenerateCache& c) {
    json o = json::object();
    write_optional(o, "entry", c.entry);
    write_optional(o, "group", c.group);
    write_optional(o, "parent", c.parent);
    write_ttl(o, c.ttl_s);
    write_optional(o, "history_end", c.history_end);
    if (!c.marks.empty()) {
        o["marks"] = c.marks;
    }
    if (!c.segments.empty()) {
        json a = json::array();
        for (const Segment& seg : c.segments) {
            a.push_back(to_json(seg));
        }
        o["segments"] = std::move(a);
    }
    return o;
}

json to_json(const Generate& g) {
    json o{{"type", "generate"}, {"id", g.id}};
    write_prompt(o, g.prompt);
    write_optional(o, "temperature", g.temperature);
    write_optional(o, "top_p", g.top_p);
    write_optional(o, "top_k", g.top_k);
    write_optional(o, "seed", g.seed);
    write_optional(o, "max_tokens", g.max_tokens);
    if (!g.stop.empty()) {
        o["stop"] = g.stop;
    }
    write_optional(o, "ignore_eos", g.ignore_eos);
    write_optional(o, "grammar", g.grammar);
    if (g.cache) {
        o["cache"] = to_json(*g.cache);
    }
    return o;
}

json to_json(const Score& s) { return {{"type", "score"}, {"id", s.id}, {"tokens", s.tokens}}; }

json to_json(const Count& c) {
    json o{{"type", "count"}, {"id", c.id}};
    write_prompt(o, c.prompt);
    return o;
}

json to_json(const Cancel& c) { return {{"type", "cancel"}, {"id", c.id}}; }

json to_json(const CacheStats& c) { return {{"type", "cache.stats"}, {"id", c.id}}; }

json to_json(const CacheGet& c) { return {{"type", "cache.get"}, {"id", c.id}, {"entry", c.entry}}; }

json to_json(const CacheDelete& c) { return {{"type", "cache.delete"}, {"id", c.id}, {"entry", c.entry}}; }

json to_json(const CachePut& c) {
    json o{{"type", "cache.put"}, {"id", c.id}, {"entry", c.entry}};
    write_optional(o, "from", c.from);
    write_ttl(o, c.ttl_s);
    return o;
}

json to_json(const CheckRender& c) {
    json o{{"type", "cache.check_render"}, {"id", c.id}, {"entry", c.entry}};
    write_prompt(o, c.prompt);
    return o;
}

// The first failing field of a request, thrown by the field checks and caught by parse() and check().
struct Fault {
    ErrorCode code;
    std::string field;
    std::string reason;
    std::optional<std::int64_t> prompt_tokens{};
};

[[noreturn]] void bad(std::string field, std::string reason) {
    throw Fault{ErrorCode::bad_request, std::move(field), std::move(reason)};
}

constexpr std::int64_t int32_max = std::numeric_limits<std::int32_t>::max();
constexpr std::int64_t int64_max = std::numeric_limits<std::int64_t>::max();
constexpr const char* token_range = "not an integer in 0..2^31-1";

std::string range(std::int64_t min, std::int64_t max) {
    return "out of range " + std::to_string(min) + ".." + std::to_string(max);
}

// The range checks of a field's value, shared by parse() (after reading the JSON) and check() (on a built request),
// so that the two give the same first fault. Each runs where parse() reads its field.

void check_token_ids(const std::vector<std::int32_t>& ids) {
    if (std::any_of(ids.begin(), ids.end(), [](std::int32_t t) { return t < 0; })) {
        bad("tokens", token_range);
    }
}

void check_prompt(const Prompt& p) {
    if (const auto* t = std::get_if<Tokens>(&p)) {
        if (t->ids.empty()) {
            bad("tokens", "empty");
        }
        check_token_ids(t->ids);
    } else if (const auto* ps = std::get_if<Parts>(&p); ps && ps->parts.empty()) {
        bad("parts", "empty");
    }
}

void check_temperature(double t) {
    if (!std::isfinite(t)) {
        bad("temperature", "not finite");
    }
    if (t < 0) {
        bad("temperature", "negative");
    }
}

void check_top_p(double p) {
    if (!std::isfinite(p)) {
        bad("top_p", "not finite");
    }
    if (!(p > 0 && p <= 1)) {
        bad("top_p", "outside (0, 1]");
    }
}

void check_top_k(std::int64_t k) {
    if (k < 0 || k > int32_max) {
        bad("top_k", range(0, int32_max));
    }
}

void check_max_tokens(std::int64_t n) {
    if (n < 1) {
        bad("max_tokens", range(1, int64_max));
    }
}

void check_stop_count(std::size_t n) {
    if (n > max_stop_strings) {
        bad("stop", std::to_string(n) + " strings, more than 16");
    }
}

void check_stop_item(std::size_t i, const std::string& s) {
    if (s.empty()) {
        bad("stop[" + std::to_string(i) + "]", "not a non-empty string");
    }
}

void check_grammar(const std::string& grammar) {
    if (grammar.empty()) {
        bad("grammar", "empty");
    }
}

// Once grammar and ignore_eos are valid on their own (§ Requests).
void check_grammar_with(const Generate& g) {
    if (g.grammar && g.ignore_eos == true) {
        bad("grammar", "not with ignore_eos");
    }
}

// A tokens prompt of N >= L tokens; text and parts prompts are counted by the engine.
void check_length(const Prompt& p, const Limits& limits) {
    if (const auto* t = std::get_if<Tokens>(&p)) {
        const auto n = static_cast<std::int64_t>(t->ids.size());
        if (n >= limits.context_length) {
            throw Fault{
                ErrorCode::context_length_exceeded,
                "prompt",
                std::to_string(n) + " tokens reach the context of " + std::to_string(limits.context_length),
                n};
        }
    }
}

void check_forms(int forms) {
    if (forms == 0) {
        bad("prompt", "none of text, tokens and parts given, exactly one is required");
    }
    if (forms > 1) {
        bad("prompt", std::to_string(forms) + " of text, tokens and parts given, exactly one is allowed");
    }
}

void check_score_count(std::size_t size, const Limits& limits) {
    const auto n = static_cast<std::int64_t>(size);
    if (n < 2) {
        bad("tokens", std::to_string(n) + " tokens, a score request needs at least 2");
    }
    if (n > limits.context_length) {
        bad("tokens", std::to_string(n) + " tokens pass context_length " + std::to_string(limits.context_length));
    }
}

// Prompt Cache names (Entries, Groups, tools): 1-256 code points of the string as serialize() writes it.
constexpr std::size_t max_name_code_points = 256, max_kind_code_points = 64, max_marks = 64;

void check_name(const std::string& field, const std::string& name, std::size_t max = max_name_code_points) {
    const std::size_t n = detail::code_points(detail::replaced(name));
    if (n < 1 || n > max) {
        bad(field, std::to_string(n) + " characters, not 1-" + std::to_string(max));
    }
}

// An Entry a driver may create: not an anonymous Entry's name.
void check_creatable(const std::string& field, const std::string& name) {
    check_name(field, name);
    if (name.front() == '~') {
        bad(field, "starts with ~, the mark of an anonymous Entry");
    }
}

void check_ttl(const std::string& field, const Ttl& ttl) {
    if (ttl && *ttl < 1) {
        bad(field, range(1, int64_max));
    }
}

// The items a boundary counts: parts items or token ids; nullopt for a text prompt, which takes none.
std::optional<std::int64_t> boundary_items(const Prompt& p) {
    if (const auto* t = std::get_if<Tokens>(&p)) {
        return static_cast<std::int64_t>(t->ids.size());
    }
    if (const auto* ps = std::get_if<Parts>(&p)) {
        return static_cast<std::int64_t>(ps->parts.size());
    }
    return std::nullopt;
}

std::int64_t needs_items(const std::string& field, const Prompt& p) {
    const auto n = boundary_items(p);
    if (!n) {
        bad(field, "needs a parts or tokens prompt");
    }
    return *n;
}

void check_boundary(const std::string& field, std::int64_t b, std::int64_t items) {
    if (b < 1 || b > items) {
        bad(field, range(1, items));
    }
}

void check_mark_count(std::size_t n) {
    if (n > max_marks) {
        bad("cache.marks", std::to_string(n) + " marks, more than 64");
    }
}

// Mark i after mark i - 1 (prev, absent for the first).
void check_mark(std::size_t i, std::int64_t b, std::optional<std::int64_t> prev, std::int64_t items) {
    const std::string field = "cache.marks[" + std::to_string(i) + "]";
    check_boundary(field, b, items);
    if (prev && b <= *prev) {
        bad(field, "not after the mark before it");
    }
}

std::string segment_field(std::size_t i, const char* key) { return "cache.segments[" + std::to_string(i) + "]." + key; }

void check_segment_end(std::size_t i, std::int64_t end, std::optional<std::int64_t> prev, std::int64_t items) {
    const std::string field = segment_field(i, "end");
    check_boundary(field, end, items);
    if (prev && end <= *prev) {
        bad(field, "not after the end before it");
    }
}

void check_segment_message(std::size_t i, std::int64_t message) {
    if (message < 0) {
        bad(segment_field(i, "message"), range(0, int64_max));
    }
}

void check_segment_kind(std::size_t i, const std::string& kind) {
    check_name(segment_field(i, "kind"), kind, max_kind_code_points);
}

void check_segment_tool(std::size_t i, const std::string& tool) { check_name(segment_field(i, "tool"), tool); }

void check_last_segment(std::size_t n, std::int64_t end, std::int64_t items) {
    if (end != items) {
        bad(segment_field(n - 1, "end"),
            std::to_string(end) + ", not the prompt's " + std::to_string(items) + " items");
    }
}

// A built cache object, in the order parse() reads it (§ Prompt Cache).
void check_cache(const GenerateCache& c, const Prompt& p) {
    if (c.entry) {
        check_creatable("cache.entry", *c.entry);
    }
    if (c.group) {
        check_name("cache.group", *c.group);
    }
    if (c.parent) {
        check_name("cache.parent", *c.parent);
    }
    if (c.ttl_s) {
        check_ttl("cache.ttl_s", *c.ttl_s);
    }
    if (c.history_end) {
        check_boundary("cache.history_end", *c.history_end, needs_items("cache.history_end", p));
    }
    if (!c.marks.empty()) {
        const std::int64_t items = needs_items("cache.marks", p);
        check_mark_count(c.marks.size());
        for (std::size_t i = 0; i < c.marks.size(); ++i) {
            check_mark(i, c.marks[i], i ? std::optional(c.marks[i - 1]) : std::nullopt, items);
        }
    }
    if (!c.segments.empty()) {
        const std::int64_t items = needs_items("cache.segments", p);
        for (std::size_t i = 0; i < c.segments.size(); ++i) {
            const Segment& seg = c.segments[i];
            check_segment_end(i, seg.end, i ? std::optional(c.segments[i - 1].end) : std::nullopt, items);
            if (seg.message) {
                check_segment_message(i, *seg.message);
            }
            check_segment_kind(i, seg.kind);
            if (seg.tool) {
                check_segment_tool(i, *seg.tool);
            }
        }
        check_last_segment(c.segments.size(), c.segments.back().end, items);
    }
}

void check_put_source(const CachePut& c) {
    if (!c.from && !c.ttl_s) {
        bad("from", "missing, and no ttl_s");
    }
}

// Readers: a field's JSON type (and the range of its C++ type), then its range check.

std::vector<std::int32_t> read_ids(const json& a) {
    std::vector<std::int32_t> ids;
    ids.reserve(a.size());
    for (const json& t : a) {
        const auto i = detail::integer_in(t, std::numeric_limits<std::int32_t>::min(), int32_max);
        if (!i) {
            bad("tokens", token_range);
        }
        ids.push_back(static_cast<std::int32_t>(*i));
    }
    return ids;
}

Part read_part(const json& item, const std::string& field) {
    if (item.is_string()) {
        return item.get<std::string>();
    }
    if (!item.is_object()) {
        bad(field, "not a string or an object");
    }
    const auto it = item.find("special");
    if (item.size() != 1 || it == item.end()) {
        bad(field, "not an object with exactly the key special");
    }
    if (!it->is_string()) {
        bad(field + ".special", "not a string");
    }
    return Special{it->get<std::string>()};
}

// text, tokens and parts, in that order; the number of forms given.
int read_prompt(const json& o, Prompt& prompt) {
    int forms = 0;
    if (const auto it = o.find("text"); it != o.end()) {
        if (!it->is_string()) {
            bad("text", "not a string");
        }
        prompt = Text{it->get<std::string>()};
        ++forms;
    }
    if (const auto it = o.find("tokens"); it != o.end()) {
        if (!it->is_array()) {
            bad("tokens", "not an array");
        }
        prompt = Tokens{read_ids(*it)};
        check_prompt(prompt);
        ++forms;
    }
    if (const auto it = o.find("parts"); it != o.end()) {
        if (!it->is_array()) {
            bad("parts", "not an array");
        }
        Parts ps;
        for (std::size_t i = 0; i < it->size(); ++i) {
            ps.parts.push_back(read_part((*it)[i], "parts[" + std::to_string(i) + "]"));
        }
        prompt = std::move(ps);
        check_prompt(prompt);
        ++forms;
    }
    return forms;
}

double read_number(const json& v, const std::string& field) {
    if (!v.is_number()) {
        bad(field, "not a number");
    }
    return v.get<double>();
}

std::int64_t read_integer(const json& v, const std::string& field) {
    if (!v.is_number_integer()) {
        bad(field, "not an integer");
    }
    const auto i = detail::integer_in(v, std::numeric_limits<std::int64_t>::min(), int64_max);
    if (!i) {
        bad(field, "out of range, beyond 2^63-1");
    }
    return *i;
}

std::string read_string(const json& v, const std::string& field) {
    if (!v.is_string()) {
        bad(field, "not a string");
    }
    return v.get<std::string>();
}

Ttl read_ttl(const json& v, const std::string& field) {
    if (v.is_null()) {
        return std::nullopt;
    }
    if (!v.is_number_integer()) {
        bad(field, "not an integer or null");
    }
    const Ttl ttl = read_integer(v, field);
    check_ttl(field, ttl);
    return ttl;
}

std::vector<Segment> read_segments(const json& a, std::int64_t items) {
    std::vector<Segment> out;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const json& item = a[i];
        if (!item.is_object()) {
            bad("cache.segments[" + std::to_string(i) + "]", "not an object");
        }
        for (const auto& kv : item.items()) {
            if (kv.key() != "end" && kv.key() != "message" && kv.key() != "kind" && kv.key() != "tool") {
                bad(segment_field(i, kv.key().c_str()), "unknown field");
            }
        }
        Segment seg;
        const auto end = item.find("end");
        if (end == item.end()) {
            bad(segment_field(i, "end"), "missing");
        }
        seg.end = read_integer(*end, segment_field(i, "end"));
        check_segment_end(i, seg.end, out.empty() ? std::nullopt : std::optional(out.back().end), items);
        if (const auto it = item.find("message"); it != item.end()) {
            seg.message = read_integer(*it, segment_field(i, "message"));
            check_segment_message(i, *seg.message);
        }
        const auto kind = item.find("kind");
        if (kind == item.end()) {
            bad(segment_field(i, "kind"), "missing");
        }
        seg.kind = read_string(*kind, segment_field(i, "kind"));
        check_segment_kind(i, seg.kind);
        if (const auto it = item.find("tool"); it != item.end()) {
            seg.tool = read_string(*it, segment_field(i, "tool"));
            check_segment_tool(i, *seg.tool);
        }
        out.push_back(std::move(seg));
    }
    if (!out.empty()) {
        check_last_segment(out.size(), out.back().end, items);
    }
    return out;
}

// generate.cache, once the prompt has exactly one form.
GenerateCache read_cache(const json& v, const Prompt& prompt) {
    if (!v.is_object()) {
        bad("cache", "not an object");
    }
    constexpr std::array<std::string_view, 7> keys{
        "entry", "group", "parent", "ttl_s", "history_end", "marks", "segments"};
    for (const auto& item : v.items()) {
        if (std::find(keys.begin(), keys.end(), item.key()) == keys.end()) {
            bad("cache." + item.key(), "unknown field");
        }
    }
    GenerateCache c;
    if (const auto it = v.find("entry"); it != v.end()) {
        c.entry = read_string(*it, "cache.entry");
        check_creatable("cache.entry", *c.entry);
    }
    if (const auto it = v.find("group"); it != v.end()) {
        c.group = read_string(*it, "cache.group");
        check_name("cache.group", *c.group);
    }
    if (const auto it = v.find("parent"); it != v.end()) {
        c.parent = read_string(*it, "cache.parent");
        check_name("cache.parent", *c.parent);
    }
    if (const auto it = v.find("ttl_s"); it != v.end()) {
        c.ttl_s = read_ttl(*it, "cache.ttl_s");
    }
    if (const auto it = v.find("history_end"); it != v.end()) {
        const std::int64_t items = needs_items("cache.history_end", prompt);
        c.history_end = read_integer(*it, "cache.history_end");
        check_boundary("cache.history_end", *c.history_end, items);
    }
    if (const auto it = v.find("marks"); it != v.end()) {
        if (!it->is_array()) {
            bad("cache.marks", "not an array");
        }
        if (!it->empty()) {
            const std::int64_t items = needs_items("cache.marks", prompt);
            check_mark_count(it->size());
            for (std::size_t i = 0; i < it->size(); ++i) {
                const std::int64_t b = read_integer((*it)[i], "cache.marks[" + std::to_string(i) + "]");
                check_mark(i, b, c.marks.empty() ? std::nullopt : std::optional(c.marks.back()), items);
                c.marks.push_back(b);
            }
        }
    }
    if (const auto it = v.find("segments"); it != v.end()) {
        if (!it->is_array()) {
            bad("cache.segments", "not an array");
        }
        if (!it->empty()) {
            c.segments = read_segments(*it, needs_items("cache.segments", prompt));
        }
    }
    return c;
}

Generate read_generate(const json& o, std::string id, const Limits& limits) {
    Generate g{.id = std::move(id)};
    const int forms = read_prompt(o, g.prompt);
    if (const auto it = o.find("temperature"); it != o.end()) {
        g.temperature = read_number(*it, "temperature");
        check_temperature(*g.temperature);
    }
    if (const auto it = o.find("top_p"); it != o.end()) {
        g.top_p = read_number(*it, "top_p");
        check_top_p(*g.top_p);
    }
    if (const auto it = o.find("top_k"); it != o.end()) {
        const std::int64_t k = read_integer(*it, "top_k");
        check_top_k(k);
        g.top_k = static_cast<std::int32_t>(k);
    }
    if (const auto it = o.find("seed"); it != o.end()) {
        if (!it->is_number_unsigned()) {
            bad("seed", "not an integer in 0..2^64-1");
        }
        g.seed = it->get<std::uint64_t>();
    }
    if (const auto it = o.find("max_tokens"); it != o.end()) {
        g.max_tokens = read_integer(*it, "max_tokens");
        check_max_tokens(*g.max_tokens);
    }
    if (const auto it = o.find("stop"); it != o.end()) {
        if (!it->is_array()) {
            bad("stop", "not an array");
        }
        check_stop_count(it->size());
        for (std::size_t i = 0; i < it->size(); ++i) {
            const json& s = (*it)[i];
            if (!s.is_string()) {
                bad("stop[" + std::to_string(i) + "]", "not a non-empty string");
            }
            g.stop.push_back(s.get<std::string>());
            check_stop_item(i, g.stop.back());
        }
    }
    if (const auto it = o.find("ignore_eos"); it != o.end()) {
        if (!it->is_boolean()) {
            bad("ignore_eos", "not a boolean");
        }
        g.ignore_eos = it->get<bool>();
    }
    if (const auto it = o.find("grammar"); it != o.end()) {
        if (!it->is_string()) {
            bad("grammar", "not a string");
        }
        g.grammar = it->get<std::string>();
        check_grammar(*g.grammar);
    }
    check_grammar_with(g);
    check_forms(forms);
    if (const auto it = o.find("cache"); it != o.end()) {
        g.cache = read_cache(*it, g.prompt);
    }
    check_length(g.prompt, limits);
    return g;
}

Score read_score(const json& o, std::string id, const Limits& limits) {
    const auto it = o.find("tokens");
    if (it == o.end()) {
        bad("tokens", "missing");
    }
    if (!it->is_array()) {
        bad("tokens", "not an array");
    }
    Score s{.id = std::move(id), .tokens = read_ids(*it)};
    check_token_ids(s.tokens);
    check_score_count(s.tokens.size(), limits);
    return s;
}

Count read_count(const json& o, std::string id, const Limits& limits) {
    Count c{.id = std::move(id)};
    check_forms(read_prompt(o, c.prompt));
    check_length(c.prompt, limits);
    return c;
}

std::string read_entry(const json& o) {
    const auto it = o.find("entry");
    if (it == o.end()) {
        bad("entry", "missing");
    }
    std::string entry = read_string(*it, "entry");
    check_name("entry", entry);
    return entry;
}

CachePut read_put(const json& o, std::string id) {
    CachePut c{.id = std::move(id), .entry = read_entry(o)};
    check_creatable("entry", c.entry);
    if (const auto it = o.find("from"); it != o.end()) {
        c.from = read_string(*it, "from");
        check_name("from", *c.from);
    }
    if (const auto it = o.find("ttl_s"); it != o.end()) {
        c.ttl_s = read_ttl(*it, "ttl_s");
    }
    check_put_source(c);
    return c;
}

CheckRender read_check_render(const json& o, std::string id) {
    CheckRender c{.id = std::move(id), .entry = read_entry(o)};
    check_forms(read_prompt(o, c.prompt));  // no length check: the engine checks the Entry first
    return c;
}

struct Kind {
    std::string_view type;
    std::vector<std::string_view> fields;  // besides type and id
};

const std::array<Kind, 8> kinds{
    Kind{
        "generate",
        {"text",
         "tokens",
         "parts",
         "temperature",
         "top_p",
         "top_k",
         "seed",
         "max_tokens",
         "stop",
         "ignore_eos",
         "grammar",
         "cache"}},
    Kind{"score", {"tokens"}},
    Kind{"count", {"text", "tokens", "parts"}},
    Kind{"cache.stats", {}},
    Kind{"cache.get", {"entry"}},
    Kind{"cache.put", {"entry", "from", "ttl_s"}},
    Kind{"cache.delete", {"entry"}},
    Kind{"cache.check_render", {"entry", "text", "tokens", "parts"}}};

bool blank(std::string_view line) {
    return std::all_of(line.begin(), line.end(), [](char c) { return c == ' ' || c == '\t' || c == '\r'; });
}

std::optional<std::string> id_problem(std::string_view id) {
    const std::size_t n = detail::code_points(id);
    if (n < 1 || n > max_id_code_points) {
        return "id: " + std::to_string(n) + " characters, not 1-128";
    }
    return std::nullopt;
}

Rejection rejection(ErrorCode code, std::string field, std::string message) {
    return Rejection{.code = code, .field = std::move(field), .message = std::move(message)};
}

// A fault's rejection of a request with a usable id.
Rejection with_fault(Rejection r, Fault f) {
    r.code = f.code;
    r.message = f.field + ": " + f.reason;
    r.field = std::move(f.field);
    r.prompt_tokens = f.prompt_tokens;
    return r;
}

Parsed parse_object(const json& o, const Limits& limits) {
    const auto id_it = o.find("id");
    if (id_it == o.end()) {
        return rejection(ErrorCode::bad_request, "id", "id: missing");
    }
    if (!id_it->is_string()) {
        return rejection(ErrorCode::bad_request, "id", "id: not a string");
    }
    std::string id = id_it->get<std::string>();
    if (auto problem = id_problem(id)) {
        return rejection(ErrorCode::bad_request, "id", std::move(*problem));
    }
    const auto type_it = o.find("type");
    const std::string* type =
        type_it != o.end() && type_it->is_string() ? &type_it->get_ref<const std::string&>() : nullptr;
    if (type && *type == "cancel") {
        for (const auto& item : o.items()) {
            if (item.key() != "type" && item.key() != "id") {
                Rejection r = rejection(ErrorCode::bad_request, item.key(), item.key() + ": unknown field in a cancel");
                r.id = std::move(id);
                return r;
            }
        }
        return Request{Cancel{std::move(id)}};
    }
    Rejection r{.code = ErrorCode::bad_request, .id = id, .final = true};
    const Kind* kind = nullptr;
    if (type) {
        const auto it = std::find_if(kinds.begin(), kinds.end(), [&](const Kind& k) { return k.type == *type; });
        kind = it != kinds.end() ? &*it : nullptr;
    }
    if (kind && kind->type != "generate") {
        r.seed = 0;
    } else if (const auto seed = o.find("seed"); seed != o.end()) {
        r.seed = seed->is_number_unsigned() ? seed->get<std::uint64_t>() : 0;
    }
    if (!kind) {
        r.field = "type";
        r.message = type_it == o.end() ? "type: missing" : !type ? "type: not a string" : "type: unknown " + *type;
        return r;
    }
    for (const auto& item : o.items()) {
        if (item.key() != "type" && item.key() != "id" &&
            std::find(kind->fields.begin(), kind->fields.end(), item.key()) == kind->fields.end()) {
            r.field = item.key();
            r.message = item.key() + ": unknown field";
            return r;
        }
    }
    try {
        if (kind->type == "generate") {
            return Request{read_generate(o, std::move(id), limits)};
        }
        if (kind->type == "score") {
            return Request{read_score(o, std::move(id), limits)};
        }
        if (kind->type == "count") {
            return Request{read_count(o, std::move(id), limits)};
        }
        if (kind->type == "cache.stats") {
            return Request{CacheStats{std::move(id)}};
        }
        if (kind->type == "cache.get") {
            return Request{CacheGet{.id = std::move(id), .entry = read_entry(o)}};
        }
        if (kind->type == "cache.delete") {
            return Request{CacheDelete{.id = std::move(id), .entry = read_entry(o)}};
        }
        if (kind->type == "cache.put") {
            return Request{read_put(o, std::move(id))};
        }
        return Request{read_check_render(o, std::move(id))};
    } catch (Fault& f) {
        return with_fault(std::move(r), std::move(f));
    }
}

}  // namespace

std::string joined(const Parts& p) {
    std::string out;
    for (const Part& part : p.parts) {
        out += std::visit(
            Overloaded{[](const std::string& s) { return s; }, [](const Special& s) { return s.name; }}, part);
    }
    return out;
}

Parsed parse(std::string_view line, const Limits& limits) {
    if (blank(line)) {
        return Blank{};
    }
    json o;
    try {
        o = json::parse(line);
    } catch (const json::exception& e) {
        return rejection(ErrorCode::bad_json, "", std::string("not JSON: ") + e.what());
    }
    if (!o.is_object()) {
        return rejection(ErrorCode::bad_json, "", "not a JSON object");
    }
    return parse_object(o, limits);
}

std::optional<Rejection> check(const Request& request, const Limits& limits) {
    std::string id = detail::replaced(std::visit([](const auto& r) -> const std::string& { return r.id; }, request));
    if (auto problem = id_problem(id)) {
        return rejection(ErrorCode::bad_request, "id", std::move(*problem));
    }
    if (std::holds_alternative<Cancel>(request)) {
        return std::nullopt;
    }
    const auto* g = std::get_if<Generate>(&request);
    Rejection r{.code = ErrorCode::bad_request, .id = std::move(id), .final = true};
    r.seed = g ? g->seed : std::optional<std::uint64_t>(0);
    try {
        std::visit(
            Overloaded{
                [&](const Generate& x) {
                    check_prompt(x.prompt);
                    if (x.temperature) {
                        check_temperature(*x.temperature);
                    }
                    if (x.top_p) {
                        check_top_p(*x.top_p);
                    }
                    if (x.top_k) {
                        check_top_k(*x.top_k);
                    }
                    if (x.max_tokens) {
                        check_max_tokens(*x.max_tokens);
                    }
                    check_stop_count(x.stop.size());
                    for (std::size_t i = 0; i < x.stop.size(); ++i) {
                        check_stop_item(i, x.stop[i]);
                    }
                    if (x.grammar) {
                        check_grammar(*x.grammar);
                    }
                    check_grammar_with(x);
                    if (x.cache) {
                        check_cache(*x.cache, x.prompt);
                    }
                    check_length(x.prompt, limits);
                },
                [&](const Score& x) {
                    check_token_ids(x.tokens);
                    check_score_count(x.tokens.size(), limits);
                },
                [&](const Count& x) {
                    check_prompt(x.prompt);
                    check_length(x.prompt, limits);
                },
                [](const Cancel&) {},
                [](const CacheStats&) {},
                [](const CacheGet& x) { check_name("entry", x.entry); },
                [](const CacheDelete& x) { check_name("entry", x.entry); },
                [](const CachePut& x) {
                    check_creatable("entry", x.entry);
                    if (x.from) {
                        check_name("from", *x.from);
                    }
                    if (x.ttl_s) {
                        check_ttl("ttl_s", *x.ttl_s);
                    }
                    check_put_source(x);
                },
                [](const CheckRender& x) {
                    check_name("entry", x.entry);
                    check_prompt(x.prompt);
                }},
            request);
    } catch (Fault& f) {
        return with_fault(std::move(r), std::move(f));
    }
    return std::nullopt;
}

std::string serialize(const Request& r) {
    return detail::line_of(std::visit([](const auto& x) { return to_json(x); }, r));
}

}  // namespace ttiom::protocol
