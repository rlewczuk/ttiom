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
    return o;
}

json to_json(const Score& s) { return {{"type", "score"}, {"id", s.id}, {"tokens", s.tokens}}; }

json to_json(const Count& c) {
    json o{{"type", "count"}, {"id", c.id}};
    write_prompt(o, c.prompt);
    return o;
}

json to_json(const Cancel& c) { return {{"type", "cancel"}, {"id", c.id}}; }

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

double read_number(const json& v, const char* field) {
    if (!v.is_number()) {
        bad(field, "not a number");
    }
    return v.get<double>();
}

std::int64_t read_integer(const json& v, const char* field) {
    if (!v.is_number_integer()) {
        bad(field, "not an integer");
    }
    const auto i = detail::integer_in(v, std::numeric_limits<std::int64_t>::min(), int64_max);
    if (!i) {
        bad(field, "out of range, beyond 2^63-1");
    }
    return *i;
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

struct Kind {
    std::string_view type;
    std::vector<std::string_view> fields;  // besides type and id
};

const std::array<Kind, 3> kinds{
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
         "grammar"}},
    Kind{"score", {"tokens"}},
    Kind{"count", {"text", "tokens", "parts"}}};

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
    if (type && (*type == "score" || *type == "count")) {
        r.seed = 0;
    } else if (const auto seed = o.find("seed"); seed != o.end()) {
        r.seed = seed->is_number_unsigned() ? seed->get<std::uint64_t>() : 0;
    }
    const Kind* kind = nullptr;
    if (type) {
        const auto it = std::find_if(kinds.begin(), kinds.end(), [&](const Kind& k) { return k.type == *type; });
        kind = it != kinds.end() ? &*it : nullptr;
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
        return Request{read_count(o, std::move(id), limits)};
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
                [](const Cancel&) {}},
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
