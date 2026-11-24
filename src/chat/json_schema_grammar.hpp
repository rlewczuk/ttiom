// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <map>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "chat/grammar_writer.hpp"
#include "ttiom/chat/output_constraint.hpp"

// The JSON Schema converter of output_grammar: a schema of the subset (spec § JSON Schema converter) as grammar
// rules of its JSON values, with no outer whitespace. Unknown keywords only loosen it.
namespace ttiom::chat::detail {

// Bounded whitespace between JSON tokens: at most one \n, then at most this many spaces or tabs, nested as
// optionals ("\n"? ( [ \t] ( [ \t] … )? )?) so that it is one stack, not up to this many.
inline constexpr int jws_spaces = 20;
static_assert(jws_spaces + 2 < max_group_nesting, "jws's nesting stays within the grammar's group limit");

// Bounds of a JSON number's integer part and exponent (the fraction is unbounded): the largest value is < 1e119,
// under double's 1.8e308, so nlohmann's parse (the server's check of constrained output) never refuses one.
inline constexpr int json_int_digits = 19;
inline constexpr int json_exp_digits = 2;
static_assert(json_int_digits + 2 < max_group_nesting, "a number's nesting stays within the grammar's group limit");

// Schemas nested deeper than this (through $refs too) are any JSON value below it: the converter recurses once per
// level, and so do copying and dump() of a json value (src/protocol/event.cpp's max_depth).
inline constexpr int max_schema_depth = 256;

// The member of a JSON object, or nullptr (also when schema is not an object).
const ordered_json* member(const ordered_json& schema, const char* key);

// The base rules, written on first use.
std::string jws(GrammarWriter& w);
std::string jstr(GrammarWriter& w);
std::string jany(GrammarWriter& w);

// The schemas reached from one root (a content schema, or one tool's parameters): its local $refs become one rule
// each.
class SchemaConverter {
public:
    // loose: every schema is any JSON value (the grammar over a limit, or unproductive).
    SchemaConverter(GrammarWriter& w, const ordered_json& root, bool loose) : w_(w), root_(root), loose_(loose) {}

    // The rule of the root schema's values.
    std::string root_value();
    // The rule of a sub-schema's values ($ref against the root).
    std::string value(const ordered_json& schema);

    // What a tool parameter's schema admits: strings (with only these literal values, when string_literals is set)
    // and non-strings.
    struct Forms {
        bool strings = false;
        bool others = false;
        std::optional<std::vector<std::string>> string_literals;
    };
    Forms forms(const ordered_json& schema);

private:
    std::string ref(const std::string& pointer);
    const ordered_json* resolve(const std::string& pointer) const;
    std::string object(const ordered_json& schema);
    std::string array(const ordered_json& schema);
    std::string type(const ordered_json& schema, const std::string& t);
    std::string alternatives(const std::vector<std::string>& names);
    Forms ref_forms(const std::string& pointer);

    // Counts the nesting of value() and forms() calls.
    class Nested {
    public:
        explicit Nested(int& depth) : depth_(++depth) {}
        ~Nested() { --depth_; }
        Nested(const Nested&) = delete;
        Nested& operator=(const Nested&) = delete;

    private:
        int& depth_;
    };

    GrammarWriter& w_;
    const ordered_json& root_;
    bool loose_;
    std::map<std::string, std::string> refs_;  // pointer → rule
    // The objects' and arrays' rules by schema node (true: object), so that a node is walked once however many
    // paths reach it (type arrays naming one type twice).
    std::map<std::pair<const ordered_json*, bool>, std::string> shapes_;
    std::map<std::string, Forms> ref_forms_;  // pointer → forms
    int depth_ = 0;
    // The $refs entered since the last object or array: one reached again would be a left-recursive rule.
    std::set<std::string> guard_;
    std::set<std::string> forms_guard_;
};

}  // namespace ttiom::chat::detail
