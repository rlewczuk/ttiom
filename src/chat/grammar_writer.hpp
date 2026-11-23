// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <map>
#include <string>
#include <string_view>
#include <vector>

// The rule writer behind output_grammar: protocol 3 grammar text (docs/ENGINE-JSONL.md § Grammars) as an ordered
// rule table with generated names.
//
// The rules it is given must keep ttiom_grammar's stack set small (GRAMMAR r-002 R2-1: ambiguity nested in the left
// corner, `a ::= b "x" | b "y"` over n levels, gives 2^n stacks). Every caller keeps these invariants:
//  1. Left-corner nesting is one level deep. A rule that sits at the left corner of a sequence with a continuation
//     after it (`i jws ( "," … )*` in an array, `jany jws …` in jobj and jarr, `key jws ":" …` of an additional
//     member) has only alternatives that start with a terminal, or lone references to rules that end at such
//     rules (an anyOf over value rules, a $ref). Value rules are of these two kinds. So ambiguity never nests in
//     the left corner (no `a ::= b "x" | b "y"` over levels), and the initial expansion stays linear in the leaves.
//  2. JSON values have no outer whitespace: exactly one `jws` goes between two adjacent JSON tokens, never two
//     nullable items in a row, and no nullable item under `*` / `+`.
//  3. Shared prefixes are factored: every invoke and every parameter shares one opening rule, then the names.
//  4. Identical bodies are one rule (rule() memoizes), and alternative lists are deduplicated by rule name.
//  5. Bounded whitespace is nested optionals, one stack, not a run of `?`s.
namespace ttiom::chat::detail {

// The limits of docs/ENGINE-JSONL.md § Grammars, refusal 7.
inline constexpr std::size_t max_grammar_bytes = 1'048'576;
inline constexpr std::size_t max_grammar_rules = 16'384;
inline constexpr int max_group_nesting = 64;

// What one alternative of a rule needs to match a finite text (the rules it always goes through), for the check of
// refusal 5 that the writer runs over its own table.
struct Alt {
    std::vector<std::string> needs;
};

class GrammarWriter {
public:
    // The name of a rule with this body (one per distinct body). `alts` describes it for the checks; the default is
    // one alternative needing nothing (a rule built only from terminals or from rules that are always productive).
    std::string rule(const std::string& body, std::vector<Alt> alts = {Alt{}});
    // A rule with a fixed name (the base rules); defined once, later calls return the name.
    std::string named(const std::string& name, const std::string& body, std::vector<Alt> alts = {Alt{}});
    // A name now, its body later (recursive rules).
    std::string reserve();
    void define(const std::string& name, const std::string& body, std::vector<Alt> alts);

    // `root ::= body` first, then the rules in the order they were made.
    std::string text(const std::string& root_body) const;
    std::size_t rules() const { return rules_.size() + 1; }
    // A rule that matches no finite text (refusal 5). Left recursion (refusal 3) is avoided by construction: the
    // converter turns a $ref cycle that consumes nothing into any value.
    bool unproductive() const;

private:
    struct Rule {
        std::string name, body;
        std::vector<Alt> alts;
    };
    std::size_t index(const std::string& name) const;

    std::vector<Rule> rules_;
    std::map<std::string, std::size_t> by_name_;
    std::map<std::string, std::string> by_body_;
    std::size_t next_ = 0;
};

// A client string as a grammar byte string: valid UTF-8 kept raw, `"` and `\` escaped, controls as \xHH.
// std::invalid_argument for invalid UTF-8.
std::string literal(std::string_view s);

}  // namespace ttiom::chat::detail
