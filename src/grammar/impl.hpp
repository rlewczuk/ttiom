// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "grammar/utf8.hpp"
#include "ttiom/grammar/grammar.hpp"

namespace ttiom::grammar::detail {

// The byte trie of the plain tokens: node 0 is the root (the empty prefix). A node's children are
// edges[edge_begin, edge_end), sorted by byte; its tokens (whose bytes end here) ids[id_begin, id_end).
struct TrieNode {
    std::uint32_t edge_begin = 0, edge_end = 0;
    std::uint32_t id_begin = 0, id_end = 0;
};

struct TrieEdge {
    std::uint8_t byte = 0;
    std::uint32_t child = 0;
};

struct VocabularyImpl {
    std::vector<Token> tokens;
    std::int32_t eos = 0;
    std::size_t words = 0;
    std::unordered_map<std::string, std::int32_t> specials;  // text → id
    std::vector<TrieNode> nodes;
    std::vector<TrieEdge> edges;
    std::vector<std::int32_t> ids;
    // Per pending class (utf8.hpp): the plain tokens whose bytes keep pending + bytes valid UTF-8, with at most
    // an incomplete character at the end.
    std::array<std::vector<std::uint64_t>, pending_classes> any_text;
};

enum class ElemType : std::uint8_t { end, cls, special, ref };

struct Elem {
    ElemType type = ElemType::end;
    bool any_text = false;    // a class of every code point under * or + (both copies of x+ → x x*)
    std::uint32_t value = 0;  // class index, special id or rule index
    std::size_t offset = 0;   // in the grammar text, for refusals
};

using Ranges = std::vector<std::pair<std::uint32_t, std::uint32_t>>;  // sorted, disjoint, no surrogates

struct Rule {
    std::vector<std::uint32_t> alts;  // the first element of each alternative; each runs to an `end`
    std::size_t offset = 0;
};

struct GrammarImpl {
    Vocabulary vocabulary;
    std::vector<Elem> elems;
    std::vector<Ranges> classes;
    std::vector<Rule> rules;
    std::vector<Stack> initial;  // the expanded start of root
};

bool class_has(const Ranges& r, std::uint32_t cp);
bool class_meets(const Ranges& r, std::uint32_t lo, std::uint32_t hi);

struct StackHash {
    std::size_t operator()(const Stack& s) const noexcept {
        std::uint64_t h = 14695981039346656037ull;  // FNV-1a over the positions
        for (const std::uint32_t x : s) {
            h = (h ^ x) * 1099511628211ull;
        }
        return static_cast<std::size_t>(h);
    }
};

// A stack set whose storage is reused: items[0, n) are the stacks, the rest keep their capacity.
struct StackSet {
    std::vector<Stack> items;
    std::size_t n = 0;
    Stack spare;                                // expand's scratch
    std::unordered_set<Stack, StackHash> seen;  // expand's scratch: the stacks one call has reached

    Stack& push() {  // its contents are unspecified
        if (n == items.size()) {
            items.emplace_back();
        }
        return items[n++];
    }
    std::span<const Stack> view() const { return {items.data(), n}; }
};

// The most stacks one set holds (docs/ENGINE-JSONL.md § Grammars: refusal 7 at the start, Masked sampling's
// deterministic subset later): ambiguity that nests (a ::= b "x" | b "y", chained) doubles them per level.
constexpr std::size_t max_stacks = 4096;

// Replaces every Ref/End top of the stacks in `work` by what they expand to and appends the results (terminal
// tops, or the empty stack) to `out`. Empties `work`. A stack reached again in the same call is dropped (past a
// few expansions), so the work is bounded by the distinct stacks, not by the paths to them; `out` may still hold
// duplicates, which sort_unique removes. Returns true when it stopped at the cap: `out` already held max_stacks
// results (raw, duplicates counted) and another was reached; the rest of `work` is dropped.
[[nodiscard]] bool expand(const GrammarImpl& g, StackSet& work, StackSet& out);
void sort_unique(StackSet& stacks);

}  // namespace ttiom::grammar::detail
