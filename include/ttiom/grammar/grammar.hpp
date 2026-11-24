// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

// The grammar engine of constrained decoding: the grammar language of docs/ENGINE-JSONL.md § Grammars, compiled
// against a vocabulary, matched token by token, with the per-token mask the engine puts on the logits.
// Vocabulary and Grammar are cheap-to-copy handles over immutable shared data: their const members, compile and
// separate Matchers may run from any threads at once; one Matcher is used by one thread at a time.
namespace ttiom::grammar {

namespace detail {
struct VocabularyImpl;
struct GrammarImpl;
using Stack = std::vector<std::uint32_t>;  // element positions, the top (always a terminal) at the back
struct Pending {                           // the bytes of an incomplete UTF-8 character
    std::uint32_t value = 0;               // its bits so far
    std::uint32_t lo = 0, hi = 0;          // the code points it can still complete to
    std::uint8_t remaining = 0;            // continuation bytes still missing; 0: nothing pending
};
}  // namespace detail

class Grammar;

// What one id stands for: a plain token's bytes (possibly partial UTF-8), or a special token's text.
struct Token {
    std::string bytes;
    bool special = false;
};

class Vocabulary {
public:
    // id = index; eos is the EOS id, a special. std::invalid_argument for two specials with the same text, a
    // special with empty text, or an eos that is no special id.
    Vocabulary(std::vector<Token> tokens, std::int32_t eos);
    std::size_t size() const;
    std::size_t words() const;  // ⌈size / 64⌉, the length of a mask
    std::int32_t eos() const;

private:
    friend class Matcher;
    friend class Grammar;
    friend Grammar compile(std::string_view, const Vocabulary&);
    std::shared_ptr<const detail::VocabularyImpl> impl_;
};

// A refused grammar: the byte offset of the fault in the grammar text and a one-line message.
class GrammarError : public std::runtime_error {
public:
    GrammarError(std::size_t offset, const std::string& message);
    std::size_t offset() const { return offset_; }

private:
    std::size_t offset_;
};

// Made only by compile.
class Grammar {
private:
    Grammar() = default;
    friend class Matcher;
    friend Grammar compile(std::string_view, const Vocabulary&);
    std::shared_ptr<const detail::GrammarImpl> impl_;
};

// Throws GrammarError for every refusal of docs/ENGINE-JSONL.md § Grammars.
Grammar compile(std::string_view text, const Vocabulary& vocabulary);

// A position in a Grammar's language, starting at the beginning of root. Every accept is all or nothing: on false
// the state is unchanged.
class Matcher {
public:
    explicit Matcher(const Grammar& grammar);

    // Bit id % 64 of word id / 64 is set iff accept(id) would return true now; bits past size() are 0.
    // std::invalid_argument unless bits.size() is the vocabulary's words(). EOS is never set (see accepting()).
    void mask(std::span<std::uint64_t> bits) const;
    // std::out_of_range outside the vocabulary.
    bool accept(std::int32_t id);
    // The same item-wise, for text without token ids: bytes, or the special token whose text is `text`.
    bool accept_bytes(std::string_view bytes);
    bool accept_special(std::string_view text);
    // The items so far are a complete root: EOS is allowed here.
    bool accepting() const;
    // A step of this Matcher hit the parse-stack cap (docs/ENGINE-JSONL.md § Grammars, Masked sampling): its sets
    // are then a deterministic subset, the masks a non-empty subset of the exact ones. Sticky; copied with the
    // Matcher.
    bool pruned() const { return pruned_; }

private:
    bool accept_special_id(std::int32_t id);

    Grammar grammar_;
    std::vector<detail::Stack> stacks_;  // sorted, deduplicated; the empty stack is a complete root
    detail::Pending pending_;
    bool pruned_ = false;
};

}  // namespace ttiom::grammar
