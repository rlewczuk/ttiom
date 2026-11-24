// SPDX-License-Identifier: Apache-2.0

#include "grammar_check.hpp"

#include <doctest/doctest.h>

#include <string>
#include <variant>

#include "cases.hpp"
#include "grammar/vocab.hpp"

namespace ttiom::test::chat {

namespace {

const ttiom::grammar::Vocabulary& vocabulary() {
    static const ttiom::grammar::Vocabulary v(ttiom::test::grammar::byte_tokens(), ttiom::test::grammar::byte_eos);
    return v;
}

}  // namespace

ttiom::grammar::Matcher matcher_for_text(const std::string& grammar) {
    try {
        return ttiom::grammar::Matcher(ttiom::grammar::compile(grammar, vocabulary()));
    } catch (const ttiom::grammar::GrammarError& e) {
        FAIL("grammar refused at offset " << e.offset() << ": " << e.what() << "\n" << grammar);
        throw;
    }
}

ttiom::grammar::Matcher matcher_for(const ttiom::chat::OutputConstraint& constraint) {
    return matcher_for_text(ttiom::chat::output_grammar(constraint));
}

std::string refusal(ttiom::grammar::Matcher m, const std::string& output) {
    const auto parts = split(output).parts;
    for (std::size_t i = 0; i < parts.size(); ++i) {
        const auto* bytes = std::get_if<std::string>(&parts[i]);
        if (bytes) {
            // Byte by byte, so the refusal names the first refused byte.
            for (std::size_t k = 0; k < bytes->size(); ++k) {
                if (!m.accept_bytes(bytes->substr(k, 1))) {
                    return "item " + std::to_string(i) + " refused at byte " + std::to_string(k) + " of \"" + *bytes +
                           "\"";
                }
            }
        } else if (!m.accept_special(std::get<protocol::Special>(parts[i]).name)) {
            return "item " + std::to_string(i) + " refused: special " + std::get<protocol::Special>(parts[i]).name;
        }
    }
    CHECK(!m.pruned());  // GRAMMAR-BUILD's grammars stay under the parse-stack cap
    return m.accepting() ? "" : "not accepting";
}

}  // namespace ttiom::test::chat
