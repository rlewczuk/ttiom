// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <string>
#include <utility>
#include <vector>

#include "ttiom/chat/output_constraint.hpp"
#include "ttiom/grammar/grammar.hpp"

// The output grammars' test side: output_grammar's text compiled by ttiom_grammar on the ByteCodec-shaped test
// vocabulary (test/grammar/vocab.hpp), and outputs fed to it item by item.
namespace ttiom::test::chat {

// OutputConstraint shapes: clang's -Wmissing-designated-field-initializers (in -Wextra) refuses designated
// initializers that leave fields out, so the tests build constraints with these and set further members.
inline ttiom::chat::OutputConstraint json_content(ttiom::chat::ordered_json schema) {
    ttiom::chat::OutputConstraint c;
    c.json = std::move(schema);
    return c;
}
inline ttiom::chat::OutputConstraint with_calls(
    ttiom::chat::OutputConstraint::Calls calls, std::vector<ttiom::chat::ConstraintTool> tools = {}) {
    ttiom::chat::OutputConstraint c;
    c.calls = calls;
    c.tools = std::move(tools);
    return c;
}
inline ttiom::chat::OutputConstraint with_reasoning(ttiom::chat::OutputConstraint c) {
    c.reasoning = true;
    return c;
}

// The compiled grammar of the constraint. A GrammarError fails the test case, naming the offset and the text.
ttiom::grammar::Matcher matcher_for(const ttiom::chat::OutputConstraint& constraint);
ttiom::grammar::Matcher matcher_for_text(const std::string& grammar);

// "" when the output (split on encoding.py's specials, cases.hpp `split`) is accepted item by item and ends
// accepting; else which item was refused, or "not accepting".
std::string refusal(ttiom::grammar::Matcher m, const std::string& output);
inline bool accepts(const ttiom::chat::OutputConstraint& c, const std::string& output) {
    return refusal(matcher_for(c), output).empty();
}

}  // namespace ttiom::test::chat
