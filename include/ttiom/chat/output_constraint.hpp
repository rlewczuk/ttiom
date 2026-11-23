// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <nlohmann/json.hpp>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

// What a Request's output may be, and the grammar text (docs/ENGINE-JSONL.md § Grammars) that sends it to the
// engine: free reasoning up to </think>, the content (free text or a JSON value of a JSON Schema), and the DSML
// calls block of encoding.py with the declared tools and their typed arguments.
namespace ttiom::chat {

using ordered_json = nlohmann::ordered_json;

struct ConstraintTool {
    std::string name;         // as rendered in `invoke name` (qualified, ns::name)
    ordered_json parameters;  // the tool's parameters JSON Schema; null: none declared
};

struct OutputConstraint {
    bool reasoning = false;              // free text, then the special `</think>`, before the rest
    std::optional<ordered_json> json{};  // content: nullopt free text, else this JSON Schema
    enum class Calls : std::uint8_t { none, optional, required } calls = Calls::none;
    std::vector<ConstraintTool> tools{};      // the invoke names; non-empty unless calls is none
    std::optional<std::string> first_tool{};  // a fixed first invoke, one of tools
    bool single_invoke = false;               // at most one invoke
};

// The grammar text (protocol 3, docs/ENGINE-JSONL.md); the same constraint gives the same text, byte for byte.
// Throws std::invalid_argument for an inconsistent constraint (calls without tools, first_tool not in tools) and for
// a client string that is not valid UTF-8. A grammar over the protocol's limits is loosened (every schema becomes any
// JSON value); one still over them is returned as built, for the engine to refuse.
std::string output_grammar(const OutputConstraint& constraint);

}  // namespace ttiom::chat
