// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "ttiom/engine/backend.hpp"
#include "ttiom/engine/codec.hpp"
#include "ttiom/grammar/grammar.hpp"
#include "ttiom/protocol/request.hpp"
#include "ttiom/protocol/version.hpp"

// The prompt checks of docs/ENGINE-JSONL.md § Prompts, the same for a generate's admission and a count.
namespace ttiom::engine::detail {

struct PromptRejection {
    protocol::ErrorCode code;  // bad_request or context_length_exceeded
    std::string message;
    std::int64_t prompt_tokens = 0;  // N for context_length_exceeded, else 0
};

struct PromptCheck {
    std::vector<std::int32_t> ids;  // the prompt's tokens when it passes
    std::optional<PromptRejection> rejection;
    double tokenize_ms = 0;  // the encoding's, 0 for a tokens prompt
};

// Whether a request's rejection with `code` writes a stderr `error` beside its final: every code but
// context_length_exceeded and unsupported_grammar, which are a final only (docs/ENGINE-JSONL.md § Error codes).
inline bool has_stderr_error(protocol::ErrorCode code) {
    return code != protocol::ErrorCode::context_length_exceeded && code != protocol::ErrorCode::unsupported_grammar;
}

// Encodes a text or parts prompt, checks the ids against info.vocab and N against `limit` (L); never throws for a bad
// prompt (an exception from encode is a bad_request naming the field).
PromptCheck check_prompt(const protocol::Prompt&, const Codec&, const ModelInfo&, std::int64_t limit);

struct GrammarCheck {
    std::optional<grammar::Grammar> grammar;  // compiled; else `refusal` is the unsupported_grammar message
    std::string refusal;
    double ms = 0;  // grammar_ms
};

// The compile after the prompt checks (docs/ENGINE-JSONL.md § Grammars), on the reader or at admission. Without
// masked sampling nothing is compiled. Throws only what is not a GrammarError.
GrammarCheck check_grammar(std::string_view text, const grammar::Vocabulary&, bool masked_sampling);

// The Vocabulary of ids 0 .. info.vocab − 1 (token_bytes, is_special) with info.eos.
grammar::Vocabulary make_vocabulary(const Codec&, const ModelInfo&);

}  // namespace ttiom::engine::detail
