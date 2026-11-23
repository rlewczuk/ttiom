// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "ttiom/engine/backend.hpp"
#include "ttiom/engine/codec.hpp"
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

// Until the engine compiles grammars, it refuses every one after the prompt checks (§ Grammars).
inline constexpr std::string_view no_grammar_support = "grammar: this engine supports no grammar";

// Encodes a text or parts prompt, checks the ids against info.vocab and N against `limit` (L); never throws for a bad
// prompt (an exception from encode is a bad_request naming the field).
PromptCheck check_prompt(const protocol::Prompt&, const Codec&, const ModelInfo&, std::int64_t limit);

}  // namespace ttiom::engine::detail
