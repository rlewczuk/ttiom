// SPDX-License-Identifier: Apache-2.0

#include "engine/prompt_check.hpp"

#include <chrono>
#include <exception>
#include <string>
#include <utility>
#include <variant>

namespace ttiom::engine::detail {

PromptCheck check_prompt(
    const protocol::Prompt& prompt, const Codec& codec, const ModelInfo& info, std::int64_t limit) {
    PromptCheck c;
    const auto bad = [&](std::string message) {
        c.rejection = PromptRejection{.code = protocol::ErrorCode::bad_request, .message = std::move(message)};
        return c;
    };
    if (const auto* t = std::get_if<protocol::Text>(&prompt)) {
        const auto t0 = std::chrono::steady_clock::now();
        try {
            c.ids = codec.encode(t->text);
        } catch (const std::exception& e) {
            return bad(std::string("text: ") + e.what());
        } catch (...) {
            return bad("text: an unknown exception");
        }
        c.tokenize_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (c.ids.empty()) {
            return bad("text: no tokens");
        }
    } else if (const auto* ids = std::get_if<protocol::Tokens>(&prompt)) {
        c.ids = ids->ids;
    } else {
        return bad("parts: not supported");  // until 003-SERVER/PROMPT-PARTS
    }
    for (const std::int32_t id : c.ids) {
        if (id >= info.vocab) {
            return bad(
                "tokens: id " + std::to_string(id) + " is outside the vocabulary of " + std::to_string(info.vocab));
        }
    }
    const auto n = static_cast<std::int64_t>(c.ids.size());
    if (n >= limit) {
        c.rejection = PromptRejection{
            .code = protocol::ErrorCode::context_length_exceeded,
            .message = "prompt: " + std::to_string(n) + " tokens reach the context of " + std::to_string(limit),
            .prompt_tokens = n};
    }
    return c;
}

}  // namespace ttiom::engine::detail
