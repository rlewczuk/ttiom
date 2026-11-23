// SPDX-License-Identifier: Apache-2.0

#include "engine/prompt_check.hpp"

#include <chrono>
#include <cstddef>
#include <exception>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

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
        // Each run of adjacent strings is encoded as one plain text, so where a sender splits a string never
        // changes the ids; only special items become special tokens.
        const auto& parts = std::get<protocol::Parts>(prompt).parts;
        const auto t0 = std::chrono::steady_clock::now();
        std::string run;
        std::size_t run_start = 0;
        const auto flush = [&]() -> std::optional<std::string> {
            if (run.empty()) {
                return std::nullopt;
            }
            try {
                const auto ids = codec.encode_plain(run);
                c.ids.insert(c.ids.end(), ids.begin(), ids.end());
            } catch (const std::exception& e) {
                return "parts[" + std::to_string(run_start) + "]: " + e.what();
            } catch (...) {
                return "parts[" + std::to_string(run_start) + "]: an unknown exception";
            }
            run.clear();
            return std::nullopt;
        };
        for (std::size_t i = 0; i < parts.size(); ++i) {
            if (const auto* str = std::get_if<std::string>(&parts[i])) {
                if (run.empty()) {
                    run_start = i;
                }
                run += *str;
                continue;
            }
            if (auto error = flush()) {
                return bad(std::move(*error));
            }
            const auto& name = std::get<protocol::Special>(parts[i]).name;
            const auto id = codec.special(name);
            if (!id) {
                return bad("parts[" + std::to_string(i) + "]: \"" + name + "\" is not a special token");
            }
            c.ids.push_back(*id);
        }
        if (auto error = flush()) {
            return bad(std::move(*error));
        }
        c.tokenize_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (c.ids.empty()) {
            return bad("parts: no tokens");
        }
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

GrammarCheck check_grammar(std::string_view text, const grammar::Vocabulary& vocabulary, bool masked_sampling) {
    const auto t0 = std::chrono::steady_clock::now();
    GrammarCheck c;
    if (!masked_sampling) {
        c.refusal = "grammar: the backend has no masked sampling";
    } else {
        try {
            c.grammar = grammar::compile(text, vocabulary);
        } catch (const grammar::GrammarError& e) {
            c.refusal = std::string("grammar: ") + e.what() + " at byte " + std::to_string(e.offset());
        }
    }
    c.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return c;
}

grammar::Vocabulary make_vocabulary(const Codec& codec, const ModelInfo& info) {
    std::vector<grammar::Token> tokens;
    tokens.reserve(static_cast<std::size_t>(info.vocab));
    for (std::int32_t id = 0; id < info.vocab; ++id) {
        tokens.push_back({.bytes = codec.token_bytes(id), .special = codec.is_special(id)});
    }
    return {std::move(tokens), info.eos};
}

}  // namespace ttiom::engine::detail
