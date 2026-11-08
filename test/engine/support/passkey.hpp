// SPDX-License-Identifier: Apache-2.0

// The 128K-context passkey prompt (002-ENGINE/ENGINE/LONG-CONTEXT): built in memory from the tokenizer, its
// pieces encoded one by one and their ids concatenated, so the length is exact and no 130K-token encode runs.

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "ttiom/tokenizer.hpp"

namespace ttiom::test::engine {

struct PasskeyPrompt {
    std::vector<TokenId> tokens;
    std::string passkey;        // 5 decimal digits
    std::size_t passkey_token;  // index in tokens of the passkey line's first token
};

// Deterministic in (tokenizer, seed). Throws std::invalid_argument if no filler count gives
// min_tokens <= size <= max_tokens.
PasskeyPrompt passkey_prompt(
    const Tokenizer& tokenizer,
    std::uint64_t seed = 0,
    std::size_t min_tokens = 130'000,
    std::size_t max_tokens = 131'056);

}  // namespace ttiom::test::engine
