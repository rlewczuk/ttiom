// SPDX-License-Identifier: Apache-2.0

#include "passkey.hpp"

#include <stdexcept>
#include <string>
#include <vector>

namespace ttiom::test::engine {

namespace {

// The standard splitmix64's first output for `seed`.
std::uint64_t splitmix64(std::uint64_t seed) {
    std::uint64_t z = seed + 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

// Mohtashami and Jaggi's (Landmark Attention, 2023) task text.
constexpr const char* kIntro =
    "<｜begin▁of▁sentence｜><｜User｜>There is an important piece of information hidden inside a lot of irrelevant "
    "text. Find it and memorize it. I will quiz you about it.\n\n";
constexpr const char* kFiller =
    "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again.\n";
constexpr const char* kQuestion = "\nWhat is the pass key?<｜Assistant｜></think>The pass key is";

}  // namespace

PasskeyPrompt passkey_prompt(
    const Tokenizer& tokenizer, std::uint64_t seed, std::size_t min_tokens, std::size_t max_tokens) {
    PasskeyPrompt p;
    p.passkey = std::to_string(10000 + splitmix64(seed) % 90000);
    const std::vector<TokenId> intro = tokenizer.encode(kIntro);
    const std::vector<TokenId> line =
        tokenizer.encode("The pass key is " + p.passkey + ". Remember it. " + p.passkey + " is the pass key.\n");
    const std::vector<TokenId> filler = tokenizer.encode(kFiller);
    const std::vector<TokenId> question = tokenizer.encode(kQuestion);
    const std::size_t fixed = intro.size() + line.size() + question.size();
    const std::size_t k = min_tokens > fixed ? (min_tokens - fixed + filler.size() - 1) / filler.size() : 0;
    const std::size_t size = fixed + k * filler.size();
    if (size > max_tokens) {
        throw std::invalid_argument(
            "passkey_prompt: no filler count gives " + std::to_string(min_tokens) +
            " <= size <= " + std::to_string(max_tokens) + " (the smallest is " + std::to_string(size) + ")");
    }
    p.tokens.reserve(size);
    p.tokens.insert(p.tokens.end(), intro.begin(), intro.end());
    p.passkey_token = p.tokens.size();
    p.tokens.insert(p.tokens.end(), line.begin(), line.end());
    for (std::size_t i = 0; i < k; ++i) {
        p.tokens.insert(p.tokens.end(), filler.begin(), filler.end());
    }
    p.tokens.insert(p.tokens.end(), question.begin(), question.end());
    return p;
}

}  // namespace ttiom::test::engine
