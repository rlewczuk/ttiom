// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ttiom {

namespace gguf {
class Reader;
}

using TokenId = std::int32_t;

// DeepSeek-V4.1's byte-level BPE tokenizer, matching HF `tokenizers` token for
// token. Immutable after construction: encode, decode and the lookups may run
// from several threads at once. Movable, not copyable.
class Tokenizer {
public:
    // GGUF token types 1, 3 and 4; added tokens are the last two.
    enum class TokenType : std::uint8_t { normal, control, user_defined };

    // Reads tokenizer.ggml.{model,pre,tokens,token_type,merges,bos_token_id,eos_token_id}.
    // Throws std::runtime_error unless model == "gpt2" and pre == "joyai-llm",
    // and for inconsistent tables.
    explicit Tokenizer(const gguf::Reader& shard);
    ~Tokenizer();
    Tokenizer(Tokenizer&&) noexcept;
    Tokenizer& operator=(Tokenizer&&) noexcept;
    Tokenizer(const Tokenizer&) = delete;
    Tokenizer& operator=(const Tokenizer&) = delete;

    // Added tokens (CONTROL or USER_DEFINED) in the text become their IDs; the rest is
    // pre-tokenized and BPE-merged. Adds no BOS/EOS. Throws std::invalid_argument on invalid UTF-8.
    std::vector<TokenId> encode(std::string_view text) const;
    // The whole text pre-tokenized and BPE-merged: no added token is matched, so its
    // text stays plain. Adds no BOS/EOS. Throws std::invalid_argument on invalid UTF-8.
    std::vector<TokenId> encode_plain(std::string_view text) const;
    // Equals HF decode(ids, skip_special_tokens=False). Throws std::out_of_range on a bad ID.
    std::string decode(std::span<const TokenId> ids) const;

    std::size_t vocab_size() const;
    std::string_view token_text(TokenId id) const;  // the vocabulary string as in the GGUF
    std::string token_bytes(TokenId id) const;      // the bytes it stands for (may be partial UTF-8)
    TokenType token_type(TokenId id) const;
    bool is_added(TokenId id) const;                           // CONTROL or USER_DEFINED
    std::optional<TokenId> find(std::string_view text) const;  // exact vocabulary lookup
    TokenId bos() const;
    TokenId eos() const;

    // Streaming decode of one sequence. Keeps a reference to its Tokenizer.
    class Decoder {
    public:
        explicit Decoder(const Tokenizer& tokenizer);
        // The newly final text: complete characters, and U+FFFD for bytes that can no
        // longer form one. "" while a character is incomplete; at most 3 bytes are held back.
        std::string push(TokenId id);
        std::string flush();  // what is left at end of stream

    private:
        const Tokenizer* tokenizer_;
        std::string pending_;
    };

private:
    struct Impl;
    std::unique_ptr<const Impl> impl_;
};

// The byte offset in `text` from which appending text can change its JoyAI pre-tokens (the pre-tokenizer of
// Tokenizer, the only one it accepts): the start of the last pre-token, or, when the text ends in whitespace-only
// pre-tokens, the first of those (`\s*[\r\n]+` re-splits a whitespace run when a line break follows). Every
// pre-token before it, hence every token, is the same in text + any suffix. 0 for "". Throws
// std::invalid_argument on invalid UTF-8.
std::size_t join_start(std::string_view text);

}  // namespace ttiom
