// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "ttiom/tokenizer.hpp"

// Text to ids and ids to text pieces, as Tokenizer and Tokenizer::Decoder do.
namespace ttiom::engine {

// push returns the newly final text: complete UTF-8 characters, U+FFFD for bytes that can no longer form one, ""
// while a character is incomplete (at most 3 bytes held back); flush the rest, as U+FFFD. A special token renders
// as its text. push throws std::out_of_range on an id outside the vocabulary.
struct PieceDecoder {
    virtual ~PieceDecoder() = default;
    virtual std::string push(std::int32_t id) = 0;
    virtual std::string flush() = 0;
};

class Codec {  // const members thread-safe; a decoder must not outlive its codec
public:
    virtual ~Codec() = default;
    // Special texts become their ids; no BOS. std::invalid_argument on invalid UTF-8.
    virtual std::vector<std::int32_t> encode(std::string_view text) const = 0;
    // No special text is matched; no BOS. std::invalid_argument on invalid UTF-8.
    virtual std::vector<std::int32_t> encode_plain(std::string_view text) const = 0;
    // The id of the special token whose text is exactly `text`.
    virtual std::optional<std::int32_t> special(std::string_view text) const = 0;
    // std::out_of_range outside the vocabulary.
    virtual bool is_special(std::int32_t id) const = 0;
    // The bytes the id stands for (possibly partial UTF-8), a special token's text; std::out_of_range outside the
    // vocabulary.
    virtual std::string token_bytes(std::int32_t id) const = 0;
    virtual std::unique_ptr<PieceDecoder> decoder() const = 0;
};

// FakeBackend's codec: ids 0, 1, 2 are <｜begin▁of▁sentence｜>, <｜end▁of▁sentence｜>, <｜▁pad▁｜> (the real
// model's), id 3 + b is byte b, ids 259-265 are <｜User｜>, <｜Assistant｜>, <｜System｜>, <｜latest_reminder｜>,
// <think>, </think>, ｜DSML｜ (the chat template's); these ten are its special tokens.
class ByteCodec final : public Codec {
public:
    static constexpr std::int32_t vocab = 266;
    std::vector<std::int32_t> encode(std::string_view text) const override;
    std::vector<std::int32_t> encode_plain(std::string_view text) const override;
    std::optional<std::int32_t> special(std::string_view text) const override;
    bool is_special(std::int32_t id) const override;
    std::string token_bytes(std::int32_t id) const override;
    std::unique_ptr<PieceDecoder> decoder() const override;
};

class TokenizerCodec final : public Codec {
public:
    explicit TokenizerCodec(Tokenizer);
    const Tokenizer& tokenizer() const { return tokenizer_; }
    std::vector<std::int32_t> encode(std::string_view text) const override;
    std::vector<std::int32_t> encode_plain(std::string_view text) const override;
    std::optional<std::int32_t> special(std::string_view text) const override;  // an added token of either type
    bool is_special(std::int32_t id) const override;                            // Tokenizer::is_added
    std::string token_bytes(std::int32_t id) const override;                    // Tokenizer::token_bytes
    std::unique_ptr<PieceDecoder> decoder() const override;

private:
    Tokenizer tokenizer_;
};

}  // namespace ttiom::engine
