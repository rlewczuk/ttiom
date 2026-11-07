// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <memory>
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
    virtual std::unique_ptr<PieceDecoder> decoder() const = 0;
};

// FakeBackend's codec: ids 0, 1, 2 are <｜begin▁of▁sentence｜>, <｜end▁of▁sentence｜>, <｜▁pad▁｜> (the real
// model's), id 3 + b is byte b; vocabulary 259.
class ByteCodec final : public Codec {
public:
    std::vector<std::int32_t> encode(std::string_view text) const override;
    std::unique_ptr<PieceDecoder> decoder() const override;
};

class TokenizerCodec final : public Codec {
public:
    explicit TokenizerCodec(Tokenizer);
    const Tokenizer& tokenizer() const { return tokenizer_; }
    std::vector<std::int32_t> encode(std::string_view text) const override;
    std::unique_ptr<PieceDecoder> decoder() const override;

private:
    Tokenizer tokenizer_;
};

}  // namespace ttiom::engine
