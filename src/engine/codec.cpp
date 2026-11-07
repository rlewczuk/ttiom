// SPDX-License-Identifier: Apache-2.0

#include "ttiom/engine/codec.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "tokenizer/unicode.h"
#include "tokenizer/utf8.hpp"

namespace ttiom::engine {

namespace {

// ByteCodec's ids 0, 1, 2: the real model's BOS, EOS and pad texts (tokenizer.json).
constexpr std::array<std::string_view, 3> special_texts = {
    "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜▁pad▁｜>"};
constexpr std::int32_t byte_offset = 3;
constexpr std::int32_t byte_vocab = 259;

// The same steps as Tokenizer::Decoder: append the token's bytes, emit what is final.
class BytePieceDecoder final : public PieceDecoder {
public:
    std::string push(std::int32_t id) override {
        if (id < 0 || id >= byte_vocab) {
            throw std::out_of_range("ByteCodec: token ID " + std::to_string(id) + " is outside the vocabulary");
        }
        if (id < byte_offset) {
            pending_ += special_texts[static_cast<std::size_t>(id)];
        } else {
            pending_ += static_cast<char>(id - byte_offset);
        }
        std::string out;
        pending_.erase(0, tokenizer_detail::append_lossy_utf8(pending_, out, false));
        return out;
    }

    std::string flush() override {
        std::string out;
        tokenizer_detail::append_lossy_utf8(pending_, out, true);
        pending_.clear();
        return out;
    }

private:
    std::string pending_;
};

class TokenizerPieceDecoder final : public PieceDecoder {
public:
    explicit TokenizerPieceDecoder(const Tokenizer& tokenizer) : decoder_(tokenizer) {}
    std::string push(std::int32_t id) override { return decoder_.push(id); }
    std::string flush() override { return decoder_.flush(); }

private:
    Tokenizer::Decoder decoder_;
};

}  // namespace

std::vector<std::int32_t> ByteCodec::encode(std::string_view text) const {
    for (std::size_t offset = 0; offset < text.size();) {
        const std::size_t at = offset;
        try {
            tokenizer_detail::unicode_cpt_from_utf8(text, offset);
        } catch (const std::invalid_argument&) {
            throw std::invalid_argument("ByteCodec::encode: invalid UTF-8 at byte " + std::to_string(at));
        }
    }
    std::vector<std::int32_t> ids;
    for (std::size_t i = 0; i < text.size();) {
        bool special = false;
        for (std::size_t s = 0; s < special_texts.size(); ++s) {
            if (text.substr(i).starts_with(special_texts[s])) {
                ids.push_back(static_cast<std::int32_t>(s));
                i += special_texts[s].size();
                special = true;
                break;
            }
        }
        if (!special) {
            ids.push_back(byte_offset + static_cast<unsigned char>(text[i]));
            ++i;
        }
    }
    return ids;
}

std::unique_ptr<PieceDecoder> ByteCodec::decoder() const { return std::make_unique<BytePieceDecoder>(); }

TokenizerCodec::TokenizerCodec(Tokenizer tokenizer) : tokenizer_(std::move(tokenizer)) {}

std::vector<std::int32_t> TokenizerCodec::encode(std::string_view text) const { return tokenizer_.encode(text); }

std::unique_ptr<PieceDecoder> TokenizerCodec::decoder() const {
    return std::make_unique<TokenizerPieceDecoder>(tokenizer_);
}

}  // namespace ttiom::engine
