// SPDX-License-Identifier: Apache-2.0

#include "ttiom/engine/codec.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "tokenizer/utf8.hpp"

namespace ttiom::engine {

namespace {

struct SpecialText {
    std::string_view text;
    std::int32_t id;
};

// ByteCodec's special tokens: the real model's BOS, EOS and pad texts (tokenizer.json), then the texts the chat
// template writes. None is a prefix of another, so encode may take the first that matches.
constexpr std::array<SpecialText, 10> specials = {{
    {"<｜begin▁of▁sentence｜>", 0},
    {"<｜end▁of▁sentence｜>", 1},
    {"<｜▁pad▁｜>", 2},
    {"<｜User｜>", 259},
    {"<｜Assistant｜>", 260},
    {"<｜System｜>", 261},
    {"<｜latest_reminder｜>", 262},
    {"<think>", 263},
    {"</think>", 264},
    {"｜DSML｜", 265},
}};
constexpr std::int32_t byte_offset = 3;
constexpr std::int32_t first_template_id = byte_offset + 256;
static_assert(first_template_id + 7 == ByteCodec::vocab);

void check_byte_id(std::int32_t id) {
    if (id < 0 || id >= ByteCodec::vocab) {
        throw std::out_of_range("ByteCodec: token ID " + std::to_string(id) + " is outside the vocabulary");
    }
}

bool is_byte_id(std::int32_t id) { return id >= byte_offset && id < first_template_id; }

std::string_view special_text(std::int32_t id) {
    for (const auto& s : specials) {
        if (s.id == id) {
            return s.text;
        }
    }
    throw std::logic_error("ByteCodec: no special text for id " + std::to_string(id));
}

// The same steps as Tokenizer::Decoder: append the token's bytes, emit what is final.
class BytePieceDecoder final : public PieceDecoder {
public:
    std::string push(std::int32_t id) override {
        check_byte_id(id);
        if (is_byte_id(id)) {
            pending_ += static_cast<char>(id - byte_offset);
        } else {
            pending_ += special_text(id);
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
    tokenizer_detail::check_utf8(text, "ByteCodec::encode");
    std::vector<std::int32_t> ids;
    for (std::size_t i = 0; i < text.size();) {
        bool special = false;
        for (const auto& s : specials) {
            if (text.substr(i).starts_with(s.text)) {
                ids.push_back(s.id);
                i += s.text.size();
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

std::vector<std::int32_t> ByteCodec::encode_plain(std::string_view text) const {
    tokenizer_detail::check_utf8(text, "ByteCodec::encode_plain");
    std::vector<std::int32_t> ids;
    ids.reserve(text.size());
    for (const char c : text) {
        ids.push_back(byte_offset + static_cast<unsigned char>(c));
    }
    return ids;
}

std::optional<std::int32_t> ByteCodec::special(std::string_view text) const {
    for (const auto& s : specials) {
        if (s.text == text) {
            return s.id;
        }
    }
    return std::nullopt;
}

bool ByteCodec::is_special(std::int32_t id) const {
    check_byte_id(id);
    return !is_byte_id(id);
}

std::string ByteCodec::token_bytes(std::int32_t id) const {
    check_byte_id(id);
    return is_byte_id(id) ? std::string(1, static_cast<char>(id - byte_offset)) : std::string(special_text(id));
}

std::unique_ptr<PieceDecoder> ByteCodec::decoder() const { return std::make_unique<BytePieceDecoder>(); }

TokenizerCodec::TokenizerCodec(Tokenizer tokenizer) : tokenizer_(std::move(tokenizer)) {}

std::vector<std::int32_t> TokenizerCodec::encode(std::string_view text) const { return tokenizer_.encode(text); }

std::vector<std::int32_t> TokenizerCodec::encode_plain(std::string_view text) const {
    return tokenizer_.encode_plain(text);
}

std::optional<std::int32_t> TokenizerCodec::special(std::string_view text) const {
    const auto id = tokenizer_.find(text);
    return id && tokenizer_.is_added(*id) ? id : std::nullopt;
}

bool TokenizerCodec::is_special(std::int32_t id) const { return tokenizer_.is_added(id); }

std::string TokenizerCodec::token_bytes(std::int32_t id) const { return tokenizer_.token_bytes(id); }

std::unique_ptr<PieceDecoder> TokenizerCodec::decoder() const {
    return std::make_unique<TokenizerPieceDecoder>(tokenizer_);
}

}  // namespace ttiom::engine
