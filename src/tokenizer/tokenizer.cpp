// SPDX-License-Identifier: Apache-2.0

#include "ttiom/tokenizer.hpp"

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <forward_list>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "tokenizer/bpe.hpp"
#include "tokenizer/unicode.h"
#include "ttiom/loader/gguf.hpp"

namespace ttiom {

namespace {

using tokenizer_detail::fragment_buffer_variant;
using tokenizer_detail::Vocab;

// GGUF token types (llama_token_type).
constexpr std::int32_t TYPE_NORMAL = 1;
constexpr std::int32_t TYPE_CONTROL = 3;
constexpr std::int32_t TYPE_USER_DEFINED = 4;

// Decodes the UTF-8 in `in` into `out` as Rust's String::from_utf8_lossy (which
// HF uses) does: one U+FFFD per maximal ill-formed subpart (Unicode § 3.9). Unless
// `final`, stops before a trailing sequence that is still incomplete. Returns the
// bytes consumed.
std::size_t append_lossy_utf8(std::string_view in, std::string& out, bool final) {
    static constexpr std::string_view replacement = "\xEF\xBF\xBD";
    std::size_t i = 0;
    while (i < in.size()) {
        const auto b0 = static_cast<unsigned char>(in[i]);
        if (b0 < 0x80) {
            out += static_cast<char>(b0);
            ++i;
            continue;
        }
        // The length of the sequence b0 starts, and the range of its second byte.
        std::size_t length = 0;
        unsigned char lo = 0x80;
        unsigned char hi = 0xBF;
        if (b0 >= 0xC2 && b0 <= 0xDF) {
            length = 2;
        } else if (b0 >= 0xE0 && b0 <= 0xEF) {
            length = 3;
            lo = b0 == 0xE0 ? 0xA0 : 0x80;
            hi = b0 == 0xED ? 0x9F : 0xBF;
        } else if (b0 >= 0xF0 && b0 <= 0xF4) {
            length = 4;
            lo = b0 == 0xF0 ? 0x90 : 0x80;
            hi = b0 == 0xF4 ? 0x8F : 0xBF;
        }
        std::size_t n = 1;  // bytes of the sequence seen to be well formed so far
        while (length > 0 && n < length && i + n < in.size()) {
            const auto b = static_cast<unsigned char>(in[i + n]);
            if (n == 1 ? (b < lo || b > hi) : (b < 0x80 || b > 0xBF)) {
                break;
            }
            ++n;
        }
        if (n == length) {
            out.append(in.substr(i, n));
        } else if (length > 0 && i + n == in.size() && !final) {
            break;  // may still complete
        } else {
            out += replacement;
        }
        i += n;
    }
    return i;
}

std::runtime_error bad_vocab(const gguf::Reader& shard, const std::string& reason) {
    return std::runtime_error(shard.path().string() + ": tokenizer: " + reason);
}

}  // namespace

struct Tokenizer::Impl {
    Vocab vocab;
    std::vector<bool> added;
    std::vector<std::string> bytes;  // what each token stands for
    TokenId bos = 0;
    TokenId eos = 0;

    void check_id(TokenId id) const {
        if (id < 0 || static_cast<std::size_t>(id) >= vocab.id_to_text.size()) {
            throw std::out_of_range("Tokenizer: token ID " + std::to_string(id) + " is outside the vocabulary");
        }
    }
};

Tokenizer::Tokenizer(const gguf::Reader& shard) {
    const auto model = shard.get<std::string>("tokenizer.ggml.model");
    const auto pre = shard.get<std::string>("tokenizer.ggml.pre");
    if (model != "gpt2" || pre != "joyai-llm") {
        throw bad_vocab(shard, "model '" + model + "' with pre '" + pre + "'; only gpt2 with joyai-llm is supported");
    }
    auto impl = std::make_unique<Impl>();
    Vocab& vocab = impl->vocab;
    vocab.id_to_text = shard.get_array<std::string>("tokenizer.ggml.tokens");
    const auto types = shard.get_array<std::int32_t>("tokenizer.ggml.token_type");
    const auto merges = shard.get_array<std::string>("tokenizer.ggml.merges");
    const std::size_t n = vocab.id_to_text.size();
    if (types.size() != n) {
        throw bad_vocab(shard, std::to_string(types.size()) + " token types for " + std::to_string(n) + " tokens");
    }
    if (n > static_cast<std::size_t>(INT32_MAX)) {
        throw bad_vocab(shard, "too many tokens");
    }

    vocab.text_to_id.reserve(n);
    impl->added.resize(n);
    for (std::size_t id = 0; id < n; ++id) {
        if (!vocab.text_to_id.emplace(vocab.id_to_text[id], static_cast<TokenId>(id)).second) {
            throw bad_vocab(shard, "token " + std::to_string(id) + " repeats an earlier token's text");
        }
        if (types[id] == TYPE_CONTROL || types[id] == TYPE_USER_DEFINED) {
            impl->added[id] = true;
            vocab.special_ids.push_back(static_cast<TokenId>(id));
        } else if (types[id] != TYPE_NORMAL) {
            throw bad_vocab(shard, "token " + std::to_string(id) + " has type " + std::to_string(types[id]));
        }
    }
    // Longest first, as llama.cpp's cache_special_tokens (stable for equal lengths).
    std::stable_sort(vocab.special_ids.begin(), vocab.special_ids.end(), [&](TokenId a, TokenId b) {
        return vocab.id_to_text[a].size() > vocab.id_to_text[b].size();
    });

    // Every byte and every merge result must be a token, so BPE never meets an unknown symbol.
    for (int b = 0; b < 256; ++b) {
        if (vocab.text_to_token(tokenizer_detail::unicode_byte_to_utf8(static_cast<std::uint8_t>(b))) < 0) {
            throw bad_vocab(shard, "byte " + std::to_string(b) + " has no token");
        }
    }
    vocab.bpe_ranks.reserve(merges.size());
    std::string merged;
    for (std::size_t rank = 0; rank < merges.size(); ++rank) {
        const std::string& merge = merges[rank];
        const auto space = merge.find(' ');
        if (space == std::string::npos || space == 0 || space + 1 == merge.size() ||
            merge.find(' ', space + 1) != std::string::npos) {
            throw bad_vocab(shard, "merge " + std::to_string(rank) + " is not two tokens separated by a space");
        }
        merged.assign(merge, 0, space).append(merge, space + 1);
        if (vocab.text_to_token(merged) < 0) {
            throw bad_vocab(shard, "merge " + std::to_string(rank) + " makes a string that is not a token");
        }
        if (!vocab.bpe_ranks.emplace(merge, static_cast<int>(rank)).second) {
            throw bad_vocab(shard, "merge " + std::to_string(rank) + " repeats an earlier merge");
        }
    }

    // A NORMAL token maps through GPT-2's byte-to-unicode map in reverse, an added
    // token is its own UTF-8 text. HF's ByteLevel decoder keeps a token's raw text
    // when a character falls outside the map; so does this.
    impl->bytes.resize(n);
    for (std::size_t id = 0; id < n; ++id) {
        const std::string& text = vocab.id_to_text[id];
        std::string& out = impl->bytes[id];
        if (!impl->added[id]) {
            try {
                for (std::size_t offset = 0; offset < text.size();) {
                    out += static_cast<char>(
                        tokenizer_detail::unicode_cpt_to_byte(tokenizer_detail::unicode_cpt_from_utf8(text, offset)));
                }
                continue;
            } catch (const std::exception&) {  // invalid UTF-8 or a character outside the map
                out.clear();
            }
        }
        out = text;
    }

    const auto bos = shard.get<std::uint32_t>("tokenizer.ggml.bos_token_id");
    const auto eos = shard.get<std::uint32_t>("tokenizer.ggml.eos_token_id");
    if (bos >= n || eos >= n) {
        throw bad_vocab(shard, "bos_token_id or eos_token_id is outside the vocabulary");
    }
    impl->bos = static_cast<TokenId>(bos);
    impl->eos = static_cast<TokenId>(eos);
    impl_ = std::move(impl);
}

Tokenizer::~Tokenizer() = default;
Tokenizer::Tokenizer(Tokenizer&&) noexcept = default;
Tokenizer& Tokenizer::operator=(Tokenizer&&) noexcept = default;

std::vector<TokenId> Tokenizer::encode(std::string_view text) const {
    for (std::size_t offset = 0; offset < text.size();) {
        const std::size_t at = offset;
        try {
            tokenizer_detail::unicode_cpt_from_utf8(text, offset);
        } catch (const std::invalid_argument&) {
            throw std::invalid_argument("Tokenizer::encode: invalid UTF-8 at byte " + std::to_string(at));
        }
    }

    std::forward_list<fragment_buffer_variant> fragments;
    fragments.emplace_front(0, static_cast<std::int64_t>(text.size()));
    tokenizer_detail::tokenizer_st_partition(impl_->vocab, text, fragments);

    std::vector<TokenId> ids;
    tokenizer_detail::llm_tokenizer_bpe_session session(impl_->vocab);
    for (const auto& fragment : fragments) {
        if (fragment.type == tokenizer_detail::FRAGMENT_BUFFER_VARIANT_TYPE_TOKEN) {
            ids.push_back(fragment.token);
        } else {
            session.tokenize(
                text.substr(static_cast<std::size_t>(fragment.offset), static_cast<std::size_t>(fragment.length)), ids);
        }
    }
    return ids;
}

std::string Tokenizer::decode(std::span<const TokenId> ids) const {
    std::string bytes;
    for (const TokenId id : ids) {
        impl_->check_id(id);
        bytes += impl_->bytes[static_cast<std::size_t>(id)];
    }
    std::string out;
    out.reserve(bytes.size());
    append_lossy_utf8(bytes, out, true);
    return out;
}

std::string Tokenizer::token_bytes(TokenId id) const {
    impl_->check_id(id);
    return impl_->bytes[static_cast<std::size_t>(id)];
}

Tokenizer::Decoder::Decoder(const Tokenizer& tokenizer) : tokenizer_(&tokenizer) {}

std::string Tokenizer::Decoder::push(TokenId id) {
    const Impl& impl = *tokenizer_->impl_;
    impl.check_id(id);
    pending_ += impl.bytes[static_cast<std::size_t>(id)];
    std::string out;
    pending_.erase(0, append_lossy_utf8(pending_, out, false));
    return out;
}

std::string Tokenizer::Decoder::flush() {
    std::string out;
    append_lossy_utf8(pending_, out, true);
    pending_.clear();
    return out;
}

std::size_t Tokenizer::vocab_size() const { return impl_->vocab.id_to_text.size(); }

std::string_view Tokenizer::token_text(TokenId id) const {
    impl_->check_id(id);
    return impl_->vocab.id_to_text[static_cast<std::size_t>(id)];
}

bool Tokenizer::is_added(TokenId id) const {
    impl_->check_id(id);
    return impl_->added[static_cast<std::size_t>(id)];
}

std::optional<TokenId> Tokenizer::find(std::string_view text) const {
    const TokenId id = impl_->vocab.text_to_token(text);
    return id < 0 ? std::nullopt : std::optional<TokenId>(id);
}

TokenId Tokenizer::bos() const { return impl_->bos; }
TokenId Tokenizer::eos() const { return impl_->eos; }

}  // namespace ttiom
