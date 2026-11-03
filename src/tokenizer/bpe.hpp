// SPDX-License-Identifier: MIT
//
// From llama.cpp src/llama-vocab.cpp at commit
// 8642541b255bfb5dc39cd351a178be09013a55d6, Copyright (c) 2023-2026 The ggml
// authors: llm_symbol, llm_bigram_bpe, llama_priority_queue (L242-280),
// llm_tokenizer_bpe_session (L603-853) and tokenizer_st_partition
// (L3632-3749). Changed: a small Vocab struct replaces llama_vocab; the session
// tokenizes one raw fragment with the JoyAI pre-tokenizer only (no other
// pre-types, BOS/EOS, ignore_merges or byte fallback); the partition has no
// LSTRIP/RSTRIP or parse_special and works on offsets into one string_view;
// namespace ttiom::tokenizer_detail. See THIRD_PARTY_NOTICES.md.

#pragma once

#include <cstddef>
#include <cstdint>
#include <forward_list>
#include <functional>
#include <queue>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace ttiom::tokenizer_detail {

using token_id = std::int32_t;
inline constexpr token_id TOKEN_NULL = -1;

// The vocabulary as llama_vocab provides it to the BPE code.
struct Vocab {
    struct Hash {
        using is_transparent = void;
        std::size_t operator()(std::string_view s) const { return std::hash<std::string_view>{}(s); }
    };
    using Map = std::unordered_map<std::string, std::int32_t, Hash, std::equal_to<>>;

    std::vector<std::string> id_to_text;
    Map text_to_id;
    Map bpe_ranks;                      // "left right" -> rank
    std::vector<token_id> special_ids;  // CONTROL and USER_DEFINED, longest text first

    token_id text_to_token(std::string_view text) const;
    int find_bpe_rank(std::string_view left, std::string_view right) const;
};

// NOLINTBEGIN: copied from llama.cpp

struct llm_symbol {
    using index = int;
    index prev;
    index next;
    const char* text;
    size_t n;
};

template <typename T, typename Container = std::vector<T>, typename Compare = std::less<typename Container::value_type>>
class llama_priority_queue : public std::priority_queue<T, Container, Compare> {
public:
    using std::priority_queue<T, Container, Compare>::priority_queue;

    T pop_move() {
        T item = std::move(this->c.front());
        std::pop_heap(this->c.begin(), this->c.end(), this->comp);
        this->c.pop_back();
        return item;
    }

    void pop() = delete;
};

struct llm_bigram_bpe {
    struct comparator {
        bool operator()(const llm_bigram_bpe& l, const llm_bigram_bpe& r) const {
            return l.rank > r.rank || (l.rank == r.rank && l.left > r.left);
        }
    };

    using queue_storage = std::vector<llm_bigram_bpe>;
    using queue = llama_priority_queue<llm_bigram_bpe, queue_storage, comparator>;
    llm_symbol::index left;
    llm_symbol::index right;
    std::string text;
    int rank;
    size_t size;
};

struct llm_tokenizer_bpe_session {
    explicit llm_tokenizer_bpe_session(const Vocab& vocab) : vocab(vocab) {}

    // Pre-tokenizes, byte-encodes and merges `text`, which holds no added
    // token, appending the token IDs to `output`.
    void tokenize(std::string_view text, std::vector<token_id>& output);

private:
    void add_new_bigram(int left, int right);

    const Vocab& vocab;

    std::vector<llm_symbol> symbols;
    llm_bigram_bpe::queue work_queue;
};

enum FRAGMENT_BUFFER_VARIANT_TYPE { FRAGMENT_BUFFER_VARIANT_TYPE_TOKEN, FRAGMENT_BUFFER_VARIANT_TYPE_RAW_TEXT };

struct fragment_buffer_variant {
    explicit fragment_buffer_variant(token_id _token) :
        type(FRAGMENT_BUFFER_VARIANT_TYPE_TOKEN), token(_token), offset(0), length(0) {}

    fragment_buffer_variant(int64_t _offset, int64_t _length) :
        type(FRAGMENT_BUFFER_VARIANT_TYPE_RAW_TEXT), token(TOKEN_NULL), offset(_offset), length(_length) {}

    FRAGMENT_BUFFER_VARIANT_TYPE type;
    token_id token;
    int64_t offset;  // into the raw text
    int64_t length;
};

// NOLINTEND

// Splits the raw fragments of `buffer`, which index `raw_text`, at every
// occurrence of the vocabulary's added tokens, longest first.
void tokenizer_st_partition(
    const Vocab& vocab, std::string_view raw_text, std::forward_list<fragment_buffer_variant>& buffer);

}  // namespace ttiom::tokenizer_detail
