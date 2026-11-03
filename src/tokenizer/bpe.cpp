// SPDX-License-Identifier: MIT
//
// From llama.cpp src/llama-vocab.cpp at commit
// 8642541b255bfb5dc39cd351a178be09013a55d6, Copyright (c) 2023-2026 The ggml
// authors: llm_tokenizer_bpe_session::tokenize and add_new_bigram (L603-853),
// tokenizer_st_partition (L3632-3749), find_bpe_rank (L4602). Changed: see
// bpe.hpp; also the partition tracks the fragment before the current one
// instead of std::next(buffer.begin(), source - 1), which was quadratic in the
// number of matches, and an unknown symbol throws instead of falling back to
// bytes. See THIRD_PARTY_NOTICES.md.

#include "tokenizer/bpe.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <forward_list>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "tokenizer/unicode.h"

namespace ttiom::tokenizer_detail {

token_id Vocab::text_to_token(std::string_view text) const {
    const auto it = text_to_id.find(text);
    return it == text_to_id.end() ? TOKEN_NULL : it->second;
}

int Vocab::find_bpe_rank(std::string_view left, std::string_view right) const {
    std::string key;
    key.reserve(left.size() + 1 + right.size());
    key.append(left).append(1, ' ').append(right);
    const auto it = bpe_ranks.find(key);
    return it == bpe_ranks.end() ? -1 : it->second;
}

// NOLINTBEGIN: copied from llama.cpp

void llm_tokenizer_bpe_session::tokenize(std::string_view text, std::vector<token_id>& output) {
    const std::vector<size_t> pieces = unicode_regex_split(text, joyai_regex_exprs());

    std::string word;
    size_t start = 0;
    for (const size_t length : pieces) {
        word.clear();
        unicode_byte_encode(text.substr(start, length), word);
        start += length;

        work_queue = llm_bigram_bpe::queue();
        symbols.clear();

        int index = 0;
        size_t offset = 0;

        while (offset < word.size()) {
            llm_symbol sym;
            size_t char_len = std::min(word.size() - offset, (size_t)unicode_len_utf8(word[offset]));
            sym.text = word.c_str() + offset;
            sym.n = char_len;
            offset += sym.n;
            sym.prev = index - 1;
            sym.next = offset == word.size() ? -1 : index + 1;
            index++;
            symbols.emplace_back(sym);
        }
        for (int i = 1; i < (int)symbols.size(); ++i) {
            add_new_bigram(i - 1, i);
        }

        // build token(s)
        while (!work_queue.empty()) {
            auto bigram = work_queue.pop_move();

            auto& left_symbol = symbols[bigram.left];
            auto& right_symbol = symbols[bigram.right];

            if (left_symbol.n == 0 || right_symbol.n == 0) {
                continue;
            }
            std::string left_token = std::string(left_symbol.text, left_symbol.n);
            std::string right_token = std::string(right_symbol.text, right_symbol.n);
            if (left_token + right_token != bigram.text) {
                continue;  // Skip this bigram if it's outdated
            }

            // merge the right sym into the left one
            left_symbol.n += right_symbol.n;
            right_symbol.n = 0;

            // remove the right sym from the chain
            left_symbol.next = right_symbol.next;
            if (right_symbol.next >= 0) {
                symbols[right_symbol.next].prev = bigram.left;
            }

            add_new_bigram(left_symbol.prev, bigram.left);  // left side of current symbol
            add_new_bigram(bigram.left, left_symbol.next);  // right side of current symbol
        }

        for (const auto& symbol : symbols) {
            if (symbol.n == 0) {
                continue;
            }
            const auto token = vocab.text_to_token(std::string_view(symbol.text, symbol.n));
            if (token == TOKEN_NULL) {
                throw std::logic_error("BPE: a symbol that is not in the vocabulary");
            }
            output.push_back(token);
        }
    }
}

void llm_tokenizer_bpe_session::add_new_bigram(int left, int right) {
    if (left == -1 || right == -1) {
        return;
    }
    std::string left_token = std::string(symbols[left].text, symbols[left].n);
    std::string right_token = std::string(symbols[right].text, symbols[right].n);

    int rank_found = -1;

    rank_found = vocab.find_bpe_rank(left_token, right_token);

    if (rank_found < 0) {
        return;
    }

    llm_bigram_bpe bigram;

    bigram.left = left;
    bigram.right = right;
    bigram.text = left_token + right_token;
    bigram.size = left_token.size() + right_token.size();
    bigram.rank = rank_found;

    work_queue.push(bigram);
}

void tokenizer_st_partition(
    const Vocab& vocab, std::string_view raw_text, std::forward_list<fragment_buffer_variant>& buffer) {
    // for each special token
    for (const token_id special_id : vocab.special_ids) {
        const auto& text = vocab.id_to_text[special_id];

        // for each text fragment
        auto prev = buffer.before_begin();  // the fragment before it
        auto it = buffer.begin();
        while (it != buffer.end()) {
            auto& fragment = (*it);

            // if a fragment is text ( not yet processed )
            if (fragment.type == FRAGMENT_BUFFER_VARIANT_TYPE_RAW_TEXT) {
                auto raw_text_base_offset = fragment.offset;
                auto raw_text_base_length = fragment.length;

                // loop over the text
                while (true) {
                    // find the first occurrence of a given special token in this fragment
                    //  passing offset argument only limit the "search area" but match coordinates
                    //  are still relative to the source full raw_text
                    //  string_view begins at pos 0 for the same reason
                    auto match = raw_text.substr(0, raw_text_base_offset + raw_text_base_length)
                                     .find(text, raw_text_base_offset);

                    // no occurrences found, stop processing this fragment for a given special token
                    if (match == std::string::npos) {
                        break;
                    }

                    // if match is further than base offset
                    //  then we have some text to the left of it
                    if ((int64_t)match > raw_text_base_offset) {
                        // left
                        const int64_t left_reminder_offset = raw_text_base_offset + 0;
                        int64_t left_reminder_length = match - raw_text_base_offset;

                        if (left_reminder_length > 0) {
                            buffer.emplace_after(it, left_reminder_offset, left_reminder_length);
                            it++;
                        }
                    }

                    // special token
                    buffer.emplace_after(it, special_id);
                    it++;

                    // right
                    if ((int64_t)(match + text.length()) < raw_text_base_offset + raw_text_base_length) {
                        int64_t right_reminder_offset = match + text.length();
                        int64_t right_reminder_length =
                            raw_text_base_length - ((match - raw_text_base_offset) + text.length());

                        const auto before_right = it;
                        if (right_reminder_length > 0) {
                            buffer.emplace_after(it, right_reminder_offset, right_reminder_length);
                            it++;
                        }

                        buffer.erase_after(prev);
                        prev = before_right;

                        // repeat for the right side
                        raw_text_base_offset = right_reminder_offset;
                        raw_text_base_length = right_reminder_length;
                    } else {
                        buffer.erase_after(prev);
                        break;
                    }
                }
            }
            prev = it;
            it++;
        }
    }
}

// NOLINTEND

}  // namespace ttiom::tokenizer_detail
