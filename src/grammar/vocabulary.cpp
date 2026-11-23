// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "grammar/impl.hpp"
#include "grammar/utf8.hpp"
#include "ttiom/grammar/grammar.hpp"

namespace ttiom::grammar {

namespace {

using detail::TrieEdge;
using detail::TrieNode;
using detail::VocabularyImpl;

// The trie node of order[lo, hi) (sorted by bytes, all sharing their first `depth` bytes); returns its index.
std::uint32_t build_trie(
    VocabularyImpl& v, const std::vector<std::int32_t>& order, std::size_t lo, std::size_t hi, std::size_t depth) {
    const auto node = static_cast<std::uint32_t>(v.nodes.size());
    v.nodes.emplace_back();
    const auto bytes = [&](std::size_t i) -> const std::string& { return v.tokens[order[i]].bytes; };
    std::size_t i = lo;
    v.nodes[node].id_begin = static_cast<std::uint32_t>(v.ids.size());
    for (; i < hi && bytes(i).size() == depth; ++i) {
        v.ids.push_back(order[i]);
    }
    v.nodes[node].id_end = static_cast<std::uint32_t>(v.ids.size());
    std::vector<std::pair<std::size_t, std::size_t>> groups;
    while (i < hi) {
        const char b = bytes(i)[depth];
        std::size_t j = i + 1;
        while (j < hi && bytes(j)[depth] == b) {
            ++j;
        }
        groups.emplace_back(i, j);
        i = j;
    }
    const auto first = static_cast<std::uint32_t>(v.edges.size());
    v.edges.resize(first + groups.size());
    v.nodes[node].edge_begin = first;
    v.nodes[node].edge_end = static_cast<std::uint32_t>(v.edges.size());
    for (std::size_t k = 0; k < groups.size(); ++k) {
        const auto b = static_cast<std::uint8_t>(bytes(groups[k].first)[depth]);
        const std::uint32_t child = build_trie(v, order, groups[k].first, groups[k].second, depth + 1);
        v.edges[first + k] = TrieEdge{b, child};
    }
    return node;
}

bool valid_after(detail::Pending p, const std::string& bytes) {
    for (const char c : bytes) {
        if (!detail::step_utf8(p, static_cast<std::uint8_t>(c)).ok) {
            return false;
        }
    }
    return true;
}

}  // namespace

Vocabulary::Vocabulary(std::vector<Token> tokens, std::int32_t eos) {
    auto v = std::make_shared<VocabularyImpl>();
    v->tokens = std::move(tokens);
    v->eos = eos;
    v->words = (v->tokens.size() + 63) / 64;
    const auto n = static_cast<std::int32_t>(v->tokens.size());
    if (eos < 0 || eos >= n || !v->tokens[eos].special) {
        throw std::invalid_argument("grammar vocabulary: eos " + std::to_string(eos) + " is no special id");
    }
    std::vector<std::int32_t> order;
    for (std::int32_t id = 0; id < n; ++id) {
        const Token& t = v->tokens[id];
        if (t.special) {
            if (t.bytes.empty()) {
                throw std::invalid_argument("grammar vocabulary: special " + std::to_string(id) + " has empty text");
            }
            if (!v->specials.emplace(t.bytes, id).second) {
                throw std::invalid_argument(
                    "grammar vocabulary: specials " + std::to_string(v->specials[t.bytes]) + " and " +
                    std::to_string(id) + " have the same text");
            }
        } else if (!t.bytes.empty()) {
            order.push_back(id);
        }
    }
    std::stable_sort(order.begin(), order.end(), [&](std::int32_t a, std::int32_t b) {
        return v->tokens[a].bytes < v->tokens[b].bytes;
    });
    build_trie(*v, order, 0, order.size(), 0);
    for (int c = 0; c < detail::pending_classes; ++c) {
        auto& m = v->any_text[c];
        m.assign(v->words, 0);
        const detail::Pending p = detail::pending_of_class(c);
        for (const std::int32_t id : order) {
            if (valid_after(p, v->tokens[id].bytes)) {
                m[id / 64] |= std::uint64_t{1} << (id % 64);
            }
        }
    }
    impl_ = std::move(v);
}

std::size_t Vocabulary::size() const { return impl_->tokens.size(); }
std::size_t Vocabulary::words() const { return impl_->words; }
std::int32_t Vocabulary::eos() const { return impl_->eos; }

}  // namespace ttiom::grammar
