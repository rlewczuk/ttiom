// SPDX-License-Identifier: Apache-2.0

// The public-domain passage of the score and cancel model entries (002-ENGINE/ENGINE/MODEL § Passage):
// test/data/engine/passage.txt, Chapter 1 of Pride and Prejudice (THIRD_PARTY_NOTICES.md).

#pragma once

#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include "ttiom/tokenizer.hpp"

namespace ttiom::test::engine {

inline std::string passage_text(const std::filesystem::path& source_dir) {
    const std::filesystem::path path = source_dir / "test/data/engine/passage.txt";
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        throw std::runtime_error("cannot read " + path.string());
    }
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

// The score tokens: [bos] + encode(passage).
inline std::vector<TokenId> passage_ids(const Tokenizer& tokenizer, const std::string& text) {
    std::vector<TokenId> ids{tokenizer.bos()};
    const std::vector<TokenId> body = tokenizer.encode(text);
    ids.insert(ids.end(), body.begin(), body.end());
    return ids;
}

// engine_cancel's prompt: `ids` repeated, cut to exactly n.
inline std::vector<TokenId> cancel_prompt(const std::vector<TokenId>& ids, std::size_t n = 8192) {
    if (ids.empty()) {
        throw std::invalid_argument("cancel_prompt: no ids");
    }
    std::vector<TokenId> r;
    r.reserve(n);
    while (r.size() < n) {
        r.insert(r.end(), ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(std::min(ids.size(), n - r.size())));
    }
    return r;
}

}  // namespace ttiom::test::engine
