// SPDX-License-Identifier: Apache-2.0

#include "ttiom/protocol/stop.hpp"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ttiom::protocol {

StopMatcher::StopMatcher(std::vector<std::string> stops) : stops_(std::move(stops)) {
    for (const std::string& s : stops_) {
        longest_ = std::max(longest_, s.size());
    }
}

StopMatcher::Step StopMatcher::push(std::string_view piece, bool special) {
    if (special) {
        std::string text = std::move(held_);
        held_.clear();
        text += piece;
        return {std::move(text), std::nullopt};
    }
    if (piece.empty()) {
        return {"", std::nullopt};
    }
    std::string w = std::move(held_);
    held_.clear();
    const std::size_t old_len = w.size();
    w += piece;

    // The earliest-ending match, ties by request order. None ends inside the old held text, a proper prefix, so each
    // search starts at old_len − |s| + 1.
    const std::string* best = nullptr;
    std::size_t best_at = 0;
    for (const std::string& s : stops_) {
        if (s.empty()) {
            continue;
        }
        const std::size_t from = old_len + 1 > s.size() ? old_len + 1 - s.size() : 0;
        const std::size_t at = w.find(s, from);
        if (at != std::string::npos && (best == nullptr || at + s.size() < best_at + best->size())) {
            best = &s;
            best_at = at;
        }
    }
    if (best != nullptr) {
        w.resize(best_at);
        return {std::move(w), *best};
    }

    // Hold the longest suffix that is a proper prefix of some stop. It starts with a stop's first byte, so the
    // emitted rest ends on a whole UTF-8 character.
    const std::size_t max_hold = longest_ > 0 ? std::min(w.size(), longest_ - 1) : 0;
    for (std::size_t k = max_hold; k > 0; --k) {
        const std::size_t at = w.size() - k;
        const bool prefix = std::any_of(stops_.begin(), stops_.end(), [&](const std::string& s) {
            return s.size() > k && s.compare(0, k, w, at, k) == 0;
        });
        if (prefix) {
            held_.assign(w, at, k);
            w.resize(at);
            break;
        }
    }
    return {std::move(w), std::nullopt};
}

std::string StopMatcher::release() {
    std::string text = std::move(held_);
    held_.clear();
    return text;
}

}  // namespace ttiom::protocol
