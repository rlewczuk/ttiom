// SPDX-License-Identifier: Apache-2.0

#include "server/json_fence.hpp"

#include <nlohmann/json.hpp>
#include <utility>

namespace ttiom::server::generation {

namespace {

bool space(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v'; }

enum class Lead : unsigned char { partial, fence, not_fence };

// The leading fence: whitespace, ```, an info string, '\n'. fence: it ends at `end` (past the newline).
Lead lead_fence(std::string_view s, std::size_t& end) {
    std::size_t i = 0;
    while (i < s.size() && space(s[i])) {
        ++i;
    }
    for (int k = 0; k < 3; ++k, ++i) {
        if (i == s.size()) {
            return Lead::partial;
        }
        if (s[i] != '`') {
            return Lead::not_fence;
        }
    }
    const std::size_t nl = s.find('\n', i);
    if (nl == std::string_view::npos) {
        return Lead::partial;
    }
    end = nl + 1;
    return Lead::fence;
}

// s could still become the trailing fence: up to three backticks, then only whitespace after the third.
bool trailing_prefix(std::string_view s) {
    std::size_t i = 0;
    while (i < s.size() && i < 3 && s[i] == '`') {
        ++i;
    }
    if (i < s.size() && i < 3) {
        return false;
    }
    for (; i < s.size(); ++i) {
        if (!space(s[i])) {
            return false;
        }
    }
    return true;
}

bool complete_trailing(std::string_view s) { return s.size() >= 3 && s.substr(0, 3) == "```" && trailing_prefix(s); }

}  // namespace

// cppcheck-suppress passedByValue // text is returned, so a by-value parameter moves where a const& would copy
std::string JsonFence::release(std::string text) {
    out_ += text;
    return text;
}

std::string JsonFence::push(std::string_view piece) {
    held_ += piece;
    if (state_ == State::lead) {
        std::size_t end = 0;
        switch (lead_fence(held_, end)) {
            case Lead::partial: return {};
            case Lead::not_fence: state_ = State::plain; return release(std::exchange(held_, {}));
            case Lead::fence:
                state_ = State::fenced;
                held_.erase(0, end);
                break;
        }
    }
    if (state_ == State::plain) {
        return release(std::exchange(held_, {}));
    }
    // Fenced: hold the earliest suffix that could still be the trailing fence.
    std::size_t p = 0;
    while (p < held_.size() && !trailing_prefix(std::string_view(held_).substr(p))) {
        ++p;
    }
    std::string now = held_.substr(0, p);
    held_.erase(0, p);
    return release(std::move(now));
}

JsonFence::End JsonFence::finish() {
    std::string rest;
    if (state_ != State::fenced || !complete_trailing(held_)) {
        rest = release(std::exchange(held_, {}));
    }
    held_.clear();
    const bool valid = nlohmann::json::accept(out_);
    return {std::move(rest), valid, std::move(out_)};
}

}  // namespace ttiom::server::generation
