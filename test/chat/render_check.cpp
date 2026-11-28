// SPDX-License-Identifier: Apache-2.0

#include "render_check.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "break_event.hpp"
#include "cases.hpp"

namespace ttiom::test::chat {

CheckCase render_check(
    const ttiom::chat::Rendered& prompt, std::string_view completion, const ttiom::chat::Rendered& next) {
    std::vector<Tok> head;
    std::vector<std::int64_t> prompt_starts;
    append(head, std::get<protocol::Parts>(prompt.prompt), &prompt_starts);
    const auto P = std::ssize(head);
    append(head, split(std::string(completion)));
    const auto H = prompt_starts.at(static_cast<std::size_t>(prompt.history_end));

    std::vector<Tok> next_tokens;
    std::vector<std::int64_t> next_starts;
    append(next_tokens, std::get<protocol::Parts>(next.prompt), &next_starts);
    REQUIRE(next.message_ends.size() >= 2);
    const auto first = static_cast<std::size_t>(prompt.history_end);
    const auto last = static_cast<std::size_t>(next.message_ends[next.message_ends.size() - 2]);
    REQUIRE(first <= last);
    // The head before H is next's tokens before the same parts index (plan § Risks).
    REQUIRE(next_starts.at(first) == H);
    REQUIRE(std::equal(head.begin(), head.begin() + H, next_tokens.begin()));
    const std::vector<Tok> sent(next_tokens.begin() + next_starts[first], next_tokens.begin() + next_starts.at(last));
    std::vector<std::int64_t> part_starts;  // token position of each sent part within sent, and of the end
    for (std::size_t i = first; i <= last; ++i) {
        part_starts.push_back(next_starts[i] - next_starts[first]);
    }

    const auto old_tokens = std::ssize(head) - H, new_tokens = std::ssize(sent);
    std::int64_t k = 0;
    while (k < old_tokens && k < new_tokens &&
           head[static_cast<std::size_t>(H + k)] == sent[static_cast<std::size_t>(k)]) {
        ++k;
    }
    CheckCase c{{}, prompt.history_end, P};
    nlohmann::json& r = c.result;
    r["entry"] = "e1";
    r["start"] = H;
    r["old"] = {{"tokens", old_tokens}};
    r["new"] = {{"tokens", new_tokens}};
    r["point"] = nullptr;
    if (k == old_tokens && k == new_tokens) {
        r["result"] = "match";
        r["offset"] = nullptr;
        r["point_status"] = nullptr;
        return c;
    }
    const std::int64_t D = H + k;
    r["result"] = "mismatch";
    r["offset"] = k;
    r["before"] = decoded(head, D - 100, D);
    r["old"]["after"] = decoded(head, D, D + 200);
    r["new"]["after"] = decoded(sent, k, k + 200);
    const auto parts = std::ssize(part_starts) - 1;
    std::int64_t part = parts;
    for (std::int64_t i = 0; i < parts; ++i) {
        if (part_starts[static_cast<std::size_t>(i)] <= k && k < part_starts[static_cast<std::size_t>(i) + 1]) {
            part = i;
            break;
        }
    }
    r["new"]["part"] = part;
    r["new"]["char_offset"] =
        part < parts ? code_points(decoded(sent, part_starts[static_cast<std::size_t>(part)], k)) : 0;
    r["point_status"] = "out_of_reach";
    return c;
}

}  // namespace ttiom::test::chat
