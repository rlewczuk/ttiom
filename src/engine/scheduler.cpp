// SPDX-License-Identifier: Apache-2.0

#include "engine/scheduler.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ttiom::engine::detail {

PromptSplit split_prompt(std::int64_t tokens, std::int64_t chunk_tokens, std::int32_t sessions) {
    PromptSplit s;
    std::int64_t left = tokens;
    while (left >= chunk_tokens) {
        s.chunks.push_back(chunk_tokens);
        left -= chunk_tokens;
    }
    if (left > static_cast<std::int64_t>(step_rows) || (left > 0 && sessions == 1)) {
        s.chunks.push_back(left);
    } else {
        s.part = left;
    }
    return s;
}

std::int32_t lowest_free(const std::vector<bool>& used) {
    const auto it = std::find(used.begin(), used.end(), false);
    return it == used.end() ? -1 : static_cast<std::int32_t>(it - used.begin());
}

namespace {

int row_rank(PartKind k) {
    switch (k) {
        case PartKind::score: return 0;
        case PartKind::prompt: return 1;
        case PartKind::decode: return 2;
    }
    return 3;
}

}  // namespace

StepChoice StepChooser::next(std::span<const Lane> lanes) {
    std::vector<std::size_t> ready, prefilling;
    for (std::size_t i = 0; i < lanes.size(); ++i) {
        if (lanes[i].part) {
            ready.push_back(i);
        } else if (lanes[i].chunk > 0) {
            prefilling.push_back(i);
        }
    }
    StepChoice c;
    if (ready.empty() && prefilling.empty()) {
        return c;
    }
    if (!prefilling.empty() && (ready.empty() || last_ == Ran::window)) {
        // The next prefilling lane after the last chunk's in admission order, wrapping.
        const auto by_admission = [&](std::size_t a, std::size_t b) { return lanes[a].admission < lanes[b].admission; };
        std::sort(prefilling.begin(), prefilling.end(), by_admission);
        auto it = prefilling.begin();
        if (last_chunk_) {
            it = std::find_if(
                prefilling.begin(), prefilling.end(), [&](std::size_t i) { return lanes[i].admission > *last_chunk_; });
            if (it == prefilling.end()) {
                it = prefilling.begin();
            }
        }
        c.chunk = *it;
        last_chunk_ = lanes[*it].admission;
        last_ = Ran::chunk;
        return c;
    }
    std::sort(ready.begin(), ready.end(), [&](std::size_t a, std::size_t b) {
        const Lane& x = lanes[a];
        const Lane& y = lanes[b];
        return x.part->since != y.part->since ? x.part->since < y.part->since : x.admission < y.admission;
    });
    std::size_t rows = 0;
    for (const std::size_t i : ready) {
        const ReadyPart& p = *lanes[i].part;  // NOLINT(bugprone-unchecked-optional-access): ready lanes have a part
        if (rows + p.rows > step_rows) {
            break;
        }
        rows += p.rows;
        c.parts.push_back(i);
    }
    std::sort(c.parts.begin(), c.parts.end(), [&](std::size_t a, std::size_t b) {
        const int ra = row_rank(lanes[a].part->kind), rb = row_rank(lanes[b].part->kind);
        return ra != rb ? ra < rb : lanes[a].admission < lanes[b].admission;
    });
    last_ = Ran::window;
    return c;
}

}  // namespace ttiom::engine::detail
