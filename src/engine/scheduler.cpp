// SPDX-License-Identifier: Apache-2.0

#include "engine/scheduler.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace ttiom::engine::detail {

PromptFeed prompt_feed(std::int64_t left, std::int64_t cap, std::int32_t sessions) {
    if (left > static_cast<std::int64_t>(step_rows) || sessions == 1) {
        return {.chunk = true, .rows = std::min(left, cap)};
    }
    return {.chunk = false, .rows = left};
}

std::int64_t full_from(std::int64_t left, std::int64_t rows, std::int64_t chunk, std::int64_t tail) {
    return tail > 0 && rows > static_cast<std::int64_t>(step_rows) && rows <= chunk && left - rows >= tail ? rows : 0;
}

namespace {

// The next mark or H after `at`, else P.
std::int64_t next_target(const CacheTargets& t, std::int64_t at, std::int64_t prompt) {
    std::int64_t next = prompt;
    if (t.prompt_end && *t.prompt_end > at) {
        next = std::min(next, *t.prompt_end);
    }
    const auto mark = std::upper_bound(t.marks.begin(), t.marks.end(), at);
    if (mark != t.marks.end()) {
        next = std::min(next, *mark);
    }
    return next;
}

int point_rank(PointKind k) {  // on a tie the lower wins (rule 6)
    switch (k) {
        case PointKind::mark: return 0;
        case PointKind::prompt_end: return 1;
        case PointKind::segment: return 2;
        case PointKind::generation_end: return 3;
        case PointKind::render: return 4;  // never planned: cache.check_render's, read on its own
    }
    return 4;
}

}  // namespace

std::int64_t target_left(const CacheTargets& t, std::int64_t at, std::int64_t prompt) {
    return (t.on ? next_target(t, at, prompt) : prompt) - at;
}

PromptFeed cache_feed(
    const CacheTargets& t, std::int64_t at, std::int64_t prompt, std::int64_t cap, std::int32_t sessions) {
    const PromptFeed f = prompt_feed(prompt - at, cap, sessions);
    if (!t.on) {
        return f;
    }
    std::int64_t cut = at + f.rows;
    const auto mark = std::upper_bound(t.marks.begin(), t.marks.end(), at);
    if (mark != t.marks.end()) {
        cut = std::min(cut, *mark);
    }
    for (const auto& r : {t.prompt_end, t.pre_token}) {
        if (r && *r % 2 == 1 && *r > at) {
            cut = std::min(cut, *r);
        }
    }
    return cut == at + f.rows ? f : prompt_feed(cut - at, cap, sessions);
}

std::vector<PlannedPoint> call_points(
    const CacheTargets& t,
    std::int64_t first,
    std::int64_t end,
    std::int64_t prompt,
    std::int64_t lowest,
    std::int64_t last_point) {
    struct Candidate {
        PlannedPoint point;
        bool kept;  // CacheTargets::keep's: no segment_gap test
    };
    std::vector<Candidate> candidates;
    std::vector<PlannedPoint> points;
    if (!t.on) {
        return points;
    }
    const auto readable = [&](std::int64_t r) { return r > first && r <= end && r >= lowest && r > t.start; };
    const auto add_exact = [&](std::int64_t r, PointKind kind) {  // a mark, H or Q: read where it lies, or not at all
        if (readable(r) && (r % 2 == 0 || r == end)) {
            candidates.push_back({{r, kind}, kind == PointKind::segment});
        }
    };
    for (const std::int64_t r : t.marks) {
        add_exact(r, PointKind::mark);
    }
    if (t.prompt_end) {
        add_exact(*t.prompt_end, PointKind::prompt_end);
    }
    if (t.pre_token && (!t.prompt_end || *t.pre_token <= *t.prompt_end)) {
        add_exact(*t.pre_token, PointKind::segment);
    }
    const auto add_segment = [&](std::int64_t r, bool kept) {
        if (r % 2 == 1 && r < end) {
            --r;  // one token recomputed
        }
        if (readable(r) && (!t.prompt_end || r <= *t.prompt_end)) {
            candidates.push_back({{r, PointKind::segment}, kept});
        }
    };
    for (const std::int64_t r : t.segments) {
        add_segment(r, false);
    }
    for (const std::int64_t r : t.keep) {
        add_segment(r, true);
    }
    std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
        return a.point.position != b.point.position ? a.point.position < b.point.position
                                                    : point_rank(a.point.kind) < point_rank(b.point.kind);
    });
    std::int64_t previous = last_point;
    for (const Candidate& c : candidates) {
        const std::int64_t r = c.point.position;
        if (!points.empty() && points.back().position == r) {
            continue;
        }
        if (c.point.kind == PointKind::segment && !c.kept &&
            (r - previous < segment_gap || next_target(t, r, prompt) - r < segment_gap)) {
            continue;
        }
        points.push_back(c.point);
        previous = r;
    }
    return points;
}

std::optional<PlannedPoint> final_point(const CacheTargets& t, std::int64_t position, std::int64_t lowest) {
    if (!t.on || position <= t.start || position < lowest) {
        return std::nullopt;
    }
    return PlannedPoint{position, PointKind::generation_end};
}

std::vector<PlannedChunk> prompt_plan(
    std::int64_t prompt,
    std::int64_t chunk_tokens,
    std::int64_t sweep_tokens,
    std::int32_t sessions,
    std::int64_t tail,
    bool flag,
    const CacheTargets& targets) {
    std::vector<PlannedChunk> plan;
    const std::int64_t cap = std::max(chunk_tokens, sweep_tokens);
    std::optional<std::int64_t> skipped_end;  // the end of the last skipped call
    std::int64_t last_point = targets.start;
    for (std::int64_t at = targets.start; at < prompt;) {
        const PromptFeed f = cache_feed(targets, at, prompt, cap, sessions);
        const std::int64_t end = at + f.rows;
        const std::int64_t from =
            f.chunk && flag ? full_from(target_left(targets, at, prompt), f.rows, chunk_tokens, tail) : 0;
        if (from > 0) {
            skipped_end = end;
        }
        const std::int64_t lowest = skipped_end ? std::max(at, *skipped_end + tail - 1) : at;
        std::vector<PlannedPoint> points = call_points(targets, at, end, prompt, lowest, last_point);
        if (!points.empty()) {
            last_point = points.back().position;
        }
        plan.push_back({.first = at, .rows = f.rows, .chunk = f.chunk, .full_from = from, .points = std::move(points)});
        at = end;
    }
    return plan;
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
        const std::int64_t alone = std::max(rule_.chunk, rule_.sweep);
        const std::int64_t size = ready.empty() && !rule_.always_shared ? alone : rule_.shared;
        c.rows = std::min(lanes[*it].chunk, size);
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
