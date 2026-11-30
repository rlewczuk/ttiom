// SPDX-License-Identifier: Apache-2.0

// The step choice (002-ENGINE/BATCH/SCHEDULER) against docs/architecture.md § 8.2.5's scheduling rules, one case
// per rule, on hand-made lanes. Expected choices are worked out from the rules' text.

#include <doctest/doctest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <numeric>
#include <optional>
#include <random>
#include <utility>
#include <vector>

#include "engine/scheduler.hpp"

using ttiom::engine::PartKind;
using ttiom::engine::detail::cache_feed;
using ttiom::engine::detail::CacheTargets;
using ttiom::engine::detail::call_points;
using ttiom::engine::detail::ChunkRule;
using ttiom::engine::detail::final_point;
using ttiom::engine::detail::full_from;
using ttiom::engine::detail::Lane;
using ttiom::engine::detail::lowest_free;
using ttiom::engine::detail::PlannedChunk;
using ttiom::engine::detail::PlannedPoint;
using ttiom::engine::detail::PointKind;
using ttiom::engine::detail::prompt_feed;
using ttiom::engine::detail::prompt_plan;
using ttiom::engine::detail::PromptFeed;
using ttiom::engine::detail::ReadyPart;
using ttiom::engine::detail::segment_gap;
using ttiom::engine::detail::StepChoice;
using ttiom::engine::detail::StepChooser;
using ttiom::engine::detail::target_left;
using Sizes = std::vector<std::int64_t>;

namespace {

Lane prefilling(std::uint64_t admission, std::int64_t chunk) { return {.admission = admission, .chunk = chunk}; }

Lane ready(std::uint64_t admission, PartKind kind, std::size_t rows, std::uint64_t since) {
    return {.admission = admission, .part = ReadyPart{.kind = kind, .rows = rows, .since = since}};
}

// The admissions of a choice's parts, in row order.
std::vector<std::uint64_t> admissions(const std::vector<Lane>& lanes, const StepChoice& c) {
    std::vector<std::uint64_t> out;
    out.reserve(c.parts.size());
    for (const std::size_t i : c.parts) {
        out.push_back(lanes[i].admission);
    }
    return out;
}

// A request in a small simulation of the loop: a prompt of `prompt` tokens fed by prompt_feed and the chooser's
// rows, then `parts` parts of `part_rows` rows of `kind` (decode rows or score windows); it arrives at step `from`.
struct Sim {
    std::int64_t prompt;
    std::size_t parts;
    PartKind kind = PartKind::decode;
    std::size_t part_rows = 1;
    std::uint64_t from = 0;
    std::int64_t fed = 0;
    std::vector<std::int64_t> sizes{};  // its calls: +n a chunk of n, -n a part of n rows
};

struct Run {
    std::vector<Sizes> sizes;  // each request's calls
    Sizes steps;               // every step: +n a chunk of n rows, -n a 32-row step of n rows
    std::vector<bool> ready;   // every step: whether a lane had a part ready at its choice
};

// Runs the requests through the chooser under `rule` at `sessions`; returns each one's calls and the steps.
Run simulate(std::vector<Sim> sims, ChunkRule rule, std::int32_t sessions) {
    StepChooser chooser(rule);
    Run run;
    std::vector<std::uint64_t> since;
    since.reserve(sims.size());
    for (const Sim& s : sims) {
        since.push_back(s.from);
    }
    for (std::uint64_t step = 0;; ++step) {
        std::vector<Lane> lanes;
        std::vector<std::size_t> of;
        bool waiting = false;
        for (std::size_t r = 0; r < sims.size(); ++r) {
            Sim& s = sims[r];
            if (step < s.from) {
                waiting = true;
                continue;
            }
            Lane l{.admission = r};
            if (s.fed < s.prompt) {
                const PromptFeed f = prompt_feed(s.prompt - s.fed, std::max(rule.chunk, rule.sweep), sessions);
                if (f.chunk) {
                    l.chunk = f.rows;
                } else {
                    l.part = ReadyPart{
                        .kind = PartKind::prompt, .rows = static_cast<std::size_t>(f.rows), .since = since[r]};
                }
            } else if (s.parts > 0) {
                l.part = ReadyPart{.kind = s.kind, .rows = s.part_rows, .since = since[r]};
            } else {
                continue;
            }
            lanes.push_back(l);
            of.push_back(r);
        }
        if (lanes.empty()) {
            if (waiting) {
                run.steps.push_back(0);  // an idle step until the next arrival
                run.ready.push_back(false);
                continue;
            }
            break;
        }
        const StepChoice c = chooser.next(lanes);
        REQUIRE_FALSE(c.empty());
        run.ready.push_back(std::any_of(lanes.begin(), lanes.end(), [](const Lane& l) { return l.part.has_value(); }));
        if (c.chunk) {
            Sim& s = sims[of[*c.chunk]];
            REQUIRE(c.rows > 0);
            REQUIRE(c.rows <= lanes[*c.chunk].chunk);
            s.sizes.push_back(c.rows);
            s.fed += c.rows;
            since[of[*c.chunk]] = step + 1;
            run.steps.push_back(c.rows);
        }
        std::int64_t rows = 0;
        for (const std::size_t i : c.parts) {
            Sim& s = sims[of[i]];
            const ReadyPart& p = *lanes[i].part;  // NOLINT(bugprone-unchecked-optional-access): a chosen part is ready
            s.sizes.push_back(-static_cast<std::int64_t>(p.rows));
            rows += static_cast<std::int64_t>(p.rows);
            if (p.kind == PartKind::prompt) {
                s.fed = s.prompt;
            } else {
                --s.parts;
            }
            since[of[i]] = step + 1;
        }
        if (!c.parts.empty()) {
            run.steps.push_back(-rows);
        }
    }
    run.sizes.reserve(sims.size());
    for (const Sim& s : sims) {
        run.sizes.push_back(s.sizes);
    }
    return run;
}

// A prompt's calls alone at `sessions`: each turn's prompt_feed, its chunk uncut.
Sizes alone(std::int64_t p, std::int64_t chunk, std::int32_t sessions) {
    Sizes out;
    for (std::int64_t left = p; left > 0;) {
        const PromptFeed f = prompt_feed(left, chunk, sessions);
        out.push_back(f.chunk ? f.rows : -f.rows);
        left -= f.rows;
    }
    return out;
}

constexpr ChunkRule grown{.chunk = 8192, .shared = 2048, .always_shared = false};
constexpr ChunkRule sweeps{.chunk = 2048, .shared = 2048, .always_shared = false, .sweep = 32768};

}  // namespace

TEST_SUITE("sessions") {
    TEST_CASE("step choice, rule 1: chunks and 32-row steps alternate; chunk turns round-robin in admission order") {
        StepChooser c;
        const std::vector<Lane> lanes = {
            prefilling(4, 256), ready(5, PartKind::decode, 1, 0), prefilling(7, 256), prefilling(6, 512)};
        std::vector<std::optional<std::size_t>> chunks;
        for (int k = 0; k < 8; ++k) {
            const StepChoice s = c.next(lanes);
            CHECK(s.chunk.has_value() != !s.parts.empty());
            if (k % 2 == 0) {  // a 32-row step first, then alternating
                CHECK(admissions(lanes, s) == std::vector<std::uint64_t>{5});
            } else {
                REQUIRE(s.chunk);
                chunks.push_back(s.chunk);
            }
        }
        // Admissions 4, 6, 7, then 4 again: lanes 0, 3, 2, 0.
        CHECK(chunks == std::vector<std::optional<std::size_t>>{0, 3, 2, 0});
        // Without a ready part, chunks follow each other, still in turn.
        const std::vector<Lane> only = {prefilling(4, 256), prefilling(6, 512), prefilling(7, 256)};
        CHECK(c.next(only).chunk == std::optional<std::size_t>(1));  // after 4: 6
        CHECK(c.next(only).chunk == std::optional<std::size_t>(2));
        CHECK(c.next(only).chunk == std::optional<std::size_t>(0));
        // Without a prefilling lane, 32-row steps follow each other.
        const std::vector<Lane> parts = {ready(1, PartKind::decode, 1, 0)};
        CHECK(c.next(parts).parts.size() == 1);
        CHECK(c.next(parts).parts.size() == 1);
        CHECK(c.next({}).empty());
    }

    TEST_CASE("step choice, rule 2: oldest ready first, never split, stop at the first misfit, row order") {
        StepChooser c;
        // Ready since: a prompt of 20 (adm 3) at 5; score windows of 16 (adm 1) at 2 and (adm 2) at 4; decodes at 6.
        const std::vector<Lane> lanes = {
            ready(3, PartKind::prompt, 20, 5),
            ready(1, PartKind::score, 16, 2),
            ready(2, PartKind::score, 16, 4),
            ready(4, PartKind::decode, 1, 6),
            ready(0, PartKind::decode, 1, 6),
        };
        // Oldest first: adm 1 (16), adm 2 (16) = 32; adm 3's 20 does not fit: stop, the decodes wait too.
        CHECK(admissions(lanes, c.next(lanes)) == std::vector<std::uint64_t>{1, 2});
        // Ties in admission order; rows: score, prompt, then decode, each by admission.
        const std::vector<Lane> mixed = {
            ready(5, PartKind::decode, 1, 3),
            ready(2, PartKind::decode, 1, 3),
            ready(4, PartKind::prompt, 7, 3),
            ready(3, PartKind::score, 9, 3),
            ready(1, PartKind::prompt, 30, 3),  // the oldest by admission: 30 rows, then only 2 fit
        };
        const StepChoice s = c.next(mixed);
        CHECK(admissions(mixed, s) == std::vector<std::uint64_t>{1, 2});  // 30 + decode 2 = 31; score 9 misfits
        const std::vector<Lane> fits = {
            ready(5, PartKind::decode, 1, 3),
            ready(2, PartKind::decode, 1, 3),
            ready(4, PartKind::prompt, 7, 3),
            ready(3, PartKind::score, 9, 3)};
        CHECK(admissions(fits, c.next(fits)) == std::vector<std::uint64_t>{3, 4, 2, 5});
        // A part older than the new decode rows goes first next time, so a 32-row prompt is never starved.
        std::vector<Lane> starve;
        starve.reserve(32);
        for (std::uint64_t a = 0; a < 31; ++a) {
            starve.push_back(ready(a, PartKind::decode, 1, 10));
        }
        starve.push_back(ready(40, PartKind::prompt, 32, 9));
        CHECK(admissions(starve, c.next(starve)) == std::vector<std::uint64_t>{40});
    }

    TEST_CASE("step choice, rule 3: admission takes the lowest free session") {
        CHECK(lowest_free(std::vector<bool>{true, false, true, false}) == 1);
        CHECK(lowest_free(std::vector<bool>{false}) == 0);
        CHECK(lowest_free(std::vector<bool>(32, true)) == -1);
        std::vector<bool> used(32, true);
        used[31] = false;
        CHECK(lowest_free(used) == 31);
    }

    TEST_CASE("step choice, rule 4: a lane gone between calls (cancelled or ended) leaves the turn order intact") {
        StepChooser c;
        const std::vector<Lane> three = {prefilling(1, 32), prefilling(2, 32), prefilling(3, 32)};
        CHECK(c.next(three).chunk == std::optional<std::size_t>(0));  // adm 1
        // Adm 2 is cancelled at the boundary: its rows leave; the turn goes to adm 3, then wraps to 1.
        const std::vector<Lane> two = {prefilling(1, 32), prefilling(3, 32)};
        CHECK(c.next(two).chunk == std::optional<std::size_t>(1));
        CHECK(c.next(two).chunk == std::optional<std::size_t>(0));
        // The last chunk's lane itself gone: the next after its admission.
        const std::vector<Lane> later = {prefilling(3, 32), prefilling(9, 32)};
        CHECK(c.next(later).chunk == std::optional<std::size_t>(0));
    }

    TEST_CASE("step choice, rule 5: the tail rule at each turn; short prompts are one part") {
        // A prompt's calls alone: +n a chunk of n, -n a short-prompt part of n rows.
        const auto check = [](std::int64_t p, std::int64_t chunk, std::int32_t sessions, const Sizes& calls) {
            CAPTURE(p);
            CAPTURE(chunk);
            CAPTURE(sessions);
            CHECK(alone(p, chunk, sessions) == calls);
        };
        check(1, 256, 32, {-1});
        check(32, 256, 32, {-32});
        check(33, 256, 32, {33});
        check(256, 256, 32, {256});
        check(512, 256, 32, {256, 256});
        check(256 + 32, 256, 32, {256, -32});
        check(256 + 33, 256, 32, {256, 33});
        check(1000, 256, 32, {256, 256, 256, 232});
        check(2 * 32 + 5, 32, 4, {32, 32, -5});
        // sessions = 1: v1, every prompt in chunks.
        check(5, 256, 1, {5});
        check(256 + 32, 256, 1, {256, 32});
        check(512, 256, 1, {256, 256});
        // The tail rule judged on the rows left at the turn, after a chunk the chooser cut.
        CHECK(prompt_feed(2048 + 20, 8192, 4).rows == 2048 + 20);
        CHECK(prompt_feed(20, 8192, 4).chunk == false);
        CHECK(prompt_feed(20, 8192, 1).chunk == true);
    }

    TEST_CASE("step choice, rule 6: a request's chunk and part sizes are the same alone and with other requests") {
        const auto sim = [](std::int64_t p, std::size_t decodes) { return Sim{.prompt = p, .parts = decodes}; };
        const std::vector<Sim> all = {sim(1000, 5), sim(20, 8), sim(300, 3), sim(32, 4), sim(600, 2), sim(1, 6)};
        // Under shared = chunk, and under always_shared with a grown chunk (Reproducible Mode at sessions > 1).
        for (const ChunkRule rule :
             {ChunkRule{.chunk = 256, .shared = 256, .always_shared = false},
              ChunkRule{.chunk = 8192, .shared = 256, .always_shared = true}}) {
            CAPTURE(rule.chunk);
            const std::vector<Sizes> together = simulate(all, rule, 32).sizes;
            for (std::size_t r = 0; r < all.size(); ++r) {
                CAPTURE(r);
                CHECK(together[r] == simulate({all[r]}, rule, 32).sizes[0]);
            }
            CHECK(together[0] == Sizes{256, 256, 256, 232, -1, -1, -1, -1, -1});
            CHECK(together[1].front() == -20);
        }
    }

    TEST_CASE("step choice, chunk rule: a lone prefilling lane takes the whole chunk, its tail by rule 5") {
        // 20,000 = 2 × 8,192 + 3,616 at sessions 1 and 4.
        CHECK(simulate({Sim{.prompt = 20000, .parts = 0}}, grown, 1).sizes[0] == Sizes{8192, 8192, 3616});
        CHECK(simulate({Sim{.prompt = 20000, .parts = 0}}, grown, 4).sizes[0] == Sizes{8192, 8192, 3616});
        // A tail of <= 32 rows: a chunk at sessions 1, a short-prompt part at 4.
        CHECK(simulate({Sim{.prompt = 8192 + 20, .parts = 0}}, grown, 1).sizes[0] == Sizes{8192, 20});
        CHECK(simulate({Sim{.prompt = 8192 + 20, .parts = 0}}, grown, 4).sizes[0] == Sizes{8192, -20});
    }

    TEST_CASE(
        "step choice, chunk rule: while another lane has a part ready, chunks take the shared size and alternate") {
        // Beside a 20,000-row prompt: a decoding request, one with score windows of 16, or two short prompts of 20
        // rows (the second waits a step: 40 rows do not fit in 32).
        const std::vector<std::vector<Sim>> others = {
            {Sim{.prompt = 1, .parts = 40}},
            {Sim{.prompt = 0, .parts = 40, .kind = PartKind::score, .part_rows = 16}},
            {Sim{.prompt = 20, .parts = 0}, Sim{.prompt = 20, .parts = 0}},
        };
        for (std::size_t o = 0; o < others.size(); ++o) {
            CAPTURE(o);
            std::vector<Sim> sims = {Sim{.prompt = 20000, .parts = 0}};
            sims.insert(sims.end(), others[o].begin(), others[o].end());
            const Run run = simulate(sims, grown, 4);
            // Every chunk chosen while a part is ready is at most 2,048, with a 32-row step before it.
            std::size_t shared = 0;
            for (std::size_t k = 0; k < run.steps.size(); ++k) {
                CAPTURE(k);
                if (run.steps[k] > 0 && run.ready[k]) {
                    ++shared;
                    CHECK(run.steps[k] <= 2048);
                    REQUIRE(k > 0);
                    CHECK(run.steps[k - 1] < 0);
                }
            }
            CHECK(shared > 0);
            const Sizes& chunks = run.sizes[0];
            CHECK(chunks.front() == 2048);
            CHECK(std::accumulate(chunks.begin(), chunks.end(), std::int64_t{0}) == 20000);
        }
        // Exactly, with a request decoding 3 rows after its 1-token prompt: its prompt part, then each chunk at
        // 2,048 with a decode step between; after its last decode the rest alone: 20,000 - 3 × 2,048 = 8,192 + 5,664.
        const Run run = simulate({Sim{.prompt = 20000, .parts = 0}, Sim{.prompt = 1, .parts = 3}}, grown, 4);
        CHECK(run.sizes[0] == Sizes{2048, 2048, 2048, 8192, 5664});
        CHECK(run.steps == Sizes{-1, 2048, -1, 2048, -1, 2048, -1, 8192, 5664});
    }

    TEST_CASE("step choice, chunk rule: a part ready during a chunk shrinks the next chunk, never that one") {
        // The other arrives at step 2 with a short prompt: it became ready during step 1's chunk.
        const Run run =
            simulate({Sim{.prompt = 30000, .parts = 0}, Sim{.prompt = 20, .parts = 2, .from = 2}}, grown, 4);
        REQUIRE(run.steps.size() > 4);
        CHECK(run.steps[0] == 8192);
        CHECK(run.steps[1] == 8192);  // the chunk chosen at k - 1 = 1
        CHECK(run.steps[2] == -20);   // the part at k = 2
        CHECK(run.steps[3] == 2048);  // the chunk at k + 1
    }

    TEST_CASE("step choice, chunk rule: two prefilling lanes with nothing ready take whole-chunk turns round-robin") {
        const Run run = simulate({Sim{.prompt = 20000, .parts = 0}, Sim{.prompt = 17000, .parts = 0}}, grown, 4);
        CHECK(run.steps == Sizes{8192, 8192, 8192, 8192, 3616, 616});
        CHECK(run.sizes[0] == Sizes{8192, 8192, 3616});
        CHECK(run.sizes[1] == Sizes{8192, 8192, 616});
    }

    TEST_CASE("step choice, chunk rule: always_shared keeps every chunk at the shared size whatever the others do") {
        const ChunkRule reproducible{.chunk = 8192, .shared = 2048, .always_shared = true};
        const Run lone = simulate({Sim{.prompt = 20000, .parts = 0}}, reproducible, 4);
        CHECK(lone.sizes[0] == Sizes{2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 1568});
        const Run mixed = simulate(
            {Sim{.prompt = 20000, .parts = 0}, Sim{.prompt = 1, .parts = 3}, Sim{.prompt = 9000, .parts = 1}},
            reproducible,
            4);
        for (const std::int64_t n : mixed.steps) {
            CHECK(n <= 2048);
        }
        CHECK(mixed.sizes[0] == lone.sizes[0]);
    }

    TEST_CASE("step choice, sweep rule: a lone prefilling lane takes up to sweep rows a turn, its tail by rule 5") {
        CHECK(simulate({Sim{.prompt = 32768, .parts = 0}}, sweeps, 1).sizes[0] == Sizes{32768});
        CHECK(simulate({Sim{.prompt = 40000, .parts = 0}}, sweeps, 1).sizes[0] == Sizes{32768, 7232});
        CHECK(simulate({Sim{.prompt = 40000, .parts = 0}}, sweeps, 4).sizes[0] == Sizes{32768, 7232});
        CHECK(simulate({Sim{.prompt = 5000, .parts = 0}}, sweeps, 4).sizes[0] == Sizes{5000});
        // The tail after a sweep at sessions > 1: <= 32 rows left is a short-prompt part.
        CHECK(simulate({Sim{.prompt = 32768 + 20, .parts = 0}}, sweeps, 4).sizes[0] == Sizes{32768, -20});
        CHECK(simulate({Sim{.prompt = 32768 + 20, .parts = 0}}, sweeps, 1).sizes[0] == Sizes{32768, 20});
    }

    TEST_CASE(
        "step choice, sweep rule: while another lane has a part ready, turns take the shared size and alternate") {
        const ChunkRule rule{.chunk = 2048, .shared = 512, .always_shared = false, .sweep = 32768};
        const Run run = simulate({Sim{.prompt = 40000, .parts = 0}, Sim{.prompt = 1, .parts = 3}}, rule, 4);
        // The decoding request's prompt part, three 512-row turns each after a 32-row step, then sweeps alone:
        // 40,000 - 3 × 512 = 32,768 + 5,696.
        CHECK(run.sizes[0] == Sizes{512, 512, 512, 32768, 5696});
        CHECK(run.steps == Sizes{-1, 512, -1, 512, -1, 512, -1, 32768, 5696});
        for (std::size_t k = 0; k < run.steps.size(); ++k) {
            CAPTURE(k);
            if (run.ready[k] && run.steps[k] > 0) {
                CHECK(run.steps[k] <= 512);  // a decode row waits at most one shared-size chunk
                CHECK(run.steps[k - 1] < 0);
            }
        }
    }

    TEST_CASE("step choice, streaming rule at 32 lanes: one prefill call at most between 32-row steps, no sweep") {
        // BATCH-STREAM: the streaming rule (chunk 2,048, shared 512, sweep 32,768) over 32 lanes arriving 3 steps
        // apart, prompts of 20-40,000 ids, each decoding 8 tokens: while a part is ready, every prefill call follows
        // a 32-row step and takes at most the shared size.
        const ChunkRule rule{.chunk = 2048, .shared = 512, .always_shared = false, .sweep = 32768};
        std::vector<Sim> sims;
        for (std::uint64_t k = 0; k < 32; ++k) {
            const std::int64_t prompt =
                k % 4 == 0 ? 40000 : (k % 4 == 1 ? 20 : static_cast<std::int64_t>(100 + 300 * k));
            sims.push_back(Sim{.prompt = prompt, .parts = 8, .from = 3 * k});
        }
        const Run run = simulate(sims, rule, 32);
        std::size_t shared = 0, sweeps_alone = 0;
        for (std::size_t k = 0; k < run.steps.size(); ++k) {
            CAPTURE(k);
            if (run.ready[k] && run.steps[k] > 0) {
                CHECK(k > 0);
                CHECK(run.steps[k - 1] < 0);  // a 32-row step since the last prefill call
                CHECK(run.steps[k] <= 512);   // never a sweep nor a full chunk
                ++shared;
            }
            sweeps_alone += !run.ready[k] && run.steps[k] > 2048 ? 1 : 0;
        }
        CHECK(shared > 0);
        CHECK(sweeps_alone > 0);  // the rule still sweeps once nothing is ready
        for (std::size_t r = 0; r < sims.size(); ++r) {
            CAPTURE(r);
            CHECK(
                std::accumulate(
                    run.sizes[r].begin(), run.sizes[r].end(), std::int64_t{0}, [](std::int64_t a, std::int64_t n) {
                        return a + std::abs(n);
                    }) == sims[r].prompt + 8);
        }
    }

    TEST_CASE("step choice, sweep rule: a part ready during a sweep shrinks the next turn, never that one") {
        const Run run =
            simulate({Sim{.prompt = 80000, .parts = 0}, Sim{.prompt = 20, .parts = 2, .from = 2}}, sweeps, 4);
        REQUIRE(run.steps.size() > 4);
        CHECK(run.steps[0] == 32768);
        CHECK(run.steps[1] == 32768);  // chosen at step 1, before the other arrived
        CHECK(run.steps[2] == -20);
        CHECK(run.steps[3] == 2048);
    }

    TEST_CASE("step choice, sweep rule: always_shared never sweeps; sweep = chunk gives the chunk rule's choices") {
        const ChunkRule reproducible{.chunk = 2048, .shared = 2048, .always_shared = true, .sweep = 32768};
        const Run lone = simulate({Sim{.prompt = 5000, .parts = 0}}, reproducible, 4);
        CHECK(lone.sizes[0] == Sizes{2048, 2048, 904});
        // With sweep = chunk (or unset) every scenario of the chunk rule chooses the same steps.
        const std::vector<std::vector<Sim>> scenarios = {
            {Sim{.prompt = 20000, .parts = 0}},
            {Sim{.prompt = 20000, .parts = 0}, Sim{.prompt = 1, .parts = 3}},
            {Sim{.prompt = 30000, .parts = 0}, Sim{.prompt = 20, .parts = 2, .from = 2}},
            {Sim{.prompt = 20000, .parts = 0}, Sim{.prompt = 17000, .parts = 0}},
            {Sim{.prompt = 8192 + 20, .parts = 0},
             Sim{.prompt = 0, .parts = 9, .kind = PartKind::score, .part_rows = 16}},
        };
        for (std::size_t k = 0; k < scenarios.size(); ++k) {
            CAPTURE(k);
            for (const std::int32_t sessions : {1, 4}) {
                if (sessions == 1 && scenarios[k].size() > 1) {
                    continue;
                }
                ChunkRule same = grown;
                same.sweep = grown.chunk;
                CHECK(simulate(scenarios[k], same, sessions).steps == simulate(scenarios[k], grown, sessions).steps);
            }
        }
    }

    TEST_CASE("step choice, sweep rule: two prefilling lanes with nothing ready take sweep turns round-robin") {
        const Run run = simulate({Sim{.prompt = 40000, .parts = 0}, Sim{.prompt = 34000, .parts = 0}}, sweeps, 4);
        CHECK(run.steps == Sizes{32768, 32768, 7232, 1232});
    }

    TEST_CASE("sweep_rows(ModelInfo): a backend that sets only chunk_tokens has no sweep, never a smaller cap") {
        using ttiom::engine::ModelInfo;
        using ttiom::engine::sweep_rows;
        CHECK(
            sweep_rows(ModelInfo{
                .vocab = 1,
                .bos = 0,
                .eos = 0,
                .max_context = 1,
                .kv_mib = 0,
                .cache_slots = 0,
                .sessions = 1,
                .chunk_tokens = 8192}) == 8192);
        CHECK(
            sweep_rows(ModelInfo{
                .vocab = 1,
                .bos = 0,
                .eos = 0,
                .max_context = 1,
                .kv_mib = 0,
                .cache_slots = 0,
                .sessions = 1,
                .chunk_tokens = 2048,
                .sweep_tokens = 32768}) == 32768);
    }
}

TEST_SUITE("sessions") {
    constexpr std::int64_t T = 2414;  // the model's tail (LAYER-SKIP-CHECK findings § 2)

    TEST_CASE("layer skip, full_from: a chunk skips iff it ends at or before P − T") {
        CHECK(full_from(4462, 2048, 2048, T) == 2048);  // ends at 2,048 = P − T
        CHECK(full_from(4461, 2048, 2048, T) == 0);     // ends one row after P − T
        CHECK(full_from(2414, 2048, 2048, T) == 0);
        CHECK(full_from(100000, 2048, 2048, 0) == 0);  // no tail: the key off
        CHECK(full_from(100000, 32, 32, T) == 0);      // a 32-row shape: prefill.chunk_tokens 32
        CHECK(full_from(100000, 33, 2048, T) == 33);
        CHECK(full_from(100000, 1000, 2048, T) == 1000);  // a cut chunk
    }

    TEST_CASE("layer skip, full_from: a Prefill Sweep never skips, wherever it ends") {
        CHECK(full_from(100000, 4096, 2048, T) == 0);     // two chunks, both before P − T
        CHECK(full_from(100000, 2049, 2048, T) == 0);     // one row over the chunk
        CHECK(full_from(40000, 32768, 2048, T) == 0);     // a prompt longer than sweep_tokens + T
        CHECK(full_from(8192, 8192, 2048, T) == 0);       // the speed prompt as one sweep
        CHECK(full_from(100000, 2048, 2048, T) == 2048);  // the same prompt's chunk call still skips
    }

    TEST_CASE("layer skip, prompt_plan: under Prefill Sweeps the sweep calls run every layer") {
        // prefill.sweep_tokens 32,768 at chunk 2,048, as "auto" in MXFP4 / 64 GB.
        for (const std::int64_t p : {std::int64_t{8192}, 32768 + T, std::int64_t{40000}, std::int64_t{70000}}) {
            CAPTURE(p);
            const std::vector<PlannedChunk> plan = prompt_plan(p, 2048, 32768, 1, T, true);
            std::int64_t at = 0;
            for (const PlannedChunk& c : plan) {
                CHECK(c.first == at);
                CHECK(c.rows == prompt_feed(p - at, 32768, 1).rows);
                CHECK(c.full_from == (c.rows <= 2048 ? full_from(p - at, c.rows, 2048, T) : 0));
                at += c.rows;
            }
            CHECK(at == p);
        }
        CHECK(prompt_plan(8192, 2048, 32768, 1, T, true) == std::vector<PlannedChunk>{{0, 8192, true, 0}});
        CHECK(
            prompt_plan(40000, 2048, 32768, 1, T, true) ==
            std::vector<PlannedChunk>{{0, 32768, true, 0}, {32768, 7232, true, 0}});
        // sweep_tokens = the chunk: no sweep, the chunk plan.
        CHECK(prompt_plan(8192, 2048, 2048, 1, T, true) == prompt_plan(8192, 2048, 0, 1, T, true));
        CHECK(prompt_plan(8192, 2048, 2048, 1, T, true)[1].full_from == 2048);
    }

    TEST_CASE(
        "layer skip, prompt_plan: over 1 .. 3 chunks plus the tail, rows from P − T run every layer, earlier chunks "
        "skip") {
        for (const std::int64_t chunk : {2048, 4096, 8192}) {
            for (const std::int32_t sessions : {1, 32}) {
                for (const std::int64_t k : {1, 2, 3}) {
                    for (const std::int64_t extra : {-1, 0, 1, 31, 777}) {
                        const std::int64_t p = (k * chunk) + T + extra;
                        CAPTURE(chunk);
                        CAPTURE(sessions);
                        CAPTURE(p);
                        const std::vector<PlannedChunk> plan = prompt_plan(p, chunk, chunk, sessions, T, true);
                        REQUIRE(plan == prompt_plan(p, chunk, chunk, sessions, T, true));
                        // The calls are prompt_feed's, uncut.
                        std::int64_t at = 0, skipped_chunks = 0, skipped_rows = 0;
                        for (const PlannedChunk& c : plan) {
                            const PromptFeed f = prompt_feed(p - at, chunk, sessions);
                            CHECK(c.first == at);
                            CHECK(c.chunk == f.chunk);
                            CHECK(c.rows == f.rows);
                            CHECK((c.full_from == 0 || c.full_from == c.rows));  // whole chunks only
                            if (c.full_from == c.rows) {
                                CHECK(c.chunk);
                                CHECK(c.first + c.rows <= p - T);  // no row of [P − T, P) skips
                                ++skipped_chunks;
                                skipped_rows += c.rows;
                            } else {
                                // A chunk that ran every layer reaches past P − T, or is not a chunk.
                                CHECK((!c.chunk || c.first + c.rows > p - T));
                            }
                            at += c.rows;
                        }
                        CHECK(at == p);
                        // Every whole chunk before P − T: ⌊(P − T) / C⌋ of them.
                        CHECK(skipped_chunks == (p - T) / chunk);
                        CHECK(skipped_rows == (p - T) / chunk * chunk);
                    }
                }
            }
        }
    }

    TEST_CASE("layer skip, prompt_plan: prompts of at most T tokens, the key off, or no tail skip nothing") {
        for (const std::int64_t p : {1, 20, 32, 33, 2048, 2414}) {
            for (const std::int32_t sessions : {1, 32}) {
                for (const PlannedChunk& c : prompt_plan(p, 2048, 2048, sessions, T, true)) {
                    CHECK(c.full_from == 0);
                }
            }
        }
        for (const PlannedChunk& c : prompt_plan(20000, 2048, 2048, 1, T, false)) {
            CHECK(c.full_from == 0);
        }
        for (const PlannedChunk& c : prompt_plan(20000, 2048, 2048, 1, 0, true)) {
            CHECK(c.full_from == 0);
        }
    }

    TEST_CASE("layer skip, prompt_plan: a short-prompt part is never a chunk and never skips") {
        // 3 × 2,048 + 20 at sessions 32: the 20-row end is a part; at sessions 1 a chunk, which runs every layer.
        const std::vector<PlannedChunk> plan = prompt_plan(6144 + 20, 2048, 2048, 32, T, true);
        REQUIRE(plan.size() == 4);
        CHECK(plan.back() == PlannedChunk{.first = 6144, .rows = 20, .chunk = false, .full_from = 0});
        CHECK(plan[0].full_from == 2048);
        CHECK(plan[1].full_from == 0);
        CHECK(plan[2].full_from == 0);
        CHECK(
            prompt_plan(6144 + 20, 2048, 2048, 1, T, true).back() ==
            PlannedChunk{.first = 6144, .rows = 20, .chunk = true, .full_from = 0});
    }

    TEST_CASE("layer skip, full_from under cut chunks: the rule at each turn never skips a row of [P − T, P)") {
        // A 20,000-row prompt beside a decoding request (chunks cut to 2,048) and alone, under the grown rule.
        const std::int64_t p = 20000;
        for (const bool beside : {false, true}) {
            CAPTURE(beside);
            std::vector<Sim> sims = {Sim{.prompt = p, .parts = 0}};
            if (beside) {
                sims.push_back(Sim{.prompt = 1, .parts = 3});
            }
            const Run run = simulate(sims, grown, 32);
            std::int64_t at = 0, skipped = 0;
            for (const std::int64_t n : run.sizes[0]) {
                REQUIRE(n > 0);  // every call of this prompt is a chunk
                const std::int64_t from = full_from(p - at, n, grown.chunk, T);
                CHECK((from == 0 || from == n));
                if (from == n) {
                    CHECK(at + n <= p - T);
                    skipped += n;
                } else {
                    CHECK(at + n > p - T);
                }
                at += n;
            }
            CHECK(skipped > 0);
            CHECK(skipped <= p - T);
        }
    }

    TEST_CASE("layer skip, full_from under the sweep rule: only the calls cut to the shared size skip") {
        // 40,000 rows beside a decoding request (512-row turns while it has parts), then sweeps alone.
        const ChunkRule rule{.chunk = 2048, .shared = 512, .always_shared = false, .sweep = 32768};
        const std::int64_t p = 40000;
        const Run run = simulate({Sim{.prompt = p, .parts = 0}, Sim{.prompt = 1, .parts = 3}}, rule, 4);
        std::int64_t at = 0, skipped = 0, sweeps = 0;
        for (const std::int64_t n : run.sizes[0]) {
            REQUIRE(n > 0);
            const std::int64_t from = full_from(p - at, n, rule.chunk, T);
            if (n > rule.chunk) {
                CHECK(from == 0);
                ++sweeps;
            } else {
                CHECK(from == (at + n <= p - T ? n : 0));
            }
            skipped += from;
            at += n;
        }
        CHECK(sweeps > 0);
        CHECK(skipped > 0);
    }
}

// Restore Points and the cuts (006-CACHE/POINTS, docs/architecture.md § 8.2.5 rule 7).
TEST_SUITE("sessions") {
    constexpr std::int64_t T = 2414;
    using Calls = std::vector<std::pair<std::int64_t, std::int64_t>>;  // [first, end)

    Calls calls_of(const std::vector<PlannedChunk>& plan) {
        Calls out;
        for (const PlannedChunk& c : plan) {
            out.emplace_back(c.first, c.first + c.rows);
        }
        return out;
    }

    std::vector<PlannedPoint> points_of(const std::vector<PlannedChunk>& plan) {
        std::vector<PlannedPoint> out;
        for (const PlannedChunk& c : plan) {
            out.insert(out.end(), c.points.begin(), c.points.end());
        }
        return out;
    }

    CacheTargets marks_at(std::vector<std::int64_t> marks) { return {.on = true, .marks = std::move(marks)}; }

    // prompt_plan before this Issue, verbatim: the cache-off reference.
    std::vector<PlannedChunk> old_plan(
        std::int64_t prompt,
        std::int64_t chunk_tokens,
        std::int64_t sweep_tokens,
        std::int32_t sessions,
        std::int64_t tail,
        bool flag) {
        std::vector<PlannedChunk> plan;
        const std::int64_t cap = std::max(chunk_tokens, sweep_tokens);
        for (std::int64_t at = 0; at < prompt;) {
            const PromptFeed f = prompt_feed(prompt - at, cap, sessions);
            plan.push_back(
                {.first = at,
                 .rows = f.rows,
                 .chunk = f.chunk,
                 .full_from = f.chunk && flag ? full_from(prompt - at, f.rows, chunk_tokens, tail) : 0});
            at += f.rows;
        }
        return plan;
    }

    TEST_CASE("points, cache off: the calls and full_from are unchanged, with no points") {
        for (const std::int64_t p : {1, 31, 32, 33, 2047, 2048, 2049, 10000, 40000}) {
            for (const std::int64_t sweep : {2048, 8192, 32768}) {
                for (const std::int32_t sessions : {1, 4}) {
                    for (const std::int64_t tail : {std::int64_t{0}, T}) {
                        for (const bool flag : {false, true}) {
                            CAPTURE(p);
                            CAPTURE(sweep);
                            CAPTURE(sessions);
                            CAPTURE(tail);
                            CAPTURE(flag);
                            const std::vector<PlannedChunk> plan =
                                prompt_plan(p, 2048, sweep, sessions, tail, flag, CacheTargets{});
                            CHECK(plan == old_plan(p, 2048, sweep, sessions, tail, flag));
                            CHECK(points_of(plan).empty());
                        }
                    }
                }
            }
        }
        // The functions alone, off: prompt_feed, P − at, no point, even with targets set.
        const CacheTargets off{.on = false, .prompt_end = 2995, .segments = {1500}, .marks = {1000}};
        CHECK(target_left(off, 100, 3000) == 2900);
        const PromptFeed f = cache_feed(off, 0, 3000, 2048, 1);
        CHECK(f.chunk);
        CHECK(f.rows == 2048);
        CHECK(call_points(off, 0, 2048, 3000, 0, 0).empty());
        CHECK(prompt_plan(3000, 2048, 2048, 1, T, true, off) == old_plan(3000, 2048, 2048, 1, T, true));
    }

    TEST_CASE("points, mark cut: a mark ends its call, wherever it lies") {
        const std::vector<PlannedChunk> plan = prompt_plan(10000, 2048, 2048, 1, 0, false, marks_at({5000}));
        CHECK(
            calls_of(plan) == Calls{{0, 2048}, {2048, 4096}, {4096, 5000}, {5000, 7048}, {7048, 9096}, {9096, 10000}});
        REQUIRE(plan.size() == 6);
        CHECK(plan[2].points == std::vector<PlannedPoint>{{5000, PointKind::mark}});
        CHECK(points_of(plan) == std::vector<PlannedPoint>{{5000, PointKind::mark}});
        // An odd mark cuts the same way.
        const std::vector<PlannedChunk> odd = prompt_plan(10000, 2048, 2048, 1, 0, false, marks_at({5001}));
        CHECK(calls_of(odd) == Calls{{0, 2048}, {2048, 4096}, {4096, 5001}, {5001, 7049}, {7049, 9097}, {9097, 10000}});
        CHECK(points_of(odd) == std::vector<PlannedPoint>{{5001, PointKind::mark}});
        // A mark at an offer's end cuts nothing.
        const std::vector<PlannedChunk> at_end = prompt_plan(10000, 2048, 2048, 1, 0, false, marks_at({6144}));
        CHECK(calls_of(at_end) == calls_of(prompt_plan(10000, 2048, 2048, 1, 0, false)));
        CHECK(points_of(at_end) == std::vector<PlannedPoint>{{6144, PointKind::mark}});
        // Under Prefill Sweeps.
        CHECK(
            calls_of(prompt_plan(10000, 2048, 8192, 1, 0, false, marks_at({5000}))) == Calls{{0, 5000}, {5000, 10000}});
        // cache_feed alone.
        const PromptFeed f = cache_feed(marks_at({5000}), 4096, 10000, 2048, 1);
        CHECK(f.chunk);
        CHECK(f.rows == 904);
    }

    TEST_CASE("points, cut at sessions > 1: a cut of at most 32 rows is a short-prompt part") {
        const auto feed = [](std::int64_t p, std::int64_t mark, std::int64_t at) {
            return cache_feed(marks_at({mark}), at, p, 2048, 4);
        };
        PromptFeed f = feed(100, 50, 0);
        CHECK((f.chunk && f.rows == 50));
        f = feed(100, 50, 50);
        CHECK((f.chunk && f.rows == 50));
        f = feed(100, 20, 0);
        CHECK((!f.chunk && f.rows == 20));
        f = feed(100, 20, 20);
        CHECK((f.chunk && f.rows == 80));
        f = feed(40, 15, 0);
        CHECK((!f.chunk && f.rows == 15));
        f = feed(40, 15, 15);
        CHECK((!f.chunk && f.rows == 25));
        CHECK(
            prompt_plan(100, 2048, 2048, 4, 0, false, marks_at({20})) ==
            std::vector<PlannedChunk>{
                {.first = 0, .rows = 20, .chunk = false, .full_from = 0, .points = {{20, PointKind::mark}}},
                {.first = 20, .rows = 80, .chunk = true, .full_from = 0}});
    }

    TEST_CASE("points, end of prompt: an odd H ends its call, an even one is read inside it") {
        const auto with_h = [](std::int64_t h) { return CacheTargets{.on = true, .prompt_end = h}; };
        std::vector<PlannedChunk> plan = prompt_plan(3000, 2048, 2048, 1, 0, false, with_h(2995));
        CHECK(calls_of(plan) == Calls{{0, 2048}, {2048, 2995}, {2995, 3000}});
        CHECK(plan[1].points == std::vector<PlannedPoint>{{2995, PointKind::prompt_end}});
        CHECK(points_of(plan) == std::vector<PlannedPoint>{{2995, PointKind::prompt_end}});
        plan = prompt_plan(3000, 2048, 2048, 1, 0, false, with_h(2996));
        CHECK(calls_of(plan) == Calls{{0, 2048}, {2048, 3000}});
        CHECK(plan[1].points == std::vector<PlannedPoint>{{2996, PointKind::prompt_end}});
        plan = prompt_plan(3000, 2048, 2048, 1, 0, false, with_h(3000));
        CHECK(calls_of(plan) == Calls{{0, 2048}, {2048, 3000}});
        CHECK(points_of(plan) == std::vector<PlannedPoint>{{3000, PointKind::prompt_end}});
        // Out of the ring's reach.
        CHECK(call_points(with_h(2996), 2048, 3000, 3000, 2997, 0).empty());
        CHECK(
            call_points(with_h(2996), 2048, 3000, 3000, 2996, 0) ==
            std::vector<PlannedPoint>{{2996, PointKind::prompt_end}});
    }

    TEST_CASE("points, lowest and parity: segment ends out of reach drop, odd ones move one back") {
        CacheTargets t{.on = true, .prompt_end = 19990, .segments = {8500, 9601}};
        CHECK(
            call_points(t, 8192, 12288, 20000, 8192, 7000) ==
            std::vector<PlannedPoint>{{8500, PointKind::segment}, {9600, PointKind::segment}});
        CHECK(call_points(t, 8192, 12288, 20000, 9000, 7000) == std::vector<PlannedPoint>{{9600, PointKind::segment}});
        t.segments = {8500, 9000};
        CHECK(call_points(t, 8192, 12288, 20000, 8192, 7000) == std::vector<PlannedPoint>{{8500, PointKind::segment}});
        // An odd segment end at the call's end stays; an odd mark or H inside a call (never planned) is no point.
        t.segments = {12287};
        CHECK(call_points(t, 8192, 12287, 20000, 8192, 7000) == std::vector<PlannedPoint>{{12287, PointKind::segment}});
        CHECK(call_points(CacheTargets{.on = true, .prompt_end = 9001, .marks = {9003}}, 8192, 12288, 20000, 8192, 0)
                  .empty());
        // One point per position: a mark outranks H, H a segment.
        CHECK(
            call_points(
                CacheTargets{.on = true, .prompt_end = 10000, .segments = {10000}, .marks = {10000}},
                8192,
                10000,
                20000,
                8192,
                0) == std::vector<PlannedPoint>{{10000, PointKind::mark}});
        CHECK(
            call_points(
                CacheTargets{.on = true, .prompt_end = 10000, .segments = {10000}}, 8192, 10000, 20000, 8192, 0) ==
            std::vector<PlannedPoint>{{10000, PointKind::prompt_end}});
    }

    TEST_CASE("points, layer skip: the T rows before a mark run every layer") {
        std::vector<PlannedChunk> plan = prompt_plan(20000, 2048, 2048, 1, T, true, marks_at({10000}));
        CHECK(
            calls_of(plan) == Calls{
                                  {0, 2048},
                                  {2048, 4096},
                                  {4096, 6144},
                                  {6144, 8192},
                                  {8192, 10000},
                                  {10000, 12048},
                                  {12048, 14096},
                                  {14096, 16144},
                                  {16144, 18192},
                                  {18192, 20000}});
        std::vector<bool> skips;
        for (const PlannedChunk& c : plan) {
            CHECK((c.full_from == 0 || c.full_from == c.rows));
            skips.push_back(c.full_from > 0);
        }
        CHECK(skips == std::vector<bool>{true, true, true, false, false, true, true, true, false, false});
        CHECK(points_of(plan) == std::vector<PlannedPoint>{{10000, PointKind::mark}});
        CHECK(target_left(marks_at({10000}), 6144, 20000) == 3856);
        CHECK(target_left(marks_at({10000}), 10000, 20000) == 10000);
        // Without the mark: the chunks ending at or before 16,384 skip, the last two run in full.
        plan = prompt_plan(20000, 2048, 2048, 1, T, true, CacheTargets{.on = true});
        REQUIRE(plan.size() == 10);
        for (const PlannedChunk& c : plan) {
            CHECK(c.full_from == (c.first + c.rows <= 16384 ? c.rows : 0));
        }
    }

    TEST_CASE("points, H as a skip target: the chunk ending in (H − T, P − T] runs in full") {
        std::vector<PlannedChunk> plan =
            prompt_plan(14710, 2048, 2048, 1, T, true, CacheTargets{.on = true, .prompt_end = 14700});
        REQUIRE(plan.size() == 8);
        CHECK(plan[5].first == 10240);
        CHECK(plan[5].full_from == 0);
        CHECK(plan[4].full_from == 2048);
        CHECK(points_of(plan) == std::vector<PlannedPoint>{{14700, PointKind::prompt_end}});
        plan = prompt_plan(14710, 2048, 2048, 1, T, true, CacheTargets{.on = true});
        CHECK(plan[5].full_from == 2048);
    }

    TEST_CASE("points, segment thinning: segment_gap from the previous point and before H, none after H") {
        CacheTargets t{.on = true, .prompt_end = 9990};
        for (std::int64_t s = 100; s <= 9900; s += 100) {
            t.segments.push_back(s);
        }
        const std::vector<PlannedChunk> plan = prompt_plan(10000, 2048, 2048, 1, 0, false, t);
        const std::vector<PlannedPoint> points = points_of(plan);
        std::int64_t previous = 0;
        for (const PlannedPoint& p : points) {
            if (p.kind == PointKind::segment) {
                CHECK(p.position - previous >= segment_gap);
                CHECK(9990 - p.position >= segment_gap);
            }
            CHECK(p.position <= 9990);
            previous = p.position;
        }
        std::vector<PlannedPoint> expected;
        for (const std::int64_t s : {1100, 2200, 3300, 4400, 5500, 6600, 7700, 8800}) {
            expected.push_back({s, PointKind::segment});
        }
        expected.push_back({9990, PointKind::prompt_end});
        CHECK(points == expected);
        // None after H; with no H, none within segment_gap of P.
        t.prompt_end = 5000;
        for (const PlannedPoint& p : points_of(prompt_plan(10000, 2048, 2048, 1, 0, false, t))) {
            CHECK(p.position <= 5000);
        }
        t.prompt_end.reset();
        CHECK(
            points_of(prompt_plan(10000, 2048, 2048, 1, 0, false, t)).back() == PlannedPoint{8800, PointKind::segment});
    }

    TEST_CASE("points, kept: the Anchor 200 before H is a point, the gap rule still drops other segment ends") {
        // Cold: segment ends every 300 up to the Anchor A = 3000, H = A + 200; 1700 lies 500 after the point at 1200.
        CacheTargets t{.on = true, .prompt_end = 3200, .keep = {3000}};
        for (std::int64_t s = 300; s <= 3000; s += 300) {
            t.segments.push_back(s);
        }
        t.segments.insert(std::upper_bound(t.segments.begin(), t.segments.end(), 1700), 1700);
        CHECK(
            points_of(prompt_plan(3210, 2048, 2048, 1, 0, false, t)) ==
            std::vector<PlannedPoint>{
                {1200, PointKind::segment}, {3000, PointKind::segment}, {3200, PointKind::prompt_end}});
        t.keep.clear();
        CHECK(
            points_of(prompt_plan(3210, 2048, 2048, 1, 0, false, t)) ==
            std::vector<PlannedPoint>{{1200, PointKind::segment}, {3200, PointKind::prompt_end}});
    }

    TEST_CASE("points, kept: the last message's start 400 before H is a point") {
        CacheTargets t{
            .on = true,
            .start = 8000,
            .prompt_end = 12000,
            .segments = {9000, 10000, 11000, 11600, 11900},
            .keep = {11600}};
        const std::vector<PlannedPoint> expected{
            {10000, PointKind::segment}, {11600, PointKind::segment}, {12000, PointKind::prompt_end}};
        CHECK(points_of(prompt_plan(12010, 2048, 2048, 1, 0, false, t)) == expected);
        // Kept less than segment_gap after the previous point as well.
        t.keep = {10400};
        CHECK(
            call_points(t, 10240, 12010, 12010, 10240, 10000) ==
            std::vector<PlannedPoint>{{10400, PointKind::segment}, {12000, PointKind::prompt_end}});
    }

    TEST_CASE("points, kept: parity, start, reach and H as for a segment end") {
        CacheTargets t{.on = true, .start = 8000, .prompt_end = 12000, .keep = {11601}};
        CHECK(
            call_points(t, 10240, 12010, 12010, 10240, 10000) ==
            std::vector<PlannedPoint>{{11600, PointKind::segment}, {12000, PointKind::prompt_end}});
        t.keep = {11601};  // odd at the call's end: read there
        CHECK(
            call_points(t, 10240, 11601, 12010, 10240, 10000) ==
            std::vector<PlannedPoint>{{11601, PointKind::segment}});
        t.keep = {11600};  // out of reach
        CHECK(
            call_points(t, 10240, 12010, 12010, 11700, 10000) ==
            std::vector<PlannedPoint>{{12000, PointKind::prompt_end}});
        t.keep = {8000};  // not after start
        CHECK(call_points(t, 7000, 9000, 12010, 7000, 7000).empty());
        t.keep = {12004};  // after H
        CHECK(
            call_points(t, 10240, 12010, 12010, 10240, 10000) ==
            std::vector<PlannedPoint>{{12000, PointKind::prompt_end}});
        // On a segment end of its own: one point.
        t.keep = {11600};
        t.segments = {11600};
        CHECK(
            call_points(t, 10240, 12010, 12010, 10240, 10000) ==
            std::vector<PlannedPoint>{{11600, PointKind::segment}, {12000, PointKind::prompt_end}});
    }

    TEST_CASE("points, pre-token: Q a few tokens before H is read exactly, whatever segment_gap says") {
        // The previous point lies 100 before Q, H 4 after it; an even and an odd Q are each read at Q, never Q − 1.
        CacheTargets t{
            .on = true, .start = 8000, .prompt_end = 12000, .segments = {9000, 10000, 11000}, .pre_token = 11996};
        CHECK(
            call_points(t, 10240, 12010, 12010, 10240, 11896) ==
            std::vector<PlannedPoint>{{11996, PointKind::segment}, {12000, PointKind::prompt_end}});
        t.pre_token = 11997;  // odd: the call cut there reads it
        CHECK(
            call_points(t, 10240, 11997, 12010, 10240, 11896) ==
            std::vector<PlannedPoint>{{11997, PointKind::segment}});
        CHECK(
            call_points(t, 10240, 12010, 12010, 10240, 11896) ==
            std::vector<PlannedPoint>{{12000, PointKind::prompt_end}});
        t.keep = {11997};  // a kept point at the same position: Q's exact reading wins, one point
        CHECK(
            call_points(t, 10240, 11997, 12010, 10240, 11896) ==
            std::vector<PlannedPoint>{{11997, PointKind::segment}});
    }

    TEST_CASE("points, pre-token: an odd Q ends a call, a part at sessions > 1, a chunk at 1") {
        CacheTargets t{.on = true, .start = 8000, .prompt_end = 12000, .pre_token = 11997};
        for (const std::int32_t sessions : {1, 2}) {
            CAPTURE(sessions);
            const std::vector<PlannedChunk> plan = prompt_plan(12010, 2048, 2048, sessions, 0, false, t);
            CHECK(
                plan == std::vector<PlannedChunk>{
                            {8000, 2048, true, 0, {}},
                            {10048, 1949, true, 0, {{11997, PointKind::segment}}},
                            {11997, 13, sessions == 1, 0, {{12000, PointKind::prompt_end}}}});
        }
        t.pre_token = 11996;  // even: read inside the call
        CHECK(
            prompt_plan(12010, 2048, 2048, 2, 0, false, t) ==
            std::vector<PlannedChunk>{
                {8000, 2048, true, 0, {}},
                {10048, 1962, true, 0, {{11996, PointKind::segment}, {12000, PointKind::prompt_end}}}});
    }

    TEST_CASE("points, pre-token: start, reach and H bound Q") {
        CacheTargets t{.on = true, .start = 8000, .prompt_end = 12000, .pre_token = 8000};  // not after start
        CHECK(call_points(t, 7000, 9000, 12010, 7000, 7000).empty());
        t.pre_token = 11996;  // out of reach
        CHECK(
            call_points(t, 10240, 12010, 12010, 11998, 10000) ==
            std::vector<PlannedPoint>{{12000, PointKind::prompt_end}});
        t.pre_token = 12004;  // after H
        CHECK(
            call_points(t, 10240, 12010, 12010, 10240, 10000) ==
            std::vector<PlannedPoint>{{12000, PointKind::prompt_end}});
        t.pre_token = 12000;  // at H: one point
        CHECK(
            call_points(t, 10240, 12010, 12010, 10240, 10000) ==
            std::vector<PlannedPoint>{{12000, PointKind::prompt_end}});
        t.prompt_end.reset();  // no H: Q up to P
        t.pre_token = 12009;
        CHECK(cache_feed(t, 10240, 12010, 2048, 1).rows == 12009 - 10240);
        CHECK(
            call_points(t, 10240, 12009, 12010, 10240, 10000) ==
            std::vector<PlannedPoint>{{12009, PointKind::segment}});
    }

    TEST_CASE("points, property: cuts only at targets, every mark and H a point, every point exact") {
        std::mt19937_64 rng(20261127);
        const auto uniform = [&](std::int64_t lo, std::int64_t hi) {  // [lo, hi]
            return std::uniform_int_distribution<std::int64_t>(lo, hi)(rng);
        };
        for (int n = 0; n < 2000; ++n) {
            const std::int64_t p = uniform(1, 40000);
            const std::int64_t sweep = uniform(0, 1) == 0 ? 2048 : 8192;
            const std::int32_t sessions = uniform(0, 1) == 0 ? 1 : 4;
            const std::int64_t tail = uniform(0, 1) == 0 ? 0 : T;
            CacheTargets t{.on = true, .start = uniform(0, 1) == 0 ? 0 : uniform(0, p - 1)};
            const auto positions = [&](std::int64_t count) {  // ascending, unique, in (start, P]
                std::vector<std::int64_t> out;
                for (std::int64_t i = 0; i < count; ++i) {
                    out.push_back(uniform(t.start + 1, p));
                }
                std::sort(out.begin(), out.end());
                out.erase(std::unique(out.begin(), out.end()), out.end());
                return out;
            };
            t.marks = positions(uniform(0, 5));
            t.segments = positions(uniform(0, 40));
            for (const std::int64_t s : t.segments) {
                if (uniform(0, 7) == 0) {
                    t.keep.push_back(s);
                }
            }
            if (uniform(0, 3) > 0) {
                t.prompt_end = uniform(t.start + 1, p);
            }
            if (uniform(0, 1) == 0) {
                t.pre_token = uniform(t.start + 1, t.prompt_end.value_or(p));
            }
            CAPTURE(n);
            CAPTURE(p);
            CAPTURE(sweep);
            CAPTURE(sessions);
            CAPTURE(tail);
            CAPTURE(t.start);
            const std::vector<PlannedChunk> plan = prompt_plan(p, 2048, sweep, sessions, tail, true, t);
            const std::int64_t cap = std::max<std::int64_t>(2048, sweep);
            std::int64_t at = t.start, skipped_to = -1;  // the end of the last skipped call
            std::vector<std::int64_t> point_positions;
            for (const PlannedChunk& c : plan) {
                REQUIRE(c.first == at);
                REQUIRE(c.rows > 0);
                const std::int64_t end = c.first + c.rows;
                const bool at_mark = std::binary_search(t.marks.begin(), t.marks.end(), end);
                const bool at_odd_h = t.prompt_end == end && end % 2 == 1;
                const bool at_odd_q = t.pre_token == end && end % 2 == 1;
                CHECK(
                    (end == p || end == at + prompt_feed(p - at, cap, sessions).rows || at_mark || at_odd_h ||
                     at_odd_q));
                if (c.full_from > 0) {
                    skipped_to = end;
                }
                const std::int64_t lowest = skipped_to < 0 ? c.first : std::max(c.first, skipped_to + tail - 1);
                for (std::int64_t k : t.keep) {  // every kept end the call reaches, at or before H, is a point
                    if (k % 2 == 1 && k < end) {
                        --k;
                    }
                    if (k > c.first && k <= end && k >= lowest && k > t.start &&
                        (!t.prompt_end || k <= *t.prompt_end)) {
                        CAPTURE(k);
                        CHECK(std::any_of(
                            c.points.begin(), c.points.end(), [&](const PlannedPoint& q) { return q.position == k; }));
                    }
                }
                for (const PlannedPoint& q : c.points) {
                    CHECK(q.position > c.first);
                    CHECK(q.position <= end);
                    CHECK((q.position % 2 == 0 || q.position == end));
                    CHECK((skipped_to < 0 || skipped_to <= q.position - (T - 1)));
                    point_positions.push_back(q.position);
                }
                at = end;
            }
            CHECK(at == p);
            CHECK(std::is_sorted(point_positions.begin(), point_positions.end()));
            CHECK(std::adjacent_find(point_positions.begin(), point_positions.end()) == point_positions.end());
            std::vector<std::int64_t> must = t.marks;
            if (t.prompt_end) {
                must.push_back(*t.prompt_end);
            }
            if (t.pre_token && tail == 0) {  // read exactly; a skipped call may leave it out of reach (H is its target)
                must.push_back(*t.pre_token);
            }
            for (const std::int64_t r : must) {
                CAPTURE(r);
                CHECK(std::binary_search(point_positions.begin(), point_positions.end(), r));
            }
            if (t.marks.empty() && !t.prompt_end && !t.pre_token) {
                std::vector<PlannedChunk> bare = plan;
                const std::vector<PlannedChunk> off =
                    prompt_plan(p, 2048, sweep, sessions, tail, true, CacheTargets{.start = t.start});
                for (PlannedChunk& c : bare) {
                    c.points.clear();
                }
                CHECK(bare == off);
            }
        }
    }

    TEST_CASE("points, final_point: the end of generation, if after start and in reach") {
        const CacheTargets on{.on = true, .start = 4000};
        CHECK(final_point(on, 9000, 8557) == PlannedPoint{9000, PointKind::generation_end});
        CHECK(final_point(on, 9001, 8557) == PlannedPoint{9001, PointKind::generation_end});  // any parity
        CHECK_FALSE(final_point(on, 9000, 9001));
        CHECK_FALSE(final_point(on, 4000, 0));
        CHECK_FALSE(final_point(CacheTargets{}, 9000, 8557));
    }
}
