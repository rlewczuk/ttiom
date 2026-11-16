// SPDX-License-Identifier: Apache-2.0

// The step choice (002-ENGINE/BATCH/SCHEDULER) against docs/architecture.md § 8.2.5's scheduling rules, one case
// per rule, on hand-made lanes. Expected choices are worked out from the rules' text.

#include <doctest/doctest.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <vector>

#include "engine/scheduler.hpp"

using ttiom::engine::PartKind;
using ttiom::engine::detail::Lane;
using ttiom::engine::detail::lowest_free;
using ttiom::engine::detail::PromptSplit;
using ttiom::engine::detail::ReadyPart;
using ttiom::engine::detail::split_prompt;
using ttiom::engine::detail::StepChoice;
using ttiom::engine::detail::StepChooser;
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

// A request in a small simulation of the loop: a prompt split, then `parts` decode parts.
struct Sim {
    PromptSplit split;
    std::size_t decodes;
    std::size_t next_chunk = 0;
    bool part_done = false;
    std::vector<std::int64_t> sizes{};  // its calls: +n a chunk of n, -n a part of n rows
};

// Runs the requests from the same start through the chooser; returns each one's calls.
std::vector<Sizes> simulate(std::vector<Sim> sims) {
    StepChooser chooser;
    std::vector<std::uint64_t> since(sims.size(), 0);
    for (std::uint64_t step = 0;; ++step) {
        std::vector<Lane> lanes;
        std::vector<std::size_t> of;
        for (std::size_t r = 0; r < sims.size(); ++r) {
            Sim& s = sims[r];
            Lane l{.admission = r};
            if (s.next_chunk < s.split.chunks.size()) {
                l.chunk = s.split.chunks[s.next_chunk];
            } else if (s.split.part > 0 && !s.part_done) {
                l.part = ReadyPart{
                    .kind = PartKind::prompt, .rows = static_cast<std::size_t>(s.split.part), .since = since[r]};
            } else if (s.decodes > 0) {
                l.part = ReadyPart{.kind = PartKind::decode, .rows = 1, .since = since[r]};
            } else {
                continue;
            }
            lanes.push_back(l);
            of.push_back(r);
        }
        if (lanes.empty()) {
            break;
        }
        const StepChoice c = chooser.next(lanes);
        REQUIRE_FALSE(c.empty());
        if (c.chunk) {
            Sim& s = sims[of[*c.chunk]];
            s.sizes.push_back(s.split.chunks[s.next_chunk++]);
            since[of[*c.chunk]] = step + 1;
        }
        for (const std::size_t i : c.parts) {
            Sim& s = sims[of[i]];
            const ReadyPart& p = *lanes[i].part;  // NOLINT(bugprone-unchecked-optional-access): a chosen part is ready
            s.sizes.push_back(-static_cast<std::int64_t>(p.rows));
            if (p.kind == PartKind::prompt) {
                s.part_done = true;
            } else {
                --s.decodes;
            }
            since[of[i]] = step + 1;
        }
    }
    std::vector<Sizes> out;
    out.reserve(sims.size());
    for (const Sim& s : sims) {
        out.push_back(s.sizes);
    }
    return out;
}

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

    TEST_CASE("step choice, rule 5: chunk boundaries equal those alone; short prompts are one part") {
        const auto check =
            [](std::int64_t p, std::int64_t chunk, std::int32_t sessions, const Sizes& chunks, std::int64_t part) {
                CAPTURE(p);
                CAPTURE(chunk);
                CAPTURE(sessions);
                const PromptSplit s = split_prompt(p, chunk, sessions);
                CHECK(s.chunks == chunks);
                CHECK(s.part == part);
            };
        check(1, 256, 32, {}, 1);
        check(32, 256, 32, {}, 32);
        check(33, 256, 32, {33}, 0);
        check(256, 256, 32, {256}, 0);
        check(512, 256, 32, {256, 256}, 0);
        check(256 + 32, 256, 32, {256}, 32);
        check(256 + 33, 256, 32, {256, 33}, 0);
        check(1000, 256, 32, {256, 256, 256, 232}, 0);
        check(2 * 32 + 5, 32, 4, {32, 32}, 5);
        // sessions = 1: v1, every prompt in chunks.
        check(5, 256, 1, {5}, 0);
        check(256 + 32, 256, 1, {256, 32}, 0);
        check(512, 256, 1, {256, 256}, 0);
    }

    TEST_CASE("step choice, rule 6: a request's chunk and part sizes are the same alone and with other requests") {
        const auto sim = [](std::int64_t p, std::size_t decodes) {
            return Sim{.split = split_prompt(p, 256, 32), .decodes = decodes};
        };
        const std::vector<Sim> all = {sim(1000, 5), sim(20, 8), sim(300, 3), sim(32, 4), sim(600, 2), sim(1, 6)};
        const std::vector<Sizes> together = simulate(all);
        for (std::size_t r = 0; r < all.size(); ++r) {
            CAPTURE(r);
            CHECK(together[r] == simulate({all[r]})[0]);
        }
        CHECK(together[0] == Sizes{256, 256, 256, 232, -1, -1, -1, -1, -1});
        CHECK(together[1].front() == -20);
    }
}
