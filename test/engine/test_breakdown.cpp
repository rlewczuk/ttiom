// SPDX-License-Identifier: Apache-2.0

// perf::Breakdown (002-ENGINE/PERF/BREAKDOWN spec § Components) on a fake clock: exclusive scopes, untimed scopes,
// deltas and counts.

#include <doctest/doctest.h>

#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "ttiom/perf/breakdown.hpp"

using ttiom::perf::Breakdown;
using ttiom::perf::Event;
using ttiom::perf::Part;
using ttiom::perf::Scope;
using ttiom::perf::Totals;
using ttiom::perf::Write;

namespace {

Breakdown::Clock::time_point fake_time{};
Breakdown::Clock::time_point fake_now() { return fake_time; }
void advance(int ms) { fake_time += std::chrono::milliseconds(ms); }

Breakdown::Options fake(bool timed = true, bool sync_segments = false) {
    return {.timed = timed, .sync_segments = sync_segments, .now = &fake_now};
}

}  // namespace

TEST_SUITE("breakdown") {
    TEST_CASE("nested scopes are counted once: outer 10 ms with an inner 3 ms gives 7 and 3") {
        Breakdown b(fake());
        {
            const Scope outer(&b, Part::cold);
            advance(4);
            {
                const Scope inner(&b, Part::sync);
                advance(3);
            }
            advance(3);
        }
        advance(5);  // outside every scope: charged to nothing
        CHECK(b.totals()[Part::cold] == doctest::Approx(7.0));
        CHECK(b.totals()[Part::sync] == doctest::Approx(3.0));
        CHECK(b.totals().sum_ms() == doctest::Approx(10.0));
    }

    TEST_CASE("a scope of the enclosing part and repeated scopes add up") {
        Breakdown b(fake());
        for (int i = 0; i < 3; ++i) {
            const Scope s(&b, Part::routing);
            advance(2);
            const Scope again(&b, Part::routing);
            advance(1);
        }
        CHECK(b.totals()[Part::routing] == doctest::Approx(9.0));
    }

    TEST_CASE("untimed and null: scopes and add charge nothing; counts still count on an untimed one") {
        Breakdown b(fake(false));
        {
            const Scope s(&b, Part::device_a);
            advance(5);
        }
        b.add(Part::sampling, 2.0);
        b.step();
        b.writes(Write::l2, 3);
        b.readback();
        b.replay();
        CHECK(b.totals().sum_ms() == 0.0);
        CHECK(b.totals().steps == 1);
        CHECK(b.totals().writes == 3);
        CHECK(b.totals().class_writes[static_cast<std::size_t>(Write::l2)] == 3);
        CHECK(b.totals().readbacks == 1);
        CHECK(b.totals().replays == 1);
        {
            const Scope none(nullptr, Part::cold);
            advance(1);
        }
        ttiom::perf::count_writes(nullptr, ttiom::perf::Write::p, 2);
        ttiom::perf::count_readback(nullptr);
        ttiom::perf::count_replay(nullptr);
    }

    TEST_CASE("deltas: the difference of two snapshots is the work between them, the writes by class too") {
        Breakdown b(fake());
        {
            const Scope s(&b, Part::dispatch);
            advance(2);
        }
        b.step();
        b.writes(Write::p, 16);
        const Totals before = b.totals();
        {
            const Scope s(&b, Part::dispatch);
            advance(5);
        }
        b.add(Part::sampling, 1.5);
        b.step();
        b.step();
        b.writes(Write::p, 9);
        b.writes(Write::e0, 1);
        b.writes(Write::e, 2);
        b.writes(Write::l2, 20);
        b.writes(Write::l3, 40);
        b.readback();
        b.replay();
        b.replay();
        const Totals d = b.totals() - before;
        CHECK(d[Part::dispatch] == doctest::Approx(5.0));
        CHECK(d[Part::sampling] == doctest::Approx(1.5));
        CHECK(d.steps == 2);
        CHECK(d.writes == 72);
        CHECK(d.class_writes == std::array<std::uint64_t, ttiom::perf::kWrites>{9, 20, 40, 1, 2});  // p, l2, l3, e0, e
        CHECK(d.readbacks == 1);
        CHECK(d.replays == 2);
    }

    TEST_CASE("stall and demand reads: counted untimed too, outside sum_ms, in deltas and sums") {
        Breakdown b(fake(false));
        ttiom::perf::count_stall(&b, 6.5);
        ttiom::perf::count_demand_read(&b, 4096, 0.5, 1.5);
        const Totals before = b.totals();
        ttiom::perf::count_stall(&b, 2.0);
        ttiom::perf::count_demand_read(&b, 8192, 0.25, 2.0);
        ttiom::perf::count_demand_read(&b, 4096, 1.0, 0.5);
        ttiom::perf::count_stall(nullptr, 1.0);  // null: nothing
        ttiom::perf::count_demand_read(nullptr, 1, 1.0, 1.0);
        const Totals& t = b.totals();
        CHECK(t.stall_ms == doctest::Approx(8.5));
        CHECK(t.demand_reads == 3);
        CHECK(t.demand_bytes == 16384);
        CHECK(t.demand_queue_ms == doctest::Approx(1.75));
        CHECK(t.demand_read_ms == doctest::Approx(4.0));
        CHECK(t.sum_ms() == 0.0);  // stall_ms lies within cold_ms: not a part of its own
        const Totals d = t - before;
        CHECK(d.stall_ms == doctest::Approx(2.0));
        CHECK(d.demand_reads == 2);
        CHECK(d.demand_bytes == 12288);
        CHECK(d.demand_queue_ms == doctest::Approx(1.25));
        CHECK(d.demand_read_ms == doctest::Approx(2.5));
        const Totals s = d + before;
        CHECK(s.stall_ms == doctest::Approx(8.5));
        CHECK(s.demand_reads == 3);
        CHECK(s.demand_bytes == 16384);
        CHECK(s.demand_queue_ms == doctest::Approx(1.75));
        CHECK(s.demand_read_ms == doctest::Approx(4.0));
        Breakdown timed(fake());
        timed.stall(3.0);
        CHECK(timed.totals().stall_ms == doctest::Approx(3.0));
        CHECK(timed.totals().sum_ms() == 0.0);
    }

    TEST_CASE("sync_segments: one record per step, drained by take_segments") {
        Breakdown off(fake());
        off.step();
        CHECK(off.take_segments().empty());
        CHECK_THROWS_AS(off.segments(), std::logic_error);

        Breakdown b(fake(true, true));
        b.step();
        b.segments().a_ms[3] = 1.25;
        b.step();
        b.segments().h_ms = 2.0;
        const auto records = b.take_segments();
        REQUIRE(records.size() == 2);
        CHECK(records[0].a_ms[3] == 1.25);
        CHECK(records[1].h_ms == 2.0);
        CHECK(b.take_segments().empty());
    }

    TEST_CASE("layer_events: offsets from the layer's landing, NaN where not reached; no-ops when off") {
        Breakdown off(fake());
        off.step();
        off.landed(0);
        off.mark(0, Event::picks);
        CHECK(off.take_segments().empty());

        Breakdown b({.layer_events = true, .now = &fake_now});
        b.step();
        b.landed(2);
        advance(3);
        b.mark(2, Event::picks);
        b.landed(3);
        b.mark(2, Event::pool_done, fake_now() + std::chrono::milliseconds(1));
        advance(2);
        b.mark(2, Event::a_next_enqueued);
        b.mark(3, Event::split);
        const auto records = b.take_segments();
        REQUIRE(records.size() == 1);
        const auto& e = records[0].events;
        CHECK(e[2][static_cast<std::size_t>(Event::picks)] == 3.0F);
        CHECK(e[2][static_cast<std::size_t>(Event::pool_done)] == 4.0F);
        CHECK(e[2][static_cast<std::size_t>(Event::a_next_enqueued)] == 5.0F);
        CHECK(e[3][static_cast<std::size_t>(Event::split)] == 2.0F);
        CHECK(std::isnan(e[2][static_cast<std::size_t>(Event::split)]));
        CHECK(std::isnan(e[0][static_cast<std::size_t>(Event::picks)]));
        CHECK(records[0].a_ms[0] == 0.0);
    }
}
