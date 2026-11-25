// SPDX-License-Identifier: Apache-2.0

// perf::Breakdown (002-ENGINE/PERF/BREAKDOWN spec § Components) on a fake clock: exclusive scopes, untimed scopes,
// deltas and counts.

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "engine/request.hpp"
#include "ttiom/perf/breakdown.hpp"

using ttiom::perf::Breakdown;
using ttiom::perf::Event;
using ttiom::perf::kLayers;
using ttiom::perf::LatencyHistogram;
using ttiom::perf::Part;
using ttiom::perf::Scope;
using ttiom::perf::SegmentTimes;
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

    TEST_CASE("stream counts: per layer, counted untimed too, outside sum_ms, in deltas and sums") {
        Breakdown b(fake(false));
        ttiom::perf::count_stream(
            &b, {.reads = 3, .bytes = 300, .offline_bytes = 300, .joins = 1, .stall_ms = 2.5, .span_ms = 7.0});
        const Totals before = b.totals();
        ttiom::perf::count_stream(
            &b, {.reads = 2, .bytes = 200, .offline_bytes = 150, .joins = 0, .stall_ms = 0.5, .span_ms = 4.0});
        ttiom::perf::count_stream(nullptr, {.reads = 9});
        const Totals& t = b.totals();
        CHECK(t.stream_reads == 5);
        CHECK(t.stream_bytes == 500);
        CHECK(t.stream_offline_bytes == 450);
        CHECK(t.stream_joins == 1);
        CHECK(t.stream_stall_ms == doctest::Approx(3.0));
        CHECK(t.stream_span_ms == doctest::Approx(11.0));
        CHECK(t.sum_ms() == 0.0);
        CHECK(t.demand_reads == 0);  // MOE counts its stream reads as demand reads itself
        const Totals d = t - before;
        CHECK(d.stream_reads == 2);
        CHECK(d.stream_bytes == 200);
        CHECK(d.stream_offline_bytes == 150);
        CHECK(d.stream_joins == 0);
        CHECK(d.stream_stall_ms == doctest::Approx(0.5));
        CHECK(d.stream_span_ms == doctest::Approx(4.0));
        const Totals s = d + before;
        CHECK(s.stream_reads == 5);
        CHECK(s.stream_offline_bytes == 450);
        CHECK(s.stream_span_ms == doctest::Approx(11.0));
    }

    TEST_CASE("LatencyHistogram: p50 within 2^(1/64) of the exact median (sample ceil(n/2))") {
        // Values off the bin edges; the exact median is the sorted samples' element ceil(n/2) (1-based).
        const double tol = std::pow(2.0, 1.0 / 64) * (1 + 1e-12);
        const auto check_p50 = [&](std::vector<double> samples) {
            LatencyHistogram h;
            for (const double v : samples) {
                h.add(v);
            }
            CHECK(h.count() == samples.size());
            std::sort(samples.begin(), samples.end());
            const double median = samples[(samples.size() + 1) / 2 - 1];
            const auto p50 = h.p50();
            REQUIRE(p50.has_value());
            CHECK(*p50 <= median * tol);
            CHECK(*p50 >= median / tol);
        };
        check_p50({14.3});                                              // one value
        check_p50({3.7, 0.91, 22.4, 7.3, 150.2});                       // odd count
        check_p50({9.9, 1.13, 2.71, 41.5, 0.33, 120.7});                // even count: sample n/2
        check_p50({0.2, 0.7, 3.3, 5.1, 12.9, 33.3, 80.1, 400.6, 2.1});  // > 3 octaves (0.2 .. 400 ms)
        check_p50({1000.3, 1000.3, 1000.3, 0.07});                      // repeated values
    }

    TEST_CASE("LatencyHistogram: empty gives nullopt; end bins take under- and overflow and report their bounds") {
        LatencyHistogram h;
        CHECK(h.count() == 0);
        CHECK_FALSE(h.p50().has_value());
        h.add(0.01);
        h.add(-1.0);
        h.add(std::nan(""));
        CHECK(h.bins.front() == 3);
        CHECK(h.p50() == LatencyHistogram::kMinMs);
        LatencyHistogram big;
        big.add(LatencyHistogram::kMaxMs);
        big.add(1e9);
        CHECK(big.bins.back() == 2);
        CHECK(big.p50() == LatencyHistogram::kMaxMs);
        LatencyHistogram edges;  // just inside both ends: inner bins
        edges.add(LatencyHistogram::kMinMs * 1.0001);
        edges.add(LatencyHistogram::kMaxMs * 0.9999);
        CHECK(edges.bins.front() == 0);
        CHECK(edges.bins.back() == 0);
        CHECK(edges.count() == 2);
    }

    TEST_CASE("LatencyHistogram: (a + b) - b is a bin by bin; two steps summed equal one histogram of all") {
        LatencyHistogram a, b, all;
        for (const double v : {0.5, 3.1, 3.1, 77.7}) {
            a.add(v);
            all.add(v);
        }
        for (const double v : {0.02, 12.5, 4000.1}) {
            b.add(v);
            all.add(v);
        }
        CHECK(((a + b) - b).bins == a.bins);
        CHECK((a + b).bins == all.bins);
        CHECK((a + b).count() == 7);
    }

    TEST_CASE("demand_ms: count_demand_read adds queue + read; Totals' deltas and sums carry it") {
        Breakdown b(fake(false));
        ttiom::perf::count_demand_read(&b, 4096, 0.5, 1.5);  // 2.0 ms
        const Totals before = b.totals();
        ttiom::perf::count_demand_read(&b, 4096, 3.0, 5.2);    // 8.2 ms
        ttiom::perf::count_demand_read(&b, 4096, 10.0, 20.3);  // 30.3 ms
        ttiom::perf::count_demand_read(&b, 4096, 0.1, 6.0);    // 6.1 ms
        const Totals& t = b.totals();
        CHECK(t.demand_ms.count() == 4);
        const Totals d = t - before;
        CHECK(d.demand_ms.count() == 3);
        const double tol = std::pow(2.0, 1.0 / 64) * (1 + 1e-12);
        REQUIRE(d.demand_ms.p50().has_value());
        const double p50 = *d.demand_ms.p50();  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
        CHECK(p50 <= 8.2 * tol);                // median of {6.1, 8.2, 30.3}
        CHECK(p50 >= 8.2 / tol);
        LatencyHistogram one;
        one.add(2.0);
        CHECK(before.demand_ms.bins == one.bins);
        CHECK((d + before).demand_ms.bins == t.demand_ms.bins);
    }

    TEST_CASE("demand_ms_uploading: only the flagged reads, p50 near their median; deltas and sums carry it") {
        Breakdown b(fake(false));
        ttiom::perf::count_demand_read(&b, 4096, 0.5, 1.5);  // 2.0 ms, not flagged
        CHECK(b.totals().demand_ms_uploading.count() == 0);
        CHECK_FALSE(b.totals().demand_ms_uploading.p50().has_value());
        ttiom::perf::count_demand_read(&b, 4096, 1.0, 2.0, true);  // 3.0 ms
        const Totals before = b.totals();
        ttiom::perf::count_demand_read(&b, 4096, 4.0, 7.0, true);    // 11.0 ms
        ttiom::perf::count_demand_read(&b, 4096, 0.2, 0.3);          // 0.5 ms, not flagged
        ttiom::perf::count_demand_read(&b, 4096, 20.0, 25.0, true);  // 45.0 ms
        ttiom::perf::count_demand_read(&b, 4096, 1.0, 4.0, true);    // 5.0 ms
        ttiom::perf::count_demand_read(nullptr, 1, 1.0, 1.0, true);
        const Totals& t = b.totals();
        CHECK(t.demand_ms.count() == 6);
        CHECK(t.demand_ms_uploading.count() == 4);
        const double tol = std::pow(2.0, 1.0 / 64) * (1 + 1e-12);
        REQUIRE(t.demand_ms_uploading.p50().has_value());
        const double t_p50 = *t.demand_ms_uploading.p50();  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
        CHECK(t_p50 <= 5.0 * tol);                          // {3, 5, 11, 45}: sample ceil(4/2) = 5.0
        CHECK(t_p50 >= 5.0 / tol);
        const Totals d = t - before;
        CHECK(d.demand_ms_uploading.count() == 3);
        REQUIRE(d.demand_ms_uploading.p50().has_value());
        const double d_p50 = *d.demand_ms_uploading.p50();  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
        CHECK(d_p50 <= 11.0 * tol);                         // {5, 11, 45}
        CHECK(d_p50 >= 11.0 / tol);
        CHECK((d + before).demand_ms_uploading.bins == t.demand_ms_uploading.bins);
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

    TEST_CASE("sync_segments: two A segments of one layer in one step add up (a Prefill Sweep's chunks)") {
        Breakdown b(fake(true, true));
        b.step();
        b.add_segment(Part::device_a, 5, 1.5);
        b.add_segment(Part::device_a, 5, 2.25);
        b.add_segment(Part::device_b, 5, 4.0);
        b.add_segment(Part::device_h, 40, 0.5);
        b.step();
        b.add_segment(Part::device_a, 5, 1.0);
        const auto records = b.take_segments();
        REQUIRE(records.size() == 2);
        CHECK(records[0].a_ms[5] == 3.75);
        CHECK(records[0].b_ms[5] == 4.0);
        CHECK(std::isnan(records[0].a_ms[4]));  // NaN: the segment did not run
        CHECK(records[0].h_ms == 0.5);
        CHECK(records[1].a_ms[5] == 1.0);  // a new step's record starts with no segment run
        CHECK(std::isnan(records[1].h_ms));
        b.step();
        CHECK_THROWS_AS(b.add_segment(Part::dispatch, 5, 1.0), std::invalid_argument);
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
        CHECK(std::isnan(records[0].a_ms[0]));
    }

    TEST_CASE("perf_layers: each median over the steps that ran the segment, null where none did") {
        // A layer-skip prompt (docs/architecture.md § 3.1): two steps run every segment, two stop after A of layer
        // 20 (the source), so B_20 .. B_39, A_21 .. A_39 and H did not run in them.
        std::vector<SegmentTimes> records(4);
        for (std::size_t i = 0; i < records.size(); ++i) {
            const bool skipped = i < 2;
            for (std::size_t l = 0; l < static_cast<std::size_t>(kLayers); ++l) {
                if (!skipped || l <= 20) {
                    records[i].a_ms[l] = 1.0 + static_cast<double>(i);
                }
                if (!skipped || l < 20) {
                    records[i].b_ms[l] = 10.0 + static_cast<double>(i);
                }
            }
            if (!skipped) {
                records[i].h_ms = 100.0 + static_cast<double>(i);
            }
        }
        const nlohmann::json p = ttiom::engine::detail::perf_layers("prefill", records);
        CHECK(p.at("steps") == 4);
        CHECK(p.at("a_ms")[20].get<double>() == 2.5);  // all four ran A_20
        CHECK(p.at("a_ms")[21].get<double>() == 3.5);  // steps 2 and 3 only
        CHECK(p.at("b_ms")[19].get<double>() == 11.5);
        CHECK(p.at("b_ms")[20].get<double>() == 12.5);
        CHECK(p.at("h_ms").get<double>() == 102.5);

        const nlohmann::json none = ttiom::engine::detail::perf_layers("prefill", {records[0]});
        CHECK(none.at("a_ms")[20].get<double>() == 1.0);
        CHECK(none.at("a_ms")[21].is_null());
        CHECK(none.at("b_ms")[20].is_null());
        CHECK(none.at("h_ms").is_null());
    }
}
