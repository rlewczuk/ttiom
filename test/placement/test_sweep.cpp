// SPDX-License-Identifier: Apache-2.0

// The Placement sweep's replay (sweep.hpp): the recorded cache model on a golden
// scenario against strata_oracle.py, the emulated queue on a hand-timed trace, and
// the budget solver on docs/architecture.md § 5.1's table, the grid's rows over a base, and
// the Cold fit.

#include <doctest/doctest.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <nlohmann/json.hpp>
#include <numeric>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "placement_test.hpp"
#include "sweep.hpp"
#include "ttiom/placement/config.hpp"
#include "ttiom/placement/policy.hpp"
#include "ttiom/placement/trace.hpp"
#include "ttiom/placement/usage_profile.hpp"

namespace fs = std::filesystem;
using nlohmann::json;
using namespace ttiom::placement;
using namespace ttiom::test::placement;
namespace sw = ttiom::placement::sweep;

namespace {

UsageProfile profile_with(const std::string& name, const std::vector<std::uint64_t>& counts) {
    ProfileFile p;
    p.counts = counts;
    const fs::path path = scratch_dir() / ("sweep-" + name + ".profile");
    write_file(path, p.bytes());
    return UsageProfile::load({.shipped = path, .learned = path.string() + ".learned", .shipped_only = true});
}

// Every layer counts expert 0 once and nothing else.
UsageProfile expert0_profile() {
    std::vector<std::uint64_t> counts(std::size_t{40} * 384, 0);
    for (std::size_t l = 0; l < 40; ++l) {
        counts[l * 384] = 1;
    }
    return profile_with("expert0", counts);
}

// steady_ns: 0 at the open, then the given milliseconds, one per tick.
TraceClock tick_clock(const std::vector<std::uint64_t>& ms) {
    auto calls = std::make_shared<std::size_t>(0);
    return TraceClock{
        [] { return std::uint64_t{0}; },
        [calls, ms] {
            const std::size_t i = (*calls)++;
            return i == 0 ? 0 : ms.at(i - 1) * 1'000'000;
        }};
}

void record_step(
    TraceRecorder& rec,
    Phase phase,
    std::uint64_t pos,
    std::uint32_t tokens,
    std::uint16_t layer,
    const std::vector<Expert>& experts,
    float layer_ms) {
    const std::vector<float> weights(experts.size(), 1.0f / 6);
    const std::vector<std::uint8_t> on_device(experts.size(), 0);
    rec.step({1, phase, pos, tokens, layer, experts, weights, on_device}, {0.0f, 0.0f, layer_ms});
}

void record_tick(TraceRecorder& rec, Phase phase, std::uint32_t tokens) {
    rec.tick({phase, tokens, {}, {}}, Decisions{}, 1);  // the session of record_step
}

}  // namespace

TEST_SUITE("sweep") {
    TEST_CASE("recorded: the prompt-decode scenario replays the oracle's residency and Promotions") {
        const fs::path inputs(TTIOM_PLACEMENT_INPUTS);
        std::ifstream f(fs::path(TTIOM_PLACEMENT_GOLDEN) / "prompt-decode.json");
        const json expected = json::parse(f);
        REQUIRE_MESSAGE(fs::exists(inputs / "prompt-decode.trace"), "run the placement_oracle test");
        const UsageProfile profile = UsageProfile::load(
            {.shipped = inputs / "prompt-decode.profile", .learned = "unused.learned", .shipped_only = true});
        const Budgets budgets = one_card(
            expected["budgets"]["cache_bytes"].get<std::uint64_t>(),
            expected["budgets"]["slot_bytes"].get<std::vector<std::uint64_t>>());

        // The trace's own residency, read independently of the replay.
        std::uint64_t picks = 0, hot = 0;
        TraceReader reader(inputs / "prompt-decode.trace");
        while (const auto record = reader.next()) {
            if (const auto* s = std::get_if<StepRecord>(&*record)) {
                picks += s->on_device.size();
                hot += static_cast<std::uint64_t>(std::accumulate(s->on_device.begin(), s->on_device.end(), 0));
            }
        }
        REQUIRE(picks > 0);

        const sw::Trace trace = sw::load_trace(inputs / "prompt-decode.trace");
        const sw::Metrics m = sw::replay(
            trace,
            profile,
            budgets,
            parse_config(expected["config"]),
            {.model = sw::CacheModel::recorded, .keep_promotions = true});
        CHECK(m.diverged_tick == 0);
        CHECK(m.ticks == expected["totals"]["ticks"].get<std::uint32_t>());
        CHECK(m.compared == picks);
        CHECK(m.mismatches == 0);
        CHECK(m.picks == picks);
        CHECK(m.hot == hot);
        CHECK(m.slots == expected["placement"]["slots"].get<std::vector<std::uint16_t>>());
        const json& want = expected["promotions"];
        REQUIRE(m.decided.size() == want.size());
        CHECK(m.promotions == want.size());
        for (std::size_t i = 0; i < want.size(); ++i) {
            CAPTURE(i);
            const auto& [tick, p] = m.decided[i];
            CHECK(tick == want[i][0].get<std::uint32_t>());
            CHECK(
                p == Promotion{
                         want[i][1].get<std::uint32_t>(),
                         want[i][2].get<std::uint16_t>(),
                         want[i][3].get<Expert>(),
                         want[i][4].get<Expert>()});
        }
    }

    TEST_CASE("a tick's Host Cache Results are left out: recorded mode replays prompt-decode's first ticks alike") {
        const fs::path inputs(TTIOM_PLACEMENT_INPUTS);
        std::ifstream f(fs::path(TTIOM_PLACEMENT_GOLDEN) / "prompt-decode.json");
        const json expected = json::parse(f);
        REQUIRE_MESSAGE(fs::exists(inputs / "prompt-decode.trace"), "run the placement_oracle test");
        // Of 2,003 ticks: the 3,072-token prompt and the first 33 Promotions, about 5.5 MB written, not the whole 21
        // MB.
        constexpr std::size_t kTicks = 100;

        // prompt-decode.trace's records up to its kTicks-th tick, rewritten as 2.1 with a Host fill Result in every
        // tick's Results.
        std::vector<TraceRecord> records;
        std::vector<std::uint64_t> tick_ns;
        std::uint16_t picks = 0;
        TraceReader reader(inputs / "prompt-decode.trace");
        while (tick_ns.size() < kTicks) {
            auto r = reader.next();
            REQUIRE(r);
            TraceRecord& record = *r;  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
            if (const auto* t = std::get_if<TickRecord>(&record)) {
                tick_ns.push_back(t->t_ns);
            } else {
                picks = std::get<StepRecord>(record).k;
            }
            records.push_back(std::move(record));
        }
        auto calls = std::make_shared<std::size_t>(0);
        const TraceClock clock{
            [] { return std::uint64_t{0}; },
            [calls, tick_ns] {
                const std::size_t i = (*calls)++;
                return i == 0 ? 0 : tick_ns.at(i - 1);
            }};
        const fs::path path = scratch_dir() / "sweep-host-results.trace";
        Config c;
        c.trace = path;
        {
            auto rec = open_trace(c, {reader.header().layers, reader.header().experts, picks}, clock);
            REQUIRE(rec);
            std::uint32_t id = kFirstPrefetchId;
            for (const TraceRecord& r : records) {
                if (const auto* s = std::get_if<StepRecord>(&r)) {
                    rec->step(s->view(), s->timing);
                    continue;
                }
                TickRecord t = std::get<TickRecord>(r);
                t.results.push_back({id++, Result::Status::done, 4096, 0.0f, 1.0f, 0.0f});
                rec->tick(t.view(), t.decisions, t.session);
            }
        }
        CHECK(fs::file_size(path) <= std::uintmax_t{6} << 20);

        const sw::Trace trace = sw::load_trace(path);
        REQUIRE(trace.segments.size() == kTicks);
        for (const sw::Segment& seg : trace.segments) {
            REQUIRE(seg.tick);
            const auto& tick = *seg.tick;  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
            for (const Result& r : tick.results) {
                CHECK(r.id < kFirstPrefetchId);  // what placement_sweep's load count and I/O fit read
            }
        }
        // The same ticks of the golden trace, without Host Results, give the same replay.
        sw::Trace plain = sw::load_trace(inputs / "prompt-decode.trace");
        plain.segments.resize(kTicks);
        const UsageProfile profile = UsageProfile::load(
            {.shipped = inputs / "prompt-decode.profile", .learned = "unused.learned", .shipped_only = true});
        const Budgets budgets = one_card(
            expected["budgets"]["cache_bytes"].get<std::uint64_t>(),
            expected["budgets"]["slot_bytes"].get<std::vector<std::uint64_t>>());
        const auto run = [&](const sw::Trace& t) {
            return sw::replay(
                t,
                profile,
                budgets,
                parse_config(expected["config"]),
                {.model = sw::CacheModel::recorded, .keep_promotions = true});
        };
        const sw::Metrics m = run(trace);
        const sw::Metrics want = run(plain);
        CHECK(m.diverged_tick == 0);
        CHECK(m.ticks == kTicks);
        CHECK(m.mismatches == 0);
        CHECK(m.promotions > 0);
        CHECK(m.promotions == want.promotions);
        CHECK(m.decided == want.decided);
        CHECK(m.slots == want.slots);
    }

    TEST_CASE("emulated: the FIFO queue, commits at the next step's begin, Results at that step's tick") {
        // 2 slots per layer: expert 0 loaded, one spare. heat_scale 1, margin 1, bonus 0: an expert
        // picked twice (heat 2) beats expert 0 (heat 1). Loads: id = layer + 1, all entering at 0 ms;
        // 25 ms latency and 10 ms per 20,000,000 B slot, so load i finishes at 15 + 10 i ms.
        const fs::path path = scratch_dir() / "sweep-emulated.trace";
        Config c;
        c.trace = path;
        {
            auto rec = open_trace(c, kDims, tick_clock({50, 100, 400, 430, 440, 500}));
            REQUIRE(rec);
            for (std::uint64_t s = 0; s < 6; ++s) {
                for (std::uint16_t l = 0; l < 2; ++l) {
                    record_step(*rec, Phase::decode, 100 + s, 1, l, {1, 2, 3, 4, 5, 6}, 1.0f);
                }
                record_tick(*rec, Phase::decode, 1);
            }
        }
        const sw::Trace trace = sw::load_trace(path);
        REQUIRE(trace.segments.size() == 6);
        CHECK(trace.segments[0].steps[0].begin_ms == 0.0);
        CHECK(trace.segments[4].steps[0].begin_ms == 430.0);

        c.trace.clear();
        c.strata.heat_scale = 1.0;
        c.strata.margin = 1.0f;
        c.strata.bonus = 0.0f;
        const Budgets budgets =
            one_card((2 * 40 * 2 + 1) * std::uint64_t{20'000'000} / 2, std::vector<std::uint64_t>(40, 20'000'000));
        const sw::IoModel io{.loads_start_ms = 0, .latency_ms = 25, .ms_per_mib = 10.0 / (20e6 / 1048576.0)};
        const sw::Metrics m = sw::replay(
            trace,
            expert0_profile(),
            budgets,
            c,
            {.model = sw::CacheModel::emulated, .io = io, .keep_promotions = true});

        CHECK(m.slots == std::vector<std::uint16_t>(40, 2));
        // Tick 2 sees the loads of layers 0 and 1 (done at 25 and 35, committed at step 2's begin, 50 ms)
        // and swaps expert 1 in for expert 0 there. They queue behind load 40 (415 ms): 425 and 435 ms.
        REQUIRE(m.decided.size() == 2);
        CHECK(m.decided[0] == std::pair<std::uint32_t, Promotion>{2, {41, 0, 1, 0}});
        CHECK(m.decided[1] == std::pair<std::uint32_t, Promotion>{2, {42, 1, 1, 0}});
        // 425 is committed at step 5 (begins at 430, tick 4's time), 435 at step 6 (440).
        CHECK(m.results == std::vector<std::pair<std::uint32_t, std::uint32_t>>{{5, 41}, {6, 42}});
        CHECK(m.decode_hot == 3);  // layer 0's expert 1 in steps 5 and 6, layer 1's in step 6
        CHECK(m.decode_picks == 72);
        CHECK(m.layer_decode_hot[0] == 2);
        CHECK(m.layer_decode_hot[1] == 1);
        CHECK(m.evictions == 2);
        CHECK(m.decode_steps == 6);
        CHECK(m.mismatches == 3);  // the trace says Cold throughout
    }

    TEST_CASE("a trace whose layers, experts or picks differ from the budgets' is refused") {
        const Budgets budgets = one_card(std::uint64_t{80} * 20'000'000, std::vector<std::uint64_t>(40, 20'000'000));
        const auto refused = [&](const std::string& name, TraceDims dims) {
            const fs::path path = scratch_dir() / ("sweep-dims-" + name + ".trace");
            Config c;
            c.trace = path;
            {
                auto rec = open_trace(c, dims, tick_clock({50}));
                REQUIRE(rec);
                std::vector<Expert> experts(dims.picks);
                for (std::size_t j = 0; j < experts.size(); ++j) {
                    experts[j] = static_cast<Expert>(j);
                }
                record_step(*rec, Phase::decode, 0, 1, 0, experts, 1.0f);
                record_tick(*rec, Phase::decode, 1);
            }
            c.trace.clear();
            const sw::Trace trace = sw::load_trace(path);
            CHECK_THROWS_AS(sw::replay(trace, expert0_profile(), budgets, c), std::invalid_argument);
            const Budgets own = sw::budgets_of(trace, budgets.cards[0].cache_bytes, budgets.cards[0].slot_bytes);
            CHECK(own.layers == dims.layers);
            CHECK(own.experts == dims.experts);
            CHECK(own.picks == dims.picks);
        };
        refused("layers", {41, 384, 6});
        refused("experts", {40, 383, 6});
        refused("picks", {40, 384, 5});
    }

    TEST_CASE("load_trace places a prompt's chunks back from its tick by their layer_ms") {
        const fs::path path = scratch_dir() / "sweep-chunks.trace";
        Config c;
        c.trace = path;
        {
            auto rec = open_trace(c, kDims, tick_clock({100, 150}));
            REQUIRE(rec);
            for (std::uint64_t chunk = 0; chunk < 2; ++chunk) {
                for (std::uint16_t l = 0; l < 2; ++l) {
                    std::vector<Expert> picks;
                    picks.reserve(12);
                    for (Expert e = 0; e < 12; ++e) {
                        picks.push_back(static_cast<Expert>((e + chunk) % 12));
                    }
                    record_step(*rec, Phase::prefill, chunk * 2, 2, l, picks, 10.0f);
                }
            }
            record_tick(*rec, Phase::prefill, 4);
            for (std::uint16_t l = 0; l < 2; ++l) {
                record_step(*rec, Phase::decode, 4, 1, l, {1, 2, 3, 4, 5, 6}, 1.0f);
            }
            record_tick(*rec, Phase::decode, 1);
        }
        const sw::Trace trace = sw::load_trace(path);
        REQUIRE(trace.segments.size() == 2);
        REQUIRE(trace.segments[0].steps.size() == 2);
        CHECK(trace.segments[0].steps[0].begin_ms == doctest::Approx(60.0));
        CHECK(trace.segments[0].steps[1].begin_ms == doctest::Approx(80.0));
        CHECK(trace.segments[1].steps[0].begin_ms == 100.0);
        CHECK(trace.segments[0].steps[0].layers.size() == 2);
        CHECK(trace.segments[0].steps[0].tokens == 2);
    }

    TEST_CASE("the budget solver on docs/architecture.md § 5.1's table") {
        const UsageProfile profile = expert0_profile();
        const std::vector<std::uint64_t> sb = sw::table_5_1();
        std::vector<std::uint16_t> want(40, 20);
        want[0] = 26;
        CHECK(sw::slot_counts(15'163'661'312, sb, profile) == want);  // strata_oracle.py's CACHE_5_1
        CHECK(sw::slot_counts(15'153'315'840, sb, profile) == want);  // § 5.1's 806 slots, exactly
        CHECK(sw::slot_counts(15'153'315'839, sb, profile) != want);

        const std::uint64_t b813 = sw::cache_bytes_for_total(813, sb, profile);
        const std::vector<std::uint16_t> s813 = sw::slot_counts(b813, sb, profile);
        CHECK(std::accumulate(s813.begin(), s813.end(), 0) == 813);
        CHECK(s813[0] == 33);
        CHECK(b813 == 15'284'920'320);  // strata_oracle.py's slot_counts, bisected
        const std::vector<std::uint16_t> less = sw::slot_counts(b813 - 1, sb, profile);
        CHECK(std::accumulate(less.begin(), less.end(), 0) < 813);
    }

    TEST_CASE("settle subtracts the largest layer's scan outputs until it stops growing") {
        const UsageProfile profile = expert0_profile();
        const std::vector<std::uint64_t> sb = sw::table_5_1();
        const std::uint64_t scan = 1'097'728;
        // § 5.1's free DRAM before any scan outputs, and its two passes (strata_oracle.py's
        // slot_counts): the first gives layer 0 28 slots, the second (28 subtracted) 26.
        const std::uint64_t budget = 15'194'397'696;
        CHECK(sw::slot_counts(budget, sb, profile)[0] == 28);
        const std::uint64_t settled = sw::settle(budget, scan, sb, profile);
        CHECK(settled == budget - 28 * scan);
        CHECK(sw::slot_counts(settled, sb, profile)[0] == 26);
    }

    TEST_CASE("grid_rows: the base first, the grid's rows over it; config_of reads the strata keys") {
        // A trace recorded with --set placement.strata.max_inflight=8: the base row must be at 8,
        // not at the engine's default, and every grid row keeps it unless the grid sets it.
        const sw::Settings base{
            sw::parse_setting("placement.strata.max_inflight=8"), sw::parse_setting("cache.reserve_mib=500")};
        CHECK(base == sw::Settings{{"max_inflight", 8.0}, {"cache.reserve_mib", 500.0}});
        const std::vector<sw::Settings> rows =
            sw::grid_rows(base, json::parse(R"({"decay": [0.5, 0.9], "placement.strata.max_inflight": [16]})"));
        REQUIRE(rows.size() == 3);
        CHECK(rows[0] == base);
        CHECK(rows[1] == sw::Settings{{"max_inflight", 16.0}, {"cache.reserve_mib", 500.0}, {"decay", 0.5}});
        CHECK(rows[2] == sw::Settings{{"max_inflight", 16.0}, {"cache.reserve_mib", 500.0}, {"decay", 0.9}});
        CHECK(sw::config_of(rows[0]).strata.max_inflight == 8);
        CHECK(sw::config_of(rows[0]).strata.decay == Config{}.strata.decay);
        CHECK(sw::config_of(rows[2]).strata.decay == 0.9f);
        CHECK(sw::config_of({}) == Config{});
        CHECK(sw::grid_rows({}, json()) == std::vector<sw::Settings>{{}});

        CHECK_THROWS_AS(sw::parse_setting("placement.strata.speed=1"), std::invalid_argument);
        CHECK_THROWS_AS(sw::parse_setting("max_inflight"), std::invalid_argument);
        CHECK_THROWS_AS(sw::parse_setting("max_inflight=8x"), std::invalid_argument);
        CHECK_THROWS_AS(sw::grid_rows({}, json::parse(R"({"speed": [1]})")), std::invalid_argument);
        CHECK_THROWS_AS(sw::grid_rows({}, json::parse(R"({"decay": ["fast"]})")), std::invalid_argument);
        CHECK_THROWS_AS(sw::config_of({{"max_inflight", -1.0}}), std::invalid_argument);
        CHECK_THROWS_AS(sw::config_of({{"decay_tokens", 2.5}}), std::invalid_argument);
    }

    TEST_CASE("fit_cold: least squares of decode cpu_ms on Cold picks, timed decode and score records only") {
        auto record = [](Phase phase, std::uint8_t flags, std::vector<std::uint8_t> on_device, float cpu_ms) {
            StepRecord r{};
            r.phase = phase;
            r.flags = flags;
            r.timing = {cpu_ms, 0.0f, 0.0f};
            r.on_device = std::move(on_device);
            return r;
        };
        // Cold picks 0, 2, 4 with cpu_ms 1, 2, 4: b = 0.75, a = 0.833...
        sw::Trace t;
        t.segments.push_back(
            {{{Phase::decode,
               1,
               0,
               {record(Phase::decode, 3, {1, 1, 1, 1, 1, 1}, 1.0f),
                record(Phase::decode, 3, {0, 0, 1, 1, 1, 1}, 2.0f)}},
              {Phase::score, 1, 0, {record(Phase::score, 3, {0, 0, 0, 0, 1, 1}, 4.0f)}},
              // ignored: prefill, no timings, no on_device
              {Phase::prefill, 1, 0, {record(Phase::prefill, 3, {0, 0, 0, 0, 0, 0}, 99.0f)}},
              {Phase::decode,
               1,
               0,
               {record(Phase::decode, 1, {0, 0, 0, 0, 0, 0}, 99.0f), record(Phase::decode, 2, {}, 99.0f)}}},
             std::nullopt});
        const sw::ColdFit fit = sw::fit_cold(t);
        CHECK(fit.n == 3);
        CHECK(fit.b == doctest::Approx(0.75));
        CHECK(fit.a == doctest::Approx(5.0 / 6.0));
        CHECK(sw::fit_cold(sw::Trace{}).n == 0);
    }
}
