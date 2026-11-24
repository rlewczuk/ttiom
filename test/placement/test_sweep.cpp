// SPDX-License-Identifier: Apache-2.0

// The Placement sweep's replay (sweep.hpp): the recorded cache model on a golden
// scenario against strata_oracle.py, the emulated queue on a hand-timed trace, and
// the budget solver on docs/architecture.md § 5.1's table, the grid's rows over a base, and
// the Cold fit.

#include <doctest/doctest.h>

#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <span>
#include <nlohmann/json.hpp>
#include <numeric>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include "placement_test.hpp"
#include "sweep.hpp"
#include "ttiom/placement/config.hpp"
#include "ttiom/placement/policy.hpp"
#include "ttiom/placement/strata_policy.hpp"
#include "ttiom/placement/trace.hpp"
#include "ttiom/placement/usage_profile.hpp"

namespace fs = std::filesystem;
using nlohmann::json;
using namespace ttiom::placement;
using namespace ttiom::test::placement;
namespace sw = ttiom::placement::sweep;

namespace doctest {
template <>
struct StringMaker<ExpertRef> {
    static String convert(const ExpertRef& r) {
        const std::string s = "(" + std::to_string(r.layer) + "," + std::to_string(r.expert) + ")";
        return String(s.c_str());
    }
};
}  // namespace doctest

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

// A capped scenario's budgets (ORACLE-HOST's JSON budgets.host): the Host classes through host_classes() over the
// records' 4 KiB-rounded bytes, as test_golden.cpp's budgets_of builds them.
Budgets scenario_budgets(const json& expected, const UsageProfile& profile) {
    const json& b = expected["budgets"];
    Budgets out = one_card(b["cache_bytes"].get<std::uint64_t>(), b["slot_bytes"].get<std::vector<std::uint64_t>>());
    const json& h = b["host"];
    std::vector<std::uint64_t> slots;
    for (const std::uint64_t r : h["record_bytes"].get<std::vector<std::uint64_t>>()) {
        slots.insert(slots.end(), out.experts, (r + 4095) / 4096 * 4096);
    }
    out.host = host_classes(h["bytes"].get<std::uint64_t>(), slots, h["reserve_floor"].get<std::uint32_t>(), profile);
    out.host.copies_feed_promotions = h["copies_feed_promotions"].get<bool>();
    REQUIRE(out.host.classes.size() == h["classes"].size());
    return out;
}

// --- Hand-built three-tier cases: small dimensions, k = 2, no Expert Cache slots, one Host class of 4 KiB records.

constexpr std::uint16_t kPicks = 2;

UsageProfile small_profile(const std::string& name, std::uint16_t layers, std::uint16_t experts) {
    ProfileFile p;
    p.layers = layers;
    p.experts = experts;
    p.k = kPicks;
    for (std::size_t i = 0; i < std::size_t{layers} * experts; ++i) {
        p.counts.push_back(i % experts + 1);  // heat ascending with the expert id: coldest first is lowest id first
    }
    const fs::path path = scratch_dir() / ("sweep-" + name + ".profile");
    write_file(path, p.bytes());
    return UsageProfile::load({.shipped = path, .learned = path.string() + ".learned", .shipped_only = true});
}

Budgets small_budgets(std::uint16_t layers, std::uint16_t experts, std::uint32_t slots, std::uint32_t floor) {
    Budgets b{
        .layers = layers,
        .experts = experts,
        .picks = kPicks,
        .cards = {{0, std::vector<std::uint64_t>(layers, 4096)}}};
    b.host.bytes = std::uint64_t{4096} * slots;
    b.host.classes = {{4096, slots, floor}};
    b.host.record_class.assign(std::size_t{layers} * experts, 0);
    return b;
}

// static's Expert Cache side with a scripted Host side: the given fill; tick n's admit, host_evict, prefetch and
// cancel from script[n - 1], every other transient released in the given order; heat() from heats[n - 1] after tick n
// (before: static's). Each tick's Results and I/O snapshot are kept in seen.
class ScriptedPolicy final : public Policy {
public:
    struct Seen {
        std::vector<Result> results;
        std::array<std::uint64_t, 3> queued;
        std::size_t drive_rates;
    };
    std::vector<Prefetch> fill;
    std::vector<Decisions> script;
    std::vector<std::vector<float>> heats;
    std::vector<Seen> seen;
    std::vector<float> heat_before;  // heat() before tick 1, when not empty

    std::string_view name() const override { return "scripted"; }
    Placement initial(const Budgets& b, const UsageProfile& p) override {
        Placement out = inner_.initial(b, p);
        out.host_loads = fill;
        ticks_ = 0;
        return out;
    }
    void observe(const LayerStep& s) override { inner_.observe(s); }
    Decisions tick(const Tick& t) override {
        seen.push_back({{t.results.begin(), t.results.end()}, t.io.queued, t.io.drive_rate_bps.size()});
        Decisions d = ticks_ < script.size() ? script[ticks_] : Decisions{};
        ++ticks_;
        for (const ExpertRef& r : t.transients) {
            if (std::find(d.admit.begin(), d.admit.end(), r) == d.admit.end()) {
                d.release.push_back(r);
            }
        }
        return d;
    }
    std::span<const float> heat() const override {
        if (ticks_ == 0 && !heat_before.empty()) {
            return heat_before;
        }
        return ticks_ > 0 && ticks_ <= heats.size() ? std::span<const float>(heats[ticks_ - 1]) : inner_.heat();
    }

private:
    StaticPolicy inner_;
    std::size_t ticks_ = 0;
};

// One step of `rows` rows at every layer: picks[layer] holds rows x k experts.
struct HandStep {
    Phase phase;
    std::uint32_t rows;
    std::vector<std::vector<Expert>> picks;  // per layer
    std::vector<std::vector<Tier>> tiers{};  // per layer, recorded; empty: none
    std::vector<std::vector<float>> weights{};
    bool tick = true;
    std::array<std::uint64_t, 3> queued{};  // the tick's I/O snapshot, with one drive rate when not all 0
};

sw::Trace hand_trace(
    const std::string& name, std::uint16_t layers, std::uint16_t experts, const std::vector<HandStep>& steps) {
    const fs::path path = scratch_dir() / ("sweep-" + name + ".trace");
    Config c;
    c.trace = path;
    {
        std::vector<std::uint64_t> ms;
        ms.reserve(steps.size());
        for (std::size_t i = 0; i < steps.size(); ++i) {
            ms.push_back(10 * (i + 1));
        }
        auto rec = open_trace(c, {layers, experts, kPicks}, tick_clock(ms));
        REQUIRE(rec);
        std::uint64_t pos = 0;
        for (const HandStep& s : steps) {
            for (std::uint16_t l = 0; l < layers; ++l) {
                const std::vector<Expert>& e = s.picks.at(l);
                const std::vector<float> w = s.weights.empty() ? std::vector<float>(e.size(), 0.5f) : s.weights.at(l);
                const std::vector<std::uint8_t> on(e.size(), 0);
                LayerStep v{1, s.phase, pos, s.rows, l, e, w, on};
                if (!s.tiers.empty()) {
                    v.tiers = s.tiers.at(l);
                }
                rec->step(v, {0.0f, 0.0f, 1.0f});
            }
            pos += s.rows;
            if (s.tick) {
                const std::vector<double> rates = {1e9};
                Tick t{s.phase == Phase::prefill ? Phase::prefill : Phase::decode, s.rows, {}, {}};
                t.io.queued = s.queued;
                if (s.queued != std::array<std::uint64_t, 3>{}) {
                    t.io.drive_rate_bps = rates;
                }
                rec->tick(t, Decisions{}, 1);
            }
        }
    }
    return sw::load_trace(path);
}

std::vector<Tier> tiers_of(std::initializer_list<char> t) {  // d, h, o, s
    std::vector<Tier> out;
    for (const char c : t) {
        out.push_back(c == 'd' ? Tier::device : c == 'h' ? Tier::host : c == 'o' ? Tier::offline : Tier::skipped);
    }
    return out;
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

    TEST_CASE("settings: every parse_config key on the grid and in --set, the host keys, refusals naming the key") {
        // A string key on the grid: placement.policy.
        const std::vector<sw::Settings> rows =
            sw::grid_rows({}, json::parse(R"({"placement.policy": ["static", "strata"]})"));
        REQUIRE(rows.size() == 3);
        CHECK(sw::config_of(rows[1]).policy == "static");
        CHECK(sw::config_of(rows[2]).policy == "strata");
        CHECK(sw::config_of(rows[0]).policy == Config{}.policy);
        // --set with a string, a boolean, a strata key with its prefix and without, and the host keys.
        CHECK(
            sw::parse_setting("placement.policy=static") == std::pair<std::string, json>{"placement.policy", "static"});
        CHECK(sw::parse_setting("placement.profile.read_only=true").second == json(true));
        CHECK(sw::parse_setting("placement.strata.decay=0.5").first == "decay");
        CHECK(sw::parse_setting("host.bytes=68719476736").second == json(68719476736.0));
        CHECK(sw::parse_setting("host.form=mxfp4").second == json("mxfp4"));
        CHECK(sw::parse_setting("host.reserve_floor=17").second == json(17.0));
        CHECK(sw::parse_setting("prefill.chunk_tokens=1024").second == json(1024.0));
        const sw::Settings set{
            sw::parse_setting("placement.policy=static"),
            sw::parse_setting("placement.profile.read_only=true"),
            sw::parse_setting("max_inflight=8")};
        const Config c = sw::config_of(set);
        CHECK(c.policy == "static");
        CHECK(c.profile.read_only);
        CHECK(c.strata.max_inflight == 8);
        // Refused with the key named: unknown keys, bad values.
        const auto refused = [](const auto& call, const std::string& key) {
            try {
                call();
                FAIL("not refused: " << key);
            } catch (const std::invalid_argument& e) {
                CHECK_MESSAGE(std::string(e.what()).find(key) != std::string::npos, e.what());
            }
        };
        refused([] { sw::parse_setting("placement.speed=1"); }, "placement.speed");
        refused([] { sw::parse_setting("host.speed=1"); }, "host.speed");
        refused([] { sw::parse_setting("placement.policy=8"); }, "placement.policy");
        refused([] { sw::parse_setting("host.form=fp16"); }, "host.form");
        refused([] { sw::parse_setting("host.bytes=-1"); }, "host.bytes");
        refused([] { sw::parse_setting("host.reserve_floor=2.5"); }, "host.reserve_floor");
        refused([] { sw::parse_setting("prefill.chunk_tokens=0"); }, "prefill.chunk_tokens");
        refused([] { sw::parse_setting("host.bytes=1e30"); }, "host.bytes");
        refused([] { sw::parse_setting("host.reserve_floor=4294967296"); }, "host.reserve_floor");
        CHECK(sw::parse_setting("host.reserve_floor=4294967295").second == json(4294967295.0));
        refused([] { sw::grid_rows({}, json::parse(R"({"host.form": ["fp16"]})")); }, "host.form");
        refused([] { sw::grid_rows({}, json::parse(R"({"placement.policy": [["static"]]})")); }, "placement.policy");
    }

    TEST_CASE("recorded: each capped scenario's tiers, transients and Decisions are the trace's") {
        const fs::path inputs(TTIOM_PLACEMENT_INPUTS);
        std::size_t scenarios = 0;
        for (const std::string name :
             {"host-decode", "host-waves", "host-fill", "host-prompt-decode", "host-sessions", "host-mxfp4"}) {
            CAPTURE(name);
            std::ifstream f(fs::path(TTIOM_PLACEMENT_GOLDEN) / (name + ".json"));
            REQUIRE(f);
            const json expected = json::parse(f);
            const fs::path trace_path = inputs / (name + ".trace");
            REQUIRE_MESSAGE(fs::exists(trace_path), "run the placement_oracle test");
            const UsageProfile profile = UsageProfile::load(
                {.shipped = inputs / (name + ".profile"), .learned = "unused.learned", .shipped_only = true});
            const Budgets budgets = scenario_budgets(expected, profile);
            const sw::Trace trace = sw::load_trace(trace_path);
            std::uint64_t picks = 0, ticks = 0;
            for (const sw::Segment& seg : trace.segments) {
                ticks += seg.tick ? 1 : 0;
                for (const sw::TraceStep& st : seg.steps) {
                    for (const StepRecord& r : st.layers) {
                        REQUIRE(r.tiers.size() == r.experts.size());
                        picks += r.experts.size();
                    }
                }
            }
            const sw::Metrics m = sw::replay(
                trace, profile, budgets, parse_config(expected["config"]), {.model = sw::CacheModel::recorded});
            CHECK(m.host);
            CHECK(m.diverged_tick == 0);  // every tick's nine Decisions lists are the trace's
            CHECK(m.ticks == expected["totals"]["ticks"].get<std::uint32_t>());
            CHECK(m.ticks == ticks);
            CHECK(m.tier_compared == picks);
            CHECK(m.tier_mismatches == 0);
            CHECK(m.transients_compared == ticks);
            CHECK(m.transients_mismatches == 0);
            CHECK(m.mismatches == 0);
            const json& tiers = expected["coverage"]["tiers"];
            for (std::size_t t = 0; t < 4; ++t) {
                CHECK(m.tier_picks[t] == tiers[t].get<std::uint64_t>());
            }
            ++scenarios;
        }
        CHECK(scenarios == 6);
    }

    TEST_CASE("three tiers: the transient lifecycle, lingering hits and FIFO reuse of freed then lingering slots") {
        // One layer of 8 experts, one class of 4 slots, floor 2; the fill puts expert 7 in slot 2 (the first at the
        // floor), so the never-used cursor runs 0, 1, then jumps over the fill to 3. Heat ascends with the id.
        const UsageProfile profile = small_profile("lifecycle", 1, 8);
        const Budgets budgets = small_budgets(1, 8, 4, 2);
        const sw::Trace trace = hand_trace(
            "lifecycle",
            1,
            8,
            {{Phase::decode, 1, {{0, 1}}},
             {Phase::decode, 1, {{0, 2}}},
             {Phase::decode, 1, {{3, 4}}},
             {Phase::decode, 1, {{5, 0}}},
             {Phase::decode, 1, {{3, 4}}},
             {Phase::decode, 1, {{1, 7}}}});
        ScriptedPolicy policy;
        policy.fill = {{kFirstPrefetchId, 0, 7}};
        policy.script.resize(3);
        policy.script[0].admit = {{0, 1}};       // tick 1: 1 resident (slot 1), 0 released: lingers in slot 0
        policy.script[2].host_evict = {{0, 7}};  // tick 3: slot 2 to the freed FIFO
        const sw::Metrics m = sw::replay(trace, profile, budgets, policy, {.keep_detail = true});
        REQUIRE(m.layer_tiers.size() == 6);
        // 1: both leased (slots 0, 1). 2: 0 lingering, touched back (host); 2 leased (slot 3, never used).
        // 3: never-used slots gone, freed FIFO empty: the lingering FIFO, oldest release first (0's slot 0, then 2's
        // slot 3). 4: the freed FIFO first (7's slot 2, for 0), then lingering (3's slot 0, for 5).
        // 5: 4 lingers in slot 3 (host); 3 leased from the lingering FIFO's head (0's slot 2). 6: 1 resident since
        // tick 1 (host); 7 was evicted: leased from the lingering head (5's slot 0).
        CHECK(m.layer_tiers[0] == tiers_of({'o', 'o'}));
        CHECK(m.layer_tiers[1] == tiers_of({'h', 'o'}));
        CHECK(m.layer_tiers[2] == tiers_of({'o', 'o'}));
        CHECK(m.layer_tiers[3] == tiers_of({'o', 'o'}));
        CHECK(m.layer_tiers[4] == tiers_of({'o', 'h'}));
        CHECK(m.layer_tiers[5] == tiers_of({'h', 'o'}));
        REQUIRE(m.tick_log.size() == 6);
        const std::vector<std::vector<ExpertRef>> transients = {
            {{0, 0}, {0, 1}}, {{0, 0}, {0, 2}}, {{0, 3}, {0, 4}}, {{0, 0}, {0, 5}}, {{0, 3}, {0, 4}}, {{0, 7}}};
        for (std::size_t t = 0; t < 6; ++t) {
            CAPTURE(t);
            CHECK(m.tick_log[t].transients == transients[t]);
        }
        CHECK(m.tick_log[0].decisions.admit == std::vector<ExpertRef>{{0, 1}});
        CHECK(m.tick_log[0].decisions.release == std::vector<ExpertRef>{{0, 0}});
        CHECK(m.admissions == 1);
        CHECK(m.host_evictions == 1);
        CHECK(m.tier_picks == std::array<std::uint64_t, 4>{0, 3, 9, 0});
        CHECK(m.decode_offline_distinct == 9);
        CHECK(m.decode_layer_steps == 6);
    }

    TEST_CASE("three tiers: later waves reuse the slots coldest first by the last tick's heat, ties to the lower id") {
        // Two layers of 9 experts, a class of 3 slots, floor 3, per layer (one class would let layer 1 lease layer 0's
        // computed transients, tier 3), no fill. Step 1 leases 7 and 8 in both layers; tick 1 releases them and sets
        // the heat below. Step 2, a 4-row score window, picks 0-6 in both layers: in each, 0, 1, 2 lease the class's
        // three slots (never used, then lingering), 3-6 go in waves over them.
        // Layer 0 (heat 0:5 1:1 2:3 3:2 4:6 5:0 6:7): wave 1 in the order 1, 2, 0 takes 3, 4, 5; wave 2's 6 replaces
        // the coldest holder, 5: 3, 4, 6 stay. Layer 1 (3:0, the rest alike): wave 2 ties 3 and 5 at 0; the lower id,
        // 3, is replaced: 4, 5, 6 stay.
        const UsageProfile profile = small_profile("waves", 2, 9);
        Budgets budgets = small_budgets(2, 9, 3, 3);
        budgets.host.classes.push_back({8192, 3, 3});
        std::fill(budgets.host.record_class.begin() + 9, budgets.host.record_class.end(), 1);
        const std::vector<Expert> picks = {0, 1, 2, 3, 4, 5, 6, 0};
        const sw::Trace trace = hand_trace(
            "waves",
            2,
            9,
            {{Phase::decode, 1, {{7, 8}, {7, 8}}},
             {Phase::score, 4, {picks, picks}},
             {Phase::decode, 1, {{0, 1}, {0, 1}}}});
        ScriptedPolicy policy;
        std::vector<float> heat = {5, 1, 3, 2, 6, 0, 7, 9, 9, 5, 1, 3, 0, 6, 0, 7, 9, 9};
        policy.heats = {heat, heat, heat};
        const sw::Metrics m = sw::replay(trace, profile, budgets, policy, {.keep_detail = true});
        REQUIRE(m.tick_log.size() == 3);
        // Coldest first by that heat, ties to the lower (layer, expert): (1,5) 0, (0,3) 2, (0,4) 6, (1,4) 6, ...
        CHECK(m.tick_log[1].transients == std::vector<ExpertRef>{{1, 5}, {0, 3}, {0, 4}, {1, 4}, {0, 6}, {1, 6}});
        CHECK(m.layer_tiers[2] == tiers_of({'o', 'o', 'o', 'o', 'o', 'o', 'o', 'o'}));
        // Step 3: 0 and 1 were replaced in the waves: Offline again.
        CHECK(m.layer_tiers[4] == tiers_of({'o', 'o'}));
    }

    TEST_CASE("three tiers: a chunk step streams through the floor's slots and leaves every resident in place") {
        // One layer of 16 experts, one class of 6 slots, floor 2; the fill puts 10-13 in slots 2-5. A 33-row prompt
        // chunk picks 0-9 and 10: 10 is host, 0-9 stream through two never-used slots, in waves, freed at the end.
        // The prompt tick follows; then a decode step finds 10 and 12 resident, and 0 Offline again.
        const UsageProfile profile = small_profile("chunk", 1, 16);
        const Budgets budgets = small_budgets(1, 16, 6, 2);
        std::vector<Expert> chunk;
        chunk.reserve(66);
        for (std::size_t i = 0; i < 66; ++i) {
            chunk.push_back(static_cast<Expert>(i < 64 ? i % 11 : 10));
        }
        const sw::Trace trace = hand_trace(
            "chunk",
            1,
            16,
            {{Phase::prefill, 33, {chunk}}, {Phase::decode, 1, {{10, 12}}}, {Phase::decode, 1, {{0, 13}}}});
        ScriptedPolicy policy;
        policy.fill = {
            {kFirstPrefetchId, 0, 10},
            {kFirstPrefetchId + 1, 0, 11},
            {kFirstPrefetchId + 2, 0, 12},
            {kFirstPrefetchId + 3, 0, 13}};
        const sw::Metrics m = sw::replay(trace, profile, budgets, policy, {.keep_detail = true});
        REQUIRE(m.layer_tiers.size() == 3);
        for (std::size_t i = 0; i < chunk.size(); ++i) {
            CAPTURE(i);
            CHECK(m.layer_tiers[0][i] == (chunk[i] == 10 ? Tier::host : Tier::offline));
        }
        REQUIRE(m.tick_log.size() == 3);
        CHECK(m.tick_log[0].transients.empty());  // the prompt tick: stream slots are no transients
        CHECK(m.layer_tiers[1] == tiers_of({'h', 'h'}));
        CHECK(m.layer_tiers[2] == tiers_of({'o', 'h'}));
        CHECK(m.tick_log[2].transients == std::vector<ExpertRef>{{0, 0}});
        CHECK(m.decode_layer_steps == 2);  // the chunk step does not tick
    }

    TEST_CASE("three tiers: Prefetches land, are rejected below floor + 1, take lingering slots back, are cancelled") {
        // One layer of 8 experts, one class of 5 slots, floor 1 (a Prefetch needs 2 free slots), no fill. Step 1
        // leases 0 and 1 (slots 0, 1); tick 1 releases them (5 free) and prefetches, in order: 5 (never-used slot 2,
        // 4 free), 0 and 1 taken back (slots 0, 1, no read; 3, then 2 free), 6 (slot 3, 1 free), 7 (rejected: 1 <
        // 2); then cancels 1's take-back and 6's load. Each trace tick carries an I/O snapshot the Policy must not see.
        const UsageProfile profile = small_profile("prefetch", 1, 8);
        const Budgets budgets = small_budgets(1, 8, 5, 1);
        const std::array<std::uint64_t, 3> queued = {1, 2, 3};
        const sw::Trace trace = hand_trace(
            "prefetch",
            1,
            8,
            {{Phase::decode, 1, {{0, 1}}, {}, {}, true, queued},
             {Phase::decode, 1, {{5, 0}}, {}, {}, true, queued},
             {Phase::decode, 1, {{7, 6}}, {}, {}, true, queued},
             {Phase::decode, 1, {{1, 4}}, {}, {}, true, queued}});
        constexpr std::uint32_t f = kFirstPrefetchId;
        ScriptedPolicy policy;
        policy.script.resize(2);
        policy.script[0].prefetch = {{f, 0, 5}, {f + 1, 0, 0}, {f + 2, 0, 1}, {f + 3, 0, 6}, {f + 4, 0, 7}};
        policy.script[0].cancel = {f + 2, f + 3};
        // Tick 2: slots 1 and 3 freed by the cancels, 4 never used: 3 free, room for both (a slot lost to the
        // cancelled take-back would leave 2 free and reject 4).
        policy.script[1].prefetch = {{f + 5, 0, 7}, {f + 6, 0, 4}};
        const sw::Metrics m = sw::replay(trace, profile, budgets, policy, {.keep_detail = true});
        using S = Result::Status;
        const auto results = [](const std::vector<Result>& r) {
            std::vector<std::tuple<std::uint32_t, S, std::uint64_t>> out;
            out.reserve(r.size());
            for (const Result& x : r) {
                out.emplace_back(x.id, x.status, x.bytes);
            }
            return out;
        };
        using R = std::vector<std::tuple<std::uint32_t, S, std::uint64_t>>;
        REQUIRE(policy.seen.size() == 4);
        CHECK(policy.seen[0].results.empty());
        // At step 2's begin, in order: the loads that read (5 done, 6 cancelled), the take-backs last first (1
        // cancelled, 0 done with no bytes), the rejected.
        CHECK(
            results(policy.seen[1].results) == R{{f, S::done, 4096},
                                                 {f + 3, S::cancelled, 0},
                                                 {f + 2, S::cancelled, 0},
                                                 {f + 1, S::done, 0},
                                                 {f + 4, S::cancelled, 0}});
        CHECK(results(policy.seen[2].results) == R{{f + 5, S::done, 4096}, {f + 6, S::done, 4096}});
        CHECK(policy.seen[3].results.empty());
        for (const ScriptedPolicy::Seen& s : policy.seen) {  // emulated: no I/O model yet, an empty snapshot
            CHECK(s.queued == std::array<std::uint64_t, 3>{});
            CHECK(s.drive_rates == 0);
        }
        // 2: 5 and 0 resident (no transients at tick 2). 3: 7 resident, 6 Offline (its load cancelled), leased into
        // slot 1 (the freed FIFO was 3, 1; 4 took 3). 4: 4 resident, 1 Offline (its take-back cancelled).
        REQUIRE(m.layer_tiers.size() == 4);
        CHECK(m.layer_tiers[0] == tiers_of({'o', 'o'}));
        CHECK(m.layer_tiers[1] == tiers_of({'h', 'h'}));
        CHECK(m.layer_tiers[2] == tiers_of({'h', 'o'}));
        CHECK(m.layer_tiers[3] == tiers_of({'o', 'h'}));
        REQUIRE(m.tick_log.size() == 4);
        CHECK(m.tick_log[1].transients.empty());
        CHECK(m.tick_log[2].transients == std::vector<ExpertRef>{{0, 6}});
        CHECK(m.tick_log[3].transients == std::vector<ExpertRef>{{0, 1}});
    }

    TEST_CASE("three tiers: the first heat copy is MOE's, the scaled profile, whatever the Policy's heat()") {
        // Profile heat ascends with the id; the Policy's heat() before tick 1 descends. Tick 1's transients follow
        // the profile: 0 before 1.
        const UsageProfile profile = small_profile("first-heat", 1, 8);
        const sw::Trace trace = hand_trace("first-heat", 1, 8, {{Phase::decode, 1, {{1, 0}}}});
        ScriptedPolicy policy;
        policy.heat_before = {8, 7, 6, 5, 4, 3, 2, 1};
        const sw::Metrics m = sw::replay(trace, profile, small_budgets(1, 8, 4, 2), policy, {.keep_detail = true});
        REQUIRE(m.tick_log.size() == 1);
        CHECK(m.tick_log[0].transients == std::vector<ExpertRef>{{0, 0}, {0, 1}});
    }

    TEST_CASE("recorded on a pre-2.1 trace, Host classes change nothing: no Host side, every column as without them") {
        const fs::path inputs(TTIOM_PLACEMENT_INPUTS);
        std::ifstream f(fs::path(TTIOM_PLACEMENT_GOLDEN) / "prompt-decode.json");
        const json expected = json::parse(f);
        REQUIRE_MESSAGE(fs::exists(inputs / "prompt-decode.trace"), "run the placement_oracle test");
        const UsageProfile profile = UsageProfile::load(
            {.shipped = inputs / "prompt-decode.profile", .learned = "unused.learned", .shipped_only = true});
        const sw::Trace trace = sw::load_trace(inputs / "prompt-decode.trace");
        REQUIRE_FALSE((trace.header.major == 2 && trace.header.minor >= 1));  // 1.x and 2.0: no Host Results
        const Budgets plain = one_card(
            expected["budgets"]["cache_bytes"].get<std::uint64_t>(),
            expected["budgets"]["slot_bytes"].get<std::vector<std::uint64_t>>());
        Budgets host = plain;
        host.host.bytes = std::uint64_t{4096} * 64;
        host.host.classes = {{4096, 64, 2}};
        host.host.record_class.assign(std::size_t{plain.layers} * plain.experts, 0);
        const Config c = parse_config(expected["config"]);
        const sw::Options o{.model = sw::CacheModel::recorded};
        const sw::Metrics a = sw::replay(trace, profile, plain, c, o);
        const sw::Metrics b = sw::replay(trace, profile, host, c, o);
        CHECK_FALSE(b.host);
        CHECK(b.diverged_tick == 0);
        CHECK(b.picks == a.picks);
        CHECK(b.hot == a.hot);
        CHECK(b.promotions == a.promotions);
        CHECK(b.tier_compared == 0);
        CHECK(b.tier_picks == std::array<std::uint64_t, 4>{});
    }

    TEST_CASE("three tiers: the lossless gate-mass share, IQ2_XS and MXFP4, emulated and recorded") {
        // Two layers, one decode row each step, recorded tiers: layer 0 device 0.6 + host 0.4, layer 1 offline 0.3 +
        // device 0.7; a prefill step with other weights does not count. IQ2_XS: (0.6 + 0.7) / 2 = 0.65.
        const UsageProfile profile = small_profile("gate", 2, 8);
        const std::vector<HandStep> steps = {
            {Phase::prefill,
             1,
             {{2, 3}, {2, 3}},
             {tiers_of({'o', 'o'}), tiers_of({'o', 'o'})},
             {{0.9f, 0.1f}, {0.9f, 0.1f}},
             false},
            {Phase::decode,
             1,
             {{0, 1}, {0, 1}},
             {tiers_of({'d', 'h'}), tiers_of({'o', 'd'})},
             {{0.6f, 0.4f}, {0.3f, 0.7f}}}};
        Budgets budgets = small_budgets(2, 8, 4, 2);
        ScriptedPolicy policy;
        const sw::Trace iq2 = hand_trace("gate-iq2", 2, 8, steps);
        const sw::Metrics m = sw::replay(iq2, profile, budgets, policy, {.model = sw::CacheModel::recorded});
        CHECK(m.decode_weight == doctest::Approx(2.0));
        CHECK(m.gate_mass_share() == doctest::Approx(0.65));
        // MXFP4 recorded: the trace's skipped share. Layer 1's 0.3 pick skipped: 1 - 0.3 / 2 = 0.85.
        std::vector<HandStep> skipping = steps;
        skipping[1].tiers[1] = tiers_of({'s', 'd'});
        budgets.host.copies_feed_promotions = true;
        const sw::Trace mx = hand_trace("gate-mxfp4", 2, 8, skipping);
        CHECK(
            sw::replay(mx, profile, budgets, policy, {.model = sw::CacheModel::recorded}).gate_mass_share() ==
            doctest::Approx(0.85));
        // MXFP4 emulated never skips: 1.
        CHECK(sw::replay(mx, profile, budgets, policy).gate_mass_share() == 1.0);
    }

    TEST_CASE("load_trace keeps a 2.1 trace's Host Results apart, in trace order, and every Result in order") {
        const fs::path path = scratch_dir() / "sweep-host-apart.trace";
        Config c;
        c.trace = path;
        const std::vector<Result> results = {
            {1, Result::Status::done, 4096, 0.0f, 1.0f, 0.0f},
            {kFirstPrefetchId + 1, Result::Status::done, 4096, 0.0f, 1.0f, 0.0f},
            {2, Result::Status::failed, 0, 0.0f, 1.0f, 0.0f},
            {kFirstPrefetchId, Result::Status::cancelled, 0, 0.0f, 0.0f, 0.0f}};
        {
            auto rec = open_trace(c, kDims, tick_clock({50, 60}));
            REQUIRE(rec);
            record_step(*rec, Phase::decode, 0, 1, 0, {1, 2, 3, 4, 5, 6}, 1.0f);
            rec->tick({Phase::decode, 1, results, {}}, Decisions{}, 1);
            record_step(*rec, Phase::decode, 1, 1, 0, {1, 2, 3, 4, 5, 6}, 1.0f);
            record_tick(*rec, Phase::decode, 1);
        }
        const sw::Trace trace = sw::load_trace(path);
        REQUIRE(trace.segments.size() == 2);
        const auto ids = [](const std::vector<Result>& r) {
            std::vector<std::uint32_t> out;
            out.reserve(r.size());
            for (const Result& x : r) {
                out.push_back(x.id);
            }
            return out;
        };
        REQUIRE(trace.segments[0].tick);
        const auto& tick0 = *trace.segments[0].tick;  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
        CHECK(ids(tick0.results) == std::vector<std::uint32_t>{1, 2});
        CHECK(
            ids(trace.segments[0].host_results) == std::vector<std::uint32_t>{kFirstPrefetchId + 1, kFirstPrefetchId});
        CHECK(ids(trace.segments[0].all_results) == ids(results));
        CHECK(trace.segments[0].host_results[1].status == Result::Status::cancelled);
        CHECK(trace.segments[1].host_results.empty());
        CHECK(trace.segments[1].all_results.empty());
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
             std::nullopt,
             {},
             {}});
        const sw::ColdFit fit = sw::fit_cold(t);
        CHECK(fit.n == 3);
        CHECK(fit.b == doctest::Approx(0.75));
        CHECK(fit.a == doctest::Approx(5.0 / 6.0));
        CHECK(sw::fit_cold(sw::Trace{}).n == 0);
    }
}
