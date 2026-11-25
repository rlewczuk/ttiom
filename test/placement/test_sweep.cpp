// SPDX-License-Identifier: Apache-2.0

// The Placement sweep's replay (sweep.hpp): the recorded cache model on a golden
// scenario against strata_oracle.py, the emulated queue on a hand-timed trace, and
// the budget solver on docs/architecture.md § 5.1's table, the grid's rows over a base, and
// the Cold fit.

#include <doctest/doctest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <span>
#include <stdexcept>
#include <nlohmann/json.hpp>
#include <numeric>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include "host_emu.hpp"
#include "placement_test.hpp"
#include "reader_emu.hpp"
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
    std::vector<LayerTiming> times{};       // per layer; empty: 1 ms layers
    std::uint64_t tick_ms = 0;              // its tick's time; 0: 10 ms per step index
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
            ms.push_back(steps[i].tick_ms != 0 ? steps[i].tick_ms : 10 * (i + 1));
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
                rec->step(v, s.times.empty() ? LayerTiming{0.0f, 0.0f, 1.0f} : s.times.at(l));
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

// The time model's hand cases: one drive of 4,096 B per ms and 1 ms latency (a 4 KiB record reads in 2 ms), a link
// of 1,024 B per ms (a 4 KiB upload: 4 ms).
sw::ReaderModel hand_reader(std::uint64_t part_bytes = 4'194'304) {
    sw::ReaderModel r;
    r.drives = {{4.096e6, 1.0}};
    r.link_bps = 1.024e6;
    r.part_bytes = part_bytes;
    return r;
}

sw::Options timed(const sw::ReaderModel& r, sw::ColdFit cold = {}) {
    sw::Options o;
    o.keep_detail = true;
    o.reader = r;
    o.cold = cold;
    return o;
}

const sw::ReadEnd& read_of(const sw::Metrics& m, std::uint32_t tag) {
    for (const sw::ReadEnd& e : m.read_log) {
        if (e.tag == tag) {
            return e;
        }
    }
    FAIL("no read of tag " << tag);
    throw std::logic_error("unreachable");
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

    TEST_CASE("a layer-skip chunk's step of records 0 .. S − 1 groups as one step and replays") {
        // prefill.layer_skip: the first chunk's records stop at the skip source; the trace format is unchanged.
        constexpr std::uint16_t S = 20;
        const fs::path path = scratch_dir() / "sweep-layer-skip.trace";
        Config c;
        c.trace = path;
        {
            auto rec = open_trace(c, kDims, tick_clock({100, 150}));
            REQUIRE(rec);
            for (std::uint64_t chunk = 0; chunk < 2; ++chunk) {
                for (std::uint16_t l = 0; l < (chunk == 0 ? S : kDims.layers); ++l) {
                    record_step(*rec, Phase::prefill, chunk * 2, 2, l, std::vector<Expert>(12, 1), 10.0f);
                }
            }
            record_tick(*rec, Phase::prefill, 4);
            for (std::uint16_t l = 0; l < kDims.layers; ++l) {
                record_step(*rec, Phase::decode, 4, 1, l, {1, 2, 3, 4, 5, 6}, 1.0f);
            }
            record_tick(*rec, Phase::decode, 1);
        }
        const sw::Trace trace = sw::load_trace(path);
        REQUIRE(trace.segments.size() == 2);
        REQUIRE(trace.segments[0].steps.size() == 2);
        CHECK(trace.segments[0].steps[0].layers.size() == S);
        CHECK(trace.segments[0].steps[1].layers.size() == kDims.layers);
        CHECK(trace.segments[1].steps[0].layers.size() == kDims.layers);
        c.trace.clear();
        const Budgets budgets = one_card(std::uint64_t{80} * 20'000'000, std::vector<std::uint64_t>(40, 20'000'000));
        const sw::Metrics m = sw::replay(trace, expert0_profile(), budgets, c);
        CHECK(m.picks == std::uint64_t{12} * (S + kDims.layers) + std::uint64_t{6} * kDims.layers);
        CHECK(m.decode_picks == std::uint64_t{6} * kDims.layers);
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

        // The reader's keys: io.drives a string of RATE_GBPS:LATENCY_MS joined by +, the rest numbers.
        CHECK(sw::parse_setting("io.drives=1.47:1.74+1.47:1.01").second == json("1.47:1.74+1.47:1.01"));
        CHECK(sw::parse_setting("io.link_gbps=3.25").second == json(3.25));
        CHECK(sw::parse_setting("io.free_swaps=1").second == json(1));
        CHECK(sw::parse_setting("io.fill=0").second == json(0));
        const std::vector<sw::DriveModel> two = sw::parse_drives("1.47:1.74+2:0.5");
        REQUIRE(two.size() == 2);
        CHECK(two[0].rate_bps == doctest::Approx(1.47e9));
        CHECK(two[0].latency_ms == doctest::Approx(1.74));
        CHECK(two[1].rate_bps == doctest::Approx(2e9));
        CHECK(two[1].latency_ms == doctest::Approx(0.5));
        const sw::ReaderModel d = sw::reader_of({});
        CHECK(d.drives.size() == 1);
        CHECK(d.drives[0].rate_bps == doctest::Approx(1.47e9));
        CHECK(d.drives[0].latency_ms == doctest::Approx(1.73));
        CHECK(d.link_bps == doctest::Approx(6.5e9));
        CHECK_FALSE(d.free_swaps);
        CHECK_FALSE(d.fill);
        CHECK(d.part_bytes == 4'194'304);
        CHECK(d.promotion_part_bytes == 4'177'920);
        const sw::ReaderModel r = sw::reader_of(
            {sw::parse_setting("io.drives=2:1+1:3"),
             sw::parse_setting("io.link_gbps=1"),
             sw::parse_setting("io.free_swaps=1"),
             sw::parse_setting("io.fill=1")});
        CHECK(r.drives.size() == 2);
        CHECK(r.link_bps == doctest::Approx(1e9));
        CHECK(r.free_swaps);
        CHECK(r.fill);
        for (const char* bad :
             {"io.drives=1.47",
              "io.drives=0:1",
              "io.drives=1:-1",
              "io.drives=1:1+",
              "io.drives=a:b",
              "io.drives=1:1x",
              "io.drives=3"}) {
            CAPTURE(bad);
            refused([bad] { sw::parse_setting(bad); }, "io.drives");
        }
        refused([] { sw::parse_setting("io.link_gbps=0"); }, "io.link_gbps");
        refused([] { sw::parse_setting("io.link_gbps=fast"); }, "io.link_gbps");
        refused([] { sw::parse_setting("io.free_swaps=2"); }, "io.free_swaps");
        refused([] { sw::parse_setting("io.fill=0.5"); }, "io.fill");
        refused([] { sw::grid_rows({}, json::parse(R"({"io.drives": [1.5]})")); }, "io.drives");
    }

    TEST_CASE("drive fit: the default io.drives is the least-squares fit to the /v/data1 660p's queue-depth-1 rows") {
        // .cswd/issues/005-SSD-STREAMING/research/ssd-throughput.md § Results, nvme0n1 (/v/data1), QD 1: GB/s per
        // read size. A row's time is its bytes / its throughput (the mean service time at depth 1).
        const std::array<std::pair<double, double>, 4> rows = {
            {{1'048'576, 0.50}, {4'194'304, 0.86}, {10'485'760, 1.15}, {18'800'640, 1.31}}};
        double n = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
        for (const auto& [bytes, gbps] : rows) {
            const double ms = bytes / (gbps * 1e9) * 1e3;
            n += 1;
            sx += bytes;
            sy += ms;
            sxx += bytes * bytes;
            sxy += bytes * ms;
        }
        const double slope = (n * sxy - sx * sy) / (n * sxx - sx * sx);  // ms per byte
        const double latency = (sy - slope * sx) / n;
        const double rate_gbps = 1.0 / slope / 1e6;
        CHECK(rate_gbps == doctest::Approx(1.469).epsilon(0.001));
        CHECK(latency == doctest::Approx(1.735).epsilon(0.001));
        const std::vector<sw::DriveModel> d = sw::parse_drives(sw::kDefaultDrives);
        REQUIRE(d.size() == 1);
        CHECK(d[0].rate_bps / 1e9 == doctest::Approx(std::round(rate_gbps * 100) / 100));
        CHECK(d[0].latency_ms == doctest::Approx(std::round(latency * 100) / 100));
        for (const auto& [bytes, gbps] : rows) {  // the rounded default's residual on each row
            CAPTURE(bytes);
            const double ms = bytes / (gbps * 1e9) * 1e3;
            const double model = d[0].latency_ms + bytes / d[0].rate_bps * 1e3;
            CHECK(std::abs(model - ms) <= 0.25 * ms);
        }
    }

    // --- The emulated reader alone: drives of 1 MB per ms (1e9 B/s) and 1 ms latency unless said otherwise, so a
    // 4,000,000 B part takes 5 ms.

    TEST_CASE("reader: a demand read waits for the part in service, and no part starts while a demand read is queued") {
        const std::vector<sw::DriveModel> one = {{1e9, 1.0}};
        sw::ReaderEmu r(one);
        using C = sw::ByteClass;
        // A 12 MB prefetch in three 4 MB parts at 0: part 1 runs 0-5. Demand reads at 2 (1 MB, 2 ms) and 3 (2 MB,
        // 3 ms) wait for it: 5-7 and 7-10. Parts 2 and 3 only after them: 10-15, 15-20.
        const std::uint32_t pf = r.submit(0, 12'000'000, C::prefetch, 4'000'000, 7);
        const std::uint32_t a = r.submit(2, 1'000'000, C::demand);
        const std::uint32_t b = r.submit(3, 2'000'000, C::demand);
        CHECK(r.demand_end(a) == doctest::Approx(7.0));
        CHECK(r.demand_end(b) == doctest::Approx(10.0));
        CHECK(r.queued() == std::array<std::uint64_t, 3>{3'000'000, 0, 8'000'000});
        CHECK(r.ticket_of(7) == pf);
        const std::vector<sw::ReadEnd> early = r.advance(9);
        REQUIRE(early.size() == 1);
        CHECK(early[0].ticket == a);
        CHECK(early[0].start_ms == doctest::Approx(5.0));
        CHECK(early[0].end_ms == doctest::Approx(7.0));
        CHECK(r.queued() == std::array<std::uint64_t, 3>{0, 0, 8'000'000});  // b runs from 7
        const std::vector<sw::ReadEnd> rest = r.advance(100);
        REQUIRE(rest.size() == 2);
        CHECK(rest[0].ticket == b);
        CHECK(rest[0].end_ms == doctest::Approx(10.0));
        CHECK(rest[1].ticket == pf);
        CHECK(rest[1].tag == 7);
        CHECK(rest[1].submit_ms == 0.0);
        CHECK(rest[1].start_ms == 0.0);
        CHECK(rest[1].end_ms == doctest::Approx(20.0));
        CHECK(rest[1].bytes == 12'000'000);
        CHECK_FALSE(rest[1].cancelled);
        CHECK(r.bytes() == std::array<std::uint64_t, 4>{3'000'000, 0, 12'000'000, 0});
        CHECK_FALSE(r.ticket_of(7));
        // Promotion parts go before prefetch parts, after demand reads.
        sw::ReaderEmu p(one);
        const std::uint32_t low = p.submit(0, 8'000'000, C::prefetch, 4'000'000);   // 0-5, then after the Promotion
        const std::uint32_t mid = p.submit(1, 4'000'000, C::promotion, 4'000'000);  // 5-10
        const std::vector<sw::ReadEnd> e = p.advance(100);
        REQUIRE(e.size() == 2);
        CHECK(e[0].ticket == mid);
        CHECK(e[0].end_ms == doctest::Approx(10.0));
        CHECK(e[1].ticket == low);
        CHECK(e[1].end_ms == doctest::Approx(15.0));
        CHECK(p.bytes() == std::array<std::uint64_t, 4>{0, 4'000'000, 8'000'000, 0});
    }

    TEST_CASE("reader: a cancel drops the unstarted parts, the part in service finishes; raise moves them up") {
        const std::vector<sw::DriveModel> one = {{1e9, 1.0}};
        using C = sw::ByteClass;
        sw::ReaderEmu r(one);
        const std::uint32_t first = r.submit(0, 12'000'000, C::prefetch, 4'000'000);  // part 1 runs 0-5
        const std::uint32_t second = r.submit(0, 8'000'000, C::prefetch, 4'000'000);  // queued behind it
        r.cancel(first, 2);
        r.cancel(second, 2);
        CHECK(r.queued() == std::array<std::uint64_t, 3>{});
        const std::vector<sw::ReadEnd> e = r.advance(100);
        REQUIRE(e.size() == 2);
        CHECK(e[0].ticket == second);  // nothing started: ends at the cancel
        CHECK(e[0].end_ms == 2.0);
        CHECK(e[0].start_ms == 2.0);
        CHECK(e[0].bytes == 0);
        CHECK(e[0].cancelled);
        CHECK(e[1].ticket == first);  // its part in service ends at 5
        CHECK(e[1].end_ms == doctest::Approx(5.0));
        CHECK(e[1].bytes == 4'000'000);
        CHECK(e[1].cancelled);
        CHECK(r.bytes()[2] == 4'000'000);

        // raise: a prefetch's unstarted parts join the demand queue behind the demand reads already in it.
        sw::ReaderEmu s(one);
        const std::uint32_t pf = s.submit(0, 12'000'000, C::prefetch, 4'000'000);  // 0-5
        const std::uint32_t d = s.submit(1, 1'000'000, C::demand);                 // 5-7
        s.raise(pf, 1);                                                            // parts 2, 3: 7-12, 12-17
        CHECK(s.demand_end(d) == doctest::Approx(7.0));
        CHECK(s.demand_end(pf) == doctest::Approx(17.0));
        CHECK(s.queued() == std::array<std::uint64_t, 3>{9'000'000, 0, 0});
        const std::uint32_t later = s.submit(2, 1'000'000, C::demand);  // after them: 17-19
        CHECK(s.demand_end(later) == doctest::Approx(19.0));
        const std::vector<sw::ReadEnd> f = s.advance(100);
        REQUIRE(f.size() == 3);
        CHECK(f[1].ticket == pf);
        CHECK(f[1].end_ms == doctest::Approx(17.0));
    }

    TEST_CASE("reader: each read or part goes to the drive with the lowest expected completion, ties to the lower") {
        // Drive 0: 1e9 B/s, drive 1: 0.5e9 B/s, both 1 ms: a 4 MB read takes 5 and 9 ms.
        const std::vector<sw::DriveModel> two = {{1e9, 1.0}, {0.5e9, 1.0}};
        using C = sw::ByteClass;
        sw::ReaderEmu r(two);
        // At 0: A to 0 (5 < 9), B to 1 (10 > 9), C to 0 (10 < 18), D to 0 (15 < 18).
        std::vector<std::uint32_t> t;
        for (int i = 0; i < 4; ++i) {
            t.push_back(r.submit(0, 4'000'000, C::demand));
        }
        CHECK(r.demand_end(t[0]) == doctest::Approx(5.0));
        CHECK(r.demand_end(t[1]) == doctest::Approx(9.0));
        CHECK(r.demand_end(t[2]) == doctest::Approx(10.0));
        CHECK(r.demand_end(t[3]) == doctest::Approx(15.0));
        // A two-part prefetch at 100, both idle: part 1 to 0 (105 < 109), part 2 to 1 (110 > 109); ends at 109.
        const std::uint32_t pf = r.submit(100, 8'000'000, C::prefetch, 4'000'000);
        std::vector<sw::ReadEnd> e = r.advance(200);
        REQUIRE(e.size() == 5);
        CHECK(e[0].drives == 1u);
        CHECK(e[1].drives == 2u);
        CHECK(e[2].drives == 1u);
        CHECK(e[3].drives == 1u);
        CHECK(e[4].ticket == pf);
        CHECK(e[4].drives == 3u);
        CHECK(e[4].start_ms == doctest::Approx(100.0));
        CHECK(e[4].end_ms == doctest::Approx(109.0));
        // Two equal drives: the tie goes to drive 0, the next read to drive 1.
        const std::vector<sw::DriveModel> same = {{1e9, 1.0}, {1e9, 1.0}};
        sw::ReaderEmu q(same);
        q.submit(0, 4'000'000, C::demand);
        q.submit(0, 4'000'000, C::demand);
        e = q.advance(10);
        REQUIRE(e.size() == 2);
        CHECK(e[0].drives == 1u);
        CHECK(e[1].drives == 2u);
        CHECK(e[1].end_ms == doctest::Approx(5.0));
    }

    TEST_CASE("reader: the fill, a window of reads in order, each the next when one ends; claims and cancels") {
        const std::vector<sw::DriveModel> one = {{1e9, 1.0}};
        using C = sw::ByteClass;
        sw::ReaderEmu r(one);
        // Four 4 MB fill reads, window 1, from 0: 1 runs 0-5. At 1 a claim of 3 (not yet submitted) reads it whole at
        // demand priority, after the part in service: 5-10; a claim of 1 (in flight) has nothing left to raise. 2:
        // 10-15. At 12 a cancel drops 4, not yet submitted: it ends at 12 with nothing read.
        const std::vector<std::pair<std::uint32_t, std::uint64_t>> fill = {
            {1, 4'000'000}, {2, 4'000'000}, {3, 4'000'000}, {4, 4'000'000}};
        r.start_fill(0, fill, 1, 4'000'000);
        CHECK(r.queued() == std::array<std::uint64_t, 3>{});
        const std::optional<std::uint32_t> c3 = r.claim(3, 1);
        REQUIRE(c3);
        CHECK(r.demand_end(*c3) == doctest::Approx(10.0));
        const std::optional<std::uint32_t> c1 = r.claim(1, 1);
        REQUIRE(c1);
        CHECK(r.demand_end(*c1) == doctest::Approx(5.0));
        CHECK_FALSE(r.claim(99, 1));
        r.cancel_tag(4, 12);
        const std::vector<sw::ReadEnd> e = r.advance(100);
        REQUIRE(e.size() == 4);
        CHECK(e[0].tag == 1);
        CHECK(e[0].end_ms == doctest::Approx(5.0));
        CHECK(e[0].cls == C::fill);
        CHECK(e[1].tag == 3);
        CHECK(e[1].end_ms == doctest::Approx(10.0));
        CHECK(e[1].cls == C::demand);
        CHECK(e[2].tag == 4);
        CHECK(e[2].end_ms == 12.0);
        CHECK(e[2].cancelled);
        CHECK(e[3].tag == 2);
        CHECK(e[3].start_ms == doctest::Approx(10.0));
        CHECK(e[3].end_ms == doctest::Approx(15.0));
        CHECK(r.bytes() == std::array<std::uint64_t, 4>{4'000'000, 0, 0, 8'000'000});
    }

    // --- The time model on hand-timed traces (Options::reader). Steps begin at the previous tick's trace time (10
    // ms per step index) plus the felt wait so far.

    TEST_CASE("time: the felt-wait formula on two layers, the replay clock carrying layer 0's wait into layer 1") {
        // Two layers of 8 experts, one class of 4 slots. a = 0.5, b = 1. Step 1: layer 0 reads 0 and 1 at 0 (0-2,
        // 2-4): t_land 4, n_off 2, h = max(device 3, 0.5) = 3: felt 4 + 2 - 3 = 3. Layer 1 starts at 0 + 1 (layer 0's
        // layer_ms) + 3 = 4, reads 2 and 3 (4-6, 6-8): h = max(0.5, 0.5): felt 8 - 4 + 2 - 0.5 = 5.5; W = 8.5.
        // Step 2 at 10 + 8.5: layer 0 picks 0 (lingering: host) and 4 (18.5-20.5): n_off 1, h = max(0, 0.5 + 1 x 1
        // host pick) = 1.5: felt 2 + 1 - 1.5 = 1.5. Layer 1 at 10 + 1 + 10 = 21 picks 2 (host) and 5 (21-23): 1.5.
        const UsageProfile profile = small_profile("felt", 2, 8);
        const sw::Trace trace = hand_trace(
            "felt",
            2,
            8,
            {{Phase::decode, 1, {{0, 1}, {2, 3}}, {}, {}, true, {}, {{0.0f, 3.0f, 1.0f}, {0.0f, 0.5f, 1.0f}}},
             {Phase::decode, 1, {{0, 4}, {2, 5}}, {}, {}, true, {}, {{0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 1.0f}}}});
        ScriptedPolicy policy;
        const sw::Metrics m =
            sw::replay(trace, profile, small_budgets(2, 8, 4, 2), policy, timed(hand_reader(), {0.5, 1.0, 0}));
        CHECK(m.timed);
        REQUIRE(m.layer_felt.size() == 4);
        CHECK(m.layer_felt[0] == doctest::Approx(3.0));
        CHECK(m.layer_felt[1] == doctest::Approx(5.5));
        CHECK(m.layer_felt[2] == doctest::Approx(1.5));
        CHECK(m.layer_felt[3] == doctest::Approx(1.5));
        CHECK(m.layer_tiers[2] == tiers_of({'h', 'o'}));
        CHECK(m.felt_ms[static_cast<std::size_t>(Phase::decode)] == doctest::Approx(11.5));
        CHECK(m.felt_tokens[static_cast<std::size_t>(Phase::decode)] == 2);
        CHECK(m.felt_per_token(Phase::decode) == doctest::Approx(5.75));
        CHECK(m.felt_per_token(Phase::score) == 0.0);
        REQUIRE(m.read_log.size() == 6);
        CHECK(m.read_log[3].start_ms == doctest::Approx(6.0));  // the replay clock: layer 1's second read
        CHECK(m.read_log[5].start_ms == doctest::Approx(21.0));
        CHECK(m.ssd_bytes == std::array<std::uint64_t, 4>{6 * 4096, 0, 0, 0});
        // Without the reader nothing of it: no felt wait, no reads.
        ScriptedPolicy plain;
        const sw::Metrics u = sw::replay(trace, profile, small_budgets(2, 8, 4, 2), plain, {.keep_detail = true});
        CHECK_FALSE(u.timed);
        CHECK(u.layer_felt.empty());
        CHECK(u.felt_ms == std::array<double, 3>{});
        CHECK(u.ssd_bytes == std::array<std::uint64_t, 4>{});
        CHECK(u.layer_tiers == m.layer_tiers);
    }

    TEST_CASE("time: a demand read waits for the prefetch part in service; a join takes the prefetch's end") {
        // One layer of 8 experts, 6 slots, floor 1; prefetch parts of 2,048 B (1.5 ms). Step 1 reads 0 and 1 (0-2,
        // 2-4; W = 4). Tick 1 at 10 + 4 = 14 prefetches 5: parts 14-15.5, 15.5-17.
        const UsageProfile profile = small_profile("part-wait", 1, 8);
        const Budgets budgets = small_budgets(1, 8, 6, 1);
        constexpr std::uint32_t f = kFirstPrefetchId;
        const auto run = [&](const std::string& name, std::vector<Expert> second) {
            const sw::Trace trace = hand_trace(
                name, 1, 8, {{Phase::decode, 1, {{0, 1}}}, {Phase::decode, 1, {second}}, {Phase::decode, 1, {{0, 1}}}});
            ScriptedPolicy policy;
            policy.script.resize(1);
            policy.script[0].prefetch = {{f, 0, 5}};
            sw::Metrics m = sw::replay(trace, profile, budgets, policy, timed(hand_reader(2048)));
            return std::make_pair(std::move(m), std::move(policy.seen));
        };
        {
            // Step 2 at 14 reads 6, behind the part in service: 15.5-17.5, felt 3.5; part 2 only after it: 17.5-19.
            const auto [m, seen] = run("part-wait", {6, 0});
            REQUIRE(m.layer_felt.size() == 3);
            CHECK(m.layer_felt[1] == doctest::Approx(3.5));
            CHECK(m.layer_tiers[1] == tiers_of({'o', 'h'}));
            const sw::ReadEnd& pf = read_of(m, f);
            CHECK(pf.cls == sw::ByteClass::prefetch);
            CHECK(pf.start_ms == doctest::Approx(14.0));
            CHECK(pf.end_ms == doctest::Approx(19.0));
            // Landed at 19, committed at step 3's begin (20 + 7.5), its Result at tick 3 with its read time.
            REQUIRE(seen.size() == 3);
            CHECK(seen[1].results.empty());
            REQUIRE(seen[2].results.size() == 1);
            CHECK(seen[2].results[0].id == f);
            CHECK(seen[2].results[0].status == Result::Status::done);
            CHECK(seen[2].results[0].queue_ms == doctest::Approx(0.0));
            CHECK(seen[2].results[0].read_ms == doctest::Approx(5.0));
            CHECK(m.ssd_bytes == std::array<std::uint64_t, 4>{3 * 4096, 0, 4096, 0});
        }
        {
            // Step 2 at 14 picks 5, loading: a join, tier host, no read of its own; its unstarted part is raised and
            // the layer waits for the prefetch's end, 17: felt 3.
            const auto [m, seen] = run("join", {5, 0});
            CHECK(m.layer_tiers[1] == tiers_of({'h', 'h'}));
            CHECK(m.layer_felt[1] == doctest::Approx(3.0));
            CHECK(m.read_log.size() == 3);  // step 1's two and the prefetch
            CHECK(read_of(m, f).end_ms == doctest::Approx(17.0));
            CHECK(m.ssd_bytes == std::array<std::uint64_t, 4>{2 * 4096, 0, 4096, 0});
            CHECK(m.wasted_prefetch_bytes == 0);
        }
    }

    TEST_CASE("time: a cancel drops the unstarted parts, the part in service finishes; Tick.io at the ticks") {
        // As above with parts of 256 B (1.0625 ms): the prefetch of 5 runs from 14, 16 parts. Step 2 picks 0 and 1,
        // lingering: no read. Tick 2 at 20 + 4 = 24 sees parts 1-9 done (to 23.5625) and part 10 in service (to
        // 24.625): 6 x 256 B unstarted; it cancels: part 10 finishes, 2,560 B read, all wasted (never picked). It
        // lands after step 3's begin (24): committed at step 4's (34), its Result at tick 4.
        const UsageProfile profile = small_profile("cancel", 1, 8);
        constexpr std::uint32_t f = kFirstPrefetchId;
        const sw::Trace trace = hand_trace(
            "cancel",
            1,
            8,
            {{Phase::decode, 1, {{0, 1}}},
             {Phase::decode, 1, {{0, 1}}},
             {Phase::decode, 1, {{0, 1}}},
             {Phase::decode, 1, {{0, 1}}}});
        ScriptedPolicy policy;
        policy.script.resize(2);
        policy.script[0].prefetch = {{f, 0, 5}};
        policy.script[1].cancel = {f};
        const sw::Metrics m = sw::replay(trace, profile, small_budgets(1, 8, 6, 1), policy, timed(hand_reader(256)));
        REQUIRE(policy.seen.size() == 4);
        CHECK(policy.seen[0].queued == std::array<std::uint64_t, 3>{});
        CHECK(policy.seen[0].drive_rates == 1);
        CHECK(policy.seen[1].queued == std::array<std::uint64_t, 3>{0, 0, 6 * 256});
        CHECK(policy.seen[2].queued == std::array<std::uint64_t, 3>{});
        const sw::ReadEnd& pf = read_of(m, f);
        CHECK(pf.cancelled);
        CHECK(pf.end_ms == doctest::Approx(24.625));
        CHECK(pf.bytes == 2560);
        CHECK(policy.seen[2].results.empty());
        REQUIRE(policy.seen[3].results.size() == 1);  // cancelled, no bytes
        CHECK(policy.seen[3].results[0].status == Result::Status::cancelled);
        CHECK(policy.seen[3].results[0].bytes == 0);
        CHECK(m.ssd_bytes[static_cast<std::size_t>(sw::ByteClass::prefetch)] == 2560);
        CHECK(m.wasted_prefetch_bytes == 2560);
    }

    TEST_CASE("time: two drives of different rates take a layer's reads by lowest expected completion") {
        // Drive 0: 2 ms per record, drive 1 (2,048 B per ms): 3 ms. A 2-row score step reads 0, 1, 2, 3 at 0: 0 to
        // drive 0 (2), 1 to drive 1 (3 < 4), 2 to drive 0 (4 < 6), 3 to drive 0 (6, tied with drive 1: the lower).
        const UsageProfile profile = small_profile("two-drives", 1, 8);
        const sw::Trace trace = hand_trace("two-drives", 1, 8, {{Phase::score, 2, {{0, 1, 2, 3}}}});
        sw::ReaderModel r = hand_reader();
        r.drives.push_back({2.048e6, 1.0});
        ScriptedPolicy policy;
        const sw::Metrics m = sw::replay(trace, profile, small_budgets(1, 8, 6, 1), policy, timed(r));
        REQUIRE(m.read_log.size() == 4);
        CHECK(m.read_log[0].drives == 1u);
        CHECK(m.read_log[0].end_ms == doctest::Approx(2.0));
        CHECK(m.read_log[1].drives == 2u);
        CHECK(m.read_log[1].end_ms == doctest::Approx(3.0));
        CHECK(m.read_log[2].drives == 1u);
        CHECK(m.read_log[2].end_ms == doctest::Approx(4.0));
        CHECK(m.read_log[3].drives == 1u);
        CHECK(m.read_log[3].end_ms == doctest::Approx(6.0));
        CHECK(m.felt_ms[static_cast<std::size_t>(Phase::score)] == doctest::Approx(6.0));
        CHECK(m.felt_tokens[static_cast<std::size_t>(Phase::score)] == 2);
        CHECK(m.felt_per_token(Phase::score) == doctest::Approx(3.0));
    }

    TEST_CASE("time: io.fill 1, the startup fill in order from t = 0, one read per drive, a demand pick claiming one") {
        // One layer of 8 experts, 6 slots, floor 1; the fill 2, 3, 4, 5 (fill_order: by place in the pack). Fill 2
        // runs 0-2. Step 1 at 0 reads 0, behind it (2-4), and picks 5, loading and not yet submitted: claimed, read
        // whole at demand priority (4-6), tier host; felt 6. Fill 3: 6-8, fill 4: 8-10. All land before step 2
        // (10 + 6): committed there in start order, their Results at tick 2.
        const UsageProfile profile = small_profile("fill", 1, 8);
        constexpr std::uint32_t f = kFirstPrefetchId;
        const sw::Trace trace = hand_trace("fill", 1, 8, {{Phase::decode, 1, {{0, 5}}}, {Phase::decode, 1, {{0, 3}}}});
        ScriptedPolicy policy;
        policy.fill = {{f, 0, 4}, {f + 1, 0, 2}, {f + 2, 0, 5}, {f + 3, 0, 3}};
        sw::ReaderModel r = hand_reader();
        r.fill = true;
        const sw::Metrics m = sw::replay(trace, profile, small_budgets(1, 8, 6, 1), policy, timed(r));
        CHECK(m.layer_tiers[0] == tiers_of({'o', 'h'}));
        CHECK(m.layer_felt[0] == doctest::Approx(6.0));
        const std::vector<std::tuple<std::uint32_t, double, double, sw::ByteClass>> want = {
            {f + 1, 0.0, 2.0, sw::ByteClass::fill},
            {f + 2, 4.0, 6.0, sw::ByteClass::demand},
            {f + 3, 6.0, 8.0, sw::ByteClass::fill},
            {f, 8.0, 10.0, sw::ByteClass::fill}};
        for (const auto& [tag, start, end, cls] : want) {
            CAPTURE(tag);
            const sw::ReadEnd& e = read_of(m, tag);
            CHECK(e.start_ms == doctest::Approx(start));
            CHECK(e.end_ms == doctest::Approx(end));
            CHECK(e.cls == cls);
        }
        REQUIRE(policy.seen.size() == 2);
        CHECK(policy.seen[0].results.empty());
        std::vector<std::uint32_t> ids;
        for (const Result& x : policy.seen[1].results) {
            ids.push_back(x.id);
        }
        CHECK(ids == std::vector<std::uint32_t>{f + 1, f + 3, f, f + 2});   // the fill's start order: 2, 3, 4, 5
        CHECK(policy.seen[1].results[1].queue_ms == doctest::Approx(4.0));  // fill 3: submitted at 2, started at 6
        CHECK(m.layer_tiers[1] == tiers_of({'h', 'h'}));
        CHECK(m.ssd_bytes == std::array<std::uint64_t, 4>{2 * 4096, 0, 0, 3 * 4096});
        // io.fill 0: no fill reads; everything landed at step 1, its Results at tick 1.
        ScriptedPolicy filled;
        filled.fill = policy.fill;
        const sw::Metrics z = sw::replay(trace, profile, small_budgets(1, 8, 6, 1), filled, timed(hand_reader()));
        CHECK(z.layer_tiers[0] == tiers_of({'o', 'h'}));
        CHECK(z.layer_felt[0] == doctest::Approx(2.0));
        CHECK(filled.seen[0].results.size() == 4);
        CHECK(z.ssd_bytes == std::array<std::uint64_t, 4>{4096, 0, 0, 0});
    }

    TEST_CASE("time: Promotions read their SSD part unless a Host copy feeds them (MXFP4), then the link's FIFO") {
        // One layer of 8 experts, 6 slots, floor 1, Expert Cache slots of 4 KiB. Step 1 reads 0 and 1 (W = 4). Tick 1
        // at 14 promotes 0 (its bytes lingering in the Host Cache) and 3 (none). Ticks 2, 3 at 17 and 30.
        const UsageProfile profile = small_profile("promote", 1, 8);
        std::vector<HandStep> steps = {
            {Phase::decode, 1, {{0, 1}}},
            {Phase::decode, 1, {{0, 1}}},
            {Phase::decode, 1, {{0, 1}}},
            {Phase::decode, 1, {{0, 1}}}};
        steps[1].tick_ms = 17;
        steps[2].tick_ms = 30;
        steps[3].tick_ms = 40;
        const sw::Trace trace = hand_trace("promote", 1, 8, steps);
        const auto run = [&](bool mxfp4, const sw::ReaderModel& r) {
            Budgets b = small_budgets(1, 8, 6, 1);
            b.host.copies_feed_promotions = mxfp4;
            ScriptedPolicy policy;
            policy.script.resize(1);
            policy.script[0].promote = {{1, 0, 0, -1}, {2, 0, 3, -1}};
            sw::Metrics m = sw::replay(trace, profile, b, policy, timed(r));
            return std::make_pair(std::move(m), std::move(policy.seen));
        };
        const auto at = [](const std::vector<ScriptedPolicy::Seen>& seen, std::uint32_t id) {
            for (std::size_t t = 0; t < seen.size(); ++t) {
                for (const Result& x : seen[t].results) {
                    if (x.id == id) {
                        return std::make_pair(t + 1, x);
                    }
                }
            }
            FAIL("no Result " << id);
            throw std::logic_error("unreachable");
        };
        {
            // MXFP4: 0 uploads its Host copy at once (14-18); 3 reads (14-16), then waits for the link: 18-22. Step 3
            // begins at 17 + 4 = 21: 0 committed, its Result at tick 3; 3 at step 4 (34), tick 4.
            const auto [m, seen] = run(true, hand_reader());
            CHECK(m.ssd_bytes[static_cast<std::size_t>(sw::ByteClass::promotion)] == 4096);
            const auto [t1, r1] = at(seen, 1);
            const auto [t2, r2] = at(seen, 2);
            CHECK(t1 == 3);
            CHECK(r1.read_ms == 0.0f);
            CHECK(r1.upload_ms == doctest::Approx(4.0));
            CHECK(r1.bytes == 4096);
            CHECK(t2 == 4);
            CHECK(r2.read_ms == doctest::Approx(2.0));
            CHECK(r2.upload_ms == doctest::Approx(4.0));
        }
        {
            // IQ2_XS: both read: 0 at 14-16, uploads 16-20; 3 at 16-18, uploads 20-24. Ticks 3 and 4 again.
            const auto [m, seen] = run(false, hand_reader());
            CHECK(m.ssd_bytes[static_cast<std::size_t>(sw::ByteClass::promotion)] == 2 * 4096);
            const auto [t1, r1] = at(seen, 1);
            const auto [t2, r2] = at(seen, 2);
            CHECK(t1 == 3);
            CHECK(r1.read_ms == doctest::Approx(2.0));
            CHECK(t2 == 4);
            CHECK(r2.queue_ms == doctest::Approx(2.0));
            CHECK(r2.read_ms == doctest::Approx(2.0));
        }
        {
            // io.free_swaps 1: no read, no upload, no bytes: both done at 14, committed at step 2 (14), tick 2.
            sw::ReaderModel r = hand_reader();
            r.free_swaps = true;
            const auto [m, seen] = run(false, r);
            CHECK(m.ssd_bytes == std::array<std::uint64_t, 4>{2 * 4096, 0, 0, 0});
            CHECK(at(seen, 1).first == 2);
            CHECK(at(seen, 2).first == 2);
            CHECK(at(seen, 2).second.bytes == 0);
            CHECK(m.felt_ms[static_cast<std::size_t>(Phase::decode)] == doctest::Approx(4.0));
        }
    }

    TEST_CASE(
        "time: a chunk step's wait, max(0, its reads' last landing - its begin - its cpu_ms), apart from decode") {
        // The chunk case above: a 33-row chunk reads 0-9 at 0, back to back: the last lands at 20; its cpu_ms 5:
        // wait 15. Then decode: step 2 (10 + 15) all host, step 3 (20 + 15) reads 0: 35-37, felt 2.
        const UsageProfile profile = small_profile("chunk-wait", 1, 16);
        std::vector<Expert> chunk;
        for (std::size_t i = 0; i < 66; ++i) {
            chunk.push_back(static_cast<Expert>(i < 64 ? i % 11 : 10));
        }
        std::vector<HandStep> steps = {
            {Phase::prefill, 33, {chunk}}, {Phase::decode, 1, {{10, 12}}}, {Phase::decode, 1, {{0, 13}}}};
        steps[0].times = {{5.0f, 0.0f, 9.0f}};
        const sw::Trace trace = hand_trace("chunk-wait", 1, 16, steps);
        ScriptedPolicy policy;
        constexpr std::uint32_t f = kFirstPrefetchId;
        policy.fill = {{f, 0, 10}, {f + 1, 0, 11}, {f + 2, 0, 12}, {f + 3, 0, 13}};
        const sw::Metrics m = sw::replay(trace, profile, small_budgets(1, 16, 6, 2), policy, timed(hand_reader()));
        CHECK(m.chunks == 1);
        CHECK(m.chunk_wait_ms == doctest::Approx(15.0));
        REQUIRE(m.layer_felt.size() == 3);
        CHECK(m.layer_felt[0] == 0.0);
        CHECK(m.layer_felt[2] == doctest::Approx(2.0));
        CHECK(m.felt_ms == std::array<double, 3>{0.0, 2.0, 0.0});
        CHECK(m.felt_tokens == std::array<std::uint64_t, 3>{0, 2, 0});
        CHECK(m.read_log.size() == 11);
        CHECK(m.ssd_bytes[0] == 11 * 4096);
    }

    TEST_CASE("time: SSD bytes by class and wasted prefetch bytes on one trace") {
        // One layer of 8 experts, 6 slots, floor 1, io.fill 1 with 2 (0-2). Step 1 reads 0, 1 (2-4, 4-6; W 6). Tick 1
        // at 16 promotes 3 (16-18) and prefetches 5 and 6 (after it). Step 2 at 16 joins 6 (raised: 18-20), 5 runs
        // 20-22. Tick 3 Host-evicts 5, never picked: its 4,096 B wasted; 6 was picked by the join.
        const UsageProfile profile = small_profile("bytes", 1, 8);
        constexpr std::uint32_t f = kFirstPrefetchId;
        const sw::Trace trace = hand_trace(
            "bytes",
            1,
            8,
            {{Phase::decode, 1, {{0, 1}}},
             {Phase::decode, 1, {{6, 0}}},
             {Phase::decode, 1, {{0, 1}}},
             {Phase::decode, 1, {{0, 1}}}});
        ScriptedPolicy policy;
        policy.fill = {{f, 0, 2}};
        policy.script.resize(3);
        policy.script[0].promote = {{1, 0, 3, -1}};
        policy.script[0].prefetch = {{f + 1, 0, 5}, {f + 2, 0, 6}};
        policy.script[2].host_evict = {{0, 5}};
        sw::ReaderModel r = hand_reader();
        r.fill = true;
        const sw::Metrics m = sw::replay(trace, profile, small_budgets(1, 8, 6, 1), policy, timed(r));
        CHECK(m.layer_tiers[1] == tiers_of({'h', 'h'}));
        CHECK(read_of(m, f + 2).end_ms == doctest::Approx(20.0));
        CHECK(read_of(m, f + 1).end_ms == doctest::Approx(22.0));
        CHECK(m.ssd_bytes == std::array<std::uint64_t, 4>{2 * 4096, 4096, 2 * 4096, 4096});
        CHECK(m.wasted_prefetch_bytes == 4096);
        CHECK(m.host_evictions == 1);
    }

    TEST_CASE("categories: --trace CATEGORY:PATH, the all row first, pooled values ratios of pooled sums") {
        CHECK(sw::parse_trace_arg("a:/x/y.trace").category == "a");
        CHECK(sw::parse_trace_arg("a:/x/y.trace").path == fs::path("/x/y.trace"));
        CHECK(sw::parse_trace_arg("/x/y:z.trace").path == fs::path("/x/y:z.trace"));
        CHECK(sw::parse_trace_arg("/x/y:z.trace").category == "y:z");
        CHECK(sw::parse_trace_arg("dir/t.trace").category == "t");
        const auto names = [](const std::vector<sw::Category>& c) {
            std::vector<std::pair<std::string, std::vector<std::size_t>>> out;
            for (const sw::Category& x : c) {
                out.emplace_back(x.name, x.traces);
            }
            return out;
        };
        using N = std::vector<std::pair<std::string, std::vector<std::size_t>>>;
        CHECK(names(sw::categories(std::vector<std::string>{"x"})) == N{{"all", {0}}});
        CHECK(
            names(sw::categories(std::vector<std::string>{"b", "a", "b"})) ==
            N{{"all", {0, 1, 2}}, {"b", {0, 2}}, {"a", {1}}});

        // Trace A: one decode step reading 0 and 1 (felt 4). Trace B: the same, then 2 and lingering 0 (felt 2).
        // Pooled: 10 ms over 3 tokens, not the mean of 4 and 3.
        const UsageProfile profile = small_profile("pool", 1, 8);
        const sw::Trace a = hand_trace("pool-a", 1, 8, {{Phase::decode, 1, {{0, 1}}}});
        const sw::Trace b = hand_trace("pool-b", 1, 8, {{Phase::decode, 1, {{0, 1}}}, {Phase::decode, 1, {{2, 0}}}});
        ScriptedPolicy pa, pb;
        const std::vector<sw::Metrics> m = {
            sw::replay(a, profile, small_budgets(1, 8, 6, 1), pa, timed(hand_reader())),
            sw::replay(b, profile, small_budgets(1, 8, 6, 1), pb, timed(hand_reader()))};
        CHECK(m[0].felt_per_token(Phase::decode) == doctest::Approx(4.0));
        CHECK(m[1].felt_per_token(Phase::decode) == doctest::Approx(3.0));
        const std::vector<sw::Category> cats = sw::categories(std::vector<std::string>{"A", "B"});
        REQUIRE(cats.size() == 3);
        CHECK(names(cats) == N{{"all", {0, 1}}, {"A", {0}}, {"B", {1}}});
        const sw::Metrics all = sw::pool(m);
        CHECK(all.tokens == 3);
        CHECK(all.picks == 6);
        CHECK(all.ticks == 3);
        CHECK(all.tier_picks == std::array<std::uint64_t, 4>{0, 1, 5, 0});
        CHECK(all.felt_per_token(Phase::decode) == doctest::Approx(10.0 / 3));
        CHECK(all.ssd_bytes[0] == 5 * 4096);
        CHECK(all.ssd_per_token(sw::ByteClass::demand) == doctest::Approx(5.0 * 4096 / 3));
        CHECK(all.layer_decode_picks == std::vector<std::uint64_t>{6});
        CHECK(all.timed);
        CHECK(all.read_log.empty());
        const sw::Metrics only_b = sw::pool(std::span<const sw::Metrics>(m).subspan(1));
        CHECK(only_b.felt_per_token(Phase::decode) == doctest::Approx(3.0));
        CHECK(only_b.read_log.size() == m[1].read_log.size());  // one replay: itself
        CHECK_THROWS_AS(sw::pool({}), std::invalid_argument);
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
        // Free and lingering slots after each tick's apply. 1: slot 3 never used, 0's slot 0 lingers. 2: 0 and 2
        // linger in slots 0 and 3. 3: 7's slot 2 freed; 3 and 4 linger in slots 0 and 3.
        const std::vector<std::uint32_t> free = {1, 0, 1}, lingering = {1, 2, 2};
        for (std::size_t t = 0; t < 3; ++t) {
            CAPTURE(t);
            CHECK(m.tick_log[t].free == std::vector<std::uint32_t>{free[t]});
            CHECK(m.tick_log[t].lingering == std::vector<std::uint32_t>{lingering[t]});
        }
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

    TEST_CASE("HostEmu: free and lingering counts per class; a tail is never Host-evicted, tail lists disjoint") {
        // One layer of 8 experts, one class of 6 slots, floor 1.
        HostBudget b;
        b.classes = {{4096, 6, 1}};
        b.record_class.assign(8, 0);
        sw::HostEmu emu(b, 1, 8, std::vector<float>(8, 0.0f));
        CHECK(emu.free_slots(0) == 6);
        CHECK(emu.lingering_slots(0) == 0);
        for (Expert e = 0; e < 4; ++e) {  // slots 0-3, read
            emu.demand(static_cast<std::uint32_t>(emu.lease(0, e)));
        }
        CHECK(emu.free_slots(0) == 2);
        Decisions d1;
        d1.admit = {{0, 0}, {0, 1}};
        d1.release = {{0, 2}, {0, 3}};
        d1.tail_set = {{0, 1}};
        emu.apply(d1);
        CHECK(emu.free_slots(0) == 2);  // 4 and 5 never used
        CHECK(emu.lingering_slots(0) == 2);
        CHECK(emu.tail(0, 1));
        Decisions evict1;
        evict1.host_evict = {{0, 1}};
        CHECK_THROWS_AS(emu.check(evict1), std::invalid_argument);  // a tail
        evict1.tail_clear = {{0, 1}};
        CHECK_NOTHROW(emu.check(evict1));  // cleared first: no longer a tail
        Decisions evict0;
        evict0.host_evict = {{0, 0}};
        evict0.tail_set = {{0, 0}};
        CHECK_THROWS_AS(emu.check(evict0), std::invalid_argument);  // a tail from this Decisions on
        evict0.tail_set.clear();
        emu.apply(evict0);
        CHECK(emu.free_slots(0) == 3);  // slot 0 freed
        CHECK(emu.lingering_slots(0) == 2);
        constexpr std::uint32_t f = kFirstPrefetchId;
        Decisions pre;
        pre.prefetch = {{f, 0, 5}, {f + 1, 0, 2}};  // 5 into a free slot; 2 takes its lingering slot back
        emu.apply(pre);
        CHECK(emu.free_slots(0) == 2);
        CHECK(emu.lingering_slots(0) == 1);
        emu.land_all();
        CHECK(emu.commit().size() == 2);
        Decisions both;
        both.tail_set = {{0, 5}};
        both.tail_clear = {{0, 5}};
        CHECK_THROWS_AS(emu.check(both), std::invalid_argument);
        Decisions tail_then_evict;  // set at one tick, evicted at a later one
        tail_then_evict.tail_set = {{0, 5}};
        emu.apply(tail_then_evict);
        Decisions later;
        later.host_evict = {{0, 5}};
        CHECK_THROWS_AS(emu.check(later), std::invalid_argument);
        CHECK(emu.free_slots(0) + emu.lingering_slots(0) == 3);
    }

    TEST_CASE("record: an emulated run's 2.1 trace replays in recorded mode with its Decisions, tiers, transients") {
        // strata on one layer of 8 experts, 3 Expert Cache slots, a Host class of 4 slots (floor 2); decode steps whose
        // picks walk the experts, two 33-row prompt chunks (no tick) and a lingering hit or two, so Promotions,
        // leases, waves, stream slots and Host Results all reach the recording.
        const UsageProfile profile = small_profile("record", 1, 8);
        Budgets budgets = small_budgets(1, 8, 4, 2);
        budgets.cards[0].cache_bytes = 3 * 4096;
        std::vector<Expert> chunk;
        for (std::size_t i = 0; i < 66; ++i) {
            chunk.push_back(static_cast<Expert>((i * 3) % 8));
        }
        std::vector<HandStep> steps;
        for (std::size_t i = 0; i < 40; ++i) {
            if (i % 13 == 5) {
                steps.push_back({.phase = Phase::prefill, .rows = 33, .picks = {chunk}, .tick = false});
            }
            const auto a = static_cast<Expert>((i * 5) % 8), b = static_cast<Expert>((i * 5 + 3) % 8);
            steps.push_back({.phase = Phase::decode, .rows = 1, .picks = {{a, b}}});
        }
        const sw::Trace trace = hand_trace("record", 1, 8, steps);
        Config c;
        c.policy = "strata";
        c.strata.heat_scale = 1.0;
        c.strata.margin = 1.0f;
        c.strata.bonus = 0.0f;
        for (const bool host : {true, false}) {
            CAPTURE(host);
            Budgets b = budgets;
            if (!host) {  // a 2.1 trace whose Host records come from a run with no Host side
                b.host = {};
            }
            const MemFile file("record");
            sw::Options o;
            o.record = file.path();
            const sw::Metrics emulated = sw::replay(trace, profile, b, c, o);
            REQUIRE(emulated.promotions > 0);
            const sw::Trace recorded_trace = sw::load_trace(file.path());
            CHECK(recorded_trace.header.minor == 1);
            const sw::Metrics m = sw::replay(recorded_trace, profile, b, c, {.model = sw::CacheModel::recorded});
            CHECK(m.diverged_tick == 0);
            CHECK(m.ticks == emulated.ticks);
            CHECK(m.ticks == 40);
            CHECK(m.promotions == emulated.promotions);
            CHECK(m.compared == m.picks);  // on_device recorded at every pick
            CHECK(m.mismatches == 0);
            CHECK(m.host == host);
            if (host) {
                CHECK(m.tier_compared == m.picks);
                CHECK(m.tier_mismatches == 0);
                CHECK(m.transients_compared == m.ticks);
                CHECK(m.transients_mismatches == 0);
                CHECK(m.tier_picks == emulated.tier_picks);
                CHECK(m.tier_picks[static_cast<std::size_t>(Tier::host)] > 0);
            } else {
                CHECK(m.transients_compared == 0);  // no Host side: the Expert Cache's Decisions only
            }
        }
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
