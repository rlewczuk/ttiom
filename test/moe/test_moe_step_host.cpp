// SPDX-License-Identifier: Apache-2.0

// MoeStep's host logic (002-ENGINE/MOE/STEP acceptance): fakes of its seams, a recording Policy, a real Usage Profile
// and a real routing trace.

#include <doctest/doctest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <initializer_list>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <variant>
#include <vector>

#include "fakes.hpp"
#include "moe/host_fill.hpp"
#include "moe/testing.hpp"
#include "ttiom/placement/trace.hpp"
#include "ttiom/engine/watchdog.hpp"
#include "ttiom/placement/strata_policy.hpp"

namespace ttiom::test::moe {
namespace {

using dense::Mode;
using placement::CardPlacement;
using placement::Phase;
using ::ttiom::HotPick;
using ::ttiom::InitialLoadReport;
using ::ttiom::MoeOptions;
namespace host = ::ttiom::host;
using namespace std::chrono_literals;

// One MoeStep over the fakes, prepared at 32 and kChunk rows unless prepare is false.
struct Rig {
    World world;
    placement::UsageProfile profile = load_profile();
    RecordingPolicy* policy = nullptr;
    std::unique_ptr<MoeStep> step;

    explicit Rig(
        std::vector<CardPlacement> placements = {uniform(4)},
        MoeOptions options = {},
        placement::TraceRecorder* trace = nullptr,
        bool prepare = true) {
        auto p = std::make_unique<RecordingPolicy>(world, std::move(placements));
        policy = p.get();
        step = ttiom::moe::testing::make(make_backend(world), std::move(p), profile, trace, std::move(options));
        if (prepare) {
            ttiom::moe::testing::prepare(*step, kDecodeRows, kChunk);
        }
    }
    Rig(const Rig&) = delete;
    Rig& operator=(const Rig&) = delete;
    Rig(Rig&&) = delete;
    Rig& operator=(Rig&&) = delete;
    ~Rig() = default;

    Driver driver() { return Driver{.step = *step, .world = &world}; }
};

std::size_t starts_with(const std::vector<std::string>& log, const std::string& prefix) {
    return static_cast<std::size_t>(
        std::count_if(log.begin(), log.end(), [&](const std::string& e) { return e.rfind(prefix, 0) == 0; }));
}

std::uint64_t sum_slots(const CardPlacement& p) {
    std::uint64_t n = 0;
    for (const std::uint16_t s : p.slots) {
        n += s;
    }
    return n;
}

// The cache's placement fits the original budget together with the scan outputs of its own largest layer.
bool fits(const Rig& rig) {
    const CardPlacement p = rig.world.cache_placement.value_or(CardPlacement{});
    const std::uint16_t largest = p.slots.empty() ? 0 : *std::max_element(p.slots.begin(), p.slots.end());
    return (kScanPerSlot * largest) + (sum_slots(p) * kSlotBytes) <= rig.world.cache_bytes;
}

}  // namespace
}  // namespace ttiom::test::moe

using namespace ttiom::test::moe;

TEST_CASE("MOE: policy choice") {
    placement::Config config;
    config.policy = "strata";
    CHECK(ttiom::moe::make_policy(config, {})->name() == "strata");
    CHECK(ttiom::moe::make_policy(config, {.reproducible = true})->name() == "static");
    CHECK(ttiom::moe::make_policy(config, {.forced = uniform(1)})->name() == "static");
    config.policy = "tiered";
    CHECK(ttiom::moe::make_policy(config, {})->name() == "tiered");
    CHECK(ttiom::moe::make_policy(config, {.reproducible = true})->name() == "static");
    CHECK(ttiom::moe::make_policy(config, {.forced = uniform(1)})->name() == "static");
    config.policy = "static";
    CHECK(ttiom::moe::make_policy(config, {})->name() == "static");
}

TEST_CASE("MOE: ticks, results, phases") {
    Rig rig;
    Driver d = rig.driver();
    // A prompt of 3 chunks, then 20 decode steps; then a score request of 3 windows. No reset(): each request's
    // first row at position 0 resets Session 0 and takes the next request number.
    d.run(Mode::Prefill, 0, 64);
    d.run(Mode::Prefill, 64, 64);
    d.run(Mode::Prefill, 128, 8);
    CHECK(rig.policy->ticks.empty());
    rig.step->end_prompt(0);
    for (int i = 0; i < 20; ++i) {
        d.run(Mode::Decode, 136 + i, 1);
    }
    d.run(Mode::Score, 0, 16);
    d.run(Mode::Score, 16, 16);
    d.run(Mode::Score, 32, 10);

    const auto& ticks = rig.policy->ticks;
    REQUIRE(ticks.size() == 24);
    CHECK(ticks[0].phase == Phase::prefill);
    CHECK(ticks[0].tokens == 136);
    CHECK(ticks[0].result_ids == std::vector<std::uint32_t>{1, 2, 3});
    for (int i = 0; i < 20; ++i) {
        CAPTURE(i);
        CHECK(ticks[1 + i].phase == Phase::decode);
        CHECK(ticks[1 + i].tokens == 1);
        CHECK(ticks[1 + i].result_ids == std::vector<std::uint32_t>{static_cast<std::uint32_t>(4 + i)});
    }
    const std::uint32_t window_rows[] = {16, 16, 10};
    for (int w = 0; w < 3; ++w) {
        CAPTURE(w);
        CHECK(ticks[21 + w].phase == Phase::score);
        CHECK(ticks[21 + w].tokens == window_rows[w]);
        CHECK(ticks[21 + w].result_ids == std::vector<std::uint32_t>{static_cast<std::uint32_t>(24 + w)});
    }
    // Each tick's decisions reach apply().
    REQUIRE(rig.world.applied.size() == 24);
    for (std::size_t i = 0; i < 24; ++i) {
        CHECK(rig.world.applied[i].promote.at(0).id == i + 1);
    }

    // observe(): 40 per step, phase, session, pos and tokens from the step.
    struct Want {
        Phase phase;
        std::uint32_t session;
        std::uint64_t pos;
        std::uint32_t tokens;
    };
    std::vector<Want> steps = {{Phase::prefill, 1, 0, 64}, {Phase::prefill, 1, 64, 64}, {Phase::prefill, 1, 128, 8}};
    for (std::uint64_t i = 0; i < 20; ++i) {
        steps.push_back({Phase::decode, 1, 136 + i, 1});
    }
    steps.push_back({Phase::score, 2, 0, 16});
    steps.push_back({Phase::score, 2, 16, 16});
    steps.push_back({Phase::score, 2, 32, 10});
    const auto& observed = rig.policy->observed;
    REQUIRE(observed.size() == 40 * steps.size());
    for (std::size_t i = 0; i < observed.size(); ++i) {
        const Want& w = steps[i / 40];
        CAPTURE(i);
        CHECK(observed[i].layer == i % 40);
        CHECK(observed[i].phase == w.phase);
        CHECK(observed[i].session == w.session);
        CHECK(observed[i].pos == w.pos);
        CHECK(observed[i].tokens == w.tokens);
    }

    // commit() only inside begin, once per step.
    CHECK(rig.world.count("commit") == steps.size());
    bool inside = false;
    for (const std::string& e : rig.world.log) {
        if (e == "begin>") {
            inside = true;
        } else if (e == "<begin") {
            inside = false;
        } else if (e == "commit") {
            CHECK(inside);
        }
    }
}

TEST_CASE("MOE: split") {
    Rig rig;
    rig.world.slot = [](int, int e) { return e % 3 == 0 ? e / 3 : -1; };
    Driver d = rig.driver();
    d.run(Mode::Prefill, 0, 40);
    d.run(Mode::Decode, 40, 1);

    std::uint64_t hot = 0;
    for (std::size_t s = 0; s < 2; ++s) {
        const int rows = s == 0 ? 40 : 1;
        const std::int64_t pos0 = s == 0 ? 0 : 40;
        for (int layer = 0; layer < kLayers; ++layer) {
            CAPTURE(s);
            CAPTURE(layer);
            std::vector<HotPick> want_hot;
            std::vector<host::ColdPick> want_cold;
            std::vector<std::uint8_t> want_on;
            for (int r = 0; r < rows; ++r) {
                for (int j = 0; j < kK; ++j) {
                    const int e = default_pick(layer, pos0 + r, j);
                    want_on.push_back(e % 3 == 0 ? 1 : 0);
                    if (e % 3 == 0) {
                        want_hot.push_back(
                            {.row = r,
                             .expert = static_cast<std::int16_t>(e),
                             .slot = static_cast<std::int16_t>(e / 3),
                             .weight = pick_weight(j)});
                    } else {
                        want_cold.push_back({.row = r, .expert = e, .weight = pick_weight(j)});
                    }
                }
            }
            hot += want_hot.size();
            const WritePicks& got_hot = rig.world.write_picks.at((s * kLayers) + layer);
            CHECK(got_hot.layer == layer);
            CHECK(got_hot.R == (rows <= 32 ? 32 : kChunk));
            REQUIRE(got_hot.picks.size() == want_hot.size());
            for (std::size_t i = 0; i < want_hot.size(); ++i) {
                CHECK(got_hot.picks[i].row == want_hot[i].row);
                CHECK(got_hot.picks[i].expert == want_hot[i].expert);
                CHECK(got_hot.picks[i].slot == want_hot[i].slot);
                CHECK(got_hot.picks[i].weight == want_hot[i].weight);
            }
            const ColdRun& got_cold = rig.world.cold_runs.at((s * kLayers) + layer);
            CHECK(got_cold.layer == layer);
            CHECK(got_cold.n_rows == rows);
            REQUIRE(got_cold.picks.size() == want_cold.size());
            for (std::size_t i = 0; i < want_cold.size(); ++i) {
                CHECK(got_cold.picks[i].row == want_cold[i].row);
                CHECK(got_cold.picks[i].expert == want_cold[i].expert);
                CHECK(got_cold.picks[i].weight == want_cold[i].weight);
            }
            CHECK(rig.policy->observed.at((s * kLayers) + layer).on_device == want_on);
        }
    }
    CHECK(rig.step->counters().routed_picks == (40 + 1) * kLayers * kK);
    CHECK(rig.step->counters().hot_picks == hot);
}

TEST_CASE("MOE: cold sum rows") {
    Rig rig;
    // Row position 1 picks experts 0..5 (all Hot), every other row 100.. (all Cold); position 50 and up all Hot.
    rig.world.slot = [](int, int e) { return e < kK ? e : -1; };
    Driver d = rig.driver();
    d.picks = [](int layer, std::int64_t pos, int j) {
        return (pos == 1 || pos >= 50) ? j : 100 + (j * 7) + (layer % 3);
    };
    const auto value = [](int layer) {
        std::vector<std::pair<int, float>> picks;
        picks.reserve(kK);
        for (int j = 0; j < kK; ++j) {
            picks.emplace_back(100 + (j * 7) + (layer % 3), pick_weight(j));
        }
        return cold_value(picks);
    };
    const auto row = [&](int R, int r) { return rig.world.staging.at(R).at(static_cast<std::size_t>(r) * kDim); };
    const auto writes_of_step = [&](std::size_t from) {
        return std::vector<ColdWrite>(
            rig.world.cold_writes.begin() + static_cast<std::ptrdiff_t>(from), rig.world.cold_writes.end());
    };

    SUBCASE("32 rows") {
        d.run(Mode::Score, 0, 3);  // rows 0, 2 Cold, row 1 Hot
        CHECK(row(32, 0) == value(39));
        CHECK(row(32, 1) == 0.0f);
        CHECK(row(32, 2) == value(39));
        CHECK(rig.world.cold_writes.size() == 40);
        for (const ColdWrite& w : rig.world.cold_writes) {
            CHECK(w.R == 32);
            CHECK(w.first_row == 0);
            CHECK(w.rows == 3);
            CHECK_FALSE(w.zero);
        }
        std::size_t from = rig.world.cold_writes.size();
        d.run(Mode::Decode, 3, 1);  // rows 1, 2 turn to padding
        auto w = writes_of_step(from);
        REQUIRE(w.size() == 41);
        CHECK((w[0].first_row == 0 && w[0].rows == 1 && !w[0].zero));
        CHECK((w[1].first_row == 1 && w[1].rows == 2 && w[1].zero));
        CHECK(row(32, 0) == value(39));
        CHECK(row(32, 1) == 0.0f);
        CHECK(row(32, 2) == 0.0f);

        from = rig.world.cold_writes.size();
        // No Cold pick, no Cold run: layer 0 zeroes the row layer 39 left; the staging, which every layer shares,
        // then holds zeros for layers 1-39 already.
        d.run(Mode::Decode, 50, 1);
        w = writes_of_step(from);
        REQUIRE(w.size() == 1);
        CHECK((w[0].first_row == 0 && w[0].rows == 1 && w[0].zero));
        CHECK(row(32, 0) == 0.0f);
        CHECK(rig.world.cold_runs.size() == 80);

        from = rig.world.cold_writes.size();
        d.run(Mode::Decode, 51, 1);  // zeros after zeros: the staging already holds them
        CHECK(rig.world.cold_writes.size() == from);
        d.run(Mode::Score, 0, 3);  // rows 0, 2 Cold again: written; then a step without Cold zeroes all 3 at once
        from = rig.world.cold_writes.size();
        d.run(Mode::Decode, 60, 1);
        w = writes_of_step(from);
        REQUIRE(w.size() == 1);
        CHECK((w[0].first_row == 0 && w[0].rows == 3 && w[0].zero));
        CHECK(row(32, 0) == 0.0f);
        CHECK(row(32, 2) == 0.0f);
    }
    SUBCASE("chunk rows") {
        d.run(Mode::Prefill, 0, 40);
        CHECK(row(kChunk, 0) == value(39));
        CHECK(row(kChunk, 1) == 0.0f);
        CHECK(row(kChunk, 39) == value(39));
        const std::size_t from = rig.world.cold_writes.size();
        d.run(Mode::Prefill, 0, 36);
        const auto w = writes_of_step(from);
        REQUIRE(w.size() == 41);
        CHECK((w[1].R == kChunk && w[1].first_row == 36 && w[1].rows == 4 && w[1].zero));
        CHECK(row(kChunk, 36) == 0.0f);
        CHECK(row(kChunk, 39) == 0.0f);
    }
    // Every layer step adds, whatever the picks.
    CHECK(starts_with(rig.world.log, "combine ") == rig.world.count("commit") * kLayers);
}

TEST_CASE("MOE: prepare order") {
    SUBCASE("the largest layer settles") {
        CardPlacement p1 = uniform(3), p2 = uniform(3), p3 = uniform(3);
        p1.slots[0] = 34;
        p2.slots[0] = 32;
        p2.slots[1] = 2;   // the second pass's slots differ from the first's below the largest
        p3.slots[0] = 33;  // a third pass would grow again; it is never asked for
        Rig rig({p1, p2, p3});
        const std::vector<std::string> want = {
            "make_hot",
            "make_cold",
            "make_device_work",
            "budgets",
            "initial 1000000",
            "initial " + std::to_string(1'000'000 - (34 * kScanPerSlot)),
            "allocate_scan",
            "make_cache",
            "make_reader",
            "make_host",
            "set_heat",
            "start_fill 0"};
        CHECK(rig.world.log == want);
        CHECK(rig.world.scan_slots == p2.slots);
        CHECK(rig.world.cache_placement.value_or(CardPlacement{}).slots == p2.slots);
        CHECK(fits(rig));
    }
    // 002-ENGINE/MOE/REPRO: a process's second open measured 33, 31, 32, 31, ... and never settled.
    SUBCASE("a 2-cycle settles on the smaller count") {
        std::vector<CardPlacement> ps;
        for (const std::uint16_t largest : {33, 31, 32, 31, 32}) {
            ps.push_back(uniform(3));
            ps.back().slots[0] = largest;
        }
        Rig rig(ps, {}, nullptr, false);
        // Tight: the first pass's scan outputs plus the 31-slot placement's slots fill the budget exactly.
        rig.world.cache_bytes = (33 * kScanPerSlot) + (sum_slots(ps[1]) * kSlotBytes);
        ttiom::moe::testing::prepare(*rig.step, kDecodeRows, kChunk);
        CHECK(starts_with(rig.world.log, "initial ") == 2);
        CHECK(rig.world.scan_slots == ps[1].slots);
        CHECK(rig.world.cache_placement.value_or(CardPlacement{}).slots == ps[1].slots);
        CHECK(fits(rig));
    }
    SUBCASE("a growing count throws after 8 passes") {
        std::vector<CardPlacement> ps;
        ps.reserve(9);
        for (int i = 0; i < 9; ++i) {
            ps.push_back(uniform(static_cast<std::uint16_t>(10 + i)));
        }
        Rig rig(ps, {}, nullptr, false);
        CHECK_THROWS_AS(ttiom::moe::testing::prepare(*rig.step, kDecodeRows, kChunk), std::runtime_error);
        CHECK(starts_with(rig.world.log, "initial ") == 8);
        CHECK(rig.world.count("make_cache") == 0);
    }
    SUBCASE("budget 0") {
        Rig rig({uniform(0)});
        CHECK(rig.world.scan_slots == std::vector<std::uint16_t>(40, 0));
        CHECK(fits(rig));
        rig.world.slot = [](int, int) { return -1; };
        Driver d = rig.driver();
        d.run(Mode::Decode, 0, 1);
        d.run(Mode::Prefill, 1, 40);
        CHECK(starts_with(rig.world.log, "write_picks") == 0);
        CHECK(starts_with(rig.world.log, "enqueue") == 0);
        CHECK(starts_with(rig.world.log, "zero_hot") == 0);
        CHECK(rig.world.count("combine 32") == 40);
        CHECK(rig.world.count("combine 64") == 40);
    }
    SUBCASE("a 0-slot layer zeroes the Hot sum while others have slots") {
        CardPlacement p = uniform(0);
        p.slots[0] = 2;
        Rig rig({p});
        Driver d = rig.driver();
        d.run(Mode::Decode, 0, 1);
        CHECK(rig.world.count("write_picks 0") == 1);
        CHECK(rig.world.count("enqueue 0") == 1);
        CHECK(starts_with(rig.world.log, "write_picks") == 1);
        CHECK(starts_with(rig.world.log, "enqueue") == 1);
        CHECK(rig.world.count("zero_hot 32") == 39);
    }
}

// LayerStack's open runs hot and combine of every layer, the chunk shape first, before any begin or route
// (002-ENGINE/MOE/DEVICE: DEVEXP's prefill tables held no layer's picks, so the open threw).
TEST_CASE("MOE: open's warm-up: hot and combine at both shapes before any begin or route") {
    CardPlacement p = uniform(0);
    p.slots[2] = 4;
    p.slots[3] = 4;
    Rig rig({p});
    Driver d = rig.driver();
    rig.world.log.clear();
    CHECK_NOTHROW(d.open_segments(kChunk));
    CHECK_NOTHROW(d.open_segments(kDecodeRows));
    CHECK(rig.world.count("enqueue 2") == 2);
    CHECK(rig.world.count("enqueue 3") == 2);
    // The chunk shape's prefill work ran once per Hot layer at open, on picks that add exactly 0.
    for (const int layer : {2, 3}) {
        CAPTURE(layer);
        const auto it = std::find_if(rig.world.write_picks.begin(), rig.world.write_picks.end(), [&](const auto& w) {
            return w.layer == layer;
        });
        REQUIRE(it != rig.world.write_picks.end());
        CHECK(it->R == kChunk);
        REQUIRE(it->picks.size() == 1);
        CHECK(it->picks[0].weight == 0.0f);
    }
    CHECK(rig.world.write_picks.size() == 2);
    // The next step's route writes the tables itself.
    d.run(Mode::Prefill, 0, 40);
    CHECK(rig.world.write_picks.size() == 2 + 2);
}

TEST_CASE("MOE: forced") {
    const CardPlacement forced = uniform(2);
    SUBCASE("never calls the Policy") {
        Rig rig({uniform(4)}, {.forced = forced});
        CHECK(rig.world.scan_slots == forced.slots);
        CHECK(rig.world.cache_placement.value_or(CardPlacement{}).slots == forced.slots);
        Driver d = rig.driver();
        d.run(Mode::Prefill, 0, 8);
        rig.step->end_prompt(0);
        d.run(Mode::Decode, 8, 1);
        d.run(Mode::Score, 0, 4);
        CHECK(starts_with(rig.world.log, "initial") == 0);
        CHECK(starts_with(rig.world.log, "observe") == 0);
        CHECK(rig.world.count("tick") == 0);
        CHECK(rig.world.count("apply") == 0);
    }
    SUBCASE("over the budget") {
        Rig rig({uniform(4)}, {.forced = forced}, nullptr, false);
        // scan 2,000 B, then 200 B per layer: layer 10 brings the running sum to 4,200 B.
        rig.world.cache_bytes = 2000 + (10 * 200) + 50;
        try {
            ttiom::moe::testing::prepare(*rig.step, kDecodeRows, kChunk);
            FAIL("no exception");
        } catch (const std::invalid_argument& e) {
            CHECK(std::string(e.what()).find("layer 10") != std::string::npos);
        }
        CHECK(rig.world.count("make_cache") == 0);
    }
    SUBCASE("39 layers") {
        Rig rig({uniform(4)}, {.forced = uniform(2, 39)}, nullptr, false);
        CHECK_THROWS_AS(ttiom::moe::testing::prepare(*rig.step, kDecodeRows, kChunk), std::invalid_argument);
    }
}

TEST_CASE("MOE: reproducible") {
    const auto load_calls = [](MoeOptions options, bool wait) {
        Rig rig({uniform(4)}, std::move(options));
        rig.world.log.clear();
        rig.step->load_initial_experts(wait, [](const InitialLoadReport&) {});
        return rig.world.log;
    };
    using Log = std::vector<std::string>;
    CHECK(
        load_calls({.reproducible = true}, false) ==
        Log{"start_initial_load", "wait_initial_load", "wait_fill", "freeze"});
    CHECK(
        load_calls({.forced = uniform(1)}, false) ==
        Log{"start_initial_load", "wait_initial_load", "wait_fill", "freeze"});
    CHECK(load_calls({}, false) == Log{"start_initial_load"});
    CHECK(load_calls({}, true) == Log{"start_initial_load", "wait_initial_load"});

    Rig unprepared({uniform(4)}, {}, nullptr, false);
    CHECK_THROWS_AS(unprepared.step->cache(), std::logic_error);
    Rig fakes;
    CHECK_THROWS_AS(fakes.step->cache(), std::logic_error);
}

TEST_CASE("MOE: write gate") {
    // Cold first: the Cold job starts in route(), before the L2 write and B_L's enqueue, with the gate closed; cold()
    // opens the gate, observes, waits, closes the gate, then writes L3. No device call while the gate is open.
    Rig rig({uniform(4)});
    rig.world.slot = [](int layer, int) { return layer % 2 == 0 ? 0 : -1; };  // even layers all Hot, odd all Cold
    rig.world.log.clear();
    Driver d = rig.driver();
    d.run(Mode::Decode, 0, 1);
    std::vector<std::string> want = {"begin>", "pause", "commit", "host_commit", "<begin"};
    for (int layer = 0; layer < kLayers; ++layer) {
        const std::string l = std::to_string(layer);
        if (layer % 2 == 1) {
            want.push_back("cold_start " + l);
        }
        want.push_back("write_picks " + l);
        want.push_back("enqueue " + l);
        if (layer % 2 == 1) {
            want.insert(want.end(), {"resume", "observe " + l, "cold_wait " + l, "pause", "end_waves 0"});
        } else {
            want.insert(want.end(), {"observe " + l, "end_waves 0"});
        }
        // An odd layer writes its Cold sum, an even one zeroes it again; layer 0 finds the staging still zero.
        if (layer > 0) {
            want.push_back("write_cold 32");
        }
        want.push_back("combine 32");
    }
    want.insert(want.end(), {"tick", "host_check", "apply", "host_apply", "resume"});
    CHECK(rig.world.log == want);
}

TEST_CASE("MOE: decode and score jobs ask for decode_spin_us, prefill jobs for the pool's spin") {
    MoeOptions options;
    options.decode_spin_us = 1234;
    Rig rig({uniform(4)}, options);
    rig.world.slot = [](int, int) { return -1; };
    Driver d = rig.driver();
    d.run(Mode::Prefill, 0, 4);
    d.run(Mode::Decode, 4, 1);
    d.run(Mode::Score, 5, 2);
    REQUIRE(rig.world.cold_runs.size() == 3 * kLayers);
    for (std::size_t i = 0; i < rig.world.cold_runs.size(); ++i) {
        CAPTURE(i);
        CHECK(rig.world.cold_runs[i].spin_us == (i < kLayers ? -1 : 1234));
    }
}

TEST_CASE("MOE: overlap off: cold waits for the device, then starts and waits for the Cold job") {
    Rig rig({uniform(4)}, {.overlap = false});
    rig.world.slot = [](int, int) { return -1; };
    rig.world.log.clear();
    Driver d = rig.driver();
    d.run(Mode::Decode, 0, 1);
    const std::vector<std::string>& log = rig.world.log;
    const auto at = [&](const std::string& e) { return std::find(log.begin(), log.end(), e) - log.begin(); };
    for (const int layer : {0, 7, 39}) {
        CAPTURE(layer);
        const std::string l = std::to_string(layer);
        CHECK(at("write_picks " + l) < at("enqueue " + l));
        CHECK(at("enqueue " + l) < at("cold_start " + l));
        CHECK(at("cold_start " + l) < at("cold_wait " + l));
    }
    CHECK(rig.world.count("wait_device") == kLayers);
    CHECK(at("wait_device") > at("enqueue 0"));
    CHECK(at("wait_device") < at("cold_start 0"));
}

TEST_CASE("MOE: a Cold job is never left running past an exception") {
    const auto all_cold = [](int, int) { return -1; };
    SUBCASE("the L2 write throws after the start: route waits, then rethrows") {
        Rig rig({uniform(4)});
        rig.world.slot = all_cold;
        rig.world.throw_write_picks_at = 3;
        rig.world.log.clear();
        Driver d = rig.driver();
        CHECK_THROWS_AS(d.run(Mode::Decode, 0, 1), std::runtime_error);
        REQUIRE(rig.world.log.size() >= 2);
        CHECK(rig.world.log[rig.world.log.size() - 2] == "cold_start 3");
        CHECK(rig.world.log.back() == "cold_wait 3");
    }
    SUBCASE("observe throws inside the write gate: cold waits and pauses the writes, then rethrows") {
        Rig rig({uniform(4)});
        rig.world.slot = all_cold;
        rig.world.throw_observe_at = 4;
        rig.world.log.clear();
        Driver d = rig.driver();
        CHECK_THROWS_AS(d.run(Mode::Decode, 0, 1), std::logic_error);
        REQUIRE(rig.world.log.size() >= 3);
        CHECK(rig.world.log[rig.world.log.size() - 3] == "resume");
        CHECK(rig.world.log[rig.world.log.size() - 2] == "cold_wait 4");
        CHECK(rig.world.log.back() == "pause");
    }
    SUBCASE("DENSE throws between route and cold: the next begin waits first") {
        Rig rig({uniform(4)});
        rig.world.slot = all_cold;
        Driver d = rig.driver();
        d.after_route = [](int layer) {
            if (layer == 5) {
                throw std::runtime_error("DENSE");
            }
        };
        CHECK_THROWS_AS(d.run(Mode::Decode, 0, 1), std::runtime_error);
        CHECK(rig.world.log.back() == "write_picks 5");  // the job of layer 5 still runs
        d.after_route = nullptr;
        rig.world.log.clear();
        d.run(Mode::Decode, 1, 1);
        REQUIRE(rig.world.log.size() >= 3);
        CHECK(rig.world.log.at(1) == "cold_wait 5");  // after "begin>", before the gate's pause
        CHECK(rig.world.log.at(2) == "pause");
    }
    SUBCASE("the destructor waits") {
        Rig rig({uniform(4)});
        rig.world.slot = all_cold;
        Driver d = rig.driver();
        d.after_route = [](int layer) {
            if (layer == 2) {
                throw std::runtime_error("DENSE");
            }
        };
        CHECK_THROWS_AS(d.run(Mode::Decode, 0, 1), std::runtime_error);
        rig.step.reset();
        CHECK(rig.world.log.back() == "cold_wait 2");
    }
}

TEST_CASE("MOE: route refuses a k or layer outside Backend::dims()") {
    Rig rig;
    const std::vector<std::int32_t> tokens{1};
    const ttiom::dense::Step s{
        .mode = Mode::Decode, .tokens = tokens, .start_pos = 0, .logits = ttiom::dense::Logits::None};
    const std::vector<std::int32_t> picks{0, 1, 2, 3, 4, 5, 6};
    const std::vector<float> weights(picks.size(), 0.1f);
    const std::vector<bfloat16> x(kDim, bfloat16(1.0f));
    const auto input = [&](int layer, int k) {
        return ttiom::dense::MoeInput{
            .step = s,
            .layer = layer,
            .rows = 1,
            .k = k,
            .picks = std::span(picks).first(static_cast<std::size_t>(k)),
            .weights = std::span(weights).first(static_cast<std::size_t>(k)),
            .x_host = [&x] { return std::span<const bfloat16>(x); }};
    };
    rig.step->begin(s);
    CHECK_THROWS_AS(rig.step->route(input(0, kK + 1)), std::invalid_argument);
    CHECK_THROWS_AS(rig.step->route(input(0, kK - 1)), std::invalid_argument);
    CHECK_THROWS_AS(rig.step->route(input(kLayers, kK)), std::invalid_argument);
    CHECK_THROWS_AS(rig.step->route(input(-1, kK)), std::invalid_argument);
}

TEST_CASE("MOE: usage counts") {
    Rig rig;
    std::vector<std::vector<std::uint64_t>> before;
    for (std::uint16_t l = 0; l < kLayers; ++l) {
        const auto c = rig.profile.counts(l);
        before.emplace_back(c.begin(), c.end());
    }
    Driver d = rig.driver();
    d.run(Mode::Prefill, 0, 4);
    d.run(Mode::Decode, 4, 1);
    d.run(Mode::Decode, 5, 1);
    for (int l = 0; l < kLayers; ++l) {
        CAPTURE(l);
        std::vector<std::uint64_t> want = before[l];
        for (int pos = 0; pos < 6; ++pos) {
            for (int j = 0; j < kK; ++j) {
                ++want.at(static_cast<std::size_t>(default_pick(l, pos, j)));
            }
        }
        const auto got = rig.profile.counts(static_cast<std::uint16_t>(l));
        CHECK(std::vector<std::uint64_t>(got.begin(), got.end()) == want);
        std::uint64_t gained = 0;
        for (std::size_t e = 0; e < got.size(); ++e) {
            gained += got[e] - before[l][e];
        }
        CHECK(gained == 36);
    }
}

TEST_CASE("MOE: trace and timings") {
    const std::filesystem::path path = scratch_dir() / "trace.bin";
    placement::Config config;
    config.trace = path;
    const auto step_records = [&] {
        std::vector<placement::StepRecord> out;
        placement::TraceReader reader(path);
        while (auto r = reader.next()) {
            if (auto* s = std::get_if<placement::StepRecord>(&*r)) {
                out.push_back(std::move(*s));
            }
        }
        return out;
    };
    const auto mixed = [](int, int e) { return e % 2 == 0 ? 0 : -1; };

    SUBCASE("overlap off") {
        auto trace = placement::open_trace(config, {40, 384, 6});
        REQUIRE(trace);
        Rig rig({uniform(4)}, {.overlap = false}, trace.get());
        rig.world.slot = mixed;
        rig.world.wait_device_ms = 5;
        rig.world.cold_run_ms = 5;
        Driver d = rig.driver();
        d.after_route = [&](int layer) {
            trace->flush();
            CHECK(step_records().size() == static_cast<std::size_t>(layer));  // layer L-1's record, at route(L)
        };
        d.after_cold = [&](int layer) {
            trace->flush();
            CHECK(step_records().size() == static_cast<std::size_t>(layer));  // not yet layer L's
        };
        d.run(Mode::Decode, 7, 1);
        trace->flush();
        const auto records = step_records();
        REQUIRE(records.size() == 40);
        const auto last = rig.step->last_step();
        REQUIRE(last.size() == 40);
        for (int l = 0; l < kLayers; ++l) {
            CAPTURE(l);
            const placement::StepRecord& r = records[l];
            CHECK(r.layer == l);
            CHECK(r.pos == 7);
            CHECK(r.tokens == 1);
            CHECK(r.phase == Phase::decode);
            std::vector<placement::Expert> experts;
            std::vector<std::uint8_t> on;
            for (int j = 0; j < kK; ++j) {
                const int e = default_pick(l, 7, j);
                experts.push_back(static_cast<placement::Expert>(e));
                on.push_back(e % 2 == 0 ? 1 : 0);
            }
            CHECK(r.experts == experts);
            CHECK(r.on_device == on);
            CHECK(r.timing.device_ms >= 5.0f);
            CHECK(r.timing.cpu_ms >= 5.0f);
            CHECK(r.timing.layer_ms >= r.timing.device_ms + r.timing.cpu_ms);
            CHECK(last[l].cpu_ms == r.timing.cpu_ms);
            CHECK(last[l].device_ms == r.timing.device_ms);
            CHECK(last[l].layer_ms == r.timing.layer_ms);
        }
    }
    SUBCASE("overlap on") {
        Rig rig({uniform(4)});
        rig.world.slot = mixed;
        rig.world.wait_device_ms = 5;
        Driver d = rig.driver();
        d.run(Mode::Decode, 0, 1);
        CHECK(rig.world.count("wait_device") == 0);
        const auto last = rig.step->last_step();
        REQUIRE(last.size() == 40);
        for (const placement::LayerTiming& t : last) {
            CHECK(t.device_ms == 0.0f);
            CHECK(t.layer_ms >= t.cpu_ms);
        }
    }
}

TEST_CASE("MOE: trace of a layer-skip chunk: records of the routed layers only, then a full step's 40") {
    const std::filesystem::path path = scratch_dir() / "trace-skip.bin";
    placement::Config config;
    config.trace = path;
    auto trace = placement::open_trace(config, {40, 384, 6});
    REQUIRE(trace);
    Rig rig({uniform(4)}, {}, trace.get());
    Driver d = rig.driver();
    d.layers = 20;
    d.run(Mode::Prefill, 0, kChunk);
    d.layers = kLayers;
    d.run(Mode::Prefill, kChunk, kChunk);
    trace->flush();
    std::vector<placement::StepRecord> records;
    placement::TraceReader reader(path);
    while (auto r = reader.next()) {
        if (auto* s = std::get_if<placement::StepRecord>(&*r)) {
            records.push_back(std::move(*s));
        }
    }
    REQUIRE(records.size() == 20 + 40);
    for (std::size_t i = 0; i < records.size(); ++i) {
        CAPTURE(i);
        const bool first = i < 20;
        CHECK(records[i].layer == (first ? i : i - 20));
        CHECK(records[i].pos == (first ? 0 : kChunk));
        CHECK(records[i].tokens == kChunk);
    }
}

namespace {
// A clock that moves 1 µs at every read: each scope charges a positive time.
ttiom::perf::Breakdown::Clock::time_point ticking_time{};
ttiom::perf::Breakdown::Clock::time_point ticking_now() {
    ticking_time += std::chrono::microseconds(1);
    return ticking_time;
}
}  // namespace

TEST_CASE("MOE: breakdown: the host phases charge cold, promotion, routing, sync, device_b; writes per layer") {
    using ttiom::perf::Part;
    ttiom::perf::Breakdown bd(
        ttiom::perf::Breakdown::Options{.timed = true, .sync_segments = false, .now = &ticking_now});
    MoeOptions options;
    options.overlap = false;  // cold waits for the device: device_b
    options.breakdown = &bd;
    Rig rig({uniform(4)}, options);
    rig.world.slot = [](int, int e) { return e % 2 == 0 ? (e / 2) % 4 : -1; };
    Driver d = rig.driver();
    d.run(Mode::Decode, 0, 1);
    const ttiom::perf::Totals before = bd.totals();
    const std::size_t cold_writes = rig.world.cold_writes.size();
    const std::size_t cold_runs = rig.world.cold_runs.size();
    d.run(Mode::Decode, 1, 1);
    const ttiom::perf::Totals t = bd.totals() - before;
    REQUIRE(rig.world.cold_runs.size() > cold_runs);
    for (const Part p : {Part::cold, Part::promotion, Part::routing, Part::sync, Part::device_b}) {
        CAPTURE(static_cast<int>(p));
        CHECK(t[p] > 0);
    }
    for (const Part p : {Part::device_a, Part::device_h, Part::dispatch, Part::engram, Part::sampling}) {
        CAPTURE(static_cast<int>(p));
        CHECK(t[p] == 0);
    }
    // L2: the Hot pick tables of each layer with slots; L3: the Cold staging's regions.
    CHECK(t.writes == (std::size_t{kLayers} * kPickWrites) + (rig.world.cold_writes.size() - cold_writes));
    CHECK(t.readbacks == 0);
    CHECK(t.steps == 0);  // LayerStack's count
}

TEST_CASE("MOE: layer events: MOE's events once per layer of a Cold run, in the call order") {
    using ttiom::perf::Event;
    ttiom::perf::Breakdown bd(ttiom::perf::Breakdown::Options{.layer_events = true, .now = &ticking_now});
    MoeOptions options;
    options.breakdown = &bd;
    Rig rig({uniform(4)}, options);
    rig.world.slot = [](int, int e) { return e % 2 == 0 ? 0 : -1; };
    rig.world.now = &ticking_now;
    Driver d = rig.driver();
    bd.step();
    d.run(Mode::Decode, 0, 1);
    const auto records = bd.take_segments();
    REQUIRE(records.size() == 1);
    REQUIRE(rig.world.cold_runs.size() == kLayers);
    // Cold first: the job starts before the L2 write; the pool's reads fall between its start and the wait's end.
    const std::vector<Event> step_thread{
        Event::split,
        Event::pool_start,
        Event::l2_written,
        Event::wait_entered,
        Event::wait_returned,
        Event::l3_written};
    const std::vector<Event> pool{Event::pool_start, Event::pool_first_task, Event::pool_done, Event::wait_returned};
    for (int l = 0; l < kLayers; ++l) {
        CAPTURE(l);
        const auto& e = records[0].events[static_cast<std::size_t>(l)];
        const auto at = [&](Event ev) { return e[static_cast<std::size_t>(ev)]; };
        for (const auto* order : {&step_thread, &pool}) {
            for (std::size_t i = 0; i < order->size(); ++i) {
                CAPTURE(i);
                REQUIRE_FALSE(std::isnan(at((*order)[i])));
                if (i > 0) {
                    CHECK(at((*order)[i - 1]) < at((*order)[i]));
                }
            }
        }
        // LayerStack's events.
        for (const Event ev : {Event::picks, Event::b_enqueued, Event::a_next_enqueued}) {
            CHECK(std::isnan(at(ev)));
        }
    }
}

namespace {

// The rows of `rows` copied into the vectors a LayerStep's per-row spans view: request numbers (by Session, from
// `numbers`), positions and phases.
struct WantRows {
    std::vector<std::uint32_t> sessions;
    std::vector<std::uint64_t> positions;
    std::vector<Phase> phases;
};
WantRows want_rows(const std::vector<Row>& rows, const std::map<int, std::uint32_t>& numbers) {
    WantRows w;
    for (const Row& r : rows) {
        w.sessions.push_back(numbers.at(r.session));
        w.positions.push_back(static_cast<std::uint64_t>(r.pos));
        w.phases.push_back(
            r.mode == Mode::Prefill ? Phase::prefill : (r.mode == Mode::Decode ? Phase::decode : Phase::score));
    }
    return w;
}

std::vector<Row> rows_of(int session, std::int64_t pos, int n, Mode mode) {
    std::vector<Row> out;
    out.reserve(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        out.push_back({.session = session, .pos = pos + i, .mode = mode});
    }
    return out;
}

std::vector<Row> concat(std::initializer_list<std::vector<Row>> parts) {
    std::vector<Row> out;
    for (const std::vector<Row>& p : parts) {
        out.insert(out.end(), p.begin(), p.end());
    }
    return out;
}

}  // namespace

TEST_CASE("MOE: one session leaves LayerStep uniform and every Cold pick in group 0") {
    Rig rig;
    Driver d = rig.driver();
    rig.step->reset(0);
    d.run(Mode::Prefill, 0, 64);
    d.run(Mode::Prefill, 64, 64);
    d.run(Mode::Prefill, 128, 8);
    rig.step->end_prompt(0);
    for (int i = 0; i < 20; ++i) {
        d.run(Mode::Decode, 136 + i, 1);
    }
    rig.step->reset(0);
    d.run(Mode::Score, 0, 16);
    d.run(Mode::Score, 16, 16);
    d.run(Mode::Score, 32, 10);
    // Step's per-row fields of one Session at consecutive positions are uniform too.
    d.run_rows(rows_of(0, 42, 16, Mode::Score));

    REQUIRE(rig.policy->observed.size() == 40 * 27);
    for (const ObservedStep& o : rig.policy->observed) {
        CAPTURE(o.layer);
        CHECK(o.sessions.empty());
        CHECK(o.positions.empty());
        CHECK(o.phases.empty());
    }
    CHECK(rig.policy->observed.back().session == 2);
    REQUIRE(rig.world.cold_runs.size() == 40 * 27);
    for (const ColdRun& run : rig.world.cold_runs) {
        for (const host::ColdPick& p : run.picks) {
            REQUIRE(p.group == 0);
        }
    }
}

TEST_CASE("MOE: sessions from the step's rows") {
    Rig rig;
    Driver d = rig.driver();
    // Session 0: a score window at 100..115; Session 1: a short prompt from 0, reset first; Session 2: a decode row.
    const std::vector<Row> rows =
        concat({rows_of(0, 100, 16, Mode::Score), rows_of(1, 0, 15, Mode::Prefill), rows_of(2, 50, 1, Mode::Decode)});
    REQUIRE(rows.size() == 32);
    rig.step->reset(1);
    d.run_rows(rows);

    const WantRows want = want_rows(rows, {{0, 1}, {1, 2}, {2, 3}});
    const auto& observed = rig.policy->observed;
    REQUIRE(observed.size() == 40);
    for (std::size_t l = 0; l < observed.size(); ++l) {
        CAPTURE(l);
        const ObservedStep& o = observed[l];
        CHECK(o.layer == l);
        CHECK(o.tokens == 32);
        CHECK(o.session == 1);  // row 0's
        CHECK(o.phase == Phase::score);
        CHECK(o.pos == 100);
        CHECK(o.sessions == want.sessions);
        CHECK(o.positions == want.positions);
        CHECK(o.phases == want.phases);
    }
    REQUIRE(rig.world.cold_runs.size() == 40);
    std::size_t picks = 0;
    for (const ColdRun& run : rig.world.cold_runs) {
        for (const host::ColdPick& p : run.picks) {
            REQUIRE(p.group == rows.at(static_cast<std::size_t>(p.row)).session);
            ++picks;
        }
    }
    CHECK(picks == 40 * 32 * kK);  // every pick is Cold on the fakes

    // A Session index outside 0..31 throws before any state changes.
    const std::vector<std::int32_t> tokens(2, 1);
    const std::vector<std::int32_t> sessions{0, 32};
    const std::vector<std::int64_t> positions{116, 0};
    const std::vector<Mode> modes{Mode::Score, Mode::Prefill};
    const ttiom::dense::Step bad{
        .mode = Mode::Score,
        .tokens = tokens,
        .start_pos = 116,
        .logits = ttiom::dense::Logits::None,
        .sessions = sessions,
        .positions = positions,
        .modes = modes};
    const std::size_t commits = rig.world.count("commit");
    CHECK_THROWS_AS(rig.step->begin(bad), std::out_of_range);
    CHECK(rig.world.count("commit") == commits);
    CHECK_THROWS_AS(rig.step->reset(32), std::out_of_range);
    CHECK_THROWS_AS(rig.step->end_prompt(32), std::out_of_range);
    CHECK_THROWS_AS(rig.step->counters(32), std::out_of_range);
    CHECK_THROWS_AS(rig.step->reset(-1), std::out_of_range);
    const std::vector<Mode> short_modes{Mode::Score};
    const ttiom::dense::Step uneven{
        .mode = Mode::Score,
        .tokens = tokens,
        .start_pos = 116,
        .logits = ttiom::dense::Logits::None,
        .sessions = sessions,
        .positions = positions,
        .modes = short_modes};
    CHECK_THROWS_AS(rig.step->begin(uneven), std::invalid_argument);
    // The next step's rows still take the numbers they had.
    d.run_rows(rows_of(0, 116, 1, Mode::Decode));
    CHECK(observed.back().session == 1);
}

TEST_CASE("MOE: a Session's row at position 0 resets it without reset()") {
    Rig rig;
    Driver d = rig.driver();
    d.run_rows(rows_of(0, 0, 10, Mode::Prefill));
    CHECK(rig.policy->observed.back().session == 1);
    // Without end_prompt(0) or reset(0): a new request at position 0.
    d.run_rows(rows_of(0, 0, 4, Mode::Prefill));
    CHECK(rig.policy->observed.back().session == 2);
    CHECK(rig.step->counters(0).routed_picks == std::uint64_t{4} * kLayers * kK);
    const std::size_t before = rig.policy->ticks.size();
    rig.step->end_prompt(0);
    REQUIRE(rig.policy->ticks.size() == before + 1);
    CHECK(rig.policy->ticks.back().phase == Phase::prefill);
    CHECK(rig.policy->ticks.back().tokens == 4);  // the first request's 10 prompt rows were dropped
}

TEST_CASE("MOE: reset() gives the next row the next request number at any position") {
    Rig rig;
    Driver d = rig.driver();
    d.run_rows(rows_of(0, 0, 8, Mode::Prefill));
    d.run_rows(rows_of(0, 8, 1, Mode::Decode));
    CHECK(rig.policy->observed.back().session == 1);
    rig.step->reset(0);
    d.run_rows(rows_of(0, 30, 1, Mode::Decode));
    CHECK(rig.policy->observed.back().session == 2);
    d.run_rows(rows_of(0, 31, 1, Mode::Decode));
    CHECK(rig.policy->observed.back().session == 2);
}

TEST_CASE("MOE: one tick per step with decode or score rows, one prefill tick per session's prompt") {
    const std::filesystem::path path = scratch_dir() / "sessions-trace.bin";
    placement::Config config;
    config.trace = path;
    auto trace = placement::open_trace(config, {40, 384, 6});
    REQUIRE(trace);
    Rig rig({uniform(4)}, {}, trace.get());
    Driver d = rig.driver();
    // Request numbers by first appearance in row order: Sessions 3, 4, 0, 1, 2 take 1..5, then 5 takes 6, 6 and 7
    // take 7 and 8.
    const std::vector<Row> a = concat(
        {rows_of(3, 0, 20, Mode::Prefill),
         rows_of(4, 0, 7, Mode::Prefill),
         rows_of(0, 10, 1, Mode::Decode),
         rows_of(1, 20, 1, Mode::Decode),
         rows_of(2, 30, 1, Mode::Decode)});
    d.run_rows(a);
    const std::size_t after_a = rig.policy->ticks.size();
    d.run_rows(rows_of(3, 20, 20, Mode::Prefill));  // prompt rows only: no tick
    CHECK(rig.policy->ticks.size() == after_a);
    rig.step->end_prompt(4);
    rig.step->end_prompt(3);
    d.run_rows(concat({rows_of(5, 0, 5, Mode::Prefill), rows_of(0, 11, 1, Mode::Decode)}));
    rig.step->reset(5);  // drops Session 5's 5 prompt rows, without a tick
    const std::size_t before_reset_tick = rig.policy->ticks.size();
    rig.step->end_prompt(5);
    REQUIRE(rig.policy->ticks.size() == before_reset_tick + 1);
    d.run_rows(concat({rows_of(6, 0, 4, Mode::Score), rows_of(7, 0, 3, Mode::Prefill)}));
    trace->flush();

    struct Want {
        Phase phase;
        std::uint32_t tokens, session;
    };
    const std::vector<Want> want{
        {Phase::decode, 3, 3},    // step a: Sessions 0, 1, 2's decode rows; Session 0's number
        {Phase::prefill, 7, 2},   // end_prompt(4)
        {Phase::prefill, 40, 1},  // end_prompt(3): its rows of two steps
        {Phase::decode, 1, 3},
        {Phase::prefill, 0, 6},  // end_prompt(5) after reset(5)
        {Phase::score, 4, 7}};
    REQUIRE(rig.policy->ticks.size() == want.size());
    placement::TraceReader reader(path);
    std::vector<placement::TickRecord> ticks;
    std::vector<placement::StepRecord> steps;
    while (auto r = reader.next()) {
        if (auto* t = std::get_if<placement::TickRecord>(&*r)) {
            ticks.push_back(std::move(*t));
        } else {
            steps.push_back(std::move(std::get<placement::StepRecord>(*r)));
        }
    }
    REQUIRE(ticks.size() == want.size());
    for (std::size_t i = 0; i < want.size(); ++i) {
        CAPTURE(i);
        CHECK(rig.policy->ticks[i].phase == want[i].phase);
        CHECK(rig.policy->ticks[i].tokens == want[i].tokens);
        CHECK(ticks[i].phase == want[i].phase);
        CHECK(ticks[i].tokens == want[i].tokens);
        CHECK(ticks[i].session == want[i].session);
    }
    // The trace's step records of step a carry its rows; step b's (one Session's prompt rows) none.
    REQUIRE(steps.size() == 40 * 4);
    const WantRows rows_a = want_rows(a, {{3, 1}, {4, 2}, {0, 3}, {1, 4}, {2, 5}});
    for (std::size_t l = 0; l < 40; ++l) {
        CAPTURE(l);
        CHECK(steps[l].flags == 15);  // on_device, timings, per-row arrays, tiers
        CHECK(steps[l].session == 1);
        CHECK(steps[l].phase == Phase::prefill);
        CHECK(steps[l].sessions == rows_a.sessions);
        CHECK(steps[l].positions == rows_a.positions);
        CHECK(steps[l].phases == rows_a.phases);
        CHECK(steps[40 + l].flags == 11);  // no per-row arrays
        CHECK(steps[40 + l].sessions.empty());
        CHECK(steps[40 + l].pos == 20);
    }
}

TEST_CASE("MOE: per-session counters") {
    Rig rig;
    const auto hot = [](int, int e) { return e % 3 == 0 ? e / 3 : -1; };
    rig.world.slot = hot;
    Driver d = rig.driver();
    const std::vector<std::vector<Row>> steps{
        concat({rows_of(0, 0, 10, Mode::Prefill), rows_of(1, 5, 1, Mode::Decode), rows_of(2, 0, 16, Mode::Score)}),
        concat({rows_of(0, 10, 3, Mode::Prefill), rows_of(1, 6, 1, Mode::Decode)}),
        concat({rows_of(2, 16, 4, Mode::Score), rows_of(1, 7, 1, Mode::Decode), rows_of(0, 13, 2, Mode::Prefill)})};
    const ttiom::MoeCounters total0 = rig.step->counters();
    for (const std::vector<Row>& s : steps) {
        d.run_rows(s);
    }
    // Expected values from the picks and the fake cache's slot rule, not from MoeStep.
    std::map<int, ttiom::MoeCounters> want;
    for (const std::vector<Row>& s : steps) {
        for (const Row& r : s) {
            for (int l = 0; l < kLayers; ++l) {
                for (int j = 0; j < kK; ++j) {
                    ++want[r.session].routed_picks;
                    want[r.session].hot_picks += hot(l, default_pick(l, r.pos, j)) >= 0 ? 1 : 0;
                }
            }
        }
    }
    ttiom::MoeCounters sum;
    for (int s = 0; s < 3; ++s) {
        CAPTURE(s);
        const ttiom::MoeCounters c = rig.step->counters(s);
        CHECK(c.routed_picks == want[s].routed_picks);
        CHECK(c.hot_picks == want[s].hot_picks);
        CHECK(c.hot_picks > 0);
        sum.routed_picks += c.routed_picks;
        sum.hot_picks += c.hot_picks;
    }
    CHECK(want[0].routed_picks == 15 * 40 * 6);
    const ttiom::MoeCounters total = rig.step->counters();
    CHECK(total.routed_picks - total0.routed_picks == sum.routed_picks);
    CHECK(total.hot_picks - total0.hot_picks == sum.hot_picks);

    rig.step->reset(1);
    CHECK(rig.step->counters(1).routed_picks == 0);
    CHECK(rig.step->counters(1).hot_picks == 0);
    CHECK(rig.step->counters(0).routed_picks == want[0].routed_picks);
    CHECK(rig.step->counters(2).hot_picks == want[2].hot_picks);
    CHECK(rig.step->counters().routed_picks == total.routed_picks);
    CHECK(rig.step->counters().hot_picks == total.hot_picks);
}

TEST_CASE("MOE: ticks of a frozen Policy promote nothing") {
    // docs/architecture.md § 8.2.7 row 8: Reproducible Mode's StaticPolicy, over steps of several Sessions.
    World world;
    world.commit_results = false;  // no load Results: the fake cache's ids are not the Placement's
    placement::UsageProfile profile = load_profile();
    placement::Config config;
    const MoeOptions options{.reproducible = true};
    auto step = ttiom::moe::testing::make(
        make_backend(world), ttiom::moe::make_policy(config, options), profile, nullptr, options);
    ttiom::moe::testing::prepare(*step, kDecodeRows, kChunk);
    step->load_initial_experts(false);
    Driver d{.step = *step, .world = &world};
    d.run_rows(
        concat({rows_of(0, 0, 20, Mode::Prefill), rows_of(1, 3, 1, Mode::Decode), rows_of(2, 0, 8, Mode::Score)}));
    d.run_rows(concat({rows_of(0, 20, 4, Mode::Prefill), rows_of(1, 4, 1, Mode::Decode)}));
    step->end_prompt(0);
    d.run_rows(concat({rows_of(2, 8, 8, Mode::Score), rows_of(1, 5, 1, Mode::Decode)}));
    step->end_prompt(2);
    REQUIRE(world.applied.size() == 5);
    for (const placement::Decisions& a : world.applied) {
        CHECK(a.promote.empty());
        CHECK(a.evict.empty());
        CHECK(a.prefetch.empty());
        CHECK(a.cancel.empty());
    }
}

namespace {

// Records what reaches it; wait returns fixed times.
class RecordingKernel final : public ::ttiom::host::HostKernel {
public:
    struct Calls {
        int starts = 0, waits = 0;
        int layer = -1, n_rows = -1, spin_us = 0;
        const float* x = nullptr;
        float* y = nullptr;
        const ::ttiom::host::ColdPick* picks = nullptr;
        std::size_t n_picks = 0, n_waves = 99;
        const ::ttiom::host::WaveRead* waves = nullptr;
        void (*submit)(void*, const ::ttiom::host::WaveRead&) = nullptr;
        void* ctx = nullptr;
    };
    RecordingKernel(Calls& calls, ::ttiom::host::JobTimes times) : calls_(calls), times_(times) {}
    void start(
        int layer,
        std::span<const float> x,
        int n_rows,
        std::span<const ::ttiom::host::ColdPick> picks,
        std::span<float> y,
        int spin_us,
        const ::ttiom::host::WaveReads& waves) override {
        ++calls_.starts;
        calls_.layer = layer;
        calls_.x = x.data();
        calls_.n_rows = n_rows;
        calls_.picks = picks.data();
        calls_.n_picks = picks.size();
        calls_.y = y.data();
        calls_.spin_us = spin_us;
        calls_.n_waves = waves.reads.size();
        calls_.waves = waves.reads.data();
        calls_.submit = waves.submit;
        calls_.ctx = waves.ctx;
    }
    ::ttiom::host::JobTimes wait() override {
        ++calls_.waits;
        return times_;
    }

private:
    Calls& calls_;
    ::ttiom::host::JobTimes times_;
};

}  // namespace

TEST_CASE("MOE: cold seam over a HostKernel forwards start with its wave reads, and wait with its times") {
    using clock = std::chrono::steady_clock;
    const auto t0 = clock::now();
    const ::ttiom::host::JobTimes times{
        t0, t0 + std::chrono::microseconds(1), t0 + std::chrono::microseconds(3), t0 + std::chrono::microseconds(2)};
    RecordingKernel::Calls calls;
    const auto seam = ::ttiom::moe::make_cold_seam(std::make_unique<RecordingKernel>(calls, times));
    std::vector<float> x(std::size_t{2} * 5120), y(std::size_t{2} * 5120);
    const std::vector<::ttiom::host::ColdPick> picks = {{0, 4, 0.5F}, {1, 7, 0.25F}};
    std::atomic<bool> mark{true};
    const std::vector<::ttiom::host::WaveRead> reads = {{.after = 4, .expert = 9, .mark = &mark, .token = 77}};
    int context = 0;  // not `ctx`: cppcheck takes `.ctx = &ctx` for an int assigned an address
    const ::ttiom::host::WaveReads waves{
        .reads = reads, .submit = [](void*, const ::ttiom::host::WaveRead&) {}, .ctx = &context};
    seam->start(3, x, 2, picks, y, 150, waves);
    CHECK(calls.starts == 1);
    CHECK(calls.layer == 3);
    CHECK(calls.x == x.data());
    CHECK(calls.n_rows == 2);
    CHECK(calls.picks == picks.data());
    CHECK(calls.n_picks == 2);
    CHECK(calls.y == y.data());
    CHECK(calls.spin_us == 150);
    CHECK(calls.waves == reads.data());
    CHECK(calls.n_waves == 1);
    CHECK(calls.submit == waves.submit);
    CHECK(calls.ctx == &context);
    const ::ttiom::host::JobTimes got = seam->wait();
    CHECK(calls.waits == 1);
    CHECK(got.start == times.start);
    CHECK(got.first_task == times.first_task);
    CHECK(got.done == times.done);
    CHECK(got.resident_done == times.resident_done);
}

namespace {

constexpr std::uint32_t kRecords = std::uint32_t{kLayers} * 384;

std::vector<std::uint32_t> fill_records(const std::vector<placement::Prefetch>& fill) {
    std::vector<std::uint32_t> out;
    out.reserve(fill.size());
    for (const placement::Prefetch& p : fill) {
        out.push_back((std::uint32_t{p.layer} * 384) + static_cast<std::uint32_t>(p.expert));
    }
    return out;
}

// Loads of records first, first + 1, … with ids from kFirstPrefetchId, in that (rank) order.
std::vector<placement::Prefetch> ranked_loads(std::uint32_t first, std::uint32_t n) {
    std::vector<placement::Prefetch> out;
    for (std::uint32_t i = 0; i < n; ++i) {
        const std::uint32_t r = first + i;
        out.push_back(
            {placement::kFirstPrefetchId + i,
             static_cast<std::uint16_t>(r / 384),
             static_cast<placement::Expert>(r % 384)});
    }
    return out;
}

}  // namespace

TEST_CASE("MOE: the forced fill takes each class's slots less its floor, in rank order (placement::host_loads)") {
    // Class 0: even records, 5 slots, floor 2; class 1: odd records, 4 slots, floor 1; class 2: none fit (floor =
    // slots).
    const auto b = hand_budget({{5, 2}, {4, 1}, {3, 3}}, [](std::uint32_t i) {
        return static_cast<std::uint8_t>(i % 2 == 0 ? 0 : (i % 3 == 0 ? 2 : 1));
    });
    // Heat rising with the index, so the records taken are the hottest, not the lowest.
    std::vector<float> heat(kRecords);
    for (std::uint32_t i = 0; i < kRecords; ++i) {
        heat[i] = static_cast<float>(i);
    }
    const auto fill = placement::host_loads(b, heat, {}, 384);
    // 15357 (odd, divisible by 3) is class 2's, which takes none.
    CHECK(fill_records(fill) == std::vector<std::uint32_t>{15359, 15358, 15356, 15355, 15354, 15353});
    for (std::size_t i = 0; i < fill.size(); ++i) {
        CHECK(fill[i].id == placement::kFirstPrefetchId + i);
    }
}

TEST_CASE("MOE: fill_order sorts each band of 256 by file offset, bands in rank order, ids kept") {
    const std::vector<placement::Prefetch> loads = ranked_loads(0, 300);
    std::vector<std::uint64_t> offsets(kRecords);
    for (std::uint32_t i = 0; i < kRecords; ++i) {
        offsets[i] = std::uint64_t{kRecords - i} * 8192;  // file order is the reverse of the rank
    }
    offsets[10] = offsets[11];  // a tie keeps rank order
    const std::vector<placement::Prefetch> fill = ttiom::moe::fill_order(loads, offsets, 384);
    const std::vector<std::uint32_t> got = fill_records(fill);
    REQUIRE(got.size() == 300);
    // Band 1: ranks 0..255 in file order (255 first); band 2: ranks 256..299 (299 first), after all of band 1.
    CHECK(got[0] == 255);
    CHECK(got[243] == 12);
    CHECK(got[244] == 10);  // 10 and 11 tie: rank order
    CHECK(got[245] == 11);
    CHECK(got[246] == 9);
    CHECK(got[255] == 0);
    CHECK(got[256] == 299);
    CHECK(got[299] == 256);
    for (const placement::Prefetch& p : fill) {  // each keeps the Policy's id
        CHECK(
            p.id ==
            placement::kFirstPrefetchId + (std::uint32_t{p.layer} * 384) + static_cast<std::uint32_t>(p.expert));
    }
}

TEST_CASE("MOE: fill_order of no loads is empty, and a load past the records throws") {
    const std::vector<std::uint64_t> offsets(kRecords);
    CHECK(ttiom::moe::fill_order({}, offsets, 384).empty());
    const std::vector<placement::Prefetch> past{{placement::kFirstPrefetchId, 40, 0}};
    CHECK_THROWS_AS(ttiom::moe::fill_order(past, offsets, 384), std::invalid_argument);
    const std::vector<placement::Prefetch> expert{{placement::kFirstPrefetchId, 0, 384}};
    CHECK_THROWS_AS(ttiom::moe::fill_order(expert, offsets, 384), std::invalid_argument);
}

namespace {

std::size_t index_in(const std::vector<std::string>& log, const std::string& e) {
    return static_cast<std::size_t>(std::find(log.begin(), log.end(), e) - log.begin());
}

}  // namespace

TEST_CASE("MOE: Host Cache at prepare: region, heat copy, then the Policy's host_loads band-sorted, ids kept") {
    World world;
    placement::UsageProfile profile = load_profile();
    placement::HostBudget budget;
    budget.classes = {{.slot_bytes = 4096, .slots = 400, .reserve_floor = 1}};
    budget.record_class.assign(kRecords, 0);
    world.host_offset = [](int layer, int expert) { return std::uint64_t{1'000'000} - ((layer * 384) + expert); };
    world.policy_host_loads = ranked_loads(100, 300);
    world.drives = {{.rate_bps = 2.5e9, .depth = 4, .card_links = 1}};
    auto* policy = new RecordingPolicy(world, std::vector<CardPlacement>{uniform(4)});
    auto step = ttiom::moe::testing::make(
        make_backend(world), std::unique_ptr<RecordingPolicy>(policy), profile, nullptr, {}, budget);
    ttiom::moe::testing::prepare(*step, kDecodeRows, kChunk);
    const auto& log = world.log;
    CHECK(index_in(log, "make_cache") < index_in(log, "make_host"));
    CHECK(index_in(log, "make_host") + 1 == index_in(log, "set_heat"));
    CHECK(index_in(log, "set_heat") + 1 == index_in(log, "start_fill 300"));
    REQUIRE(world.host_budget.has_value());
    const placement::HostBudget made = world.host_budget.value_or(placement::HostBudget{});
    CHECK(made.classes.size() == 1);
    CHECK(made.record_class.size() == kRecords);
    const std::vector<float> heat = placement::profile_heat(profile, placement::StrataConfig{}.heat_scale);
    CHECK(world.heat == heat);  // the Host Cache's copy until the Policy publishes heat
    std::vector<std::uint64_t> offsets(kRecords);
    for (std::uint32_t i = 0; i < kRecords; ++i) {
        offsets[i] = world.host_offset(static_cast<int>(i / 384), static_cast<int>(i % 384));
    }
    CHECK(world.host_fill == ttiom::moe::fill_order(world.policy_host_loads, offsets, 384));
    // File order is the reverse of the rank: the first band starts at its last load, ids kept.
    REQUIRE(world.host_fill.size() == 300);
    CHECK(world.host_fill[0] == world.policy_host_loads[255]);
    CHECK(world.host_fill[256] == world.policy_host_loads[299]);
}

TEST_CASE("MOE: a forced placement fills by the profile rank over every expert, ids from kFirstPrefetchId") {
    World world;
    placement::UsageProfile profile = load_profile();
    const auto budget = hand_budget({{6, 2}, {5, 1}}, [](std::uint32_t i) { return static_cast<std::uint8_t>(i % 2); });
    world.policy_host_loads = ranked_loads(0, 3);  // not asked: a forced placement runs no initial()
    MoeOptions o;
    o.forced = uniform(2);
    auto step = ttiom::moe::testing::make(
        make_backend(world),
        std::make_unique<RecordingPolicy>(world, std::vector<CardPlacement>{uniform(4)}),
        profile,
        nullptr,
        std::move(o),
        budget);
    ttiom::moe::testing::prepare(*step, kDecodeRows, kChunk);
    const std::vector<float> heat = placement::profile_heat(profile, placement::StrataConfig{}.heat_scale);
    const std::vector<placement::Prefetch> want = placement::host_loads(budget, heat, {}, 384);
    REQUIRE(want.size() == 8);
    std::vector<std::uint64_t> offsets(kRecords);
    for (std::uint32_t i = 0; i < kRecords; ++i) {
        offsets[i] = world.host_offset(static_cast<int>(i / 384), static_cast<int>(i % 384));
    }
    CHECK(world.host_fill == ttiom::moe::fill_order(want, offsets, 384));
    CHECK(world.count("initial 1000000") == 0);
}

TEST_CASE("MOE: Cold picks carry their Host Cache record; loading ones its landed mark and one demand per expert") {
    Rig rig({uniform(4)}, {}, nullptr, false);
    // Odd experts loading, even resident; every row picks experts 0..5, so each expert repeats over the rows.
    rig.world.host_state = [](int, int expert) {
        return std::optional<ttiom::HostCache::State>(
            expert % 2 == 1 ? ttiom::HostCache::State::loading : ttiom::HostCache::State::resident);
    };
    ttiom::moe::testing::prepare(*rig.step, kDecodeRows, kChunk);
    Driver d = rig.driver();
    d.picks = [](int, std::int64_t, int j) { return j; };
    d.run(Mode::Prefill, 0, 3);
    d.run(Mode::Prefill, 3, 2);
    REQUIRE(rig.world.cold_runs.size() == 2 * kLayers);
    for (const ColdRun& run : rig.world.cold_runs) {
        CAPTURE(run.layer);
        std::map<int, const std::atomic<bool>*> landed;
        for (const host::ColdPick& p : run.picks) {
            CAPTURE(p.expert);
            CHECK(p.record == fake_slot(run.layer, p.expert).data);
            if (p.expert % 2 == 0) {
                CHECK(p.landed == nullptr);
            } else {
                CHECK(p.landed != nullptr);
                const auto [it, first] = landed.emplace(p.expert, p.landed);
                CHECK(it->second == p.landed);  // one mark per expert
            }
        }
    }
    // Per step and layer, one demand per loading expert (1, 3, 5), however many rows pick it.
    for (int layer = 0; layer < kLayers; ++layer) {
        for (const int e : {1, 3, 5}) {
            CHECK(rig.world.count("demand " + std::to_string(layer) + " " + std::to_string(e)) == 2);
        }
        CHECK(rig.world.count("demand " + std::to_string(layer) + " 0") == 0);
    }
    // The demands of a layer come in route, before its Cold job starts.
    const auto& log = rig.world.log;
    CHECK(index_in(log, "demand 7 5") < index_in(log, "cold_start 7"));
    CHECK(index_in(log, "cold_start 6") < index_in(log, "demand 7 1"));
}

TEST_CASE("MOE: an Offline pick whose class leases nothing is a logic_error naming it, before the Cold job") {
    Rig rig({uniform(4)}, {}, nullptr, false);
    const int e = default_pick(3, 0, 2);
    rig.world.host_state = [e](int layer, int expert) {
        return layer == 3 && expert == e ? std::nullopt
                                         : std::optional<ttiom::HostCache::State>(ttiom::HostCache::State::resident);
    };
    ttiom::moe::testing::prepare(*rig.step, kDecodeRows, kChunk);
    Driver d = rig.driver();
    try {
        d.run(Mode::Decode, 0, 1);
        FAIL("no error");
    } catch (const std::logic_error& err) {
        CHECK(
            std::string(err.what()) ==
            "MoeStep: layer 3 expert " + std::to_string(e) + ": no reserve slot in its class to lease");
    }
    CHECK(rig.world.count("lease 3 " + std::to_string(e)) == 1);
    CHECK(rig.world.count("cold_start 3") == 0);
}

TEST_CASE("MOE: a failed read a layer joined ends the step after the Cold wait, with no L3 write") {
    Rig rig({uniform(4)}, {}, nullptr, false);
    const int e = default_pick(2, 0, 4);
    rig.world.host_state = [e](int layer, int expert) {
        return std::optional<ttiom::HostCache::State>(
            layer == 2 && expert == e ? ttiom::HostCache::State::loading : ttiom::HostCache::State::resident);
    };
    rig.world.host_failed = [e](int layer, int expert) { return layer == 2 && expert == e; };
    ttiom::moe::testing::prepare(*rig.step, kDecodeRows, kChunk);
    Driver d = rig.driver();
    try {
        d.run(Mode::Decode, 0, 1);
        FAIL("no error");
    } catch (const std::runtime_error& err) {
        CHECK(
            std::string(err.what()) == "MoeStep: layer 2 expert " + std::to_string(e) + ": its Host Cache read failed");
    }
    const auto& log = rig.world.log;
    REQUIRE(log.size() >= 2);
    CHECK(log[log.size() - 2] == "cold_wait 2");
    CHECK(log.back() == "pause");                  // the gate closed; no write_cold of layer 2
    CHECK(rig.world.count("write_cold 32") == 2);  // layers 0 and 1 only
    // The step after it runs.
    rig.world.host_failed = [](int, int) { return false; };
    d.run(Mode::Decode, 1, 1);
    CHECK(rig.world.count("write_cold 32") == 2 + kLayers);
}

TEST_CASE("MOE: a layer's joined reads landing mark join progress while its Cold wait lasts; no joins, no marks") {
    using clock = std::chrono::steady_clock;
    std::vector<clock::time_point> marks;  // step_progress's calls, on the Step Thread
    MoeOptions options;
    options.step_progress = [&marks] { marks.push_back(clock::now()); };
    Rig rig({uniform(4)}, std::move(options), nullptr, false);
    // Layer 2's first five picks of the one decode row are loading; every other record is resident.
    constexpr int kLoading = 5;
    std::vector<int> loading;
    loading.reserve(kLoading);
    for (int j = 0; j < kLoading; ++j) {
        loading.push_back(default_pick(2, 0, j));
    }
    rig.world.host_state = [loading](int layer, int expert) {
        const bool joins = layer == 2 && std::find(loading.begin(), loading.end(), expert) != loading.end();
        return std::optional<ttiom::HostCache::State>(
            joins ? ttiom::HostCache::State::loading : ttiom::HostCache::State::resident);
    };
    for (const int e : loading) {
        rig.world.host_landed(2, e).store(false);
    }
    ttiom::moe::testing::prepare(*rig.step, kDecodeRows, kChunk);
    clock::time_point last_landed;
    std::thread lander([&] {
        for (const int e : loading) {
            std::this_thread::sleep_for(50ms);
            last_landed = clock::now();
            rig.world.host_landed(2, e).store(true, std::memory_order_release);
        }
    });
    Driver d = rig.driver();
    d.run(Mode::Decode, 0, 1);
    lander.join();
    CHECK(rig.world.count("write_cold 32") == kLayers);  // the step completed
    CHECK(marks.size() >= 1);
    CHECK(marks.size() <= 5);
    REQUIRE_FALSE(marks.empty());
    CHECK(marks.back() >= last_landed);
    // A step without joins marks nothing.
    rig.world.host_state = [](int, int) {
        return std::optional<ttiom::HostCache::State>(ttiom::HostCache::State::resident);
    };
    const std::size_t before = marks.size();
    d.run(Mode::Decode, 1, 1);
    CHECK(marks.size() == before);
}

TEST_CASE("MOE: a layer's leased demand reads landing mark join progress; a stalled one gives no mark") {
    // MXFP4-KERNEL plan decision 4: a 2,048-row MXFP4 chunk is minutes of demand reads, so the miss path's own reads
    // mark progress as the joined fill reads do.
    using clock = std::chrono::steady_clock;
    std::vector<clock::time_point> marks;  // step_progress's calls, on the Step Thread
    std::atomic<std::size_t> mark_count{0};
    MoeOptions options;
    options.step_progress = [&marks, &mark_count] {
        marks.push_back(clock::now());
        mark_count.fetch_add(1, std::memory_order_release);
    };
    Rig rig({uniform(4)}, std::move(options), nullptr, false);
    // Layer 2's first five picks of the one decode row are Offline; each leases the slot of the record after it
    // (never picked), which is loading. Every other record is resident.
    constexpr int kOffline = 5;
    std::vector<int> offline;
    offline.reserve(kOffline);
    for (int j = 0; j < kOffline; ++j) {
        offline.push_back(default_pick(2, 0, j));
    }
    const auto is_offline = [offline](int layer, int expert) {
        return layer == 2 && std::find(offline.begin(), offline.end(), expert) != offline.end();
    };
    rig.world.host_state = [is_offline](int layer, int expert) {
        if (is_offline(layer, expert)) {
            return std::optional<ttiom::HostCache::State>{};
        }
        return std::optional<ttiom::HostCache::State>(
            is_offline(layer, expert - 1) ? ttiom::HostCache::State::loading : ttiom::HostCache::State::resident);
    };
    rig.world.host_lease = [](int layer, int expert) {
        return std::optional<ttiom::HostSlot>(fake_slot(layer, expert + 1));
    };
    const auto clear_marks = [&] {
        for (const int e : offline) {
            rig.world.host_landed(2, e + 1).store(false);
        }
    };
    clear_marks();
    ttiom::moe::testing::prepare(*rig.step, kDecodeRows, kChunk);
    Driver d = rig.driver();
    d.picks = [](int layer, std::int64_t, int j) { return default_pick(layer, 0, j); };  // every step pos 0's
    {
        clock::time_point last_landed;
        std::thread lander([&] {
            for (const int e : offline) {
                std::this_thread::sleep_for(50ms);
                last_landed = clock::now();
                rig.world.host_landed(2, e + 1).store(true, std::memory_order_release);
            }
        });
        d.run(Mode::Decode, 0, 1);
        lander.join();
        CHECK(rig.world.count("write_cold 32") == kLayers);  // the step completed
        for (const int e : offline) {
            CHECK(rig.world.count("lease 2 " + std::to_string(e)) == 1);
        }
        CHECK(marks.size() >= 2);  // the landings 50 ms apart are seen apart
        CHECK(marks.size() <= kOffline);
        REQUIRE_FALSE(marks.empty());
        CHECK(marks.back() >= last_landed);
    }
    // One read stalls: the marks stop at the landings before it, and the wait lasts until it lands.
    clear_marks();
    marks.clear();
    mark_count.store(0);
    clock::time_point stall_start, stall_end;
    std::thread lander([&] {
        for (std::size_t i = 0; i + 1 < offline.size(); ++i) {
            rig.world.host_landed(2, offline[i] + 1).store(true, std::memory_order_release);
        }
        // The poll saw them (scans ≈ 1 ms apart); bounded, so a broken poll fails the checks instead of hanging.
        const clock::time_point give_up = clock::now() + 10s;
        while (mark_count.load(std::memory_order_acquire) == 0 && clock::now() < give_up) {
            std::this_thread::sleep_for(1ms);
        }
        std::this_thread::sleep_for(20ms);
        stall_start = clock::now();
        std::this_thread::sleep_for(200ms);
        stall_end = clock::now();
        rig.world.host_landed(2, offline.back() + 1).store(true, std::memory_order_release);
    });
    d.run(Mode::Decode, 1, 1);
    lander.join();
    REQUIRE(marks.size() >= 2);
    CHECK(std::none_of(marks.begin(), marks.end(), [&](clock::time_point m) {
        return m > stall_start && m < stall_end;  // no mark while the read stalls
    }));
    // cppcheck-suppress containerOutOfBounds // REQUIREd above: the step's progress callback fills marks
    CHECK(marks.back() >= stall_end);
    // A step without Offline picks or joins marks nothing.
    rig.world.host_state = [](int, int) {
        return std::optional<ttiom::HostCache::State>(ttiom::HostCache::State::resident);
    };
    marks.clear();
    d.run(Mode::Decode, 2, 1);
    CHECK(marks.empty());
}

// STEP-WATCHDOG-GROWN-CHUNK: every record resident, so a chunk step has Cold picks but no reads, joins or leases; its
// only marks are the layer marks.
TEST_CASE("MOE: a chunk step marks progress once per layer, after the layer's write_cold; a decode step does not") {
    World* world = nullptr;
    MoeOptions options;
    options.step_progress = [&world] { world->add("mark"); };
    Rig rig({uniform(4)}, std::move(options));
    world = &rig.world;
    Driver d = rig.driver();
    std::vector<int> cold_layers;  // after_cold: the layer whose cold() just returned
    d.after_cold = [&](int layer) {
        cold_layers.push_back(layer);
        rig.world.add("after_cold " + std::to_string(layer));
    };
    rig.world.log.clear();
    d.run(Mode::Prefill, 0, kChunk);
    CHECK(rig.world.count("mark") == kLayers);
    CHECK(rig.world.count("cold_start " + std::to_string(kLayers - 1)) == 1);  // Cold picks, so a Cold job, per layer
    // Each layer: its write_cold(s), then its one mark, then cold() returns.
    const auto& log = rig.world.log;
    int layer = 0;
    bool written = false, marked = false;
    for (const std::string& e : log) {
        if (e.starts_with("write_cold")) {
            CHECK_FALSE(marked);
            written = true;
        } else if (e == "mark") {
            CAPTURE(layer);
            CHECK(written);
            CHECK_FALSE(marked);
            marked = true;
        } else if (e.starts_with("after_cold ")) {
            CHECK(e == "after_cold " + std::to_string(layer));
            CHECK(marked);
            ++layer;
            written = marked = false;
        }
    }
    CHECK(layer == kLayers);
    // A decode step marks nothing.
    rig.world.log.clear();
    d.run(Mode::Decode, kChunk, 1);
    CHECK(rig.world.count("write_cold 32") == kLayers);
    CHECK(rig.world.count("mark") == 0);
}

TEST_CASE("MOE: a chunk step whose layers advance outlasts the step watchdog; a stalled layer fires it") {
    // A real Watchdog of 1,000 ms (it checks every 100 ms) over a chunk step that lasts longer.
    using clock = std::chrono::steady_clock;
    constexpr auto kTimeout = 1000ms;
    struct Fire {
        int count = 0;
        std::int64_t ms = 0;
        clock::time_point at;
    };
    std::mutex m;
    Fire fire;
    ttiom::engine::Watchdog watchdog(kTimeout, [&](std::string_view, std::int64_t ms) {
        const std::lock_guard lock(m);
        ++fire.count;
        fire.ms = ms;
        fire.at = clock::now();
    });
    std::vector<clock::time_point> marks;  // on the Step Thread
    MoeOptions options;
    options.step_progress = [&] {
        marks.push_back(clock::now());
        watchdog.progress();
    };
    Rig rig({uniform(4)}, std::move(options));
    Driver d = rig.driver();
    SUBCASE("layers advancing: 40 × 40 ms ≈ 1.6 s, no fire") {
        rig.world.cold_run_ms = 40;
        const auto t0 = clock::now();
        watchdog.begin("prefill");
        d.run(Mode::Prefill, 0, kChunk);
        watchdog.end();
        CHECK(clock::now() - t0 > kTimeout);  // the call outlasts the timeout
        CHECK(marks.size() == kLayers);
        const std::lock_guard lock(m);
        CHECK(fire.count == 0);
    }
    SUBCASE("layer 10 stalls 1,500 ms: one fire, timed from layer 9's mark; the step still completes") {
        rig.world.on_cold_wait = [](int layer) {
            if (layer == 10) {
                std::this_thread::sleep_for(1500ms);
            }
        };
        watchdog.begin("prefill");
        d.run(Mode::Prefill, 0, kChunk);
        watchdog.end();
        CHECK(marks.size() == kLayers);
        REQUIRE(marks.size() > 9);
        const std::lock_guard lock(m);
        REQUIRE(fire.count == 1);
        CHECK(fire.ms >= 1000);
        const auto after = std::chrono::duration_cast<std::chrono::milliseconds>(fire.at - marks[9]).count();
        CHECK(after >= 1000);
        CHECK(after <= 1000 + 100 + 300);  // the period, and slack
    }
}

TEST_CASE("MOE: the Host Cache's commit follows the Expert Cache's; the duplicate flag follows the Promotions") {
    CardPlacement p = uniform(4);
    p.loads = {{.id = 1, .layer = 0, .expert = 5, .replaces = -1}, {.id = 2, .layer = 1, .expert = 6, .replaces = -1}};
    Rig rig({p}, {}, nullptr, false);
    rig.world.failed_results = {2};
    rig.world.decide = [](std::size_t n) {
        placement::Decisions d;
        if (n == 1) {
            d.promote = {{.id = 10, .layer = 3, .expert = 9, .replaces = 4}};
            d.evict = {{.layer = 6, .expert = 2}};
        }
        return d;
    };
    rig.world.next_result_id = 1;
    ttiom::moe::testing::prepare(*rig.step, kDecodeRows, kChunk);
    Driver d = rig.driver();
    rig.world.log.clear();
    d.run(Mode::Decode, 0, 1);  // commit: id 1 done (load 0/5); tick: Promotion 10 applied, 6/2 evicted
    using Log = std::vector<std::string>;
    const Log first(rig.world.log.begin(), rig.world.log.begin() + 6);
    CHECK(first == Log{"begin>", "pause", "commit", "host_commit", "set_hot 0 5 1", "<begin"});
    const auto& log = rig.world.log;
    CHECK(log[log.size() - 4] == "apply");
    CHECK(log[log.size() - 3] == "set_hot 6 2 0");
    CHECK(log[log.size() - 2] == "host_apply");
    CHECK(log.back() == "resume");
    rig.world.log.clear();
    d.run(Mode::Decode, 1, 1);  // commit: id 2 failed (load 1/6): no flag
    CHECK(starts_with(rig.world.log, "set_hot") == 0);
    rig.world.log.clear();
    rig.world.next_result_id = 10;
    d.run(Mode::Decode, 2, 1);  // commit: id 10 done: 3/9 set, 3/4 cleared
    const Log third(rig.world.log.begin(), rig.world.log.begin() + 7);
    CHECK(third == Log{"begin>", "pause", "commit", "host_commit", "set_hot 3 9 1", "set_hot 3 4 0", "<begin"});
    rig.world.log.clear();
    rig.world.next_result_id = 10;
    d.run(Mode::Decode, 3, 1);  // a Result of an id already answered, or unknown: nothing
    CHECK(starts_with(rig.world.log, "set_hot") == 0);
}

TEST_CASE("MOE: the fill's done reaches host_cache_loaded, but not once the step's destruction began") {
    int calls = 0;
    ttiom::HostCacheLoadReport got{};
    MoeOptions options;
    options.host_cache_loaded = [&](const ttiom::HostCacheLoadReport& r) {
        ++calls;
        got = r;
    };
    {
        Rig rig({uniform(4)}, options, nullptr, false);
        rig.world.fill_done_at_start = ttiom::HostCacheLoadReport{.ms = 12.5, .experts = 7, .failed = 1, .bytes = 4096};
        ttiom::moe::testing::prepare(*rig.step, kDecodeRows, kChunk);
        CHECK(calls == 1);
        CHECK(got.ms == 12.5);
        CHECK(got.experts == 7);
        CHECK(got.failed == 1);
        CHECK(got.bytes == 4096);
    }
    calls = 0;
    {
        Rig rig({uniform(4)}, options, nullptr, false);
        rig.world.fill_done_at_destroy = ttiom::HostCacheLoadReport{.ms = 1, .experts = 1, .failed = 0, .bytes = 1};
        ttiom::moe::testing::prepare(*rig.step, kDecodeRows, kChunk);
        CHECK(calls == 0);
        rig.step.reset();  // the fake Host Cache's destructor runs the fill's done
    }
    CHECK(calls == 0);
}

namespace {

// A MoeStep over the fakes with a Host budget (no classes) whose copies feed the Promotions, prepared.
struct TickRig {
    World world;
    placement::UsageProfile profile = load_profile();
    RecordingPolicy* policy = nullptr;
    std::unique_ptr<ttiom::MoeStep> step;
    explicit TickRig(MoeOptions options = {}, const std::function<void(World&)>& setup = {}) {
        if (setup) {
            setup(world);
        }
        auto p = std::make_unique<RecordingPolicy>(world, std::vector<CardPlacement>{uniform(4)});
        policy = p.get();
        placement::HostBudget budget;
        budget.copies_feed_promotions = true;
        step =
            ttiom::moe::testing::make(make_backend(world), std::move(p), profile, nullptr, std::move(options), budget);
        ttiom::moe::testing::prepare(*step, kDecodeRows, kChunk);
    }
    Driver driver() { return Driver{.step = *step, .world = &world}; }
};

std::vector<std::string> after(const std::vector<std::string>& log, const std::string& from) {
    const auto it = std::find(log.begin(), log.end(), from);
    return {it, log.end()};
}

}  // namespace

TEST_CASE("MOE: the tick runs Policy::tick, HostCache::check, the pins, both applies, then publishes heat") {
    TickRig rig({}, [](World& w) {
        w.policy_heat.assign(std::size_t{kLayers} * 384, 2.5f);
        w.decide = [](std::size_t) {
            placement::Decisions d;
            d.promote = {{.id = 7, .layer = 2, .expert = 9, .replaces = -1}};
            d.evict = {{.layer = 6, .expert = 2}};
            return d;
        };
    });
    rig.world.log.clear();
    rig.driver().run(Mode::Decode, 0, 1);
    using Log = std::vector<std::string>;
    CHECK(
        after(rig.world.log, "tick") ==
        Log{"tick", "host_check", "pin 2 9", "apply", "set_hot 6 2 0", "host_apply", "set_heat", "resume"});
    CHECK(rig.world.heat == rig.world.policy_heat);  // the Host Cache's copy is the Policy's heat
    const std::size_t sets = rig.world.count("set_heat");
    rig.driver().run(Mode::Decode, 1, 1);
    rig.driver().run(Mode::Score, 2, 4);
    CHECK(rig.world.count("set_heat") == sets + 2);  // at every tick
}

TEST_CASE("MOE: a Policy without heat leaves the Host Cache's copy as it is") {
    TickRig rig;
    const std::vector<float> before = rig.world.heat;
    rig.world.log.clear();
    rig.driver().run(Mode::Decode, 0, 1);
    CHECK(rig.world.count("set_heat") == 0);
    CHECK(rig.world.heat == before);
}

TEST_CASE("MOE: Host Cache Results reach the next tick after the Expert Cache's") {
    TickRig rig({}, [](World& w) {
        w.host_commit_results = {
            {{placement::kFirstPrefetchId, placement::Result::Status::done, 4096, 0.0f, 1.0f, 0.0f},
             {placement::kFirstPrefetchId + 1, placement::Result::Status::cancelled, 0, 0.0f, 0.0f, 0.0f}},
            {},
            {{placement::kFirstPrefetchId + 2, placement::Result::Status::failed, 0, 0.0f, 0.0f, 0.0f}}};
    });
    Driver d = rig.driver();
    d.run(Mode::Decode, 0, 1);
    d.run(Mode::Decode, 1, 1);
    d.run(Mode::Decode, 2, 1);
    REQUIRE(rig.policy->ticks.size() == 3);
    using Ids = std::vector<std::uint32_t>;
    CHECK(rig.policy->ticks[0].result_ids == Ids{1, placement::kFirstPrefetchId, placement::kFirstPrefetchId + 1});
    CHECK(rig.policy->ticks[1].result_ids == Ids{2});
    CHECK(rig.policy->ticks[2].result_ids == Ids{3, placement::kFirstPrefetchId + 2});
}

TEST_CASE("MOE: Tick.transients and Tick.io are the Host Cache's and the reader's; the Policy's release is applied") {
    TickRig rig({}, [](World& w) {
        w.host_transients = {{3, 4}, {5, 6}, {7, 8}};
        w.io_queued = {100, 200, 300};
        w.io_rates = {1.5e9, 2.5e9};
        w.drives = {{.rate_bps = 1e9, .depth = 1, .card_links = 0}, {.rate_bps = 2e9, .depth = 8, .card_links = 1}};
        w.decide = [](std::size_t n) {
            placement::Decisions d;
            if (n == 2) {
                d.admit = {{5, 6}};
                d.release = {{3, 4}, {7, 8}};
            }
            return d;
        };
    });
    Driver d = rig.driver();
    d.run(Mode::Decode, 0, 1);
    d.run(Mode::Decode, 1, 1);
    REQUIRE(rig.policy->ticks.size() == 2);
    const std::vector<placement::ExpertRef> want{{3, 4}, {5, 6}, {7, 8}};
    CHECK(rig.policy->ticks[0].transients == want);
    CHECK(rig.policy->ticks[0].queued == std::array<std::uint64_t, 3>{100, 200, 300});
    CHECK(rig.policy->ticks[0].drive_rate_bps == std::vector<double>{1.5e9, 2.5e9});
    REQUIRE(rig.world.host_applied.size() == 2);
    CHECK(rig.world.host_applied[0].release == want);  // RecordingPolicy's default: release them all
    CHECK(rig.world.host_applied[1].admit == std::vector<placement::ExpertRef>{{5, 6}});  // MOE keeps the Policy's
    CHECK(rig.world.host_applied[1].release == std::vector<placement::ExpertRef>{{3, 4}, {7, 8}});
}

TEST_CASE("MOE: a forced placement and a step that does not tick release every transient") {
    const std::vector<placement::ExpertRef> want{{1, 2}, {3, 4}};
    SUBCASE("forced") {
        TickRig rig({.forced = uniform(2)}, [&](World& w) { w.host_transients = want; });
        rig.driver().run(Mode::Decode, 0, 1);
        CHECK(rig.world.count("tick") == 0);
        REQUIRE(rig.world.host_applied.size() == 1);
        CHECK(rig.world.host_applied[0].release == want);
        CHECK(rig.world.host_applied[0].admit.empty());
    }
    SUBCASE("a prefill chunk") {
        TickRig rig({}, [&](World& w) { w.host_transients = want; });
        rig.driver().run(Mode::Prefill, 0, 8);
        CHECK(rig.world.count("tick") == 0);
        REQUIRE(rig.world.host_applied.size() == 1);
        CHECK(rig.world.host_applied[0].release == want);
    }
}

namespace {

// The real StaticPolicy, its ticks' Result ids and Decisions recorded.
class RecordedStatic final : public placement::Policy {
public:
    std::string_view name() const override { return "static"; }
    placement::Placement initial(const placement::Budgets& b, const placement::UsageProfile& p) override {
        placement = inner_.initial(b, p);
        return placement;
    }
    void observe(const placement::LayerStep& s) override { inner_.observe(s); }
    placement::Decisions tick(const placement::Tick& t) override {
        std::vector<std::uint32_t> ids;
        for (const placement::Result& r : t.results) {
            ids.push_back(r.id);
        }
        result_ids.push_back(std::move(ids));
        decided.push_back(inner_.tick(t));
        return decided.back();
    }
    std::span<const float> heat() const override { return inner_.heat(); }

    placement::Placement placement;
    std::vector<std::vector<std::uint32_t>> result_ids;
    std::vector<placement::Decisions> decided;

private:
    placement::StaticPolicy inner_;
};

}  // namespace

TEST_CASE("MOE: Reproducible Mode waits for the fill before the first step; static then only releases") {
    World world;
    placement::UsageProfile profile = load_profile();
    const auto budget = hand_budget({{6, 2}, {5, 1}}, [](std::uint32_t i) { return static_cast<std::uint8_t>(i % 2); });
    world.host_transients = {{0, 300}, {39, 301}, {5, 302}};
    auto policy = std::make_unique<RecordedStatic>();
    RecordedStatic* fixed = policy.get();
    auto step = ttiom::moe::testing::make(
        make_backend(world), std::move(policy), profile, nullptr, {.reproducible = true}, budget);
    ttiom::moe::testing::prepare(*step, kDecodeRows, kChunk);
    const std::vector<placement::Prefetch>& loads = fixed->placement.host_loads;
    REQUIRE(loads.size() == 4 + 4);
    CHECK(world.host_fill.size() == loads.size());
    std::vector<placement::Result> fill;
    fill.reserve(loads.size());
    for (const placement::Prefetch& p : loads) {
        fill.push_back({p.id, placement::Result::Status::done, 4096, 0.0f, 1.0f, 0.0f});
    }
    world.host_commit_results = {fill};  // wait_fill's commit: its Results come with the first begin's commit
    world.log.clear();
    step->load_initial_experts(false, [](const InitialLoadReport&) {});
    using Log = std::vector<std::string>;
    CHECK(world.log == Log{"start_initial_load", "wait_initial_load", "wait_fill", "freeze"});

    Driver d{.step = *step, .world = &world};
    d.run(Mode::Prefill, 0, 8);
    step->end_prompt(0);
    for (std::int64_t pos = 8; pos < 17; ++pos) {
        d.run(Mode::Decode, pos, 1);
    }
    REQUIRE(fixed->decided.size() == 10);
    std::vector<std::uint32_t> first = fixed->result_ids[0];
    for (const placement::Prefetch& p : loads) {
        CHECK(std::find(first.begin(), first.end(), p.id) != first.end());  // the fill's Results at the first tick
    }
    for (const placement::Decisions& x : fixed->decided) {
        CHECK(x.release == world.host_transients);
        CHECK(x.promote.empty());
        CHECK(x.evict.empty());
        CHECK(x.prefetch.empty());
        CHECK(x.cancel.empty());
        CHECK(x.admit.empty());
        CHECK(x.host_evict.empty());
        CHECK(x.tail_set.empty());
        CHECK(x.tail_clear.empty());
    }
    CHECK(world.count("tick") == 0);  // not RecordingPolicy's
}
