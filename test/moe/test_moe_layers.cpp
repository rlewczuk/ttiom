// SPDX-License-Identifier: Apache-2.0

// moe_layers (002-ENGINE/MOE/LAYERS, the Epic's acceptance item 4): DENSE's PerLayer driver on a real LayerStack,
// with a MoeStep serving the MoE phases of the layer under test through the kit's LayerForwardHook. Per dense-fast
// layer L and per forced placement (all Hot, mixed, all Cold, slots only at L), one fresh MoeStep and one stack with
// weights at L run s2's three schedules. Checked: the device's picks and gate weights at L are bitwise the same under
// the three placements, step by step; every route/hot/cold/combine at L reaches the MoeStep and none the ref hook;
// mixed has Hot and Cold picks, all Cold no Hot one. Printed (no bound): ffn.out at L against the golden ffn.out.
// TTIOM_MOE_LAYERS_LAYERS (a comma list) narrows the layers while developing.

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "dense/testing.hpp"
#include "device_fixture.hpp"
#include "drivers.hpp"
#include "golden.hpp"
#include "metrics.hpp"
#include "moe_stack.hpp"
#include "ref_hooks.hpp"
#include "selection.hpp"

namespace moe = ttiom::test::moe;
namespace testing = ttiom::dense::testing;
using ttiom::test::dense::CallLog;
using ttiom::test::dense::device;
using ttiom::test::dense::Golden;
using ttiom::test::dense::HookCall;
using ttiom::test::dense::HookPhase;
using ttiom::test::dense::PerLayer;
using ttiom::test::dense::ProbeKey;
using ttiom::test::dense::ProbeMap;
using ttiom::test::dense::RecordingMoeHook;
using ttiom::test::dense::RefEngramHook;
using ttiom::test::dense::RefMoeHook;
using ttiom::test::dense::Schedule;

namespace {

using Clock = std::chrono::steady_clock;
constexpr int kLayers = 40;
constexpr int kExperts = 384;
constexpr int kK = 6;
constexpr int kChunk = 256;  // s2's 200-row prompt is one chunk
constexpr int kContext = 1'024;
constexpr std::int64_t kRows = 204;  // s2's positions, prompt and decode
constexpr int kColdSlots = 14;

double seconds_since(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

std::vector<int> layers() {
    static const std::vector<int> selected = [] {
        std::vector<int> out;
        for (const auto& run : ttiom::test::dense::dense_fast().runs) {
            if (run.set == "s2") {
                out = run.layers;
            }
        }
        const char* env = std::getenv("TTIOM_MOE_LAYERS_LAYERS");
        if (env != nullptr && *env != '\0') {
            out.clear();
            std::stringstream s(env);
            for (std::string item; std::getline(s, item, ',');) {
                out.push_back(std::stoi(item));
            }
            std::sort(out.begin(), out.end());
        }
        return out;
    }();
    return selected;
}

// dense-fast's s2 run: prefill only, Rows32 then Decode, Score16.
const std::vector<Schedule>& schedules() {
    static const std::vector<Schedule> s = [] {
        for (const auto& run : ttiom::test::dense::dense_fast().runs) {
            if (run.set == "s2") {
                return run.schedules;
            }
        }
        throw std::logic_error("moe_layers: dense-fast has no s2 run");
    }();
    return s;
}

constexpr std::array<const char*, 3> kScheduleNames{"prefill", "rows32+decode", "score16"};

const Golden& s2() {
    static const Golden g = Golden::open("s2");
    return g;
}

// ---- Placements at one layer (load order = the given order)

// The golden picks' counts at the layer over s2's positions 0-203.
std::vector<int> pick_counts(int layer) {
    std::vector<int> count(kExperts, 0);
    for (const std::int64_t e : s2().index_rows(layer, "router.picks", 0, kRows).data) {
        ++count[static_cast<std::size_t>(e)];
    }
    return count;
}

// U: the experts the golden picks at the layer, ascending.
std::vector<int> picked(int layer) {
    const std::vector<int> count = pick_counts(layer);
    std::vector<int> u;
    for (int e = 0; e < kExperts; ++e) {
        if (count[e] > 0) {
            u.push_back(e);
        }
    }
    return u;
}

std::vector<int> all_hot(int layer) { return picked(layer); }

// U by pick count, descending, ties to the lower id; every second one from the first (DIRECT's plan.md Decision 2).
std::vector<int> mixed(int layer) {
    const std::vector<int> count = pick_counts(layer);
    std::vector<int> u = picked(layer);
    std::stable_sort(u.begin(), u.end(), [&](int a, int b) { return count[a] > count[b]; });
    std::vector<int> hot;
    for (std::size_t i = 0; i < u.size(); i += 2) {
        hot.push_back(u[i]);
    }
    std::sort(hot.begin(), hot.end());
    return hot;
}

// The lowest-id experts outside U ∪ D, min(14, 384 - |U ∪ D|) of them; D: the device's picks outside U, recorded
// under all Hot (plan.md Decision 3), so no device pick lands on one of these slots.
std::vector<int> all_cold(int layer, const std::set<int>& d) {
    const std::vector<int> u = picked(layer);
    std::set<int> in(u.begin(), u.end());
    in.insert(d.begin(), d.end());
    std::vector<int> out;
    for (int e = 0; e < kExperts && static_cast<int>(out.size()) < kColdSlots; ++e) {
        if (!in.contains(e)) {
            out.push_back(e);
        }
    }
    return out;
}

// ---- One (layer, placement) run

// The ref side of the call check: counts the MoE phases it gets per layer, then does what RefMoeHook does.
class CountingRefMoeHook final : public RefMoeHook {
public:
    std::array<std::array<int, 4>, kLayers> calls{};  // [layer][route, hot, cold, combine]

    void route(const ttiom::dense::MoeInput& in) override {
        ++calls.at(in.layer)[0];
        RefMoeHook::route(in);
    }
    void hot(const ttiom::dense::MoeDeviceInput& in) override {
        ++calls.at(in.layer)[1];
        RefMoeHook::hot(in);
    }
    void cold(const ttiom::dense::MoeInput& in) override {
        ++calls.at(in.layer)[2];
        RefMoeHook::cold(in);
    }
    void combine(const ttiom::dense::MoeDeviceInput& in, ttnn::Tensor& out) override {
        ++calls.at(in.layer)[3];
        RefMoeHook::combine(in, out);
    }
};

struct StepPicks {
    std::int64_t start_pos;
    int rows;
    std::vector<std::int32_t> picks;
    std::vector<float> weights;
};

struct ScheduleRun {
    std::vector<StepPicks> steps;
    ttiom::test::dense::Metrics ffn_out{};
    std::uint64_t hot = 0, cold = 0, outside_u = 0;
};

struct PlacementRun {
    std::vector<ScheduleRun> schedules;
    std::set<int> outside_u;  // the device's picks outside U
    double open_s = 0, load_s = 0, run_s = 0;
};

std::unique_ptr<moe::MoeStepKit> forced_kit(int layer, const std::vector<int>& experts) {
    std::vector<std::vector<int>> hot(kLayers);
    hot[layer] = experts;
    try {
        return moe::make_moe_step(moe::model_dir(), {.moe = {.forced = moe::forced_placement(hot)}});
    } catch (const std::invalid_argument& e) {
        std::cerr << "skipped: " << e.what() << "\n";
        std::exit(77);
    }
}

// Per step at `layer`, the stack called route, hot, cold and combine once each (eager steps only: PerLayer's).
void check_stack_calls(const CallLog& log, int layer, int steps) {
    int begins = 0;
    std::array<int, 4> in_step{};
    for (const HookCall& c : log.calls) {
        if (c.phase == HookPhase::Begin) {
            ++begins;
            in_step = {};
        } else if (c.layer == layer) {
            switch (c.phase) {
                case HookPhase::Route: ++in_step[0]; break;
                case HookPhase::Hot: ++in_step[1]; break;
                case HookPhase::Cold: ++in_step[2]; break;
                case HookPhase::Combine: ++in_step[3]; break;
                default: break;
            }
        } else if (c.phase == HookPhase::End) {
            CAPTURE(begins);
            CHECK(in_step == std::array<int, 4>{1, 1, 1, 1});
        }
    }
    CHECK(begins == steps);
}

PlacementRun run_placement(int layer, const std::vector<int>& experts) {
    const std::vector<int> u = picked(layer);
    const std::set<int> in_u(u.begin(), u.end());
    PlacementRun run;
    // Locals in this order, so the stack goes first and the kit last.
    auto kit = forced_kit(layer, experts);
    ttiom::MoeStep& step = kit->step();
    CountingRefMoeHook ref;
    RefEngramHook engram;
    ScheduleRun* current = nullptr;
    moe::LayerForwardHook fwd(step, ref, layer, [&](const ttiom::dense::MoeInput& in) {
        current->steps.push_back(
            {.start_pos = in.step.start_pos,
             .rows = in.rows,
             .picks = {in.picks.begin(), in.picks.end()},
             .weights = {in.weights.begin(), in.weights.end()}});
        for (const std::int32_t e : in.picks) {
            const bool hot = step.cache().slot(layer, e) >= 0;
            (hot ? current->hot : current->cold) += 1;
            if (!in_u.contains(e)) {
                ++current->outside_u;
                run.outside_u.insert(e);
            }
        }
    });
    CallLog log;
    RecordingMoeHook rec(log, &fwd);
    const auto t0 = Clock::now();
    auto stack = testing::open(
        device(),
        moe::model_dir(),
        ttiom::dense::Config{.context_length = kContext, .chunk_tokens = kChunk},
        rec,
        &engram,
        testing::OpenOptions{.weight_layers = std::vector<int>{layer}, .top_weights = true});
    run.open_s = seconds_since(t0);
    const auto t1 = Clock::now();
    step.load_initial_experts(true);
    run.load_s = seconds_since(t1);
    REQUIRE(step.cache().slots(layer).count == experts.size());

    const auto t2 = Clock::now();
    log.calls.clear();
    ref.calls = {};
    const ttiom::MoeCounters before = step.counters();
    const std::vector<ProbeKey> keys{{layer, "ffn.out"}};
    std::uint64_t rows = 0, hot = 0;
    for (const Schedule& schedule : schedules()) {
        ScheduleRun& s = run.schedules.emplace_back();
        current = &s;
        PerLayer driver(*stack, ref, engram, s2(), layer);
        const ProbeMap got = ttiom::test::dense::collect(driver, schedule, keys);
        const auto& p = got.at({layer, "ffn.out"});
        REQUIRE(!p.positions.empty());
        for (std::size_t i = 0; i < p.positions.size(); ++i) {
            REQUIRE(p.positions[i] == p.positions.front() + static_cast<std::int64_t>(i));
        }
        const auto want =
            s2().rows(layer, "ffn.out", p.positions.front(), static_cast<std::int64_t>(p.positions.size()));
        s.ffn_out = ttiom::test::dense::compare(p.values.data, want.data);
        for (const StepPicks& sp : s.steps) {
            rows += static_cast<std::uint64_t>(sp.rows);
        }
        hot += s.hot;
    }
    current = nullptr;
    run.run_s = seconds_since(t2);
    const ttiom::MoeCounters after = step.counters();

    // The calls at L: all of them through the stack to the MoeStep, none to the ref.
    std::size_t steps = 0;
    for (const ScheduleRun& s : run.schedules) {
        steps += s.steps.size();
    }
    check_stack_calls(log, layer, static_cast<int>(steps));
    CHECK(ref.calls.at(layer) == std::array<int, 4>{});
    CHECK(after.routed_picks - before.routed_picks == rows * kK);
    CHECK(after.hot_picks - before.hot_picks == hot);
    return run;
}

// The first difference between two runs' picks and weights at one schedule, "" when bitwise equal.
std::string first_difference(const ScheduleRun& got, const ScheduleRun& want) {
    std::ostringstream s;
    if (got.steps.size() != want.steps.size()) {
        s << got.steps.size() << " steps, want " << want.steps.size();
        return s.str();
    }
    for (std::size_t i = 0; i < got.steps.size(); ++i) {
        const StepPicks& a = got.steps[i];
        const StepPicks& b = want.steps[i];
        if (a.start_pos != b.start_pos || a.rows != b.rows || a.picks.size() != b.picks.size() ||
            a.weights.size() != b.weights.size()) {
            s << "step " << i << ": at " << a.start_pos << ", " << a.rows << " rows, want at " << b.start_pos << ", "
              << b.rows;
            return s.str();
        }
        for (std::size_t j = 0; j < a.picks.size(); ++j) {
            // Bitwise: a different NaN or -0 counts.
            if (a.picks[j] != b.picks[j] ||
                std::bit_cast<std::uint32_t>(a.weights[j]) != std::bit_cast<std::uint32_t>(b.weights[j])) {
                s << "step " << i << " (at " << a.start_pos << "), row " << j / kK << ", pick " << j % kK << ": expert "
                  << a.picks[j] << " weight " << std::setprecision(9) << a.weights[j] << ", want expert " << b.picks[j]
                  << " weight " << b.weights[j];
                return s.str();
            }
        }
    }
    return {};
}

void print_line(int layer, std::size_t schedule, const char* placement, const ScheduleRun& s) {
    const double total = static_cast<double>(s.hot + s.cold);
    std::cout << "moe_layers: L" << std::setw(2) << layer << " " << std::left << std::setw(14)
              << kScheduleNames.at(schedule) << std::setw(8) << placement << std::right << " ffn.out rel L2 "
              << std::scientific << std::setprecision(3) << s.ffn_out.rel_l2 << " PCC " << std::fixed
              << std::setprecision(6) << s.ffn_out.pcc << " max abs " << std::scientific << std::setprecision(3)
              << s.ffn_out.max_abs << std::fixed << std::setprecision(3) << ", Hot share "
              << (total > 0 ? static_cast<double>(s.hot) / total : 0.0);
    if (std::string(placement) == "all Hot") {
        std::cout << ", Cold picks " << s.cold;
    }
    std::cout << std::defaultfloat << "\n";
}

}  // namespace

TEST_CASE("placements: all Hot = U, mixed every second of U by count, all Cold outside U and D") {
    for (const int layer : layers()) {
        CAPTURE(layer);
        const std::vector<int> u = picked(layer);
        const std::vector<int> count = pick_counts(layer);
        REQUIRE(!u.empty());
        CHECK(all_hot(layer) == u);
        CHECK(std::is_sorted(u.begin(), u.end()));

        // mixed: U by count descending (ties to the lower id), positions 0, 2, 4, ...
        std::vector<int> by_count = u;
        std::stable_sort(by_count.begin(), by_count.end(), [&](int a, int b) { return count[a] > count[b]; });
        const std::vector<int> m = mixed(layer);
        const std::set<int> in_m(m.begin(), m.end());
        CHECK(m.size() == (u.size() + 1) / 2);
        for (std::size_t i = 0; i < by_count.size(); ++i) {
            CAPTURE(i);
            CHECK(in_m.contains(by_count[i]) == (i % 2 == 0));
        }

        const std::set<int> d{0, 1, 383};  // any D
        for (const std::set<int>& dd : {std::set<int>{}, d}) {
            const std::vector<int> c = all_cold(layer, dd);
            std::set<int> taken(u.begin(), u.end());
            taken.insert(dd.begin(), dd.end());
            CHECK(c.size() == std::min<std::size_t>(kColdSlots, kExperts - taken.size()));
            CHECK(!c.empty());
            for (const int e : c) {
                CHECK(!taken.contains(e));
            }
        }
    }
}

// 27 stacks (9 layers × 3 placements), each opened, loaded and run over s2's 3 schedules: ~10 min, an opt-in
// `model` entry.
TEST_CASE("PerLayer with MoeStep at L: picks independent of the placement, calls at L to the MoeStep, ffn.out") {
    (void)moe::model_dir();  // the exit 77 before the device opens
    std::map<std::string, double> worst;
    for (const int layer : layers()) {
        CAPTURE(layer);
        const std::vector<int> u = picked(layer);
        const auto report = [&](const char* name, const PlacementRun& r) {
            std::cout << "moe_layers: L" << layer << " " << name << ": open " << r.open_s << " s, initial load "
                      << r.load_s << " s, schedules " << r.run_s << " s\n";
            for (std::size_t i = 0; i < r.schedules.size(); ++i) {
                print_line(layer, i, name, r.schedules[i]);
                worst[name] = std::max(worst[name], r.schedules[i].ffn_out.rel_l2);
            }
        };

        const PlacementRun hot = run_placement(layer, all_hot(layer));
        report("all Hot", hot);
        for (const ScheduleRun& s : hot.schedules) {
            CHECK(s.cold == s.outside_u);  // all Hot's slots are U
        }

        const PlacementRun mix = run_placement(layer, mixed(layer));
        report("mixed", mix);
        const std::vector<int> cold_slots = all_cold(layer, hot.outside_u);
        REQUIRE(!cold_slots.empty());
        const PlacementRun cold = run_placement(layer, cold_slots);
        report("all Cold", cold);

        for (const auto& [name, r] : {std::pair{"mixed", &mix}, std::pair{"all Cold", &cold}}) {
            CAPTURE(name);
            REQUIRE(r->schedules.size() == hot.schedules.size());
            for (std::size_t i = 0; i < r->schedules.size(); ++i) {
                CAPTURE(kScheduleNames.at(i));
                const std::string diff = first_difference(r->schedules[i], hot.schedules[i]);
                CHECK_MESSAGE(diff.empty(), diff);
            }
        }
        std::uint64_t mix_hot = 0, mix_cold = 0, cold_hot = 0;
        for (std::size_t i = 0; i < mix.schedules.size(); ++i) {
            mix_hot += mix.schedules[i].hot;
            mix_cold += mix.schedules[i].cold;
            cold_hot += cold.schedules[i].hot;
        }
        CHECK(mix_hot > 0);
        CHECK(mix_cold > 0);
        CHECK(cold_hot == 0);
    }
    for (const char* name : {"all Hot", "mixed", "all Cold"}) {
        std::cout << "moe_layers: worst ffn.out rel L2, " << name << ": " << std::scientific << std::setprecision(3)
                  << worst[name] << std::defaultfloat << "\n";
    }
}
