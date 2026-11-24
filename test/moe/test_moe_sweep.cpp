// SPDX-License-Identifier: Apache-2.0

// MOE's Prefill Sweep (005-SSD-STREAMING/SWEEP-MOE, docs/architecture.md § 10.7, decision 24): the sizing of the
// extra table sets and Hot sums; per layer one Cold job over the n rows of W chunks, its Offline Experts streamed
// once each in ascending id; the Cold sum chunk by chunk through the one staging; the Hot side per chunk into its
// own table set; observe, the Usage Profile and the trace as W chunk steps. Over the fakes and HostRig's real
// HostCache, each sweep against the W chunk steps it replaces.

#include <doctest/doctest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "../hostcache/host_cache_test.hpp"
#include "fakes.hpp"
#include "ttiom/placement/trace.hpp"

namespace {

using namespace ttiom::test::moe;
using Mode = ::ttiom::dense::Mode;
using Tier = ttiom::placement::Tier;
namespace placement = ::ttiom::placement;

constexpr int kS = 3;  // prefill.stream_slots

// A MoeStep over the fakes, prepared with sweep_tokens.
struct Rig {
    World world;
    placement::UsageProfile profile = load_profile();
    RecordingPolicy* policy = nullptr;
    std::unique_ptr<ttiom::MoeStep> step;

    explicit Rig(
        int sweep_tokens,
        std::vector<placement::CardPlacement> placements = {uniform(4)},
        ttiom::MoeOptions options = {},
        bool prepare = true) {
        auto p = std::make_unique<RecordingPolicy>(world, std::move(placements));
        policy = p.get();
        step = ttiom::moe::testing::make(make_backend(world), std::move(p), profile, nullptr, std::move(options));
        if (prepare) {
            ttiom::moe::testing::prepare(*step, kDecodeRows, kChunk, sweep_tokens);
        }
    }
    Driver driver() { return Driver{.step = *step, .world = &world}; }
};

std::vector<std::string> layer_log(const World& w, const std::string& prefix, int layer) {
    std::vector<std::string> out;
    const std::string p = prefix + " " + std::to_string(layer) + " ";
    for (const std::string& e : w.log) {
        if (e.rfind(p, 0) == 0) {
            out.push_back(e.substr(p.size()));
        }
    }
    return out;
}

std::size_t index_of(const std::vector<std::string>& log, const std::string& event) {
    return static_cast<std::size_t>(std::find(log.begin(), log.end(), event) - log.begin());
}

// Even experts 100 .. 126, a window that moves with the position: chunks overlap in their Offline Experts.
int sweep_pick(int, std::int64_t pos, int j) {
    return 100 + (2 * static_cast<int>(((pos / 16) + (std::int64_t{3} * j)) % 14));
}

// Expert 104 of every layer is Hot (slot 1), and every pick of layers 7 and 8.
int hot_slot(int layer, int expert) {
    if (layer == 7 || layer == 8) {
        return expert % 4;
    }
    return expert == 104 ? 1 : -1;
}

HostRig::Setup stream_setup() {
    HostRig::Setup s{
        .budget = hand_budget({{100, 2}, {12, 2}}, [](std::uint32_t i) { return static_cast<std::uint8_t>(i % 2); }),
        .records = {},
        .options = {.stream_slots = kS}};
    s.records = ttiom::test::hostcache::records(s.budget);
    return s;
}

bool same_picks(const std::vector<ttiom::HotPick>& a, const std::vector<ttiom::HotPick>& b) {
    return std::equal(a.begin(), a.end(), b.begin(), b.end(), [](const ttiom::HotPick& x, const ttiom::HotPick& y) {
        return x.row == y.row && x.expert == y.expert && x.slot == y.slot && x.weight == y.weight;
    });
}

void check_same(const ObservedStep& a, const ObservedStep& b) {
    CHECK(a.session == b.session);
    CHECK(a.phase == b.phase);
    CHECK(a.pos == b.pos);
    CHECK(a.tokens == b.tokens);
    CHECK(a.layer == b.layer);
    CHECK(a.experts == b.experts);
    CHECK(a.weights == b.weights);
    CHECK(a.on_device == b.on_device);
    CHECK(a.sessions == b.sessions);
    CHECK(a.positions == b.positions);
    CHECK(a.phases == b.phases);
    CHECK(a.tiers == b.tiers);
}

std::vector<placement::StepRecord> step_records(const std::filesystem::path& path) {
    std::vector<placement::StepRecord> out;
    placement::TraceReader reader(path);
    while (auto r = reader.next()) {
        if (auto* s = std::get_if<placement::StepRecord>(&*r)) {
            out.push_back(std::move(*s));
        }
    }
    return out;
}

// The rows of a prompt of `rows` rows: chunk c's first row and rows.
std::vector<std::pair<int, int>> chunks_of(int rows) {
    std::vector<std::pair<int, int>> c;
    for (int first = 0; first < rows; first += kChunk) {
        c.emplace_back(first, std::min(kChunk, rows - first));
    }
    return c;
}

}  // namespace

TEST_SUITE("sweep") {
    TEST_CASE("MOE sweep: prepare takes W_max − 1 table sets with the scan outputs, the Hot sums before the budget") {
        // uniform(4): the largest layer has 4 slots; the second initial() sees the budget less the scan outputs
        // (4 × kScanPerSlot) and, at sweep_tokens 3R, two more table sets (2 × 4 × kTablePerSlot).
        Rig three(3 * kChunk);
        CHECK(three.world.count("initial 1000000") == 1);
        CHECK(
            three.world.count("initial " + std::to_string(1'000'000 - (4 * kScanPerSlot) - (2 * 4 * kTablePerSlot))) ==
            1);
        CHECK(three.world.scan_sets == 3);
        CHECK(three.world.hot_sums == 3);
        CHECK(three.world.cold_max_rows == 3 * kChunk);
        CHECK(index_of(three.world.log, "make_device_work") < index_of(three.world.log, "budgets"));
        Rig one(kChunk);
        Rig plain(0);
        CHECK(one.world.log == plain.world.log);
        CHECK(one.world.count("initial " + std::to_string(1'000'000 - (4 * kScanPerSlot))) == 1);
        CHECK(one.world.scan_sets == 1);
        CHECK(one.world.hot_sums == 1);
        CHECK(one.world.cold_max_rows == kChunk);
        CHECK(one.world.cache_placement->slots == plain.world.cache_placement->slots);
        CHECK_THROWS_AS(Rig(kChunk + 32), std::invalid_argument);
        // A forced placement of 190 slots a layer fits 1,000,000 B with its scan outputs (40 × 190 × 100 + 190 ×
        // 1,000), not with two more table sets (+ 2 × 190 × 300).
        Rig fits(kChunk, {}, {.forced = uniform(190)});
        CHECK(fits.world.cache_placement.has_value());
        CHECK_THROWS_AS(Rig(3 * kChunk, {}, {.forced = uniform(190)}), std::invalid_argument);
    }

    TEST_CASE("MOE sweep: one Cold job a layer over the n rows, Offline Experts streamed once, ascending") {
        // W = 3, the last chunk 40 rows; expert 110 of every layer resident (the fill's, landed).
        constexpr int kRows = (2 * kChunk) + 40;
        std::optional<ttiom::HostCache::Digest> before;  // the residents after the sweep's begin
        HostRig::Setup s = stream_setup();
        s.options.host_residents = [&before](const ttiom::HostCache::Digest& d) { before = d; };
        HostRig r(std::move(s));
        std::vector<placement::Prefetch> fill;
        for (int l = 0; l < kLayers; ++l) {
            fill.push_back(
                {.id = static_cast<std::uint32_t>(l + 1), .layer = static_cast<std::uint16_t>(l), .expert = 110});
        }
        r.world.host_fill_loads = fill;
        r.prepare(4 * kChunk);
        r.land_fill(fill.size());
        r.world.slot = hot_slot;
        Driver d = r.driver();
        d.picks = sweep_pick;
        r.world.log.clear();
        d.sweep(0, kRows);
        CHECK(r.world.cold_runs.size() == kLayers - 2);  // layers 7 and 8 have no Cold pick
        for (const ColdRun& run : r.world.cold_runs) {
            CHECK(run.n_rows == kRows);
            CHECK(run.downs_first);
        }
        for (int l = 0; l < kLayers; ++l) {
            CAPTURE(l);
            std::set<int> offline;
            for (int row = 0; row < kRows; ++row) {
                for (int j = 0; j < kK; ++j) {
                    const int e = sweep_pick(l, row, j);
                    if (hot_slot(l, e) < 0 && e != 110) {
                        offline.insert(e);
                    }
                }
            }
            std::vector<std::string> want;
            for (const int e : offline) {
                want.push_back(std::to_string(e));
            }
            CHECK(layer_log(r.world, "wave_read", l) == want);      // each once, through the stream slots
            CHECK(layer_log(r.world, "reader_submit", l) == want);  // in ascending id
            CHECK(layer_log(r.world, "lease", l).empty());
            CHECK(r.world.count("cold_wait " + std::to_string(l)) == (l == 7 || l == 8 ? 0 : 1));  // one wait a layer
        }
        CHECK(r.world.count("stream 0") == std::size_t{kS} * (kLayers - 2));
        CHECK(r.world.count("end_stream 3") == kLayers - 2);
        REQUIRE(before.has_value());
        CHECK(before->count == kLayers);
        CHECK(r.cache->resident_digest() == *before);  // no resident slot changed
        for (int e = 100; e < 128; e += 2) {
            CHECK(r.cache->find(0, e).has_value() == (e == 110));  // a streamed expert leaves no map entry
        }
        for (const auto& slots : r.world.end_stream_slots) {
            for (const ttiom::HostSlot& h : slots) {
                CHECK(r.cache->state(h) == ttiom::HostCache::State::free);
            }
        }
        CHECK(r.policy->observed.size() == std::size_t{kLayers} * 3);
        CHECK(r.policy->ticks.empty());
        r.step->end_prompt(0);
        REQUIRE(r.policy->ticks.size() == 1);  // no tick in the sweep, one at end_prompt
        CHECK(r.policy->ticks.back().tokens == kRows);
        CHECK(r.policy->ticks.back().phase == placement::Phase::prefill);
    }

    TEST_CASE("MOE sweep: tables, Hot sums, Cold sums, observe and profile as W chunk steps") {
        constexpr int kRows = (2 * kChunk) + 40;
        HostRig a(stream_setup());
        HostRig b(stream_setup());
        a.prepare(4 * kChunk);
        b.prepare(4 * kChunk);
        a.world.slot = b.world.slot = hot_slot;
        // Rig a sweeps; after each cold_sum its staging must hold that chunk's rows of the layer's Cold sum, as
        // FakeCold computes it (Σ w (e + 1) over the row's picks off the device), and 0 in the padding rows.
        Driver da = a.driver();
        da.picks = sweep_pick;
        std::size_t writes = 0;
        da.after_cold_sum = [&](int layer, int c) {
            CAPTURE(layer);
            CAPTURE(c);
            const auto [first, rows] = chunks_of(kRows).at(static_cast<std::size_t>(c));
            const std::vector<float>& staging = a.world.staging.at(kChunk);
            for (int r = 0; r < kChunk; ++r) {
                std::vector<std::pair<int, float>> cold;
                for (int j = 0; r < rows && j < kK; ++j) {
                    const int e = sweep_pick(layer, first + r, j);
                    if (hot_slot(layer, e) < 0) {
                        cold.emplace_back(e, pick_weight(j));
                    }
                }
                CHECK(staging[static_cast<std::size_t>(r) * kDim] == cold_value(cold));
                CHECK(staging[(static_cast<std::size_t>(r) * kDim) + kDim - 1] == cold_value(cold));
            }
            for (std::size_t i = writes; i < a.world.cold_writes.size(); ++i) {
                const ColdWrite& w = a.world.cold_writes[i];
                CHECK(w.R == kChunk);
                CHECK((w.zero || w.first_row + w.rows <= rows));  // data only in the chunk's valid rows
            }
            if (layer == 8) {
                CHECK(a.world.cold_writes.size() == writes);  // all picks Hot, after a layer like it: nothing
            }
            writes = a.world.cold_writes.size();
        };
        a.world.log.clear();
        da.sweep(0, kRows);
        Driver db = b.driver();
        db.picks = sweep_pick;
        for (const auto& [first, rows] : chunks_of(kRows)) {
            db.run(Mode::Prefill, first, rows);
        }
        // Each layer's W table sets are written before its first enqueue, with chunk c's picks in set c.
        for (int l = 0; l < kLayers; ++l) {
            CAPTURE(l);
            const std::string L = std::to_string(l);
            const std::size_t last_write = index_of(a.world.log, "write_picks " + L + " set 2");
            REQUIRE(last_write < a.world.log.size());
            CHECK(index_of(a.world.log, "write_picks " + L) < last_write);
            CHECK(last_write < index_of(a.world.log, "enqueue " + L));
            CHECK(index_of(a.world.log, "enqueue " + L) < index_of(a.world.log, "enqueue " + L + " set 2"));
        }
        REQUIRE(a.world.write_picks.size() == b.world.write_picks.size());
        std::vector<const WritePicks*> by_chunk;  // b's in a's order: layer-major
        for (int l = 0; l < kLayers; ++l) {
            for (int c = 0; c < 3; ++c) {
                by_chunk.push_back(&b.world.write_picks[static_cast<std::size_t>((c * kLayers) + l)]);
            }
        }
        for (std::size_t i = 0; i < by_chunk.size(); ++i) {
            CAPTURE(i);
            const WritePicks& got = a.world.write_picks[i];
            CHECK(got.layer == by_chunk[i]->layer);
            CHECK(got.set == static_cast<int>(i % 3));
            CHECK(got.R == kChunk);
            CHECK(by_chunk[i]->R == kChunk);
            CHECK(same_picks(got.picks, by_chunk[i]->picks));
        }
        // hot(c) writes chunk c's Hot sum with set c, and combine(c) reads chunk c's.
        std::vector<std::tuple<int, int, int, int>> enqueued, want_enqueued;
        for (const Enqueue& e : a.world.enqueues) {
            enqueued.emplace_back(e.layer, e.set, e.sum_R, e.sum_chunk);
        }
        std::vector<std::string> combined, want_combined;
        for (const std::string& e : a.world.log) {
            if (e.rfind("combine ", 0) == 0) {
                combined.push_back(e);
            }
        }
        for (int l = 0; l < kLayers; ++l) {
            for (int c = 0; c < 3; ++c) {
                want_enqueued.emplace_back(l, c, kChunk, c);
                if (l < kLayers - 1 || c == 2) {  // after layer 39 only the last chunk's
                    want_combined.push_back("combine 64" + std::string(c == 0 ? "" : " set " + std::to_string(c)));
                }
            }
        }
        CHECK(enqueued == want_enqueued);
        CHECK(combined == want_combined);
        // observe and the Usage Profile: the W chunk steps' sequence, equal records.
        REQUIRE(a.policy->observed.size() == b.policy->observed.size());
        for (std::size_t i = 0; i < a.policy->observed.size(); ++i) {
            CAPTURE(i);
            check_same(a.policy->observed[i], b.policy->observed[i]);
        }
        for (std::uint16_t l = 0; l < kLayers; ++l) {
            const auto x = a.profile.counts(l);
            const auto y = b.profile.counts(l);
            CHECK(std::vector<std::uint64_t>(x.begin(), x.end()) == std::vector<std::uint64_t>(y.begin(), y.end()));
        }
        CHECK(a.step->counters().routed_picks == b.step->counters().routed_picks);
        CHECK(a.step->counters().hot_picks == b.step->counters().hot_picks);
    }

    TEST_CASE("MOE sweep: the trace's step records as W chunk steps, the layer times on the last chunk's") {
        constexpr int kRows = (3 * kChunk) + 20;  // W = 4, the last chunk 20 rows: still at R
        const std::filesystem::path pa = scratch_dir() / "sweep-a.trace", pb = scratch_dir() / "sweep-b.trace";
        placement::Config ca, cb;
        ca.trace = pa;
        cb.trace = pb;
        std::vector<placement::StepRecord> ra, rb;
        std::vector<placement::LayerTiming> last;
        {
            auto ta = placement::open_trace(ca, {40, 384, 6});
            auto tb = placement::open_trace(cb, {40, 384, 6});
            REQUIRE(ta);
            REQUIRE(tb);
            World wa, wb;
            placement::UsageProfile pfa = load_profile(), pfb = load_profile();
            auto sa = ttiom::moe::testing::make(
                make_backend(wa), std::make_unique<RecordingPolicy>(wa, std::vector{uniform(4)}), pfa, ta.get(), {});
            auto sb = ttiom::moe::testing::make(
                make_backend(wb), std::make_unique<RecordingPolicy>(wb, std::vector{uniform(4)}), pfb, tb.get(), {});
            ttiom::moe::testing::prepare(*sa, kDecodeRows, kChunk, 4 * kChunk);
            ttiom::moe::testing::prepare(*sb, kDecodeRows, kChunk, 4 * kChunk);
            wa.slot = wb.slot = hot_slot;
            wa.cold_run_ms = 1;
            Driver da{.step = *sa};
            da.sweep(0, kRows);
            last.assign(sa->last_step().begin(), sa->last_step().end());
            Driver db{.step = *sb};
            for (const auto& [first, rows] : chunks_of(kRows)) {
                db.run(Mode::Prefill, first, rows);
            }
            REQUIRE(wa.cold_writes.size() >= 2);
            // The last chunk's 20 rows, and its padding rows zeroed: e0_regions' rule.
            std::set<std::tuple<int, int, bool>> tail;
            for (std::size_t i = wa.cold_writes.size() - 2; i < wa.cold_writes.size(); ++i) {
                tail.emplace(wa.cold_writes[i].first_row, wa.cold_writes[i].rows, wa.cold_writes[i].zero);
            }
            CHECK(tail == std::set<std::tuple<int, int, bool>>{{0, 20, false}, {20, kChunk - 20, true}});
            CHECK(wa.write_picks.back().R == kChunk);  // a last chunk of ≤ 32 rows at R
            CHECK(wa.write_picks.back().set == 3);
            ta->flush();
            tb->flush();
            ra = step_records(pa);
            rb = step_records(pb);
        }
        REQUIRE(ra.size() == std::size_t{4} * kLayers);
        REQUIRE(ra.size() == rb.size());
        std::vector<placement::LayerTiming> sum(kLayers, placement::LayerTiming{0, 0, 0});
        for (std::size_t i = 0; i < ra.size(); ++i) {
            CAPTURE(i);
            const placement::StepRecord& x = ra[i];
            const placement::StepRecord& y = rb[i];
            CHECK(x.session == y.session);
            CHECK(x.phase == y.phase);
            CHECK(x.pos == y.pos);
            CHECK(x.tokens == y.tokens);
            CHECK(x.layer == y.layer);
            CHECK(x.flags == y.flags);
            CHECK(x.experts == y.experts);
            CHECK(x.weights == y.weights);
            CHECK(x.on_device == y.on_device);
            CHECK(x.tiers == y.tiers);
            const bool last_chunk = i >= std::size_t{3} * kLayers;
            if (!last_chunk) {
                CHECK(x.timing.layer_ms == 0.0f);
                CHECK(x.timing.cpu_ms == 0.0f);
                CHECK(x.timing.device_ms == 0.0f);
            }
            placement::LayerTiming& t = sum[x.layer];
            t.layer_ms += x.timing.layer_ms;
            t.cpu_ms += x.timing.cpu_ms;
            t.device_ms += x.timing.device_ms;
        }
        for (int l = 0; l < kLayers; ++l) {
            CAPTURE(l);
            CHECK(sum[l].layer_ms == last[l].layer_ms);
            CHECK(sum[l].cpu_ms == last[l].cpu_ms);
            CHECK(sum[l].layer_ms > 0.0f);
        }
        CHECK(sum[0].cpu_ms > 0.0f);
    }

    TEST_CASE("MOE sweep: a progress mark after each chunk's route and at each layer's cold") {
        int marks = 0;
        Rig rig(3 * kChunk, {uniform(4)}, {.step_progress = [&marks] { ++marks; }});
        rig.world.slot = hot_slot;
        Driver d = rig.driver();
        d.picks = sweep_pick;
        int routes = 0, seen = 0;
        d.after_route = [&](int) {
            ++routes;
            CHECK(marks == seen + 1);  // its readback proved the device ran A(L, c)
            seen = marks;
        };
        d.after_cold = [&](int) {
            CHECK(marks == seen + 1);
            seen = marks;
        };
        d.sweep(0, (2 * kChunk) + 10);
        CHECK(routes == 3 * kLayers);
        CHECK(marks == 4 * kLayers);
    }

    TEST_CASE("MOE sweep: with overlap off the one job starts in cold, after the device wait") {
        Rig rig(3 * kChunk, {uniform(4)}, {.overlap = false});
        rig.world.slot = hot_slot;
        Driver d = rig.driver();
        d.picks = sweep_pick;
        d.sweep(0, 3 * kChunk);
        REQUIRE(rig.world.cold_runs.size() == kLayers - 2);
        CHECK(rig.world.cold_runs[0].n_rows == 3 * kChunk);
        CHECK(index_of(rig.world.log, "wait_device") < index_of(rig.world.log, "cold_start 0"));
        CHECK(rig.world.count("cold_start 0") == 1);
    }

    TEST_CASE("MOE sweep: phases out of order are refused") {
        Rig rig(3 * kChunk);
        const std::vector<std::int32_t> tokens(static_cast<std::size_t>(3 * kChunk), 1);
        const ttiom::dense::Step s{
            .mode = Mode::Prefill, .tokens = tokens, .start_pos = 0, .logits = ttiom::dense::Logits::None};
        std::vector<std::int32_t> p(static_cast<std::size_t>(kChunk) * kK, 100);
        for (std::size_t i = 0; i < p.size(); ++i) {
            p[i] = 100 + static_cast<int>(i % kK);
        }
        const std::vector<float> w(p.size(), 0.5f);
        const std::vector<bfloat16> x(static_cast<std::size_t>(kChunk) * kDim, bfloat16(1.0f));
        const auto in = [&](int layer, int c, int chunks, int first_row, int rows = kChunk) {
            return ttiom::dense::MoeInput{
                .step = s,
                .layer = layer,
                .rows = rows,
                .k = kK,
                .picks = p,
                .weights = w,
                .x_host = [&x] { return std::span<const bfloat16>(x); },
                .chunk = c,
                .chunks = chunks,
                .first_row = first_row};
        };
        rig.step->begin(s);
        CHECK_THROWS_AS(rig.step->route(in(0, 0, 4, 0)), std::invalid_argument);  // more chunks than W_max
        CHECK_THROWS_AS(rig.step->route(in(0, 1, 3, kChunk)), std::logic_error);  // chunk 1 first
        rig.step->route(in(0, 0, 3, 0));
        CHECK_THROWS_AS(rig.step->route(in(0, 1, 3, kChunk + 1)), std::logic_error);  // not contiguous
        CHECK_THROWS_AS(rig.step->cold_sum(in(0, 0, 3, 0)), std::logic_error);        // before cold
        CHECK_THROWS_AS(rig.step->cold(in(0, 2, 3, 2 * kChunk)), std::logic_error);   // before the last route
        rig.step->route(in(0, 1, 3, kChunk));
        rig.step->route(in(0, 2, 3, 2 * kChunk));
        CHECK_THROWS_AS(rig.step->route(in(1, 0, 3, 0)), std::logic_error);  // layer 0 had no cold
        rig.step->cold(in(0, 2, 3, 2 * kChunk));
        rig.step->cold_sum(in(0, 0, 3, 0));
        CHECK_THROWS_AS(rig.step->cold_sum(in(0, 1, 3, kChunk, 10)), std::logic_error);  // not its rows
        CHECK_THROWS_AS(rig.step->cold_sum(in(1, 1, 3, kChunk)), std::logic_error);      // layer 1 had no cold
        rig.step->route(in(1, 0, 3, 0));
        CHECK_THROWS_AS(rig.step->cold_sum(in(0, 0, 3, 0)), std::logic_error);  // layer 1's job may write y
        rig.step->cold_sum(in(0, 1, 3, kChunk));
    }
}
