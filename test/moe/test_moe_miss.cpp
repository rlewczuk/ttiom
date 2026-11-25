// SPDX-License-Identifier: Apache-2.0

// MOE's miss path (005-SSD-STREAMING/HOST-TIER/OFFLINE-MISS/LEASES, WAVES): the split, the skip hook, leases, demand
// reads, waves, end_waves, the release and the counters, over the real HostCache behind a logging seam (HostRig).

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <initializer_list>
#include <iterator>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "../hostcache/host_cache_test.hpp"
#include "fakes.hpp"
#include "moe/adapters.hpp"

namespace hc = ::ttiom::test::hostcache;
using ttiom::reader::ByteClass;
using ttiom::reader::Priority;
using ttiom::reader::ReadRequest;
using ttiom::reader::ReadResult;

namespace {

ReadRequest request(std::vector<std::byte>& dst, std::uint64_t offset, ByteClass cls, bool& done, ReadResult& got) {
    return {
        .range = {static_cast<std::uint32_t>(ttiom::reader::Pack::host), offset, 4096},
        .dst = dst,
        .priority = cls == ByteClass::demand ? Priority::demand : Priority::prefetch,
        .cls = cls,
        .done = [&done, &got](const ReadResult& r) {
            done = true;
            got = r;
        }};
}

}  // namespace

TEST_CASE("MOE: DemandReads records demand-class results by destination before the done; take works once") {
    hc::FakeReads inner;
    inner.set_lanes(3);
    ttiom::moe::DemandReads reads(inner);
    CHECK(reads.lanes(ttiom::reader::Pack::host) == 3);
    std::vector<std::byte> a(4096), b(4096), c(4096);
    bool a_done = false, b_done = false, c_done = false;
    ReadResult a_got{}, b_got{}, c_got{};
    const auto ta = reads.submit(request(a, 0, ByteClass::demand, a_done, a_got));
    const auto tb = reads.submit(request(b, 4096, ByteClass::fill, b_done, b_got));
    const auto tc = reads.submit(request(c, 8192, ByteClass::prefetch, c_done, c_got));
    CHECK(inner.submitted().size() == 3);
    CHECK_FALSE(reads.take(a.data()).has_value());  // not done yet

    reads.raise(tb, Priority::demand);  // a join passes through
    CHECK(inner.raised() == std::vector<std::pair<ttiom::reader::Ticket, Priority>>{{tb, Priority::demand}});
    CHECK(reads.cancel(tc));
    CHECK(inner.cancelled() == std::vector<ttiom::reader::Ticket>{tc});

    inner.complete(ta, ReadResult::Status::done, 4000, 0.75, 2.25);
    CHECK(a_done);
    CHECK(a_got.bytes == 4000);
    const std::optional<ReadResult> r_opt = reads.take(a.data());
    REQUIRE(r_opt.has_value());
    const auto& r = *r_opt;  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
    CHECK(r.ticket == ta);
    CHECK(r.status == ReadResult::Status::done);
    CHECK(r.bytes == 4000);
    CHECK(r.queue_ms == 0.75);
    CHECK(r.read_ms == 2.25);
    CHECK_FALSE(reads.take(a.data()).has_value());  // taken once

    inner.complete(tb);
    inner.complete(tc, ReadResult::Status::cancelled);
    CHECK(b_done);
    CHECK(c_done);
    CHECK_FALSE(reads.take(b.data()).has_value());  // fill and prefetch reads are not recorded
    CHECK_FALSE(reads.take(c.data()).has_value());

    // Recorded before the done runs: a done that takes its own result finds it.
    bool seen = false;
    std::optional<ReadResult> inside;
    ReadRequest q = request(a, 0, ByteClass::demand, seen, a_got);
    q.done = [&](const ReadResult&) { inside = reads.take(a.data()); };
    const auto t = reads.submit(std::move(q));
    inner.complete(t, ReadResult::Status::failed);
    REQUIRE(inside.has_value());
    CHECK(inside->status == ReadResult::Status::failed);  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
}

namespace {

using namespace ttiom::test::moe;
using Mode = ::ttiom::dense::Mode;
using Tier = ttiom::placement::Tier;
using State = ttiom::HostCache::State;

std::uint64_t offset_of(int layer, int expert) { return ((std::uint64_t(layer) * 384) + expert) * 12288; }

std::vector<ttiom::placement::Prefetch> loads(std::initializer_list<std::pair<int, int>> experts) {
    std::vector<ttiom::placement::Prefetch> out;
    std::uint32_t id = 1000;
    for (const auto& [l, e] : experts) {
        out.push_back(
            {.id = id++, .layer = static_cast<std::uint16_t>(l), .expert = static_cast<ttiom::placement::Expert>(e)});
    }
    return out;
}

std::size_t index_in(const std::vector<std::string>& log, const std::string& e) {
    return static_cast<std::size_t>(std::find(log.begin(), log.end(), e) - log.begin());
}
std::size_t first_with(const std::vector<std::string>& log, const std::string& prefix) {
    return static_cast<std::size_t>(
        std::find_if(log.begin(), log.end(), [&](const std::string& e) { return e.rfind(prefix, 0) == 0; }) -
        log.begin());
}
std::vector<std::string> with(const std::vector<std::string>& log, const std::string& prefix) {
    std::vector<std::string> out;
    std::copy_if(
        log.begin(), log.end(), std::back_inserter(out), [&](const std::string& e) { return e.rfind(prefix, 0) == 0; });
    return out;
}

// The tiers RecordingPolicy saw at a layer in its n-th step (0-based).
const ObservedStep& observed(const HostRig& rig, int step, int layer) {
    return rig.policy->observed.at((static_cast<std::size_t>(step) * kLayers) + layer);
}

// Picks of layers 0 and 39 from `mixed`; every other layer picks expert 10 six times (device).
Picks edge_layers(const std::vector<int>& mixed) {
    return [mixed](int layer, std::int64_t, int j) { return layer == 0 || layer == 39 ? mixed.at(j) : 10; };
}

}  // namespace

TEST_CASE("MOE miss: the rig's fill makes residents; a step over them all resident reads nothing") {
    HostRig rig({130, 2}, {130, 2});
    std::vector<ttiom::placement::Prefetch> fill;
    for (int l = 0; l < kLayers; ++l) {
        for (int j = 0; j < kK; ++j) {
            fill.push_back(
                {.id = static_cast<std::uint32_t>(1 + fill.size()),
                 .layer = static_cast<std::uint16_t>(l),
                 .expert = static_cast<ttiom::placement::Expert>(100 + j)});
        }
    }
    rig.world.host_fill_loads = fill;
    rig.prepare();
    rig.land_fill(fill.size());
    Driver d = rig.driver();
    d.picks = [](int, std::int64_t, int j) { return 100 + j; };
    d.run(Mode::Decode, 0, 1);
    for (int l = 0; l < kLayers; ++l) {
        for (int j = 0; j < kK; ++j) {
            const ttiom::HostSlot s = ttiom::test::hostcache::must(rig.cache->find(l, 100 + j));
            CHECK(rig.cache->state(s) == State::resident);
        }
        CHECK(observed(rig, 0, l).tiers == std::vector<Tier>(kK, Tier::host));
    }
    CHECK(with(rig.world.log, "lease").empty());
    CHECK(with(rig.world.log, "demand").empty());
    CHECK(rig.submits(ByteClass::demand) == 0);
    CHECK(rig.world.count("end_waves 0") == kLayers);
    CHECK(rig.step->counters().host_picks == kLayers * kK);
    CHECK(rig.step->counters().offline_picks == 0);
}

TEST_CASE("MOE miss: the split per distinct expert, touch and the hook before the first lease and read") {
    // Layers 0 and 39 pick 10 (device), 20 (resident), 21 (loading: its fill read stays open), 30, 40 and 41
    // (offline); the next step 30 again (lingering), and 42, 43 (offline). Even experts are class 0, odd class 1.
    HostRig rig;
    rig.world.slot = [](int, int e) { return e == 10 ? 0 : -1; };
    rig.world.host_fill_loads = loads({{0, 20}, {39, 20}, {0, 21}, {39, 21}});
    rig.prepare();
    rig.land_fill(
        4, [](const ttiom::FileRange& r) { return r.offset == offset_of(0, 21) || r.offset == offset_of(39, 21); });
    ttiom::moe::detail::Access::set_skip_hook(*rig.step, [&rig](const ttiom::dense::MoeInput& in, auto, auto) {
        rig.world.add("hook " + std::to_string(in.layer));
    });
    rig.world.on_cold_wait = [&rig](int) { rig.complete_demands(); };
    Driver d = rig.driver();
    d.picks = edge_layers({10, 20, 21, 30, 40, 41});
    d.run(Mode::Decode, 0, 1);
    const std::size_t fill_raises = rig.reads.raised().size();
    for (const int l : {0, 39}) {
        CAPTURE(l);
        const ObservedStep& s = observed(rig, 0, l);
        CHECK(
            s.tiers ==
            std::vector<Tier>{Tier::device, Tier::host, Tier::host, Tier::offline, Tier::offline, Tier::offline});
        CHECK(s.on_device == std::vector<std::uint8_t>{1, 0, 0, 0, 0, 0});
        const std::string L = std::to_string(l) + " ";
        CHECK(rig.world.count("demand " + L + "21") == 1);  // the join
        CHECK(rig.world.count("lease " + L + "30") == 1);
        CHECK(rig.world.count("demand " + L + "30") == 1);
        CHECK(rig.world.count("lease " + L + "20") == 0);
        CHECK(rig.world.count("demand " + L + "20") == 0);
    }
    for (int l = 1; l < 39; ++l) {
        CHECK(observed(rig, 0, l).tiers == std::vector<Tier>(kK, Tier::device));
    }
    CHECK(rig.submits(ByteClass::demand) == 6);  // the leases' reads; the joins submit nothing
    CHECK(fill_raises >= 1);                     // a join raises the fill's read

    rig.world.log.clear();
    d.picks = edge_layers({10, 20, 21, 30, 42, 43});
    d.run(Mode::Decode, 1, 1);
    const auto& log = rig.world.log;
    for (const int l : {0, 39}) {
        CAPTURE(l);
        CHECK(
            observed(rig, 1, l).tiers ==
            std::vector<Tier>{Tier::device, Tier::host, Tier::host, Tier::host, Tier::offline, Tier::offline});
        const std::string L = std::to_string(l) + " ";
        CHECK(rig.world.count("touch " + L + "30") == 1);
        CHECK(rig.world.count("lease " + L + "30") == 0);
        CHECK(index_in(log, "touch " + L + "30") < index_in(log, "hook " + std::to_string(l)));
        CHECK(index_in(log, "hook " + std::to_string(l)) < index_in(log, "lease " + L + "42"));
        CHECK(index_in(log, "lease " + L + "43") < index_in(log, "demand " + L + "42"));
    }
    CHECK(index_in(log, "hook 0") < first_with(log, "lease"));
    CHECK(index_in(log, "hook 0") < first_with(log, "demand"));
    CHECK(rig.submits(ByteClass::demand) == 6 + 4);  // 30 was lingering: no read
    const auto c = rig.step->counters();
    CHECK(c.routed_picks == 2 * kLayers * kK);
    CHECK(c.hot_picks == 2 * ((38 * kK) + 2));
    CHECK(c.host_picks == (2 * 2) + (3 * 2));  // 20, 21; then 20, 21, 30; at 2 layers
    CHECK(c.offline_picks == 2 * 3 + 2 * 2);
    CHECK(rig.step->counters(0).host_picks == c.host_picks);
    CHECK(rig.step->counters(0).offline_picks == c.offline_picks);
}

TEST_CASE("MOE miss: a 32-row step leases its Offline Experts in ascending id, one demand read each") {
    HostRig rig;
    rig.world.on_cold_wait = [&rig](int) { rig.complete_demands(); };
    rig.prepare();
    Driver d = rig.driver();
    d.picks = [](int, std::int64_t pos, int j) { return 209 - static_cast<int>((pos + j) % 10); };  // 200..209
    d.run(Mode::Decode, 0, 32);
    for (int l = 0; l < kLayers; ++l) {
        CAPTURE(l);
        std::vector<std::string> want;
        for (int e = 200; e < 210; ++e) {
            want.push_back("lease " + std::to_string(l) + " " + std::to_string(e));
            CHECK(rig.world.count("demand " + std::to_string(l) + " " + std::to_string(e)) == 1);
        }
        CHECK(with(rig.world.log, "lease " + std::to_string(l) + " ") == want);
        CHECK(std::count(observed(rig, 0, l).tiers.begin(), observed(rig, 0, l).tiers.end(), Tier::offline) == 32 * kK);
    }
    CHECK(rig.submits(ByteClass::demand) == 10 * kLayers);
    CHECK(rig.step->counters().offline_picks == 32 * kK * kLayers);
}

namespace {

using Pairs = std::vector<std::pair<int, int>>;

// The record each expert's Cold picks carry at a run, by expert.
const std::byte* record_of(const ColdRun& run, int expert) {
    const auto it =
        std::find_if(run.picks.begin(), run.picks.end(), [expert](const auto& p) { return p.expert == expert; });
    REQUIRE(it != run.picks.end());
    return it->record;
}

// Every layer's waves of `want` (after, expert): in the job's WaveReads, each wave's picks on its after's record and
// read after its after's last down block, then submitted; end_waves with `last` (expert, its chain's first expert).
void check_waves(const HostRig& rig, const Pairs& want, const Pairs& last) {
    const auto& log = rig.world.log;
    REQUIRE(rig.world.cold_runs.size() == kLayers);
    REQUIRE(rig.world.end_waves_last.size() == kLayers);
    for (int l = 0; l < kLayers; ++l) {
        CAPTURE(l);
        const ColdRun& run = rig.world.cold_runs[static_cast<std::size_t>(l)];
        CHECK(run.waves == want);
        const std::string L = std::to_string(l) + " ";
        for (const auto& [after, expert] : want) {
            CAPTURE(expert);
            CHECK(record_of(run, expert) == record_of(run, after));
            CHECK(rig.world.count("wave_read " + L + std::to_string(expert)) == 1);
            const std::size_t down = index_in(log, "down_done " + L + std::to_string(after));
            const std::size_t read = index_in(log, "wave_read " + L + std::to_string(expert));
            const std::size_t submit = index_in(log, "reader_submit " + L + std::to_string(expert));
            CHECK(down < read);
            CHECK(read < submit);
            CHECK(submit < log.size());
        }
        const auto& got = rig.world.end_waves_last[static_cast<std::size_t>(l)];
        REQUIRE(got.size() == last.size());
        for (std::size_t i = 0; i < last.size(); ++i) {
            CHECK(got[i].second.layer == l);
            CHECK(got[i].second.expert == last[i].first);
            CHECK(got[i].first.data == record_of(run, last[i].second));
        }
    }
    CHECK(with(log, "wave_read").size() == want.size() * kLayers);
    CHECK(with(log, "reader_submit").size() == want.size() * kLayers);
}

}  // namespace

TEST_CASE("MOE miss: waves read each later expert into the slot its after frees, after its last down block") {
    SUBCASE("one class: a 2-slot reserve for 6 Offline Experts, ties to the lower id") {
        HostRig rig({2, 2}, {12, 2});
        rig.world.on_cold_wait = [&rig](int) { rig.complete_demands(); };
        rig.prepare();
        Driver d = rig.driver();
        d.picks = [](int, std::int64_t, int j) { return 60 - (2 * j); };  // 50 .. 60, class 0
        d.run(Mode::Decode, 0, 1);
        // The profile's heat is all equal: wave 1 is 50, 52; wave 2 54 -> 50's slot, 56 -> 52's; wave 3 58, 60.
        check_waves(rig, {{50, 54}, {52, 56}, {54, 58}, {56, 60}}, {{58, 50}, {60, 52}});
        // 54's lease gives none: it and the rest go in waves.
        CHECK(with(rig.world.log, "lease 0 ") == std::vector<std::string>{"lease 0 50", "lease 0 52", "lease 0 54"});
        CHECK(rig.submits(ByteClass::demand) == 6 * kLayers);
        CHECK(rig.step->counters().offline_picks == kK * kLayers);
    }
    SUBCASE("two classes, each planned alone; a first-wave slot no wave reuses is not in end_waves") {
        HostRig rig({2, 2}, {2, 2});
        rig.world.on_cold_wait = [&rig](int) { rig.complete_demands(); };
        rig.prepare();
        Driver d = rig.driver();
        d.picks = [](int, std::int64_t, int j) { return std::array{53, 54, 50, 51, 55, 52}.at(j); };
        d.run(Mode::Decode, 0, 1);
        // Class 0 leases 50, 52 and reads 54 into 50's slot; class 1 leases 51, 53 and reads 55 into 51's.
        check_waves(rig, {{50, 54}, {51, 55}}, {{54, 50}, {55, 51}});
    }
}

TEST_CASE("MOE miss: a 32-row step with waves reads each distinct Offline Expert once") {
    HostRig rig({3, 3}, {3, 3});
    rig.world.on_cold_wait = [&rig](int) { rig.complete_demands(); };
    rig.prepare();
    Driver d = rig.driver();
    d.picks = [](int, std::int64_t pos, int j) { return 209 - static_cast<int>((pos + j) % 10); };  // 200..209
    d.run(Mode::Decode, 0, 32);
    for (int l = 0; l < kLayers; ++l) {
        CAPTURE(l);
        const std::string L = std::to_string(l) + " ";
        for (int e = 200; e < 210; ++e) {
            const std::string E = L + std::to_string(e);
            CHECK(rig.world.count("wave_read " + E) <= 1);
            CHECK(rig.world.count("demand " + E) + rig.world.count("reader_submit " + E) == 1);
        }
        CHECK(
            rig.world.cold_runs.at(static_cast<std::size_t>(l)).waves ==
            Pairs{{200, 206}, {202, 208}, {201, 207}, {203, 209}});
        CHECK_FALSE(rig.world.cold_runs.at(static_cast<std::size_t>(l)).downs_first);  // gate + up first, as before
    }
    CHECK(rig.submits(ByteClass::demand) == 10 * kLayers);
    CHECK(rig.step->counters().offline_picks == 32 * kK * kLayers);
}

TEST_CASE("MOE miss: 32 Sessions over 20 Offline Experts in a 4-slot reserve: each read once, no slot reused early") {
    HostRig::Setup setup{
        .budget = hand_budget({{4, 4}}, [](std::uint32_t) { return std::uint8_t{0}; }),
        .records = {},
    };
    setup.records = ttiom::test::hostcache::records(setup.budget);
    HostRig rig(std::move(setup));
    rig.world.on_cold_wait = [&rig](int) { rig.complete_demands(); };
    rig.prepare();
    Driver d = rig.driver();
    // Session r's row (at 100 + r) picks 200 + (r + 3j) mod 20: all 20 over the 32 rows.
    d.picks = [](int, std::int64_t pos, int j) { return 200 + static_cast<int>((pos + (3 * j)) % 20); };
    std::vector<Row> rows;
    for (int r = 0; r < 32; ++r) {
        rows.push_back({r, 100 + r, Mode::Decode});
    }
    d.run_rows(rows);
    const auto& log = rig.world.log;
    REQUIRE(rig.world.cold_runs.size() == kLayers);
    for (int l = 0; l < kLayers; ++l) {
        CAPTURE(l);
        const std::string L = std::to_string(l) + " ";
        const ColdRun& run = rig.world.cold_runs[static_cast<std::size_t>(l)];
        CHECK(run.waves.size() == 16);  // 4 leased, 16 in waves
        for (int e = 200; e < 220; ++e) {
            CHECK(
                rig.world.count("demand " + L + std::to_string(e)) +
                    rig.world.count("reader_submit " + L + std::to_string(e)) ==
                1);
        }
        for (const auto& [after, expert] : run.waves) {
            CAPTURE(expert);
            CHECK(record_of(run, expert) == record_of(run, after));  // its after's slot
            const std::size_t down = index_in(log, "down_done " + L + std::to_string(after));
            const std::size_t read = index_in(log, "wave_read " + L + std::to_string(expert));
            const std::size_t submit = index_in(log, "reader_submit " + L + std::to_string(expert));
            CHECK(down < read);  // the slot is reused only after its expert's last down block
            CHECK(read < submit);
            CHECK(submit < log.size());
        }
    }
    CHECK(rig.submits(ByteClass::demand) == 20 * kLayers);
}

TEST_CASE("MOE miss: a failed wave read ends the step after the layer's wait, before any L3 write") {
    for (const auto status : {ReadResult::Status::failed, ReadResult::Status::cancelled}) {
        CAPTURE(static_cast<int>(status));
        HostRig rig({2, 2}, {12, 2});
        rig.world.on_cold_wait = [&rig](int) { rig.complete_demands(); };
        rig.world.on_arrival = [&rig, status](int layer, int) {
            for (const auto& q : rig.reads.submitted()) {  // 58's wave read fails at layer 2; the others land
                const bool bad = layer == 2 && q.range.offset == offset_of(2, 58);
                rig.reads.try_complete(q.ticket, bad ? status : ReadResult::Status::done);
            }
        };
        rig.prepare();
        Driver d = rig.driver();
        d.picks = [](int, std::int64_t, int j) { return 50 + (2 * j); };
        try {
            d.run(Mode::Decode, 0, 1);
            FAIL("no error");
        } catch (const std::runtime_error& e) {
            CHECK(
                std::string(e.what()) == std::string("MoeStep: layer 2 expert 58: its demand read failed (") +
                                             (status == ReadResult::Status::failed ? "failed" : "cancelled") + ")");
        }
        const auto& log = rig.world.log;
        REQUIRE(log.size() >= 2);
        CHECK(log[log.size() - 2] == "cold_wait 2");
        CHECK(log.back() == "pause");  // no end_waves, no write_cold of layer 2
        CHECK(rig.world.count("write_cold 32") == 2);
        CHECK(rig.world.count("end_waves 2") == 2);
    }
}

TEST_CASE("MOE miss: a failed leased read is reported when the wave read into its slot lands") {
    HostRig rig({2, 2}, {12, 2});
    rig.world.on_cold_wait = [&rig](int layer) {
        for (const auto& q : rig.reads.submitted()) {  // 50's read fails at layer 2; 54's into its slot lands
            const bool bad = layer == 2 && q.range.offset == offset_of(2, 50);
            rig.reads.try_complete(q.ticket, bad ? ReadResult::Status::failed : ReadResult::Status::done);
        }
    };
    rig.prepare();
    Driver d = rig.driver();
    d.picks = [](int, std::int64_t, int j) { return 50 + (2 * j); };
    try {
        d.run(Mode::Decode, 0, 1);
        FAIL("no error");
    } catch (const std::runtime_error& e) {
        CHECK(std::string(e.what()) == "MoeStep: layer 2 expert 50: its demand read failed (failed)");
    }
    CHECK(rig.world.count("wave_read 2 54") == 1);
    CHECK(rig.world.log.back() == "pause");
}

namespace {

ttiom::perf::Breakdown::Clock::time_point g_wave_now{};
ttiom::perf::Breakdown::Clock::time_point fake_wave_now() { return g_wave_now; }

}  // namespace

TEST_CASE("MOE miss: the demand counts include every wave read") {
    ttiom::perf::Breakdown bd({.timed = false, .now = &fake_wave_now});
    HostRig rig({2, 2}, {12, 2}, ttiom::MoeOptions{.breakdown = &bd});
    rig.world.now = [] { return g_wave_now; };
    rig.world.slot = [](int layer, int) { return layer == 39 ? -1 : 0; };  // layer 39 alone has a Cold job
    rig.world.on_cold_wait = [&rig](int) { rig.complete_demands(ReadResult::Status::done, 0.25, 3.5); };
    rig.world.on_arrival = [&rig](int, int) { rig.complete_demands(ReadResult::Status::done, 0.75, 2.0); };
    rig.prepare();
    Driver d = rig.driver();
    d.picks = [](int, std::int64_t, int j) { return 50 + (2 * j); };
    d.run(Mode::Decode, 0, 1);
    REQUIRE(rig.world.cold_runs.size() == 1);
    CHECK(rig.world.cold_runs[0].waves.size() == 4);
    const ttiom::perf::Totals& t = bd.totals();
    CHECK(t.demand_reads == 6);         // 2 leased, 4 in waves
    CHECK(t.demand_bytes == 6 * 4096);  // class 0's whole 4 KiB slots
    CHECK(t.demand_queue_ms == doctest::Approx((2 * 0.25) + (4 * 0.75)));
    CHECK(t.demand_read_ms == doctest::Approx((2 * 3.5) + (4 * 2.0)));
}

TEST_CASE("MOE miss: with step_progress, waves reusing the leased slots under async reads end the poll and mark") {
    // MXFP4-KERNEL R1-1: wait_cold polls the leased slots' marks while the job's waves clear and set them again (a
    // 2-slot reserve for 6 Offline Experts at every layer), the reads landing from FakeReads' completer threads and the
    // waves running on FakeCold's own thread, as on the pool. A poll that never ends is rescued after 10 s (the marks
    // read as set), so a broken poll fails the checks instead of hanging; one still running 5 s later aborts.
    for (const bool refused : {false, true}) {
        CAPTURE(refused);
        std::atomic<std::size_t> marks{0};
        HostRig rig({2, 2}, {12, 2}, ttiom::MoeOptions{.step_progress = [&marks] { marks.fetch_add(1); }});
        rig.world.cold_async_waves = true;
        rig.world.on_arrival = nullptr;
        if (refused) {
            rig.world.refuse_wave_read = [](int layer, int expert) { return layer == 2 && expert == 58; };
        }
        rig.reads.start_completer(refused ? 42 : 41);
        rig.prepare();
        Driver d = rig.driver();
        d.picks = [](int, std::int64_t, int j) { return 60 - (2 * j); };  // 50 .. 60, class 0
        std::atomic<bool> ended{false};
        bool rescued = false;
        std::thread rescue([&] {
            const auto give_up = std::chrono::steady_clock::now() + std::chrono::seconds(10);
            while (!ended.load() && std::chrono::steady_clock::now() < give_up) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            if (!ended.load()) {
                rescued = true;
                rig.world.force_landed.store(true);
            }
            // A poll the set marks do not end (it waits for more landings than its marks can show) cannot be
            // rescued: end the process with the reason rather than hang until ctest's timeout.
            const auto last = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (!ended.load() && std::chrono::steady_clock::now() < last) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            if (!ended.load()) {
                std::fputs("MOE miss: the step never ended: wait_cold's poll hangs\n", stderr);
                std::abort();
            }
        });
        std::string error;
        try {
            d.run(Mode::Decode, 0, 1);
        } catch (const std::exception& e) {
            error = e.what();
        }
        ended = true;
        rescue.join();
        CHECK_FALSE(rescued);
        const int layers = refused ? 3 : kLayers;                 // a refused wave ends the step after its layer's wait
        CHECK(marks.load() >= static_cast<std::size_t>(layers));  // each layer's poll saw its leased reads land
        if (refused) {
            CHECK(error == "MoeStep: layer 2 expert 58: its demand read failed (failed)");
            CHECK(rig.world.count("write_cold 32") == 2);
        } else {
            CHECK(error.empty());
            CHECK(rig.world.count("write_cold 32") == kLayers);
            CHECK(rig.submits(ByteClass::demand) == 6 * kLayers);
        }
        for (int l = 0; l < layers; ++l) {
            CAPTURE(l);
            for (const int e : {54, 56, 58, 60}) {
                CHECK(rig.world.count("wave_read " + std::to_string(l) + " " + std::to_string(e)) == 1);
            }
        }
        rig.reads.stop_completer();
    }
}

TEST_CASE("MOE miss: a pick the hook skips gets no Hot entry, Cold pick, lease or read; other tiers are refused") {
    HostRig rig;
    rig.world.slot = [](int, int e) { return e == 10 ? 0 : -1; };
    rig.world.on_cold_wait = [&rig](int) { rig.complete_demands(); };
    rig.prepare();
    Driver d = rig.driver();
    d.picks = [](int, std::int64_t, int j) { return std::array{10, 40, 41, 40, 42, 44}.at(j); };
    ttiom::moe::detail::Access::set_skip_hook(
        *rig.step, [](const ttiom::dense::MoeInput& in, std::span<Tier> t, std::span<const std::uint8_t> wait) {
            CHECK(std::vector<std::uint8_t>(wait.begin(), wait.end()) == std::vector<std::uint8_t>{0, 1, 1, 1, 1, 1});
            if (in.layer == 3) {
                t[0] = Tier::skipped;  // the device pick
                t[1] = Tier::skipped;  // one of 40's two picks
                t[2] = Tier::skipped;  // 41's only pick
            }
        });
    d.run(Mode::Decode, 0, 1);
    // observe and the trace see the split's true tiers (OFFLINE-SKIP Decision 1).
    CHECK(
        observed(rig, 0, 3).tiers ==
        std::vector<Tier>{Tier::device, Tier::offline, Tier::offline, Tier::offline, Tier::offline, Tier::offline});
    CHECK(observed(rig, 0, 3).on_device == std::vector<std::uint8_t>{1, 0, 0, 0, 0, 0});
    CHECK(rig.world.count("lease 3 41") == 0);
    CHECK(rig.world.count("lease 3 40") == 1);  // its other pick is not skipped
    CHECK(rig.world.count("lease 4 41") == 1);
    const auto& hot = rig.world.write_picks.at(3);
    REQUIRE(hot.layer == 3);
    CHECK(hot.picks.empty());
    const ColdRun& run = rig.world.cold_runs.at(3);
    REQUIRE(run.layer == 3);
    std::vector<int> cold;
    cold.reserve(run.picks.size());
    for (const auto& p : run.picks) {
        cold.push_back(p.expert);
    }
    CHECK(cold == std::vector<int>{40, 42, 44});
    const auto c = rig.step->counters();
    CHECK(c.routed_picks == kLayers * kK);
    CHECK(c.hot_picks == kLayers - 1);
    CHECK(c.offline_picks == (kLayers * 5) - 2);
    CHECK(c.skipped_picks == 3);  // hot + host + offline + skipped = routed

    ttiom::moe::detail::Access::set_skip_hook(
        *rig.step, [](const ttiom::dense::MoeInput&, std::span<Tier> t, auto) { t[1] = Tier::host; });
    try {
        d.run(Mode::Decode, 1, 1);
        FAIL("no error");
    } catch (const std::logic_error& e) {
        CHECK(
            std::string(e.what()) ==
            "MoeStep: layer 0 expert 40: the skip hook changed a tier to another than skipped");
    }
}

TEST_CASE("MOE miss: a failed demand read ends the step after the layer's wait, before any L3 write") {
    for (const auto status : {ReadResult::Status::failed, ReadResult::Status::cancelled}) {
        CAPTURE(static_cast<int>(status));
        HostRig rig;
        rig.world.on_cold_wait = [&rig, status](int layer) {
            if (layer == 2) {
                // 42's read fails; the others land.
                for (const auto& q : rig.reads.submitted()) {
                    rig.reads.try_complete(
                        q.ticket, q.range.offset == offset_of(2, 42) ? status : ReadResult::Status::done);
                }
            } else {
                rig.complete_demands();
            }
        };
        rig.prepare();
        Driver d = rig.driver();
        d.picks = [](int, std::int64_t, int j) { return 40 + j; };
        try {
            d.run(Mode::Decode, 0, 1);
            FAIL("no error");
        } catch (const std::runtime_error& e) {
            CHECK(
                std::string(e.what()) == std::string("MoeStep: layer 2 expert 42: its demand read failed (") +
                                             (status == ReadResult::Status::failed ? "failed" : "cancelled") + ")");
        }
        const auto& log = rig.world.log;
        REQUIRE(log.size() >= 2);
        CHECK(log[log.size() - 2] == "cold_wait 2");
        CHECK(log.back() == "pause");  // no end_waves, no write_cold of layer 2
        CHECK(rig.world.count("write_cold 32") == 2);
        CHECK(rig.world.count("end_waves 0") == 2);
    }
}

TEST_CASE("MOE miss: end_waves with an empty span once per layer, also with no Offline pick") {
    HostRig rig;
    rig.world.on_cold_wait = [&rig](int) { rig.complete_demands(); };
    rig.prepare();
    Driver d = rig.driver();
    rig.world.slot = [](int layer, int) { return layer % 3 == 0 ? 0 : -1; };  // every third layer has no Cold job
    d.run(Mode::Decode, 0, 1);
    CHECK(rig.world.count("end_waves 0") == kLayers);
    CHECK(rig.world.cold_runs.size() == kLayers - 14);
    for (const ColdRun& run : rig.world.cold_runs) {
        CHECK(run.waves.empty());  // within the free reserve: no wave reads
    }
    const auto& log = rig.world.log;
    for (int l = 0; l < kLayers; l += 3) {
        const std::size_t observe = index_in(log, "observe " + std::to_string(l));
        REQUIRE(observe + 1 < log.size());
        CHECK(log[observe + 1] == "end_waves 0");
    }
    for (int l = 1; l < kLayers; l += 3) {
        const std::size_t wait = index_in(log, "cold_wait " + std::to_string(l));
        REQUIRE(wait + 2 < log.size());
        CHECK(log[wait + 1] == "pause");
        CHECK(log[wait + 2] == "end_waves 0");
    }
}

namespace {

// Runs one step of `rows` rows from pos and checks its release: transients() empty after it, and the last
// HostCache::apply released exactly those transients() held after layer 39's cold.
void check_release(HostRig& rig, Mode mode, std::int64_t pos, int rows) {
    Driver d = rig.driver();
    d.picks = [](int, std::int64_t p, int j) { return 40 + static_cast<int>((p + j) % 8); };
    std::vector<ttiom::placement::ExpertRef> held;
    d.after_cold = [&](int layer) {
        if (layer == kLayers - 1) {
            const auto t = rig.cache->transients();
            held.assign(t.begin(), t.end());
        }
    };
    const std::size_t applied = rig.world.host_applied.size();
    d.run(mode, pos, rows);
    CHECK(!held.empty());
    REQUIRE(rig.world.host_applied.size() == applied + 1);
    CHECK(rig.world.host_applied.back().release == held);
    CHECK(rig.world.host_applied.back().admit.empty());
    CHECK(rig.cache->transients().empty());
    for (const auto& r : held) {
        const ttiom::HostSlot s = ttiom::test::hostcache::must(rig.cache->find(r.layer, r.expert));
        CHECK(rig.cache->state(s) == State::free);  // lingering
    }
}

}  // namespace

TEST_CASE("MOE miss: transients are released at every end, ticking or not") {
    SUBCASE("a ticking end") {
        HostRig rig;
        rig.world.on_cold_wait = [&rig](int) { rig.complete_demands(); };
        rig.prepare();
        check_release(rig, Mode::Decode, 0, 1);
        CHECK(rig.world.count("tick") == 1);
        CHECK(index_in(rig.world.log, "tick") < index_in(rig.world.log, "host_check"));
        CHECK(index_in(rig.world.log, "host_check") < index_in(rig.world.log, "apply"));
        CHECK(index_in(rig.world.log, "apply") < index_in(rig.world.log, "host_apply"));
    }
    SUBCASE("a ticking end in forced (Reproducible) Mode: no Policy, the release all the same") {
        HostRig rig({12, 2}, {12, 2}, ttiom::MoeOptions{.forced = uniform(4)});
        rig.world.on_cold_wait = [&rig](int) { rig.complete_demands(); };
        rig.prepare();
        check_release(rig, Mode::Decode, 0, 1);
        CHECK(rig.world.count("tick") == 0);
        CHECK(rig.world.count("apply") == 0);
    }
    SUBCASE("a 32-row step of prompt rows only and a chunk step, then end_prompt's tick releases nothing") {
        HostRig rig;
        rig.world.on_cold_wait = [&rig](int) { rig.complete_demands(); };
        rig.prepare();
        check_release(rig, Mode::Prefill, 0, 32);
        check_release(rig, Mode::Prefill, 32, 40);  // its transients: the lingering hits it took back
        CHECK(rig.world.count("tick") == 0);
        rig.step->end_prompt(0);
        CHECK(rig.world.count("tick") == 1);
        CHECK(rig.world.host_applied.back().release.empty());
    }
}

TEST_CASE("MOE miss: the next step's leases take the released slots; a lingering pick is host with no read") {
    // Class 0 of 3 slots: each layer's three even Offline Experts take all of them, the later layers the computed
    // transients of the earlier ones.
    HostRig rig({3, 1}, {12, 2});
    rig.world.on_cold_wait = [&rig](int) { rig.complete_demands(); };
    rig.prepare();
    Driver d = rig.driver();
    d.picks = [](int /*layer*/, std::int64_t pos, int j) { return (pos == 0 ? 60 : 70) + (2 * (j % 3)); };
    d.run(Mode::Decode, 0, 1);
    std::vector<ttiom::HostSlot> released;
    for (const int e : {60, 62, 64}) {
        const ttiom::HostSlot s = ttiom::test::hostcache::must(rig.cache->find(39, e));
        CHECK(rig.cache->state(s) == State::free);
        released.push_back(s);
    }
    d.run(Mode::Decode, 1, 1);  // 70, 72, 74: the lingering slots, then the computed transients again
    for (const int e : {70, 72, 74}) {
        const auto s = rig.cache->find(0, e);
        CHECK_FALSE(s.has_value());  // layer 0's slots were reused by later layers
        const ttiom::HostSlot t = ttiom::test::hostcache::must(rig.cache->find(39, e));
        CHECK(std::find(released.begin(), released.end(), t) != released.end());
    }
    for (const int e : {60, 62, 64}) {
        CHECK_FALSE(rig.cache->find(39, e).has_value());  // their slots went to step 2's leases
    }

    // A lingering pick: only layer 39 has Cold picks.
    HostRig late;
    late.world.on_cold_wait = [&late](int) { late.complete_demands(); };
    late.world.slot = [](int layer, int) { return layer < 39 ? 0 : -1; };
    late.prepare();
    Driver e = late.driver();
    e.picks = [](int, std::int64_t, int j) { return 80 + j; };
    e.run(Mode::Decode, 0, 1);
    const std::size_t reads = late.reads.submitted().size();
    late.world.log.clear();
    e.run(Mode::Decode, 1, 1);
    CHECK(late.reads.submitted().size() == reads);  // no read
    CHECK(observed(late, 1, 39).tiers == std::vector<Tier>(kK, Tier::host));
    CHECK(with(late.world.log, "touch").size() == kK);
    CHECK(with(late.world.log, "lease").empty());
}

TEST_CASE("MOE miss: a chunk step with Offline picks leaves every resident as it was and admits nothing") {
    HostRig rig;
    rig.world.host_fill_loads = loads({{0, 20}, {0, 21}, {5, 22}, {39, 23}});
    rig.world.on_cold_wait = [&rig](int) { rig.complete_demands(); };
    rig.prepare();
    rig.land_fill(4);
    Driver d = rig.driver();
    d.run(Mode::Decode, 0, 1);  // the fill's loads become resident at begin
    std::vector<std::pair<ttiom::HostSlot, State>> before;
    for (const auto& [l, e] : {std::pair{0, 20}, {0, 21}, {5, 22}, {39, 23}}) {
        const ttiom::HostSlot s = ttiom::test::hostcache::must(rig.cache->find(l, e));
        before.emplace_back(s, rig.cache->state(s));
        CHECK(before.back().second == State::resident);
    }
    const std::size_t applied = rig.world.host_applied.size();
    d.picks = [](int, std::int64_t p, int j) { return 20 + static_cast<int>((p * 5 + j) % 16); };
    d.run(Mode::Prefill, 0, 40);
    std::size_t i = 0;
    for (const auto& [l, e] : {std::pair{0, 20}, {0, 21}, {5, 22}, {39, 23}}) {
        const ttiom::HostSlot s = ttiom::test::hostcache::must(rig.cache->find(l, e));
        CHECK(s == before[i].first);
        CHECK(rig.cache->state(s) == State::resident);
        ++i;
    }
    CHECK(rig.step->counters().offline_picks > 0);
    REQUIRE(rig.world.host_applied.size() == applied + 1);
    CHECK(rig.world.host_applied.back().admit.empty());
    CHECK(rig.world.host_applied.back().host_evict.empty());
}

namespace {

ttiom::perf::Breakdown::Clock::time_point g_now{};
ttiom::perf::Breakdown::Clock::time_point fake_now() { return g_now; }

}  // namespace

TEST_CASE("MOE miss: stall and demand counts from the job and read times; joins are not counted") {
    for (const bool after : {false, true}) {
        CAPTURE(after);
        ttiom::perf::Breakdown bd({.timed = false, .now = &fake_now});
        HostRig rig({12, 2}, {12, 2}, ttiom::MoeOptions{.breakdown = &bd});
        rig.world.now = [] { return g_now; };
        rig.world.slot = [](int layer, int) { return layer == 39 ? -1 : 0; };  // layer 39 alone has a Cold job
        rig.world.host_fill_loads = loads({{39, 21}});
        rig.world.on_cold_wait = [&rig](int) {
            rig.complete_demands(ReadResult::Status::done, 0.25, 3.5);
            g_now += std::chrono::milliseconds(10);
        };
        // The resident work ends 4 ms after the start (6 ms of stall), or 1 ms after the wait's return (none).
        rig.world.resident_done = [after](const ttiom::host::JobTimes& t) {
            return after ? t.done + std::chrono::milliseconds(1) : t.start + std::chrono::milliseconds(4);
        };
        rig.prepare();
        rig.land_fill(1, [](const ttiom::FileRange&) { return true; });  // 21 stays loading: joined
        Driver d = rig.driver();
        d.picks = [](int, std::int64_t, int j) { return std::array{40, 41, 21, 40, 41, 21}.at(j); };
        d.run(Mode::Decode, 0, 1);
        const ttiom::perf::Totals& t = bd.totals();
        CHECK(t.stall_ms == doctest::Approx(after ? 0.0 : 6.0));
        CHECK(t.demand_reads == 2);
        CHECK(t.demand_bytes == 4096 + 8192);  // 40 in class 0, 41 in class 1: whole slots of 4 KiB pages
        CHECK(t.demand_queue_ms == doctest::Approx(0.5));
        CHECK(t.demand_read_ms == doctest::Approx(7.0));
        CHECK(t.sum_ms() == 0.0);
        CHECK(rig.step->counters().host_picks == 2);
        CHECK(rig.step->counters().offline_picks == 4);
        CHECK(rig.step->counters(0).host_picks == 2);
        CHECK(rig.step->counters(0).offline_picks == 4);
    }
}

TEST_CASE("MOE miss: a layer's stall is split among its Sessions by waiting picks, else by rows") {
    // Layer 39 alone has a Cold job: its 6 ms of stall a step (as above). 21 stays loading (joined), 22 is resident.
    ttiom::perf::Breakdown bd({.timed = false, .now = &fake_now});
    HostRig rig({12, 2}, {12, 2}, ttiom::MoeOptions{.breakdown = &bd});
    rig.world.now = [] { return g_now; };
    rig.world.slot = [](int layer, int) { return layer == 39 ? -1 : 0; };
    rig.world.host_fill_loads = loads({{39, 22}, {39, 21}});
    rig.world.on_cold_wait = [&rig](int) {
        rig.complete_demands();
        g_now += std::chrono::milliseconds(10);
    };
    rig.world.resident_done = [](const ttiom::host::JobTimes& t) { return t.start + std::chrono::milliseconds(4); };
    rig.prepare();
    rig.land_fill(2, [](const ttiom::FileRange& r) { return r.offset == offset_of(39, 21); });
    Driver d = rig.driver();
    // By position: Session 0's row (10) has 6 waiting picks (40, 41 Offline, 21 joined), Session 1's (20) 2 (40);
    // the second step's rows (11, 21, 22, 23) pick only the resident 22.
    d.picks = [](int, std::int64_t pos, int j) {
        if (pos == 10) {
            return std::array{40, 41, 21, 40, 41, 21}.at(j);
        }
        return pos == 20 ? std::array{22, 22, 22, 22, 40, 40}.at(j) : 22;
    };
    d.run_rows({{0, 10, Mode::Decode}, {1, 20, Mode::Decode}});
    CHECK(bd.totals().stall_ms == doctest::Approx(6.0));
    CHECK(rig.step->counters(0).stall_ms == doctest::Approx(4.5));
    CHECK(rig.step->counters(1).stall_ms == doctest::Approx(1.5));
    // No waiting pick: by rows, Session 0's one and Session 1's three.
    d.run_rows({{0, 11, Mode::Decode}, {1, 21, Mode::Decode}, {1, 22, Mode::Decode}, {1, 23, Mode::Decode}});
    CHECK(bd.totals().stall_ms == doctest::Approx(12.0));
    CHECK(rig.step->counters(0).stall_ms == doctest::Approx(4.5 + 1.5));
    CHECK(rig.step->counters(1).stall_ms == doctest::Approx(1.5 + 4.5));
    CHECK(rig.step->counters().stall_ms == doctest::Approx(bd.totals().stall_ms));
}

TEST_CASE("MOE miss: demand_offline_bytes counts a decode step's distinct Offline Experts in whole pages") {
    ttiom::perf::Breakdown bd({.timed = false});
    HostRig rig({12, 2}, {12, 2}, ttiom::MoeOptions{.breakdown = &bd});
    rig.world.slot = [](int layer, int) { return layer == 39 ? -1 : 0; };
    rig.world.host_fill_loads = loads({{39, 21}});
    rig.world.on_cold_wait = [&rig](int) { rig.complete_demands(); };
    rig.prepare();
    rig.land_fill(1, [](const ttiom::FileRange&) { return true; });  // 21 stays loading: joined, not counted
    Driver d = rig.driver();
    d.picks = [](int, std::int64_t pos, int j) {
        return pos % 2 == 0 ? std::array{40, 41, 21, 40, 41, 21}.at(j) : std::array{41, 21, 40, 41, 21, 40}.at(j);
    };
    d.run(Mode::Decode, 0, 32);  // 32 rows, one read each of 40 and 41
    CHECK(bd.totals().demand_offline_bytes == 4096 + 8192);
    CHECK(bd.totals().demand_bytes == bd.totals().demand_offline_bytes);
    // A chunk step's Offline Experts are the stream's, not counted here.
    const ttiom::perf::Totals before = bd.totals();
    d.picks = [](int, std::int64_t, int j) { return 50 + j; };
    d.run(Mode::Prefill, 0, kChunk);
    CHECK((bd.totals() - before).demand_offline_bytes == 0);
    CHECK((bd.totals() - before).stream_offline_bytes > 0);
}

TEST_CASE("MOE miss: 32 Sessions' decode rows read each distinct Offline Expert once and join a loading one once") {
    ttiom::perf::Breakdown bd({.timed = false, .now = &fake_now});
    HostRig rig({12, 2}, {12, 2}, ttiom::MoeOptions{.breakdown = &bd});
    rig.world.now = [] { return g_now; };
    rig.world.host_fill_loads = loads({{0, 21}, {39, 21}});  // loading at layers 0 and 39, Offline elsewhere
    rig.world.on_cold_wait = [&rig](int) {
        rig.complete_demands();
        g_now += std::chrono::milliseconds(10);
    };
    rig.world.resident_done = [](const ttiom::host::JobTimes& t) { return t.start + std::chrono::milliseconds(4); };
    rig.prepare();
    rig.land_fill(2, [](const ttiom::FileRange&) { return true; });  // both stay loading
    Driver d = rig.driver();
    // Session s's row (at 100 + s) picks 21, then 5 of the 10 Offline Experts 200 .. 209 by its position: each of
    // them is picked by 16 Sessions, 21 by all 32 (joined at layers 0 and 39, read once at the others).
    d.picks = [](int, std::int64_t pos, int j) { return j == 0 ? 21 : 200 + static_cast<int>((pos + j) % 10); };
    std::vector<Row> rows;
    for (int s = 0; s < 32; ++s) {
        rows.push_back({s, 100 + s, Mode::Decode});
    }
    const std::size_t raised = rig.reads.raised().size();
    d.run_rows(rows);
    for (int l = 0; l < kLayers; ++l) {
        CAPTURE(l);
        const std::string L = std::to_string(l) + " ";
        for (int e = 200; e < 210; ++e) {
            CHECK(rig.world.count("lease " + L + std::to_string(e)) == 1);
            CHECK(rig.world.count("demand " + L + std::to_string(e)) == 1);
        }
        CHECK(rig.world.count("demand " + L + "21") == 1);  // one join, or one read, for its 32 picks
        CHECK(rig.world.count("lease " + L + "21") == (l == 0 || l == 39 ? 0 : 1));
    }
    CHECK(rig.submits(ByteClass::demand) == (10 * kLayers) + (kLayers - 2));  // the joins submit nothing
    CHECK(rig.reads.raised().size() > raised);                                // they raise the fill's reads
    // Per-Session counters sum to the step's; the stall (6 ms a layer) is split evenly: 6 waiting picks each.
    const ttiom::MoeCounters all = rig.step->counters();
    ttiom::MoeCounters sum;
    for (int s = 0; s < 32; ++s) {
        CAPTURE(s);
        const ttiom::MoeCounters c = rig.step->counters(s);
        CHECK(c.offline_picks == (5 * kLayers) + (kLayers - 2));
        CHECK(c.host_picks == 2);
        CHECK(c.stall_ms == doctest::Approx(6.0 * kLayers / 32));
        sum.routed_picks += c.routed_picks;
        sum.hot_picks += c.hot_picks;
        sum.host_picks += c.host_picks;
        sum.offline_picks += c.offline_picks;
        sum.skipped_picks += c.skipped_picks;
        sum.substituted_picks += c.substituted_picks;
        sum.stall_ms += c.stall_ms;
    }
    CHECK(sum.routed_picks == all.routed_picks);
    CHECK(sum.hot_picks == all.hot_picks);
    CHECK(sum.host_picks == all.host_picks);
    CHECK(sum.offline_picks == all.offline_picks);
    CHECK(sum.skipped_picks == all.skipped_picks);
    CHECK(sum.substituted_picks == all.substituted_picks);
    CHECK(sum.stall_ms == doctest::Approx(all.stall_ms));
    CHECK(all.stall_ms == doctest::Approx(bd.totals().stall_ms));
    CHECK(bd.totals().stall_ms == doctest::Approx(6.0 * kLayers));
    CHECK(bd.totals().demand_offline_bytes == bd.totals().demand_bytes);  // no wave, no re-read
}

TEST_CASE("MOE miss: a step of three Sessions' decode row, score window and short-prompt part: tags and transients") {
    HostRig rig({64, 2}, {64, 2});  // no layer's slot reused by a later one
    rig.world.slot = [](int, int e) { return e == 10 ? 0 : -1; };
    rig.world.on_cold_wait = [&rig](int) { rig.complete_demands(); };
    rig.prepare();
    Driver d = rig.driver();
    // The prompt rows (positions 0 .. 14) alone pick the Offline 300; every other pick is the Hot 10.
    d.picks = [](int, std::int64_t pos, int j) { return pos < 15 && j == 0 ? 300 : 10; };
    std::vector<Row> rows{{0, 50, Mode::Decode}};
    for (int i = 0; i < 16; ++i) {
        rows.push_back({1, 100 + i, Mode::Score});
    }
    for (int i = 0; i < 15; ++i) {
        rows.push_back({2, i, Mode::Prefill});
    }
    rig.step->reset(2);
    d.run_rows(rows);
    std::vector<std::uint32_t> sessions(1, 1);  // request numbers by first appearance: Sessions 0, 1, 2 take 1, 2, 3
    sessions.resize(17, 2);
    sessions.resize(32, 3);
    std::vector<ttiom::placement::Phase> phases(1, ttiom::placement::Phase::decode);
    phases.resize(17, ttiom::placement::Phase::score);
    phases.resize(32, ttiom::placement::Phase::prefill);
    std::vector<std::uint64_t> positions;
    for (const Row& r : rows) {
        positions.push_back(static_cast<std::uint64_t>(r.pos));
    }
    REQUIRE(rig.policy->observed.size() == kLayers);
    for (int l = 0; l < kLayers; ++l) {
        CAPTURE(l);
        const ObservedStep& o = observed(rig, 0, l);
        CHECK(o.tokens == 32);  // a 32-row step: tiered's decode_rows rule (no chunk-step marker)
        CHECK(o.sessions == sessions);
        CHECK(o.phases == phases);
        CHECK(o.positions == positions);
    }
    // One tick, whose transients hold the prompt row's Offline pick at every layer.
    REQUIRE(rig.policy->ticks.size() == 1);
    const auto& transients = rig.policy->ticks[0].transients;
    CHECK(transients.size() == kLayers);
    for (int l = 0; l < kLayers; ++l) {
        CAPTURE(l);
        CHECK(std::any_of(transients.begin(), transients.end(), [l](const ttiom::placement::ExpertRef& t) {
            return t.layer == l && t.expert == 300;
        }));
    }
}

TEST_CASE("MOE miss: a step of two Sessions' short-prompt parts makes no tick; its transients linger, then are hits") {
    HostRig rig({64, 2}, {64, 2});  // no layer's slot reused by a later one
    rig.world.slot = [](int, int e) { return e == 10 ? 0 : -1; };
    rig.world.on_cold_wait = [&rig](int) { rig.complete_demands(); };
    rig.prepare();
    Driver d = rig.driver();
    d.picks = [](int, std::int64_t pos, int j) { return pos <= 16 && j == 0 ? 300 : 10; };  // the prompts, and row 16
    std::vector<Row> rows;
    for (int s = 0; s < 2; ++s) {
        for (int i = 0; i < 16; ++i) {
            rows.push_back({s, i, Mode::Prefill});
        }
    }
    d.run_rows(rows);
    CHECK(rig.world.count("tick") == 0);
    CHECK(rig.cache->transients().empty());  // released at the end
    for (int l = 0; l < kLayers; ++l) {
        CAPTURE(l);
        const ttiom::HostSlot s = ttiom::test::hostcache::must(rig.cache->find(l, 300));
        CHECK(rig.cache->state(s) == State::free);  // lingering
    }
    const std::size_t reads = rig.submits(ByteClass::demand);
    CHECK(reads == kLayers);  // one read per layer for both Sessions' picks
    rig.world.log.clear();
    d.run_rows({{0, 16, Mode::Decode}, {1, 16, Mode::Decode}});
    CHECK(rig.submits(ByteClass::demand) == reads);  // taken back, no read
    CHECK(with(rig.world.log, "touch").size() == kLayers);
    CHECK(rig.world.count("tick") == 1);
}

TEST_CASE(
    "MOE miss: moe.host_fill=false starts no loads, reports the fill at once, and every non-Hot pick is Offline") {
    // Only layer 39 has Cold picks, so its slots linger into the next step.
    const auto run = [](bool fill) {
        ttiom::MoeOptions options{.host_fill = fill};
        auto loaded = std::make_shared<std::promise<ttiom::HostCacheLoadReport>>();
        options.host_cache_loaded = [loaded](const ttiom::HostCacheLoadReport& r) { loaded->set_value(r); };
        auto rig = std::make_unique<HostRig>(
            std::pair<std::uint32_t, std::uint32_t>{12, 2},
            std::pair<std::uint32_t, std::uint32_t>{12, 2},
            std::move(options));
        rig->world.host_fill_loads.reset();  // the real HostCache runs the Policy's fill, strata's here
        rig->world.policy_host_loads =
            ttiom::placement::host_loads(rig->budget, ttiom::placement::profile_heat(rig->profile), {}, 384);
        rig->world.on_cold_wait = [r = rig.get()](int) { r->complete_demands(); };
        rig->world.slot = [](int layer, int e) { return layer < 39 || e == 10 ? 0 : -1; };
        auto report = loaded->get_future();
        rig->prepare();
        return std::pair{std::move(rig), std::move(report)};
    };

    SUBCASE("false") {
        auto [rig, report] = run(false);
        CHECK(rig->world.host_fill.empty());
        REQUIRE(report.wait_for(std::chrono::seconds(1)) == std::future_status::ready);
        const ttiom::HostCacheLoadReport r = report.get();
        CHECK(r.experts == 0);
        CHECK(r.failed == 0);
        CHECK(r.bytes == 0);
        CHECK(rig->submits(ByteClass::fill) == 0);

        Driver d = rig->driver();
        d.picks = [](int, std::int64_t, int j) { return std::array{10, 30, 31, 32, 33, 34}.at(j); };
        d.run(Mode::Decode, 0, 1);
        CHECK(
            observed(*rig, 0, 39).tiers ==
            std::vector<Tier>{Tier::device, Tier::offline, Tier::offline, Tier::offline, Tier::offline, Tier::offline});
        for (const int e : {30, 31, 32, 33, 34}) {
            CHECK(rig->world.count("demand 39 " + std::to_string(e)) == 1);
        }
        CHECK(rig->submits(ByteClass::demand) == 5);
        CHECK(rig->step->counters().offline_picks == 5);
        CHECK(rig->step->counters().host_picks == 0);

        d.run(Mode::Decode, 1, 1);
        CHECK(
            observed(*rig, 1, 39).tiers ==
            std::vector<Tier>{Tier::device, Tier::host, Tier::host, Tier::host, Tier::host, Tier::host});
        CHECK(rig->submits(ByteClass::demand) == 5);  // no read
        CHECK(rig->step->counters().offline_picks == 5);
        CHECK(rig->step->counters().host_picks == 5);
    }
    SUBCASE("true: the Policy's fill") {
        auto [rig, report] = run(true);
        CHECK_FALSE(rig->world.host_fill.empty());
        rig->land_fill(rig->world.host_fill.size());
        // land_fill without keep returns only once the fill has ended, so every load is resident at the next begin
        REQUIRE(report.wait_for(std::chrono::seconds(0)) == std::future_status::ready);
        CHECK(report.get().experts == rig->world.host_fill.size());
    }
}

namespace {

// Only layer 39 has Cold picks, so its slots linger into the next step; reads complete at the Cold wait.
void late_only(HostRig& rig) {
    rig.world.on_cold_wait = [&rig](int) { rig.complete_demands(); };
    rig.world.slot = [](int layer, int) { return layer < 39 ? 0 : -1; };
}

// Each row picks `set` rotated by its position.
Picks set_of(std::array<int, kK> set) {
    return [set](int, std::int64_t pos, int j) { return set.at(static_cast<std::size_t>((pos + j) % kK)); };
}

// Runs one step and returns layer 39's Cold rows as written to the staging.
std::vector<float> late_y(HostRig& rig, const Picks& picks, Mode mode, std::int64_t pos, int rows) {
    Driver d = rig.driver();
    d.picks = picks;
    std::vector<float> y;
    d.after_cold = [&](int layer) {
        if (layer == 39) {
            const auto& s = rig.world.staging.at(rows > kDecodeRows ? kChunk : kDecodeRows);
            y.assign(s.begin(), s.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(rows) * kDim));
        }
    };
    d.run(mode, pos, rows);
    return y;
}

// The second step's rows of the same two steps with layer 39's experts 56..66 all resident.
std::vector<float> resident_late_y(const Picks& first, const Picks& second, Mode mode, int rows) {
    HostRig rig;
    late_only(rig);
    rig.world.host_fill_loads =
        loads({{39, 56}, {39, 58}, {39, 60}, {39, 61}, {39, 62}, {39, 63}, {39, 64}, {39, 65}, {39, 66}});
    rig.prepare();
    rig.land_fill(9);
    late_y(rig, first, Mode::Decode, 0, 1);
    std::vector<float> y = late_y(rig, second, mode, 1, rows);
    CHECK(rig.submits(ByteClass::demand) == 0);
    return y;
}

// Class 0 (even experts) of 3 slots, floor 1: step 1 leases 60, 62 and 64, which then linger.
const std::array<int, kK> kFirst{60, 62, 64, 61, 63, 65};

void forget_step(HostRig& rig) {
    rig.world.log.clear();
    rig.world.cold_runs.clear();
    rig.world.end_waves_last.clear();
}

}  // namespace

TEST_CASE("MOE miss: lingering hits that take every slot of a class: its Offline Expert waves on their slots") {
    // The Spec's reproduction: step 2's 66 gets no lease; 60, 62 and 64 are this layer's touched host picks.
    HostRig rig({3, 1}, {12, 2});
    late_only(rig);
    rig.prepare();
    const Picks first = set_of(kFirst), second = set_of({60, 62, 64, 66, 63, 65});
    late_y(rig, first, Mode::Decode, 0, 1);
    const ttiom::HostSlot s60 = hc::must(rig.cache->find(39, 60));
    forget_step(rig);
    std::vector<float> y;
    CHECK_NOTHROW(y = late_y(rig, second, Mode::Decode, 1, 1));
    const auto& log = rig.world.log;
    REQUIRE(rig.world.cold_runs.size() == 1);
    const ColdRun& run = rig.world.cold_runs[0];
    CHECK(run.waves == Pairs{{60, 66}});  // equal heat: ties to 60
    CHECK(record_of(run, 66) == record_of(run, 60));
    CHECK(rig.world.count("lease 39 66") == 1);  // it gives none
    for (const int e : {60, 62, 64}) {
        CHECK(rig.world.count("touch 39 " + std::to_string(e)) == 1);
        CHECK(rig.world.count("demand 39 " + std::to_string(e)) == 0);
    }
    CHECK(with(log, "wave_read") == std::vector<std::string>{"wave_read 39 66"});
    CHECK(index_in(log, "down_done 39 60") < index_in(log, "wave_read 39 66"));
    REQUIRE(rig.world.end_waves_last.size() == kLayers);
    const auto& last = rig.world.end_waves_last.back();
    REQUIRE(last.size() == 1);
    CHECK(last[0].first == s60);
    CHECK(last[0].second.expert == 66);
    CHECK_FALSE(rig.cache->find(39, 60).has_value());
    CHECK(hc::must(rig.cache->find(39, 66)) == s60);
    const auto& tiers = observed(rig, 1, 39).tiers;
    CHECK(std::count(tiers.begin(), tiers.end(), Tier::offline) == 1);  // 66; the others are host
    CHECK(y == resident_late_y(first, second, Mode::Decode, 1));
}

TEST_CASE("MOE miss: lingering hits that take every slot of a class, none below its Offline Experts: one chain") {
    ttiom::perf::Breakdown bd({.timed = false, .now = &fake_now});
    HostRig rig({3, 1}, {12, 2}, ttiom::MoeOptions{.breakdown = &bd});
    late_only(rig);
    const Picks first = set_of(kFirst);

    SUBCASE("a decode step: 58 is read into 60's slot as the job starts, then 60 again after 58's last down block") {
        rig.prepare();
        late_y(rig, first, Mode::Decode, 0, 1);
        const ttiom::HostSlot s60 = hc::must(rig.cache->find(39, 60));
        const std::uint64_t reads = bd.totals().demand_reads;
        forget_step(rig);
        const Picks second = set_of({60, 62, 64, 58, 63, 65});
        const std::vector<float> y = late_y(rig, second, Mode::Decode, 1, 1);
        const auto& log = rig.world.log;
        // Taken (its mark cleared) before the job starts, submitted right after its start returns.
        CHECK(index_in(log, "wave_read 39 58") < index_in(log, "cold_start 39"));
        CHECK(index_in(log, "cold_start 39") + 1 == index_in(log, "reader_submit 39 58"));
        REQUIRE(rig.world.cold_runs.size() == 1);
        const ColdRun& run = rig.world.cold_runs[0];
        CHECK(run.waves == Pairs{{58, 60}});
        CHECK(record_of(run, 58) == s60.data);
        CHECK(record_of(run, 60) == s60.data);
        CHECK(index_in(log, "down_done 39 58") < index_in(log, "wave_read 39 60"));
        CHECK(with(log, "wave_read") == std::vector<std::string>{"wave_read 39 58", "wave_read 39 60"});
        CHECK(with(log, "demand").empty());
        const auto& tiers = observed(rig, 1, 39).tiers;
        CHECK(std::count(tiers.begin(), tiers.end(), Tier::offline) == 1);  // 58; 60 stays host
        CHECK(bd.totals().demand_reads == reads + 2);                       // 58's and 60's re-read
        const auto& last = rig.world.end_waves_last.back();
        REQUIRE(last.size() == 1);
        CHECK(last[0].first == s60);
        CHECK(last[0].second.expert == 60);
        CHECK(hc::must(rig.cache->find(39, 60)) == s60);
        CHECK_FALSE(rig.cache->find(39, 58).has_value());
        CHECK(y == resident_late_y(first, second, Mode::Decode, 1));
    }
    SUBCASE("the job's start throws: the early read of 58 is never submitted, 60's mark is set again") {
        rig.prepare();
        late_y(rig, first, Mode::Decode, 0, 1);
        const ttiom::HostSlot s60 = hc::must(rig.cache->find(39, 60));
        forget_step(rig);
        const std::size_t submitted = rig.reads.submitted().size();
        rig.world.throw_cold_start_at = 39;
        CHECK_THROWS_AS(late_y(rig, set_of({60, 62, 64, 58, 63, 65}), Mode::Decode, 1, 1), std::invalid_argument);
        CHECK(rig.world.count("wave_read 39 58") == 1);  // its request was taken, then dropped
        CHECK(rig.world.count("reader_submit 39 58") == 0);
        CHECK(rig.world.count("cold_start 39") == 0);
        CHECK(rig.reads.submitted().size() == submitted);  // nothing in flight into 60's slot or into MoeStep
        CHECK(rig.cache->landed(s60).load());
    }
    SUBCASE("a 32-row step: each Offline Expert read once, plus the one re-read of 60") {
        rig.prepare();
        late_y(rig, first, Mode::Decode, 0, 1);
        forget_step(rig);
        const Picks second = set_of({60, 62, 64, 56, 58, 66});
        const std::vector<float> y = late_y(rig, second, Mode::Decode, 1, 32);
        const auto& log = rig.world.log;
        // Taken (its mark cleared) before the job starts, submitted right after its start returns.
        CHECK(index_in(log, "wave_read 39 56") < index_in(log, "cold_start 39"));
        CHECK(index_in(log, "cold_start 39") + 1 == index_in(log, "reader_submit 39 56"));
        REQUIRE(rig.world.cold_runs.size() == 1);
        CHECK(rig.world.cold_runs[0].waves == Pairs{{56, 58}, {58, 60}, {60, 66}});
        for (const int e : {56, 58, 66}) {
            CAPTURE(e);
            const std::string E = "39 " + std::to_string(e);
            CHECK(rig.world.count("demand " + E) + rig.world.count("wave_read " + E) == 1);
        }
        CHECK(rig.world.count("wave_read 39 60") == 1);
        CHECK(with(log, "wave_read").size() == 4);
        CHECK(y == resident_late_y(first, second, Mode::Decode, 32));
    }
    SUBCASE("a chunk step: no resident changes, nothing admitted") {
        rig.world.host_fill_loads = loads({{39, 71}});  // class 1
        rig.prepare();
        rig.land_fill(1);
        late_y(rig, first, Mode::Decode, 0, 1);
        const ttiom::HostSlot s71 = hc::must(rig.cache->find(39, 71));
        CHECK(rig.cache->state(s71) == State::resident);
        forget_step(rig);
        const Picks second = set_of({60, 62, 64, 56, 58, 66});
        std::vector<float> y;
        CHECK_NOTHROW(y = late_y(rig, second, Mode::Prefill, 1, 40));
        CHECK(rig.world.cold_runs.at(0).waves == Pairs{{56, 58}, {58, 60}, {60, 66}});
        CHECK(hc::must(rig.cache->find(39, 71)) == s71);
        CHECK(rig.cache->state(s71) == State::resident);
        CHECK(rig.world.host_applied.back().admit.empty());
        CHECK(rig.cache->transients().empty());
        CHECK(y == resident_late_y(first, second, Mode::Prefill, 40));
    }
    SUBCASE("a pinned lingering slot is no head: 66 goes after 62") {
        rig.prepare();
        late_y(rig, first, Mode::Decode, 0, 1);
        const ttiom::HostSlot s60 = hc::must(rig.cache->find(39, 60)), s62 = hc::must(rig.cache->find(39, 62));
        rig.cache->pin(s60);
        forget_step(rig);
        const Picks second = set_of({60, 62, 64, 66, 63, 65});
        const std::vector<float> y = late_y(rig, second, Mode::Decode, 1, 1);
        CHECK(rig.world.cold_runs.at(0).waves == Pairs{{62, 66}});
        CHECK(hc::must(rig.cache->find(39, 60)) == s60);
        CHECK(hc::must(rig.cache->find(39, 66)) == s62);
        rig.cache->unpin(s60);
        CHECK(y == resident_late_y(first, second, Mode::Decode, 1));
    }
}

TEST_CASE("MOE miss: a class that leases nothing and has no head is still a logic_error naming the expert") {
    HostRig rig({3, 1}, {12, 2});
    late_only(rig);
    rig.prepare();
    late_y(rig, set_of(kFirst), Mode::Decode, 0, 1);
    for (const int e : {60, 62, 64}) {
        rig.cache->pin(hc::must(rig.cache->find(39, e)));
    }
    try {
        late_y(rig, set_of({60, 62, 64, 66, 63, 65}), Mode::Decode, 1, 1);
        FAIL("no error");
    } catch (const std::logic_error& err) {
        CHECK(std::string(err.what()) == "MoeStep: layer 39 expert 66: no reserve slot in its class to lease");
    }
}
