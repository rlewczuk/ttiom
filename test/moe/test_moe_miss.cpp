// SPDX-License-Identifier: Apache-2.0

// MOE's miss path without waves (005-SSD-STREAMING/HOST-TIER/OFFLINE-MISS/LEASES): the split, the skip hook, leases,
// demand reads, end_waves, the release and the counters, over the real HostCache behind a logging seam (HostRig).

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <iterator>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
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
    const std::optional<ReadResult> r = reads.take(a.data());
    REQUIRE(r.has_value());
    CHECK(r->ticket == ta);
    CHECK(r->status == ReadResult::Status::done);
    CHECK(r->bytes == 4000);
    CHECK(r->queue_ms == 0.75);
    CHECK(r->read_ms == 2.25);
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
    CHECK(inside->status == ReadResult::Status::failed);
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
Picks edge_layers(std::vector<int> mixed) {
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
            const auto s = rig.cache->find(l, 100 + j);
            REQUIRE(s.has_value());
            CHECK(rig.cache->state(*s) == State::resident);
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

TEST_CASE("MOE miss: an Offline Expert past its class's free reserve is 'waves: not built'") {
    HostRig rig({3, 1}, {12, 2});
    rig.prepare();
    Driver d = rig.driver();
    d.picks = [](int, std::int64_t, int j) { return 50 + (2 * j); };  // six even experts, class 0 of 3 slots
    try {
        d.run(Mode::Decode, 0, 1);
        FAIL("no error");
    } catch (const std::runtime_error& e) {
        CHECK(
            std::string(e.what()) ==
            "MoeStep: layer 0 expert 56: its class's free reserve is taken by this layer's leases (waves: not built)");
    }
    CHECK(
        with(rig.world.log, "lease") ==
        std::vector<std::string>{"lease 0 50", "lease 0 52", "lease 0 54", "lease 0 56"});
    CHECK(with(rig.world.log, "demand").empty());
    CHECK(rig.world.count("cold_start 0") == 0);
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
    CHECK(
        observed(rig, 0, 3).tiers ==
        std::vector<Tier>{Tier::skipped, Tier::skipped, Tier::skipped, Tier::offline, Tier::offline, Tier::offline});
    CHECK(observed(rig, 0, 3).on_device == std::vector<std::uint8_t>(kK, 0));
    CHECK(rig.world.count("lease 3 41") == 0);
    CHECK(rig.world.count("lease 3 40") == 1);  // its other pick is not skipped
    CHECK(rig.world.count("lease 4 41") == 1);
    const auto& hot = rig.world.write_picks.at(3);
    REQUIRE(hot.layer == 3);
    CHECK(hot.picks.empty());
    const ColdRun& run = rig.world.cold_runs.at(3);
    REQUIRE(run.layer == 3);
    std::vector<int> cold;
    for (const auto& p : run.picks) {
        cold.push_back(p.expert);
    }
    CHECK(cold == std::vector<int>{40, 42, 44});
    const auto c = rig.step->counters();
    CHECK(c.routed_picks == kLayers * kK);
    CHECK(c.hot_picks == kLayers - 1);
    CHECK(c.offline_picks == (kLayers * 5) - 2);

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
        const auto s = rig.cache->find(r.layer, r.expert);
        REQUIRE(s.has_value());
        CHECK(rig.cache->state(*s) == State::free);  // lingering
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
    SUBCASE("a chunk step and a 32-row step of prompt rows only, then end_prompt's tick releases nothing") {
        HostRig rig;
        rig.world.on_cold_wait = [&rig](int) { rig.complete_demands(); };
        rig.prepare();
        check_release(rig, Mode::Prefill, 0, 40);
        check_release(rig, Mode::Prefill, 40, 32);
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
    d.picks = [](int layer, std::int64_t pos, int j) { return (pos == 0 ? 60 : 70) + (2 * (j % 3)); };
    d.run(Mode::Decode, 0, 1);
    std::vector<ttiom::HostSlot> released;
    for (const int e : {60, 62, 64}) {
        const auto s = rig.cache->find(39, e);
        REQUIRE(s.has_value());
        CHECK(rig.cache->state(*s) == State::free);
        released.push_back(*s);
    }
    d.run(Mode::Decode, 1, 1);  // 70, 72, 74: the lingering slots, then the computed transients again
    for (const int e : {70, 72, 74}) {
        const auto s = rig.cache->find(0, e);
        CHECK_FALSE(s.has_value());  // layer 0's slots were reused by later layers
        const auto t = rig.cache->find(39, e);
        REQUIRE(t.has_value());
        CHECK(std::find(released.begin(), released.end(), *t) != released.end());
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
        const auto s = rig.cache->find(l, e);
        REQUIRE(s.has_value());
        before.emplace_back(*s, rig.cache->state(*s));
        CHECK(before.back().second == State::resident);
    }
    const std::size_t applied = rig.world.host_applied.size();
    d.picks = [](int, std::int64_t p, int j) { return 20 + static_cast<int>((p * 5 + j) % 16); };
    d.run(Mode::Prefill, 0, 40);
    std::size_t i = 0;
    for (const auto& [l, e] : {std::pair{0, 20}, {0, 21}, {5, 22}, {39, 23}}) {
        const auto s = rig.cache->find(l, e);
        REQUIRE(s.has_value());
        CHECK(*s == before[i].first);
        CHECK(rig.cache->state(*s) == State::resident);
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
