// SPDX-License-Identifier: Apache-2.0

// MOE's Promotions from the RAM copy (005-SSD-STREAMING/HOST-TIER/PROMOTE-FROM-RAM spec § Pins, § Reporting): which
// promoted experts get a Host copy pinned and passed to the Expert Cache at the tick, the unpin at the begin that
// returns the Result, the copies_feed_promotions gate, and, over the real Host Cache, the pinned and duplicate flags
// and the Promotion reports.

#include <doctest/doctest.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "fakes.hpp"
#include "moe/testing.hpp"

namespace ttiom::test::moe {
namespace {

using dense::Mode;
using placement::CardPlacement;
using Status = placement::Result::Status;
using ::ttiom::MoeOptions;
using ::ttiom::PromotionReport;
using Log = std::vector<std::string>;

// One MoeStep over the fakes (FakeHost) with copies_feed_promotions as given, prepared; the first begin's commit
// returns nothing.
struct CopyRig {
    World world;
    placement::UsageProfile profile = load_profile();
    std::unique_ptr<MoeStep> step;

    explicit CopyRig(bool feed = true, MoeOptions options = {}) {
        world.commit_results = false;
        placement::HostBudget budget;
        budget.copies_feed_promotions = feed;
        auto p = std::make_unique<RecordingPolicy>(world, std::vector<CardPlacement>{uniform(4)});
        step =
            ttiom::moe::testing::make(make_backend(world), std::move(p), profile, nullptr, std::move(options), budget);
        ttiom::moe::testing::prepare(*step, kDecodeRows, kChunk);
    }
    // Picks of experts 300 and up: none of the tests' promoted experts is routed.
    Driver driver() {
        return Driver{.step = *step, .world = &world, .picks = [](int, std::int64_t, int j) { return 300 + j; }};
    }
};

placement::Decisions promote(std::initializer_list<std::pair<std::uint32_t, int>> promotions) {
    placement::Decisions d;
    for (auto [id, expert] : promotions) {
        d.promote.push_back({.id = id, .layer = 0, .expert = static_cast<placement::Expert>(expert), .replaces = -1});
    }
    return d;
}

std::size_t at(const Log& log, const std::string& event) {
    return static_cast<std::size_t>(std::find(log.begin(), log.end(), event) - log.begin());
}

std::vector<std::uint32_t> ids(const std::vector<::ttiom::cache::HostCopy>& copies) {
    std::vector<std::uint32_t> out;
    out.reserve(copies.size());
    for (const auto& c : copies) {
        out.push_back(c.id);
    }
    return out;
}

}  // namespace
}  // namespace ttiom::test::moe

using namespace ttiom::test::moe;
namespace hostcache = ttiom::test::hostcache;
using ttiom::FileRange;

TEST_CASE("MOE copies: a landed resident, transient or lingering Host slot is pinned and passed, before apply") {
    CopyRig rig;
    using S = ttiom::HostCache::State;
    rig.world.host_state = [](int layer, int expert) -> std::optional<S> {
        if (layer != 0) {
            return S::resident;
        }
        switch (expert) {
            case 2: return S::transient;
            case 3: return S::free;  // lingering
            case 4: return S::loading;
            case 5: return std::nullopt;
            default: return S::resident;
        }
    };
    rig.world.host_failed = [](int layer, int expert) { return layer == 0 && expert == 7; };
    rig.world.host_landed(0, 6).store(false);
    rig.world.host_size = 1;
    // 1-3 have copies; 4 loading, 5 no slot, 6 not landed, 7 failed; 8 is a second Promotion of expert 1, whose slot
    // the first one pinned.
    rig.world.decide = [](std::size_t n) {
        return n == 1 ? promote({{1, 1}, {2, 2}, {3, 3}, {4, 4}, {5, 5}, {6, 6}, {7, 7}, {8, 1}})
                      : placement::Decisions{};
    };
    Driver d = rig.driver();
    rig.world.log.clear();
    d.run(Mode::Decode, 0, 1);
    const Log log = rig.world.log;
    REQUIRE(rig.world.applied_copies.size() == 1);
    const auto& copies = rig.world.applied_copies[0];
    CHECK(ids(copies) == std::vector<std::uint32_t>{1, 2, 3});
    for (const auto& c : copies) {
        CAPTURE(c.id);
        CHECK(c.bytes.data() == fake_slot(0, static_cast<int>(c.id)).data);
        CHECK(c.bytes.size() == 1);
    }
    for (int e = 4; e <= 7; ++e) {
        CHECK(rig.world.count("pin 0 " + std::to_string(e)) == 0);
    }
    CHECK(rig.world.count("pin 0 1") == 1);
    CHECK(at(log, "host_check") < at(log, "pin 0 1"));
    CHECK(at(log, "pin 0 1") < at(log, "pin 0 2"));
    CHECK(at(log, "pin 0 2") < at(log, "pin 0 3"));
    CHECK(at(log, "pin 0 3") < at(log, "apply"));
    CHECK(at(log, "apply") < at(log, "host_apply"));
    CHECK(rig.world.count("unpin 0 1") == 0);
}

TEST_CASE("MOE copies: with copies_feed_promotions false nothing is pinned and apply gets no copies") {
    CopyRig rig(false);
    rig.world.decide = [](std::size_t n) { return n == 1 ? promote({{1, 1}, {2, 2}}) : placement::Decisions{}; };
    Driver d = rig.driver();
    d.run(Mode::Decode, 0, 1);
    REQUIRE(rig.world.applied_copies.size() == 1);
    CHECK(rig.world.applied_copies[0].empty());
    CHECK(rig.world.count("pin 0 1") == 0);
    CHECK(rig.world.count("pin 0 2") == 0);
}

TEST_CASE("MOE copies: each pin is unpinned once, between the commit returning its Result and the Host commit") {
    CopyRig rig;
    // A rejected Promotion's Result is cancelled too: the Expert Cache reports a rejection as cancelled.
    rig.world.result_status = {{2, Status::failed}, {3, Status::cancelled}, {4, Status::cancelled}};
    rig.world.decide = [](std::size_t n) {
        return n == 1 ? promote({{1, 11}, {2, 12}, {3, 13}, {4, 14}}) : placement::Decisions{};
    };
    Driver d = rig.driver();
    d.run(Mode::Decode, 0, 1);  // the tick pins 11-14
    CHECK(rig.world.count("pin 0 11") == 1);
    rig.world.commit_results = true;
    rig.world.next_result_id = 1;
    for (int i = 1; i <= 4; ++i) {
        CAPTURE(i);
        rig.world.log.clear();
        d.run(Mode::Decode, i, 1);  // this begin's commit returns Result i
        const Log log = rig.world.log;
        const std::string unpin = "unpin 0 " + std::to_string(10 + i);
        CHECK(std::count_if(log.begin(), log.end(), [](const std::string& e) { return e.starts_with("unpin"); }) == 1);
        CHECK(at(log, "commit") < at(log, unpin));
        CHECK(at(log, unpin) < at(log, "host_commit"));
    }
    rig.world.log.clear();
    d.run(Mode::Decode, 5, 1);  // Result 5: no Promotion of MOE's
    CHECK(rig.world.count("unpin 0 11") == 0);
}

TEST_CASE("MOE copies: a throw from the Expert Cache's apply unpins the tick's pins") {
    CopyRig rig;
    rig.world.throw_apply = true;
    rig.world.decide = [](std::size_t n) { return n == 1 ? promote({{1, 1}, {2, 2}}) : placement::Decisions{}; };
    Driver d = rig.driver();
    CHECK_THROWS_AS(d.run(Mode::Decode, 0, 1), std::invalid_argument);
    CHECK(rig.world.count("pin 0 1") == 1);
    CHECK(rig.world.count("unpin 0 1") == 1);
    CHECK(rig.world.count("unpin 0 2") == 1);
}

namespace {

// HostRig over a budget whose copies feed Promotions: experts 0/2 (filled, resident) and 0/3 (its fill read held
// open: loading); every pick is Hot, so no step reads.
struct DuplicateRig {
    std::vector<PromotionReport> reports;
    HostRig rig;

    static HostRig::Setup setup(std::vector<PromotionReport>& reports) {
        HostRig::Setup s{
            .budget = hand_budget({{12, 2}, {12, 2}}, [](std::uint32_t i) { return static_cast<std::uint8_t>(i % 2); }),
            .records = {},
            .options = {}};
        s.budget.copies_feed_promotions = true;
        s.records = hostcache::records(s.budget);
        s.options.promotion_result = [&reports](const PromotionReport& r) { reports.push_back(r); };
        return s;
    }

    DuplicateRig() : rig(setup(reports)) {
        rig.world.slot = [](int, int) { return 0; };
        rig.world.host_fill_loads = std::vector<placement::Prefetch>{
            {.id = 1000, .layer = 0, .expert = 2}, {.id = 1001, .layer = 0, .expert = 3}};
        rig.prepare();
        const FileRange loading = rig.records.at(3);
        rig.land_fill(2, [loading](const FileRange& r) { return r.offset == loading.offset; });
    }
    std::uint8_t flags(int expert) const { return rig.cache->flags(hostcache::must(rig.cache->find(0, expert))); }
};

}  // namespace

TEST_CASE("MOE copies: over the real Host Cache, pinned until the Result, then a duplicate, source or not") {
    using ttiom::HostCache;
    DuplicateRig x;
    HostRig& rig = x.rig;
    rig.world.decide = [](std::size_t n) { return n == 1 ? promote({{1, 2}, {2, 3}}) : placement::Decisions{}; };
    Driver d = rig.driver();
    d.run(Mode::Decode, 0, 1);  // the fill's 0/2 is resident at begin; the tick pins it, not the loading 0/3
    CHECK(rig.cache->state(hostcache::must(rig.cache->find(0, 2))) == HostCache::State::resident);
    CHECK((x.flags(2) & HostCache::pinned) != 0);
    CHECK((x.flags(3) & HostCache::pinned) == 0);
    REQUIRE(rig.world.applied_copies.size() == 1);
    REQUIRE(rig.world.applied_copies[0].size() == 1);
    CHECK(rig.world.applied_copies[0][0].id == 1);
    CHECK(rig.world.applied_copies[0][0].bytes.size() == rig.records.at(2).size);
    CHECK(x.reports.empty());

    rig.world.commit_results = true;
    rig.world.next_result_id = 1;
    d.run(Mode::Decode, 1, 1);  // Result 1, done
    CHECK((x.flags(2) & HostCache::pinned) == 0);
    CHECK((x.flags(2) & HostCache::duplicate) != 0);
    REQUIRE(x.reports.size() == 1);
    CHECK(x.reports[0].id == 1);
    CHECK(x.reports[0].layer == 0);
    CHECK(x.reports[0].expert == 2);
    CHECK(x.reports[0].copy);
    CHECK(x.reports[0].from_host);
    CHECK(x.reports[0].status == Status::done);
    CHECK(x.reports[0].duplicate);

    d.run(Mode::Decode, 2, 1);  // Result 2, done: 0/3's slot (still loading) is a duplicate too
    CHECK((x.flags(3) & HostCache::duplicate) != 0);
    REQUIRE(x.reports.size() == 2);
    CHECK(x.reports[1].id == 2);
    CHECK_FALSE(x.reports[1].copy);
    CHECK_FALSE(x.reports[1].from_host);
    CHECK(x.reports[1].duplicate);

    d.run(Mode::Decode, 3, 1);  // Result 3: no Promotion of MOE's, no report
    CHECK(x.reports.size() == 2);
}

TEST_CASE("MOE copies: a failed Promotion reports its status and leaves no duplicate") {
    using ttiom::HostCache;
    DuplicateRig x;
    HostRig& rig = x.rig;
    rig.world.result_status = {{1, Status::failed}};
    rig.world.decide = [](std::size_t n) { return n == 1 ? promote({{1, 2}}) : placement::Decisions{}; };
    Driver d = rig.driver();
    d.run(Mode::Decode, 0, 1);
    rig.world.commit_results = true;
    rig.world.next_result_id = 1;
    d.run(Mode::Decode, 1, 1);
    CHECK((x.flags(2) & HostCache::pinned) == 0);
    CHECK((x.flags(2) & HostCache::duplicate) == 0);
    REQUIRE(x.reports.size() == 1);
    CHECK(x.reports[0].copy);
    CHECK(x.reports[0].status == Status::failed);
    CHECK_FALSE(x.reports[0].duplicate);
}
