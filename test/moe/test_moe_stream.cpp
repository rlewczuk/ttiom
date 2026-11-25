// SPDX-License-Identifier: Apache-2.0

// MOE's streaming prefill (005-SSD-STREAMING/PREFILL-STREAM): a chunk step's Offline Experts through stream slots
// in ascending id, once each, no lease, no displacement of the Host Cache, the Policy's inputs, the 32-row demand
// path and the startup refusal, over the real HostCache behind a logging seam (HostRig) and FakeCold.

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "../hostcache/host_cache_test.hpp"
#include "fakes.hpp"

namespace {

using namespace ttiom::test::moe;
using Mode = ::ttiom::dense::Mode;
using State = ttiom::HostCache::State;
using Tier = ttiom::placement::Tier;

constexpr int kS = 3;  // prefill.stream_slots

std::uint64_t offset_of(int layer, int expert) { return ((std::uint64_t(layer) * 384) + expert) * 12288; }

// Row r of a chunk picks 6 of the 10 even experts 100 .. 118, every one in many rows.
int chunk_pick(int, std::int64_t pos, int j) {
    return 100 + (2 * static_cast<int>((pos + (std::int64_t{3} * j)) % 10));
}

std::vector<ttiom::placement::Prefetch> fill_of(const std::vector<std::pair<int, int>>& at) {
    std::vector<ttiom::placement::Prefetch> f;
    f.reserve(at.size());
    for (const auto& [l, e] : at) {
        f.push_back(
            {.id = static_cast<std::uint32_t>(1 + f.size()),
             .layer = static_cast<std::uint16_t>(l),
             .expert = static_cast<ttiom::placement::Expert>(e)});
    }
    return f;
}

// Experts 104 and 110 of every layer resident (the fill's, landed).
std::vector<std::pair<int, int>> residents() {
    std::vector<std::pair<int, int>> r;
    for (int l = 0; l < kLayers; ++l) {
        r.emplace_back(l, 104);
        r.emplace_back(l, 110);
    }
    return r;
}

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

// What a chunk step must leave as it was: the resident map entries with a hash of their slots' bytes, and the
// lingering transients with their slots.
struct HostView {
    std::set<std::tuple<int, int, int, std::uint32_t>> resident, lingering;  // (layer, expert, slot class, index)
    std::uint64_t hash = 1469598103934665603ULL;
    bool operator==(const HostView&) const = default;
};

HostView view(HostRig& rig) {
    HostView v;
    for (int l = 0; l < kLayers; ++l) {
        for (int e = 0; e < 384; ++e) {
            const auto s = rig.cache->find(l, e);
            if (!s) {
                continue;
            }
            const State st = rig.cache->state(*s);
            if (st == State::resident) {
                v.resident.emplace(l, e, s->cls, s->index);
                const std::size_t bytes = std::size_t{s->cls + 1u} * 4096;
                for (std::size_t i = 0; i < bytes; ++i) {
                    v.hash = (v.hash ^ static_cast<std::uint8_t>(s->data[i])) * 1099511628211ULL;
                }
            } else if (st == State::free) {
                v.lingering.emplace(l, e, s->cls, s->index);
            }
        }
    }
    return v;
}

// The view without the lingering entries in slots the stream took (the oldest lingering, § 10.7's reuse order).
HostView outside_stream(HostView v, const HostRig& rig) {
    std::set<std::pair<int, std::uint32_t>> taken;
    for (const auto& slots : rig.world.end_stream_slots) {
        for (const ttiom::HostSlot& s : slots) {
            taken.emplace(s.cls, s.index);
        }
    }
    std::erase_if(v.lingering, [&](const auto& t) { return taken.contains({std::get<2>(t), std::get<3>(t)}); });
    return v;
}

HostRig::Setup setup(std::uint32_t even_slots, int stream_slots = kS) {
    HostRig::Setup s{
        .budget =
            hand_budget({{even_slots, 2}, {12, 2}}, [](std::uint32_t i) { return static_cast<std::uint8_t>(i % 2); }),
        .records = {},
        .options = {.stream_slots = stream_slots}};
    s.records = ttiom::test::hostcache::records(s.budget);
    return s;
}

}  // namespace

TEST_SUITE("stream") {
    TEST_CASE("MOE stream: a chunk step reads each Offline Expert once, ascending, in at most S stream slots") {
        HostRig rig(setup(100));
        rig.world.host_fill_loads = fill_of(residents());
        rig.prepare();
        rig.land_fill(std::size_t{2} * kLayers);
        rig.world.log.clear();
        Driver d = rig.driver();
        d.picks = chunk_pick;
        d.run(Mode::Prefill, 0, kChunk);
        const std::vector<std::string> offline{"100", "102", "106", "108", "112", "114", "116", "118"};
        for (int l = 0; l < kLayers; ++l) {
            CAPTURE(l);
            CHECK(layer_log(rig.world, "wave_read", l) == offline);      // once each
            CHECK(layer_log(rig.world, "reader_submit", l) == offline);  // sent in ascending id
            CHECK(layer_log(rig.world, "lease", l).empty());
            CHECK(layer_log(rig.world, "demand", l).empty());
            for (const ttiom::placement::Tier t : rig.policy->observed.at(static_cast<std::size_t>(l)).tiers) {
                CHECK(t != Tier::device);
            }
        }
        CHECK(rig.world.count("stream 0") == kS * kLayers);  // never more than S, each asserted at its hand-out
        CHECK(rig.world.count("end_stream 3") == kLayers);
        CHECK(rig.world.count("end_waves 0") == kLayers);  // the stream slots have no map entry
        for (const auto& slots : rig.world.end_stream_slots) {
            for (const ttiom::HostSlot& s : slots) {
                CHECK(rig.cache->state(s) == State::free);
            }
        }
        CHECK(rig.submits(ttiom::reader::ByteClass::demand) == offline.size() * kLayers);
        CHECK(rig.step->counters().offline_picks + rig.step->counters().host_picks == kChunk * kK * kLayers);
        for (const ColdRun& r : rig.world.cold_runs) {
            CHECK(r.downs_first);  // a chunk step's job claims downs first
        }
    }

    TEST_CASE("MOE stream: wave reads made ready out of order are still sent in ascending id, each once") {
        // Two classes stream in each layer: rows of even position pick the even experts 100 .. 110 (class 0, 104 and
        // 110 resident), odd ones the odd experts 101 .. 111 (class 1). FakeCold hands each run of chained reads to
        // MOE in descending id, so only the ordered issue puts them back in file order.
        HostRig rig(setup(100));
        rig.world.host_fill_loads = fill_of(residents());
        rig.prepare();
        rig.land_fill(std::size_t{2} * kLayers);
        rig.world.log.clear();
        rig.world.cold_waves_held = true;
        Driver d = rig.driver();
        d.picks = [](int, std::int64_t pos, int j) {
            return 100 + static_cast<int>((pos + (std::int64_t{2} * j)) % 12);
        };
        d.run(Mode::Prefill, 0, kChunk);
        const std::vector<std::string> offline{"100", "101", "102", "103", "105", "106", "107", "108", "109", "111"};
        for (int l = 0; l < kLayers; ++l) {
            CAPTURE(l);
            std::vector<std::string> read = layer_log(rig.world, "wave_read", l);
            CHECK(read != offline);  // made ready out of order
            std::sort(read.begin(), read.end());
            CHECK(read == offline);                                      // once each
            CHECK(layer_log(rig.world, "reader_submit", l) == offline);  // sent in ascending id
        }
        CHECK(rig.world.count("end_stream 6") == kLayers);  // S per class
    }

    TEST_CASE("MOE stream: an expert loading at route time is joined, not read again") {
        HostRig rig(setup(100));
        std::vector<std::pair<int, int>> at = residents();
        at.emplace_back(5, 116);  // last: its read stays open, the others land
        rig.world.host_fill_loads = fill_of(at);
        rig.prepare();
        rig.land_fill(at.size(), [](const ttiom::FileRange& r) { return r.offset == offset_of(5, 116); });
        rig.world.on_arrival = [&rig](int layer, int expert) {
            rig.complete_demands();
            if (layer == 5 && expert == 116) {
                for (const auto& q : rig.reads.submitted()) {
                    if (q.range.offset == offset_of(5, 116)) {
                        rig.reads.try_complete(q.ticket);
                    }
                }
            }
        };
        rig.world.log.clear();
        Driver d = rig.driver();
        d.picks = chunk_pick;
        d.run(Mode::Prefill, 0, kChunk);
        CHECK(rig.world.count("demand 5 116") == 1);  // the join raises the fill read
        CHECK(rig.world.count("wave_read 5 116") == 0);
        CHECK(
            layer_log(rig.world, "wave_read", 5) ==
            std::vector<std::string>{"100", "102", "106", "108", "112", "114", "118"});
        CHECK(rig.world.count("wave_read 4 116") == 1);
    }

    TEST_CASE("MOE stream: no displacement over a chunk step and a three-chunk prompt with its end_prompt tick") {
        HostRig rig(setup(100));
        rig.world.host_fill_loads = fill_of(residents());
        rig.prepare();
        rig.land_fill(std::size_t{2} * kLayers);
        Driver d = rig.driver();
        // A decode step leaves lingering transients (its leases' last 20 slots) beside the residents.
        d.picks = [](int, std::int64_t, int j) { return std::array{104, 110, 120, 122, 124, 126}.at(j); };
        d.run(Mode::Decode, 0, 1);
        const HostView before = view(rig);
        REQUIRE(before.resident.size() == 2 * kLayers);
        REQUIRE(!before.lingering.empty());
        d.picks = chunk_pick;
        d.run(Mode::Prefill, 0, kChunk);
        CHECK(outside_stream(view(rig), rig) == outside_stream(before, rig));
        CHECK(view(rig).resident == before.resident);
        const std::size_t ticks = rig.policy->ticks.size();
        for (int c = 0; c < 3; ++c) {
            d.run(Mode::Prefill, std::int64_t{c} * kChunk, kChunk);
        }
        rig.step->end_prompt(0);
        CHECK(outside_stream(view(rig), rig) == outside_stream(before, rig));
        CHECK(view(rig).hash == before.hash);
        CHECK(before.lingering.size() - outside_stream(before, rig).lingering.size() <= kS);  // one chunk's slots
        for (const auto& slots : rig.world.end_stream_slots) {
            for (const ttiom::HostSlot& s : slots) {
                CHECK(rig.cache->state(s) == State::free);
                CHECK(rig.cache->landed(s).load());
            }
        }
        REQUIRE(rig.policy->ticks.size() == ticks + 1);
        CHECK(rig.policy->ticks.back().phase == ttiom::placement::Phase::prefill);
        CHECK(rig.policy->ticks.back().transients.empty());
        // Every chunk step's streamed pick was seen as Offline.
        const auto& steps = rig.policy->observed;
        REQUIRE(steps.size() == std::size_t{5} * kLayers);
        for (std::size_t i = kLayers; i < steps.size(); ++i) {
            const ObservedStep& s = steps[i];
            for (std::size_t p = 0; p < s.experts.size(); ++p) {
                const bool resident = s.experts[p] == 104 || s.experts[p] == 110;
                CHECK(s.tiers[p] == (resident ? Tier::host : Tier::offline));
            }
        }
    }

    TEST_CASE("MOE stream: a class whose whole reserve lingers with the layer's picks streams from its chain heads") {
        // Class 1 is layer 5's experts 100 .. 109 alone, 4 slots (a layer that is a size class of its own). A decode
        // step leaves 100 .. 103 lingering in all four; a chunk then picks 100 .. 109 at every layer, so at layer 5
        // every slot of class 1 is a touched hit and stream_slot gives none.
        HostRig::Setup s{
            .budget = hand_budget(
                {{200, 2}, {4, 2}},
                [](std::uint32_t i) {
                    return static_cast<std::uint8_t>(i / 384 == 5 && i % 384 >= 100 && i % 384 < 110 ? 1 : 0);
                }),
            .records = {},
            .options = {.stream_slots = kS}};
        s.records = ttiom::test::hostcache::records(s.budget);
        HostRig rig(std::move(s));
        rig.prepare();
        Driver d = rig.driver();
        d.picks = [](int, std::int64_t, int j) { return std::array{100, 101, 102, 103, 120, 121}.at(j); };
        d.run(Mode::Decode, 0, 1);
        const HostView before = view(rig);
        REQUIRE(std::count_if(before.lingering.begin(), before.lingering.end(), [](const auto& t) {
                    return std::get<2>(t) == 1;
                }) == 4);
        rig.world.log.clear();
        d.picks = [](int, std::int64_t pos, int j) { return 100 + static_cast<int>((pos + j) % 10); };
        d.run(Mode::Prefill, 0, kChunk);
        // The lowest S heads, 100 .. 102, became stream slots; 103 is a lingering hit as before.
        for (int l = 0; l < kLayers; ++l) {
            CAPTURE(l);
            CHECK(
                layer_log(rig.world, "stream_head", l) ==
                (l == 5 ? std::vector<std::string>{"100", "101", "102"} : std::vector<std::string>{}));
        }
        CHECK(
            layer_log(rig.world, "reader_submit", 5) ==
            std::vector<std::string>{"104", "105", "106", "107", "108", "109"});
        const HostView after = view(rig);
        CHECK(outside_stream(after, rig) == outside_stream(before, rig));
        for (int e = 100; e < 110; ++e) {
            CAPTURE(e);
            CHECK(rig.cache->find(5, e).has_value() == (e == 103));  // no map entry for a streamed expert
        }
        for (const auto& slots : rig.world.end_stream_slots) {
            for (const ttiom::HostSlot& h : slots) {
                CHECK(rig.cache->state(h) == State::free);
            }
        }
        const ObservedStep& l5 = rig.policy->observed.at(kLayers + 5);
        for (std::size_t p = 0; p < l5.experts.size(); ++p) {
            CHECK(l5.tiers[p] == (l5.experts[p] < 104 ? Tier::host : Tier::offline));
        }
    }

    TEST_CASE("MOE stream: a layer-skip chunk routed through layers 0 .. S − 1 reads, counts and times only those") {
        constexpr int S = 20;  // the model's skip source; MOE knows no source, only the layers routed
        HostRig rig(setup(100));
        rig.world.host_fill_loads = fill_of(residents());
        rig.prepare();
        rig.land_fill(std::size_t{2} * kLayers);
        rig.world.log.clear();
        std::vector<std::vector<std::uint64_t>> before;
        for (int l = 0; l < kLayers; ++l) {
            const auto c = rig.profile.counts(static_cast<std::uint16_t>(l));
            before.emplace_back(c.begin(), c.end());
        }
        const auto gained = [&](int l) {
            const auto c = rig.profile.counts(static_cast<std::uint16_t>(l));
            std::uint64_t n = 0;
            for (std::size_t e = 0; e < c.size(); ++e) {
                n += c[e] - before[static_cast<std::size_t>(l)][e];
            }
            return n;
        };
        Driver d = rig.driver();
        d.picks = chunk_pick;
        d.layers = S;
        d.run(Mode::Prefill, 0, kChunk);
        const std::vector<std::string> offline{"100", "102", "106", "108", "112", "114", "116", "118"};
        for (int l = 0; l < kLayers; ++l) {
            CAPTURE(l);
            const bool ran = l < S;
            CHECK(layer_log(rig.world, "wave_read", l) == (ran ? offline : std::vector<std::string>{}));
            CHECK(layer_log(rig.world, "reader_submit", l) == (ran ? offline : std::vector<std::string>{}));
            CHECK(layer_log(rig.world, "demand", l).empty());
            CHECK(gained(l) == (ran ? std::uint64_t{kChunk} * kK : 0));
        }
        CHECK(rig.world.count("end_stream 3") == S);
        CHECK(rig.policy->observed.size() == static_cast<std::size_t>(S));  // the Policy's inputs: routed layers only
        CHECK(rig.step->counters().offline_picks + rig.step->counters().host_picks == kChunk * kK * S);
        const auto last = rig.step->last_step();
        REQUIRE(last.size() == static_cast<std::size_t>(kLayers));
        for (int l = S; l < kLayers; ++l) {
            CAPTURE(l);
            CHECK(last[static_cast<std::size_t>(l)].layer_ms == 0.0f);
            CHECK(last[static_cast<std::size_t>(l)].cpu_ms == 0.0f);
            CHECK(last[static_cast<std::size_t>(l)].device_ms == 0.0f);
        }
        // The next chunk runs every layer as without the skip; the prompt's tick counts both chunks' rows.
        rig.world.log.clear();
        d.layers = kLayers;
        d.run(Mode::Prefill, kChunk, kChunk);
        for (int l = 0; l < kLayers; ++l) {
            CAPTURE(l);
            CHECK(layer_log(rig.world, "wave_read", l) == offline);
            CHECK(gained(l) == std::uint64_t{kChunk} * kK * (l < S ? 2 : 1));
        }
        CHECK(rig.policy->observed.size() == static_cast<std::size_t>(S + kLayers));
        const std::size_t ticks = rig.policy->ticks.size();
        rig.step->end_prompt(0);
        REQUIRE(rig.policy->ticks.size() == ticks + 1);
        CHECK(rig.policy->ticks.back().phase == ttiom::placement::Phase::prefill);
        CHECK(rig.policy->ticks.back().tokens == 2 * kChunk);
    }

    TEST_CASE("MOE stream: after a chunk step or a sweep no read is open; the next 32-row step reads its own only") {
        // § 8.2.5 under streaming: a chunk's stream reads all land within its call and its stream slots are free at
        // its end, so a 32-row step of 32 Sessions after it waits behind no prefill read.
        for (const bool sweep : {false, true}) {
            CAPTURE(sweep);
            HostRig rig(setup(100));
            rig.world.host_fill_loads = fill_of(residents());
            rig.prepare(sweep ? 4 * kChunk : 0);
            rig.land_fill(std::size_t{2} * kLayers);
            Driver d = rig.driver();
            // The prompt's rows pick chunk_pick's; the decode rows (at 1000 + s) 130 .. 139, which no chunk picks.
            d.picks = [](int l, std::int64_t pos, int j) {
                return pos >= 1000 ? 130 + static_cast<int>((pos + j) % 10) : chunk_pick(l, pos, j);
            };
            if (sweep) {
                d.sweep(0, (2 * kChunk) + 40);
            } else {
                d.run(Mode::Prefill, 0, kChunk);
            }
            REQUIRE_FALSE(rig.world.end_stream_slots.empty());
            for (const auto& slots : rig.world.end_stream_slots) {
                for (const ttiom::HostSlot& slot : slots) {
                    CHECK(rig.cache->state(slot) == State::free);  // back in the reserve
                }
            }
            const auto before = rig.reads.submitted();
            for (const auto& q : before) {
                CHECK_FALSE(rig.reads.try_complete(q.ticket));  // none still open
            }
            std::vector<Row> rows;
            for (int s = 0; s < 32; ++s) {
                rows.push_back({s, 1000 + s, Mode::Decode});
            }
            d.run_rows(rows);
            const auto after = rig.reads.submitted();
            REQUIRE(after.size() == before.size() + (10 * kLayers));
            for (std::size_t i = before.size(); i < after.size(); ++i) {
                const std::string name = rig.named(after[i].range.offset);
                CAPTURE(name);
                const int e = std::stoi(name.substr(name.find(' ') + 1));
                CHECK(after[i].cls == ttiom::reader::ByteClass::demand);
                CHECK((e >= 130 && e < 140));
            }
        }
    }

    TEST_CASE("MOE stream: a prompt tail of at most 32 rows takes the demand path and no stream slot") {
        HostRig rig(setup(100));
        rig.prepare();
        Driver d = rig.driver();
        d.picks = chunk_pick;
        d.run(Mode::Prefill, 0, 20);
        CHECK(rig.world.count("stream 0") == 0);
        CHECK(rig.world.count("end_stream 0") == 0);
        CHECK(layer_log(rig.world, "lease", 0).size() == 10);
        CHECK(layer_log(rig.world, "demand", 0).size() == 10);
    }

    TEST_CASE("MOE stream: a class with fewer slots than stream_slots fails prepare with a named error") {
        HostRig rig(setup(4, 5));
        CHECK_THROWS_WITH_AS(
            rig.prepare(), "prefill.stream_slots 5: Host Cache class 0 has 4 slots", std::runtime_error);
    }
}
