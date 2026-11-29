// SPDX-License-Identifier: Apache-2.0

#include <sched.h>

#include <atomic>
#include <chrono>
#include <map>
#include <random>
#include <string>
#include <thread>

#include "support.hpp"
#include "ttiom/prompt_cache/ssd.hpp"

using namespace ttiom::prompt_cache;
using namespace ttiom::prompt_cache::test;

TEST_CASE("ssd tier: its writer runs as pc_ssd_writer on writer_cpus") {
    // No dirs: the Tier writes no files, so the case stays out of suite ssd.
    cpu_set_t own;
    REQUIRE(sched_getaffinity(0, sizeof own, &own) == 0);
    int last = -1;
    for (int c = 0; c < CPU_SETSIZE; ++c) {
        if (CPU_ISSET(c, &own)) {
            last = c;
        }
    }
    REQUIRE(last >= 0);
    REQUIRE(no_thread("pc_ssd_writer"));  // an earlier run's writer may still be listed
    {
        Store store(test_ns(), {.host_bytes = 1u << 20, .block_tokens = B, .sweeper = false});
        PreadReader reader;
        const SsdTier tier(store, {.dirs = {}, .writer_cpus = {last}}, reader);
        CHECK(thread_cpus("pc_ssd_writer") == std::to_string(last));
    }
    CHECK(no_thread("pc_ssd_writer"));
}

TEST_CASE("threads: commit, lookup, reads, forks and allocations from 4 threads keep the invariants") {
    struct Quick : Policy {
        double drop_at(const ObjectFacts& f) const override { return f.unreferenced_since + 0.05; }
    };
    const std::uint64_t capacity = 64 * charge;
    Store s(test_ns(), {.host_bytes = capacity, .block_tokens = B}, std::make_unique<Quick>());  // with the sweeper
    std::vector<Chain> chains;
    for (int i = 0; i < 6; ++i) {
        chains.emplace_back(test_ns(), concat(ids(24), ids(24, 1000 * (i + 1))));
    }
    std::atomic<bool> stop{false};
    std::atomic<int> failures{0}, over{0}, commits{0}, lookups{0}, reads{0}, forks{0}, allocations{0};
    const auto guarded = [&](auto body) {
        return [&, body] {
            try {
                body();
            } catch (...) {
                ++failures;
            }
        };
    };

    std::vector<std::thread> threads;
    threads.emplace_back(guarded([&] {
        std::mt19937 rng(1);
        while (!stop) {
            const Chain& c = chains[rng() % chains.size()];
            const std::int32_t kv = 16 + static_cast<std::int32_t>(rng() % 33);
            Turn t{.id = "t" + std::to_string(rng() % 4), .chain = &c, .prompt_tokens = kv, .kv_tokens = kv};
            for (std::int32_t p = B; p <= kv; p += B) {
                if (auto b = s.allocate(payload)) {
                    t.objects.push_back({.position = p, .payload = std::move(*b)});
                }
            }
            if (auto b = s.allocate(payload)) {
                t.points.push_back({.position = kv - 1});
                t.objects.push_back({.kind = ObjectKind::point, .position = kv - 1, .payload = std::move(*b)});
            }
            s.commit(std::move(t));
            ++commits;
            const Match m = s.lookup(chains[rng() % chains.size()]);
            if (m.cached_tokens > 0 && m.hold.objects().back().position != m.cached_tokens) {
                ++failures;
            }
            ++lookups;
        }
    }));
    threads.emplace_back(guarded([&] {
        while (!stop) {
            if (s.stats().used_bytes[0] > capacity) {
                ++over;
            }
            for (const EntryInfo& e : s.entries()) {
                if (const auto full = s.entry(e.entry.id)) {
                    if (full->entry.tokens.size() < static_cast<std::size_t>(full->entry.kv_tokens)) {
                        ++failures;
                    }
                }
            }
            ++reads;
        }
    }));
    threads.emplace_back(guarded([&] {
        std::mt19937 rng(3);
        while (!stop) {
            const std::string from = "t" + std::to_string(rng() % 4), id = "f" + std::to_string(rng() % 3);
            (void)s.fork(id, from, {});
            (void)s.set_ttl(id, {.mode = Ttl::fixed, .seconds = 3600});
            if (rng() % 3 == 0) {
                (void)s.remove(id);
            }
            ++forks;
        }
    }));
    threads.emplace_back(guarded([&] {
        while (!stop) {
            std::vector<Buffer> live;
            for (int i = 0; i < 4; ++i) {
                if (auto b = s.allocate(payload)) {
                    live.push_back(std::move(*b));
                }
            }
            ++allocations;
        }
    }));
    std::this_thread::sleep_for(std::chrono::seconds(1));
    stop = true;
    for (std::thread& t : threads) {
        t.join();
    }

    CHECK(failures == 0);
    CHECK(over == 0);
    CHECK(commits > 0);
    CHECK(lookups > 0);
    CHECK(reads > 0);
    CHECK(forks > 0);
    CHECK(allocations > 0);
    MESSAGE(
        "commits " << commits.load() << ", reads " << reads.load() << ", forks " << forks.load() << ", allocations "
                   << allocations.load());

    // Every object's refs equal a recount from the Entries.
    std::map<std::pair<ObjectKind, Key>, std::int32_t> recount;
    for (const EntryInfo& listed : s.entries()) {
        const auto e = s.entry(listed.entry.id);
        REQUIRE(e);
        const Chain c(test_ns(), e->entry.tokens);
        for (std::int32_t p = B; p <= e->entry.kv_tokens; p += B) {
            ++recount[{ObjectKind::block, c.at(p)}];
        }
        for (const PointRef& p : e->entry.points) {
            ++recount[{ObjectKind::point, c.at(p.position)}];
        }
    }
    for (const ObjectSummary& o : s.objects(Tier::host)) {
        const auto it = recount.find({o.object.kind, o.object.key});
        CHECK(o.refs == (it == recount.end() ? 0 : it->second));
    }
    CHECK(s.stats().used_bytes[0] <= capacity);
}
