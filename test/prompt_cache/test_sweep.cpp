// SPDX-License-Identifier: Apache-2.0

#include <sched.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

#include "support.hpp"

using namespace ttiom::prompt_cache;
using namespace ttiom::prompt_cache::test;

namespace {

// Entries live 10 s after their last use; unreferenced objects 5 s.
struct Short : Policy {
    double expires_at(const Entry& e) const override { return e.last_used + 10; }
    double drop_at(const ObjectFacts& f) const override { return f.unreferenced_since + 5; }
};

// Cpus_allowed_list of this process's thread named `name`; none: no such thread.
std::optional<std::string> thread_cpus(const std::string& name) {
    for (const auto& task : std::filesystem::directory_iterator("/proc/self/task")) {
        std::ifstream in(task.path() / "status");
        std::string line, found, cpus;
        while (std::getline(in, line)) {
            if (line.starts_with("Name:\t")) {
                found = line.substr(6);
            } else if (line.starts_with("Cpus_allowed_list:\t")) {
                cpus = line.substr(19);
            }
        }
        if (found == name) {
            return cpus;
        }
    }
    return std::nullopt;
}

// A joined thread stays in /proc/self/task for a moment after pthread_join returns
// (until the kernel's release_task), so absence is awaited, up to 1 s.
bool no_thread(const std::string& name) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    while (thread_cpus(name)) {
        if (std::chrono::steady_clock::now() > deadline) {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return true;
}

}  // namespace

TEST_CASE("sweeper: runs as pc_sweeper on sweeper_cpus; none without the sweeper") {
    cpu_set_t own;
    REQUIRE(sched_getaffinity(0, sizeof own, &own) == 0);
    int last = -1;
    for (int c = 0; c < CPU_SETSIZE; ++c) {
        if (CPU_ISSET(c, &own)) {
            last = c;
        }
    }
    REQUIRE(last >= 0);
    REQUIRE(no_thread("pc_sweeper"));  // an earlier case's sweeper may still be listed
    {
        const Store none(test_ns(), {.host_bytes = 1u << 20, .block_tokens = B, .sweeper = false});
        CHECK_FALSE(thread_cpus("pc_sweeper").has_value());
    }
    {
        const Store s(test_ns(), {.host_bytes = 1u << 20, .block_tokens = B, .sweeper_cpus = {last}});
        CHECK(thread_cpus("pc_sweeper") == std::to_string(last));
    }
    CHECK(no_thread("pc_sweeper"));
}

TEST_CASE("sweep: expired Entries go first, their objects at the Policy's drop time after the expiry") {
    Clock clock;
    Store s(test_ns(), config(clock), std::make_unique<Short>());
    const Chain c(test_ns(), ids(16));
    const Committed out = save(s, c, "a", {16});
    CHECK(out.expires_at == 1010);
    clock.t = 1011;
    s.sweep();
    CHECK_FALSE(s.entry("a"));
    const auto o = s.object(ObjectKind::block, c.at(8));
    REQUIRE(o);
    CHECK(o->unreferenced_since == 1010);  // the expiry time, not the sweep's
    clock.t = 1014.9;
    s.sweep();
    CHECK(s.objects(Tier::host).size() == 3);
    clock.t = 1015;
    CHECK(s.allocate(1).has_value());  // allocate sweeps first
    CHECK(s.objects(Tier::host).empty());
    CHECK(s.stats().evictions == 0);  // a sweep is not an eviction
}

TEST_CASE("sweep: a held unreferenced object stays until its Hold goes") {
    Clock clock;
    Store s(test_ns(), config(clock), std::make_unique<Short>());
    const Chain c(test_ns(), ids(16));
    save(s, c, "a", {15});
    {
        const Match m = s.lookup(c);
        REQUIRE(m.cached_tokens == 15);
        clock.t = 1020;
        s.sweep();
        CHECK_FALSE(s.entry("a"));
        CHECK(s.objects(Tier::host).size() == 2);  // Block 2 went; Block 1 and the point are held
    }
    s.sweep();
    CHECK(s.objects(Tier::host).empty());
}

TEST_CASE("sweeper: an orphaned suffix goes 0.5-1.5 s after its commit, with no further call") {
    struct Half : Policy {
        double drop_at(const ObjectFacts& f) const override { return f.unreferenced_since + 0.5; }
    };
    struct Drops : TierHooks {
        std::mutex mu;
        std::vector<std::chrono::steady_clock::time_point> at;
        void stored(const ObjectFacts&, const Payload&) override {}
        bool evicting_host(const ObjectFacts&, const Payload&) override { return false; }
        void dropped(const ObjectRef&) override {
            const std::lock_guard lock(mu);
            at.push_back(std::chrono::steady_clock::now());
        }
        void entry_changed(const Entry&) override {}
        void entry_removed(std::string_view) override {}
    } drops;
    Store s(test_ns(), {.host_bytes = 1u << 24, .block_tokens = B}, std::make_unique<Half>());
    s.set_hooks(&drops);
    const Chain first(test_ns(), ids(40));
    save(s, first, "a", {37});
    const Chain moved(test_ns(), concat(ids(25), ids(15, 900)));
    Turn t{.id = "a", .chain = &moved, .prompt_tokens = 40, .kv_tokens = 40};
    const auto committed = std::chrono::steady_clock::now();
    s.commit(std::move(t));  // Blocks 4, 5 and the point at 37 are orphans now
    std::this_thread::sleep_for(std::chrono::milliseconds(1600));
    const std::lock_guard lock(drops.mu);
    REQUIRE(drops.at.size() == 3);
    for (const auto when : drops.at) {
        const double after = std::chrono::duration<double>(when - committed).count();
        CHECK(after >= 0.5);
        CHECK(after <= 1.5);
    }
}
