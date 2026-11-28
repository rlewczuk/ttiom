// SPDX-License-Identifier: Apache-2.0

// The SSD Tier's fetch against a cancel, with the interleaving forced (006-CACHE/SSD-STORE, Review R2-1). Its own
// executable: it replaces aligned_alloc to pause one fetch between its allocate and its second lock.

#include <stdlib.h>

#include <chrono>
#include <condition_variable>
#include <future>
#include <thread>

#include "ssd_support.hpp"

using namespace ttiom::prompt_cache;
using namespace ttiom::prompt_cache::test;

namespace {

// pass() blocks the armed thread once, until open().
struct Gate {
    std::mutex mu;
    std::condition_variable cv;
    std::atomic<bool> armed{false};
    bool arrived = false, go = false;
    void pass() {
        std::unique_lock lock(mu);
        arrived = true;
        cv.notify_all();
        cv.wait(lock, [&] { return go; });
    }
    void wait_arrived() {
        std::unique_lock lock(mu);
        cv.wait(lock, [&] { return arrived; });
    }
    void open() {
        const std::lock_guard lock(mu);
        go = true;
        cv.notify_all();
    }
};

Gate alloc_gate, rank_gate;
thread_local bool pause_alloc = false, pause_rank = false;

// Store::rank under the Store's lock: the thread marked pause_rank holds that lock at rank_gate.
struct PausingPolicy : Policy {
    RetentionPolicy p;
    explicit PausingPolicy(RetentionConfig c) : p(c) {}
    bool stores(std::int32_t n) const override { return p.stores(n); }
    double expires_at(const Entry& e) const override { return p.expires_at(e); }
    double drop_at(const ObjectFacts& f) const override { return p.drop_at(f); }
    int rank(const ObjectFacts& f, double now) const override {
        if (pause_rank && rank_gate.armed.exchange(false)) {
            rank_gate.pass();
        }
        return p.rank(f, now);
    }
    void evicting(const ObjectFacts& f, int r, Tier t, double now) const override { p.evicting(f, r, t, now); }
};

}  // namespace

// The fetch thread marked pause_alloc stops at its first aligned_alloc (Store::allocate's), at alloc_gate.
extern "C" void* aligned_alloc(size_t alignment, size_t bytes) {
    if (pause_alloc && alloc_gate.armed.exchange(false)) {
        alloc_gate.pass();
    }
    void* p = nullptr;
    return posix_memalign(&p, alignment, bytes) == 0 ? p : nullptr;
}

TEST_SUITE("ssd") {
    TEST_CASE("ssd: cancel waits for its read that another fetch's read would replace") {
        // Regression (Review R2-1): fetch B, between its allocate and its second lock, replaced fetch C's read
        // while that read attached; cancel(C) then returned at once, and C's read attached into C's Hold and called
        // C's done afterwards.
        TempDir tmp;
        Clock clock;
        Warnings w;
        const Chain c(test_ns(), ids(12));
        {
            auto store = ssd_store(clock);
            PreadReader reader;
            SsdTier tier(*store, ssd_config({tmp.path}, clock, w), reader);
            store->commit(turn_of(*store, c, {.id = "e", .points = {{.position = 12, .kind = PointKind::mark}}}));
            tier.wait_idle();
        }
        Store store(test_ns(), config(clock), std::make_unique<PausingPolicy>(RetentionConfig{.min_tokens = 0}));
        DeferReader reader;
        SsdTier tier(store, ssd_config({tmp.path}, clock, w), reader);
        Match mb = store.lookup(c, {.max_position = 12}), mc = store.lookup(c, {.max_position = 12});
        REQUIRE(mc.hold.objects().size() == 2);
        REQUIRE_FALSE(mc.hold.objects()[0].host);
        Fetched fb, fc;

        // B stops after allocating the Block's buffer, before it registers its read.
        alloc_gate.armed = true;
        std::thread tb([&] {
            pause_alloc = true;
            tier.fetch(mb.hold, fb.fn());
        });
        alloc_gate.wait_arrived();
        // C starts its own reads of both objects.
        const std::uint64_t ic = tier.fetch(mc.hold, fc.fn());
        CHECK(reader.reads == 4);
        // A helper holds the Store's lock, so C's Block read, once complete, waits in Store::attach (`completing`).
        rank_gate.armed = true;
        std::thread th([&] {
            pause_rank = true;
            (void)store.object(ObjectKind::block, c.at(8));
        });
        rank_gate.wait_arrived();
        std::thread tr([&] { reader.release(); });
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        // B goes on to its second lock while C's read attaches.
        alloc_gate.open();
        std::this_thread::sleep_for(std::chrono::milliseconds(200));

        struct AtReturn {
            bool done;
            std::shared_ptr<const Buffer> host;
        };
        auto cancelled = std::async(std::launch::async, [&] {
            tier.cancel(ic);
            const std::lock_guard lock(fc.mu);
            return AtReturn{fc.done, mc.hold.objects()[0].host};
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        rank_gate.open();
        th.join();
        const AtReturn at = cancelled.get();
        tb.join();
        tr.join();
        reader.release();

        CHECK(at.done);  // done was called by the time cancel returned
        CHECK(fc.calls == 1);
        CHECK(mc.hold.objects()[0].host == at.host);  // the Hold untouched after cancel returned
        REQUIRE(fb.done);
        CHECK(fb.result.loaded.size() == 2);
        CHECK(fb.result.failed.empty());
        CHECK(tier.stats().corrupt == 0);
        CHECK(w.size() == 0);
    }
}  // TEST_SUITE
