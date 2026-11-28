// SPDX-License-Identifier: Apache-2.0

// The SSD Tier's write-behind points, flush and fetch (006-CACHE/SSD-STORE).

#include <stdexcept>

#include "ssd_support.hpp"

using namespace ttiom::prompt_cache;
using namespace ttiom::prompt_cache::test;

namespace {

bool point_on_disk(const fs::path& dir, const Chain& c, std::int32_t r) {
    return fs::exists(object_file(dir, ObjectKind::point, c.at(r), r, payload));
}

}  // namespace

TEST_SUITE("ssd") {
    TEST_CASE("ssd: write-behind") {
        TempDir tmp;
        Clock clock;
        Warnings w;
        auto store = ssd_store(clock);
        PreadReader reader;
        auto tier = std::make_unique<SsdTier>(*store, ssd_config({tmp.path}, clock, w), reader);
        const double t0 = clock.t;

        // a: an end-of-generation point.
        const Chain a(test_ns(), ids(12));
        store->commit(turn_of(
            *store,
            a,
            {.id = "a", .prompt = 8, .kv = 12, .points = {{.position = 12, .kind = PointKind::generation_end}}}));
        // b: an end-of-prompt point, superseded by b's next turn before it is due.
        const Chain b1(test_ns(), ids(12, 200));
        const Chain b2(test_ns(), concat(ids(12, 200), ids(8, 300)));
        store->commit(turn_of(
            *store,
            b1,
            {.id = "b", .prompt = 10, .kv = 12, .points = {{.position = 10, .kind = PointKind::prompt_end}}}));
        tier->wait_idle();
        CHECK(tier->stats().pending == 2);
        clock.t = t0 + 10;
        store->commit(turn_of(*store, b2, {.id = "b", .points = {{.position = 20, .kind = PointKind::prompt_end}}}));

        clock.t = t0 + 29;
        tier->wait_idle();
        CHECK_FALSE(point_on_disk(tmp.path, a, 12));
        clock.t = t0 + 31;
        tier->wait_idle();
        CHECK(point_on_disk(tmp.path, a, 12));
        CHECK_FALSE(point_on_disk(tmp.path, b1, 10));
        CHECK_FALSE(point_on_disk(tmp.path, b2, 20));
        clock.t = t0 + 41;
        tier->wait_idle();
        CHECK(point_on_disk(tmp.path, b2, 20));
        CHECK_FALSE(point_on_disk(tmp.path, b1, 10));  // superseded: never written
        CHECK(tier->stats().pending == 0);

        // Blocks and marks go at once, with no clock advance.
        const Chain m(test_ns(), ids(20, 400));
        store->commit(turn_of(*store, m, {.id = "m", .points = {{.position = 20, .kind = PointKind::mark}}}));
        tier->wait_idle();
        CHECK(point_on_disk(tmp.path, m, 20));
        CHECK(fs::exists(object_file(tmp.path, ObjectKind::block, m.at(16), 16, payload)));

        // flush writes every pending point ranked above old_segment.
        const Chain d(test_ns(), ids(12, 500));
        const Chain e1(test_ns(), ids(12, 600));
        const Chain e2(test_ns(), concat(ids(12, 600), ids(8, 700)));
        store->commit(turn_of(
            *store,
            d,
            {.id = "d", .prompt = 8, .kv = 12, .points = {{.position = 12, .kind = PointKind::generation_end}}}));
        store->commit(turn_of(
            *store,
            e1,
            {.id = "e", .prompt = 10, .kv = 12, .points = {{.position = 10, .kind = PointKind::prompt_end}}}));
        store->commit(turn_of(*store, e2, {.id = "e", .points = {{.position = 20, .kind = PointKind::prompt_end}}}));
        tier->wait_idle();
        CHECK(tier->stats().pending == 3);
        const FlushResult f = tier->flush();
        CHECK(f.objects == 2);
        CHECK(f.bytes == 2 * (4096 + 4096));
        CHECK(point_on_disk(tmp.path, d, 12));
        CHECK(point_on_disk(tmp.path, e2, 20));
        CHECK_FALSE(point_on_disk(tmp.path, e1, 10));
        CHECK(tier->stats().pending == 0);

        // A pending point the host evicts is written.
        const Chain g(test_ns(), ids(12, 800));
        store->commit(turn_of(
            *store,
            g,
            {.id = "g", .prompt = 8, .kv = 12, .points = {{.position = 12, .kind = PointKind::generation_end}}}));
        tier->wait_idle();
        CHECK_FALSE(point_on_disk(tmp.path, g, 12));
        store->set_host_capacity(0);
        tier->wait_idle();
        CHECK(point_on_disk(tmp.path, g, 12));
        CHECK(store->object(ObjectKind::point, g.at(12))->object.tiers == tier_bit(Tier::ssd));
        CHECK(w.size() == 0);
    }

    TEST_CASE("ssd: fetch") {
        TempDir tmp;
        Clock clock;
        Warnings w;
        const Chain c(test_ns(), ids(20));
        {
            auto store = ssd_store(clock);
            PreadReader reader;
            auto tier = std::make_unique<SsdTier>(*store, ssd_config({tmp.path}, clock, w), reader);
            store->commit(turn_of(*store, c, {.id = "e", .points = {{.position = 20, .kind = PointKind::mark}}}));
            tier->wait_idle();
        }
        const LookupOptions to20{.max_position = 20};
        const auto files = files_under(ns_dir(tmp.path));

        SUBCASE("two fetches share the reads") {
            auto store = ssd_store(clock);
            DeferReader reader;
            auto tier = std::make_unique<SsdTier>(*store, ssd_config({tmp.path}, clock, w), reader);
            Match m1 = store->lookup(c, to20), m2 = store->lookup(c, to20);
            REQUIRE(m1.hold.objects().size() == 3);
            Fetched f1, f2;
            tier->fetch(m1.hold, f1.fn());
            tier->fetch(m2.hold, f2.fn());
            CHECK(reader.reads == 6);  // a header and a payload read per object
            CHECK_FALSE(f1.done);
            reader.release();
            REQUIRE(f1.done);
            REQUIRE(f2.done);
            CHECK(f1.calls == 1);
            CHECK(f1.result.loaded.size() == 3);
            CHECK(f2.result.loaded.size() == 3);
            for (std::size_t i = 0; i < 3; ++i) {
                REQUIRE(m2.hold.objects()[i].host);
                CHECK(m2.hold.objects()[i].host == m1.hold.objects()[i].host);
            }
            CHECK(reader.reads == 6);
        }
        SUBCASE("a cancel before the reads start ends them skipped") {
            auto store = ssd_store(clock);
            DeferReader reader;
            auto tier = std::make_unique<SsdTier>(*store, ssd_config({tmp.path}, clock, w), reader);
            Match m = store->lookup(c, to20);
            Fetched f;
            const std::uint64_t id = tier->fetch(m.hold, f.fn());
            tier->cancel(id);
            reader.release();
            REQUIRE(f.done);
            CHECK(f.result.skipped.size() == 3);
            CHECK(f.result.loaded.empty());
            CHECK(f.result.failed.empty());
            CHECK(files_under(ns_dir(tmp.path)) == files);
            CHECK(store->lookup(c, to20).cached_tokens == 20);
        }
        SUBCASE("a fetch after a cancel whose reads end later reads the objects again") {
            // Regression (Review R1-1): the second fetch joined the cancelled reads, ended `failed` and deleted
            // the files.
            auto store = ssd_store(clock);
            DeferReader reader;
            reader.defer_cancel = true;
            auto tier = std::make_unique<SsdTier>(*store, ssd_config({tmp.path}, clock, w), reader);
            Match m1 = store->lookup(c, to20), m2 = store->lookup(c, to20);
            Fetched f1, f2;
            tier->cancel(tier->fetch(m1.hold, f1.fn()));
            REQUIRE(f1.done);
            CHECK(f1.result.skipped.size() == 3);
            tier->fetch(m2.hold, f2.fn());
            CHECK(reader.reads == 12);  // its own reads, not joined to the cancelled ones
            reader.release();
            REQUIRE(f2.done);
            CHECK(f2.result.loaded.size() == 3);
            CHECK(f2.result.failed.empty());
            CHECK(f1.calls == 1);
            CHECK(files_under(ns_dir(tmp.path)) == files);
            CHECK(tier->stats().corrupt == 0);
            CHECK(store->lookup(c, to20).cached_tokens == 20);
        }
        SUBCASE("cancelling one of two joined fetches leaves the other loading") {
            auto store = ssd_store(clock);
            DeferReader reader;
            reader.defer_cancel = true;
            auto tier = std::make_unique<SsdTier>(*store, ssd_config({tmp.path}, clock, w), reader);
            Match m1 = store->lookup(c, to20), m2 = store->lookup(c, to20);
            Fetched f1, f2;
            const std::uint64_t id1 = tier->fetch(m1.hold, f1.fn());
            tier->fetch(m2.hold, f2.fn());
            tier->cancel(id1);
            REQUIRE(f1.done);
            CHECK(f1.result.skipped.size() == 3);
            CHECK(reader.cancelled.empty());  // the reads still serve the other fetch
            reader.release();
            REQUIRE(f2.done);
            CHECK(f2.result.loaded.size() == 3);
            CHECK(f2.result.failed.empty());
            CHECK(reader.reads == 6);
            CHECK(files_under(ns_dir(tmp.path)) == files);
        }
        SUBCASE("a reader that throws ends its reads failed") {
            // Regression (Review R2-3): a throw from ObjectReader::read left the read counted live, so the fetch
            // never ended and ~SsdTier waited forever.
            struct Throwing : ObjectReader {
                PreadReader inner;
                int calls = 0;
                std::uint64_t read(
                    const fs::path& f,
                    std::uint64_t o,
                    std::span<std::byte> d,
                    std::function<void(bool)> done) override {
                    if (++calls == 2) {
                        throw std::runtime_error("reader");  // the first object's payload part
                    }
                    return inner.read(f, o, d, std::move(done));
                }
                void cancel(std::uint64_t) override {}
            };
            auto store = ssd_store(clock);
            Throwing reader;
            auto tier = std::make_unique<SsdTier>(*store, ssd_config({tmp.path}, clock, w), reader);
            Match m = store->lookup(c, to20);
            Fetched f;
            tier->fetch(m.hold, f.fn());
            REQUIRE(f.done);
            CHECK(f.calls == 1);
            REQUIRE(f.result.failed.size() == 1);
            CHECK(f.result.failed[0].first == 0);
            CHECK(f.result.loaded == std::vector<std::size_t>{1, 2});
            tier.reset();  // returns: no read is left counted
        }
        SUBCASE("with the host pool full of held objects the rest are skipped") {
            auto store = ssd_store(clock, 2 * charge);
            PreadReader reader;
            auto tier = std::make_unique<SsdTier>(*store, ssd_config({tmp.path}, clock, w), reader);
            Match m = store->lookup(c, to20);
            Fetched f;
            tier->fetch(m.hold, f.fn());
            REQUIRE(f.done);
            CHECK(f.result.loaded == std::vector<std::size_t>{0, 1});
            CHECK(f.result.skipped == std::vector<std::size_t>{2});
            CHECK(files_under(ns_dir(tmp.path)) == files);
        }
        CHECK(w.size() == 0);
    }

}  // TEST_SUITE
