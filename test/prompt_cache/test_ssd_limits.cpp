// SPDX-License-Identifier: Apache-2.0

// The SSD Tier's directory limits, free space, write errors and throttle (006-CACHE/SSD-STORE).

#include <atomic>
#include <cerrno>
#include <chrono>
#include <map>

#include "ssd_support.hpp"

using namespace ttiom::prompt_cache;
using namespace ttiom::prompt_cache::test;

namespace {

constexpr std::uint64_t KiB = 1024, MiB = 1024 * KiB;

// A one-Block Entry of its own chain.
Chain one_block(int i) { return Chain(test_ns(), ids(8, 100 * i + 1)); }

void commit_block(Store& s, const Chain& c, const std::string& id, std::uint64_t bytes) {
    s.commit(turn_of(s, c, {.id = id}, bytes));
}

// The own object files under dir: key hex → path.
std::map<std::string, fs::path> own_objects(const fs::path& dir) {
    std::map<std::string, fs::path> out;
    for (const char* sub : {"blocks", "points"}) {
        for (const fs::path& f : files_under(ns_dir(dir) / sub)) {
            out.emplace(f.filename().string().substr(0, 32), f);
        }
    }
    return out;
}

// The bytes of every namespace's object files under dir, as on disk (the limits count object files only).
std::uint64_t object_bytes_on_disk(const fs::path& dir) {
    std::uint64_t n = 0;
    for (const auto& ns : fs::directory_iterator(dir)) {
        for (const char* sub : {"blocks", "points"}) {
            for (const fs::path& f : files_under(ns.path() / sub)) {
                n += fs::file_size(f);
            }
        }
    }
    return n;
}

}  // namespace

TEST_SUITE("ssd") {
    TEST_CASE("ssd: directory limits") {
        TempDir tmp;
        Clock clock;
        Warnings w;
        const std::vector<fs::path> dirs{tmp.path / "a", tmp.path / "b"};
        const std::vector<std::uint64_t> limits{512 * KiB, 1 * MiB};
        const fs::path foreign = dirs[0] / std::string(32, 'e') / "blocks";
        fs::create_directories(foreign);
        const std::string page(64 * KiB, 'f');
        for (const char* name : {"f1", "f2"}) {
            std::ofstream(foreign / name) << page;
        }
        auto store = ssd_store(clock);
        PreadReader reader;
        SsdConfig cfg = ssd_config(dirs, clock, w);
        cfg.dirs[0].max_bytes = limits[0];
        cfg.dirs[1].max_bytes = limits[1];
        auto tier = std::make_unique<SsdTier>(*store, cfg, reader);
        CHECK(tier->stats().dirs[0].foreign == 128 * KiB);

        constexpr std::uint64_t bytes = 60 * KiB;  // a 64 KiB file
        std::array<std::map<std::string, fs::path>, 2> seen;
        int own_deleted_a = 0;
        for (int i = 0; i < 64; ++i) {  // 4 MiB of objects
            const auto order = store->objects(Tier::ssd);
            const Chain c = one_block(i);
            commit_block(*store, c, "e" + std::to_string(i), bytes);
            tier->wait_idle();
            clock.t += 1;
            const SsdStats s = tier->stats();
            for (std::size_t d = 0; d < 2; ++d) {
                CHECK(s.dirs[d].used + s.dirs[d].foreign <= limits[d]);
                const std::uint64_t on_disk = object_bytes_on_disk(dirs[d]);
                CHECK(on_disk <= limits[d]);
                CHECK(on_disk == s.dirs[d].used + s.dirs[d].foreign);  // the counters match the files
                CHECK(s.dirs[d].limit == limits[d]);
                const auto now = own_objects(dirs[d]);
                // What left the directory is the head of its unpinned objects in eviction order.
                std::vector<std::string> gone;
                for (const auto& [k, p] : seen[d]) {
                    if (!now.contains(k)) {
                        gone.push_back(k);
                    }
                }
                std::size_t head = 0;
                for (const ObjectSummary& o : order) {
                    if (!seen[d].contains(o.object.key.hex())) {
                        continue;
                    }
                    const bool left = std::find(gone.begin(), gone.end(), o.object.key.hex()) != gone.end();
                    if (head < gone.size()) {
                        CHECK(left);
                        head += left;
                    } else {
                        CHECK_FALSE(left);
                    }
                }
                CHECK(head == gone.size());
                if (d == 0 && !gone.empty()) {
                    own_deleted_a += static_cast<int>(gone.size());
                    CHECK(files_under(foreign).empty());  // the foreign namespace went first
                }
                seen[d] = now;
            }
            if (i < 4) {  // both roomy: consecutive objects alternate
                CHECK(own_objects(dirs[static_cast<std::size_t>(i % 2)]).contains(c.at(8).hex()));
            }
        }
        CHECK(own_deleted_a > 0);
        CHECK(files_under(foreign).empty());
        CHECK(tier->stats().skipped_full == 0);
        CHECK(w.size() == 0);
    }

    TEST_CASE("ssd: free space") {
        TempDir tmp;
        Clock clock;
        Warnings w;
        std::atomic<std::uint64_t> avail{1 * MiB};
        const std::vector<fs::path> dirs{tmp.path / "a", tmp.path / "b"};
        auto store = ssd_store(clock);
        PreadReader reader;
        SsdConfig cfg = ssd_config(dirs, clock, w);
        cfg.dirs[0].max_bytes = 2 * MiB;
        cfg.dirs[1].max_bytes = 256 * KiB;
        cfg.limit_refresh_s = 0;
        cfg.space = [&](const fs::path&) { return FsSpace{.avail = avail.load(), .total = 10 * MiB}; };
        auto tier = std::make_unique<SsdTier>(*store, cfg, reader);
        CHECK(tier->stats().dirs[0].limit == 512 * KiB);  // used 0 + 1 MiB − 5% of 10 MiB
        CHECK(tier->stats().dirs[1].limit == 256 * KiB);  // max_bytes
        commit_block(*store, one_block(0), "e0", 60 * KiB);
        tier->wait_idle();
        commit_block(*store, one_block(1), "e1", 60 * KiB);  // refreshes the limits first
        tier->wait_idle();
        SsdStats s = tier->stats();
        CHECK(s.dirs[0].used == 64 * KiB);
        CHECK(s.dirs[0].limit == 64 * KiB + 512 * KiB);
        CHECK(s.dirs[1].used == 64 * KiB);

        // Below 5% free, with nothing of its own to evict: every write is skipped, one warning per directory.
        TempDir tmp2;
        avail = 400 * KiB;
        tier.reset();
        store = ssd_store(clock);
        cfg.dirs[0].path = tmp2.path / "a";
        cfg.dirs[1].path = tmp2.path / "b";
        tier = std::make_unique<SsdTier>(*store, cfg, reader);
        CHECK(tier->stats().dirs[0].limit == 0);
        std::vector<Chain> chains;
        for (int i = 0; i < 4; ++i) {
            chains.push_back(one_block(10 + i));
        }
        for (int i = 0; i < 3; ++i) {
            CHECK_NOTHROW(commit_block(*store, chains[static_cast<std::size_t>(i)], "f" + std::to_string(i), 4096));
            tier->wait_idle();
        }
        s = tier->stats();
        CHECK(s.skipped_full == 3);
        CHECK(s.dirs[0].objects + s.dirs[1].objects == 0);
        CHECK(w.count("prompt_cache_ssd_full") == 2);
        for (int i = 0; i < 3; ++i) {
            const Match m = store->lookup(chains[static_cast<std::size_t>(i)], dry());
            CHECK(m.blocks == 1);
            CHECK(in_host(*store, ObjectKind::block, chains[static_cast<std::size_t>(i)].at(8)));
        }
        clock.t += 61;
        commit_block(*store, chains[3], "f3", 4096);
        tier->wait_idle();
        CHECK(w.count("prompt_cache_ssd_full") == 3);
        CHECK(w.size() == 3);
    }

    TEST_CASE("ssd: write errors") {
        TempDir tmp;
        Clock clock;
        Warnings w;
        std::atomic<int> err{0};
        auto store = ssd_store(clock);
        PreadReader reader;
        SsdConfig cfg = ssd_config({tmp.path}, clock, w);
        cfg.fail_write = [&](const fs::path& p) { return p.extension() == ".blk" ? err.load() : 0; };
        auto tier = std::make_unique<SsdTier>(*store, cfg, reader);
        const std::vector<int> errnos{ENOSPC, EIO, EACCES};
        const std::vector<std::string> codes{
            "prompt_cache_ssd_full", "prompt_cache_write_failed", "prompt_cache_write_failed"};
        for (std::size_t i = 0; i < 3; ++i) {
            err = errnos[i];
            const Chain c = one_block(static_cast<int>(i));
            CHECK_NOTHROW(commit_block(*store, c, "e" + std::to_string(i), payload));
            tier->wait_idle();
            REQUIRE(w.size() == i + 1);
            CHECK(w.list[i].first == codes[i]);
            CHECK(store->object(ObjectKind::block, c.at(8))->object.tiers == tier_bit(Tier::host));
            clock.t += 61;
        }
        CHECK(tier->stats().write_errors == 3);
        CHECK(tier->stats().writes == 3);  // the Entry files
        err = 0;
        const Chain c = one_block(9);
        commit_block(*store, c, "ok", payload);
        tier->wait_idle();
        CHECK(store->object(ObjectKind::block, c.at(8))->object.tiers == (tier_bit(Tier::host) | tier_bit(Tier::ssd)));
        CHECK(fs::exists(object_file(tmp.path, ObjectKind::block, c.at(8), 8, payload)));
        CHECK(tier->stats().write_errors == 3);
    }

    TEST_CASE("ssd: throttle") {
        TempDir tmp;
        Clock clock;
        Warnings w;
        auto store = ssd_store(clock, 4 * MiB);
        PreadReader reader;
        SsdConfig cfg = ssd_config({tmp.path}, clock, w);
        cfg.write_bytes_per_s = 1 * MiB;
        auto tier = std::make_unique<SsdTier>(*store, cfg, reader);
        const Chain c(test_ns(), ids(64));
        Turn t = turn_of(*store, c, {.id = "e"}, 64 * KiB);  // 8 Blocks of 64 KiB + 4 KiB header
        REQUIRE(t.objects.size() == 8);
        const auto t0 = std::chrono::steady_clock::now();
        store->commit(std::move(t));
        tier->wait_idle();
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        CHECK(s >= 0.45);  // 7 gaps of 68 KiB at 1 MiB/s: 0.465 s
        CHECK(s < 5);
        CHECK(own_objects(tmp.path).size() == 8);
    }

}  // TEST_SUITE
