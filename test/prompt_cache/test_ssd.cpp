// SPDX-License-Identifier: Apache-2.0

// The SSD Tier's files (006-CACHE/SSD-STORE): layout, format, restart, corruption, crash safety, fsync and the scan.

#include <chrono>
#include <cstring>
#include <map>
#include <tuple>

#define XXH_INLINE_ALL
#include <xxhash.h>

#include "ssd_support.hpp"

using namespace ttiom::prompt_cache;
using namespace ttiom::prompt_cache::test;

namespace {

constexpr std::uint64_t H = 4096;  // round_up(96 + 4·8, 4096)

std::vector<std::byte> slurp(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    std::vector<char> c((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    std::vector<std::byte> out(c.size());
    std::memcpy(out.data(), c.data(), c.size());
    return out;
}

void spit(const fs::path& p, const std::vector<std::byte>& bytes) {
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
}

template <class T>
T at(const std::vector<std::byte>& b, std::size_t off) {
    T v;
    std::memcpy(&v, b.data() + off, sizeof v);
    return v;
}

// The 16-byte canonical form: hi, then lo, each big-endian.
std::vector<std::byte> canonical(Key k) {
    std::vector<std::byte> out(16);
    for (int i = 0; i < 8; ++i) {
        out[static_cast<std::size_t>(i)] = static_cast<std::byte>(k.hi >> (56 - 8 * i));
        out[static_cast<std::size_t>(8 + i)] = static_cast<std::byte>(k.lo >> (56 - 8 * i));
    }
    return out;
}

bool bytes_at(const std::vector<std::byte>& b, std::size_t off, const std::vector<std::byte>& want) {
    return std::equal(want.begin(), want.end(), b.begin() + static_cast<std::ptrdiff_t>(off));
}

// An Entry file's name: the id's XXH3-128 as 32 hex, then .ent (docs/formats.md).
std::string entry_file_name(std::string_view id) {
    const XXH128_hash_t h = XXH3_128bits(id.data(), id.size());
    return Key{.lo = h.low64, .hi = h.high64}.hex() + ".ent";
}

// Every field of two Entries, compared one by one.
void check_same(const Entry& x, const Entry& y) {
    CHECK(x.id == y.id);
    CHECK(x.group == y.group);
    CHECK(x.parent == y.parent);
    CHECK(x.tokens == y.tokens);
    CHECK(x.prompt_tokens == y.prompt_tokens);
    CHECK(x.kv_tokens == y.kv_tokens);
    REQUIRE(x.segments.size() == y.segments.size());
    for (std::size_t i = 0; i < x.segments.size(); ++i) {
        CHECK(x.segments[i].begin == y.segments[i].begin);
        CHECK(x.segments[i].end == y.segments[i].end);
        CHECK(x.segments[i].message == y.segments[i].message);
        CHECK(x.segments[i].kind == y.segments[i].kind);
        CHECK(x.segments[i].tool == y.segments[i].tool);
    }
    CHECK(x.marks == y.marks);
    CHECK(x.ttl.mode == y.ttl.mode);
    CHECK(x.ttl.seconds == y.ttl.seconds);
    CHECK(x.created == y.created);
    CHECK(x.last_used == y.last_used);
    REQUIRE(x.turns.size() == y.turns.size());
    for (std::size_t i = 0; i < x.turns.size(); ++i) {
        CHECK(x.turns[i].prompt_end == y.turns[i].prompt_end);
        CHECK(x.turns[i].prompt_tokens == y.turns[i].prompt_tokens);
        CHECK(x.turns[i].generation_end == y.turns[i].generation_end);
        CHECK(x.turns[i].matched == y.turns[i].matched);
    }
    REQUIRE(x.points.size() == y.points.size());
    for (std::size_t i = 0; i < x.points.size(); ++i) {
        CHECK(x.points[i].position == y.points[i].position);
        CHECK(x.points[i].kind == y.points[i].kind);
        CHECK(x.points[i].turn == y.points[i].turn);
    }
}

}  // namespace

TEST_SUITE("ssd") {
    TEST_CASE("ssd: layout") {
        TempDir tmp;
        Clock clock;
        Warnings w;
        auto store = ssd_store(clock);
        PreadReader reader;
        auto tier = std::make_unique<SsdTier>(*store, ssd_config({tmp.path / "a"}, clock, w), reader);
        const Chain c(test_ns(), ids(20));
        Turn t = turn_of(*store, c, {.id = "e", .points = {{.position = 20, .kind = PointKind::mark}}}, 5000);
        store->commit(std::move(t));
        tier->wait_idle();
        const fs::path base = ns_dir(tmp.path / "a");
        CHECK(mode_of(base) == 0700);
        for (const char* sub : {"blocks", "points", "entries", "tmp"}) {
            CHECK(mode_of(base / sub) == 0700);
        }
        const auto files = files_under(base);
        CHECK(files.size() == 4);  // 2 Blocks, the mark point, the Entry
        int objects = 0;
        for (const fs::path& f : files) {
            CHECK(mode_of(f) == 0600);
            if (f.extension() != ".ent") {
                ++objects;
                CHECK(fs::file_size(f) % 4096 == 0);
                CHECK(fs::file_size(f) == H + 8192);
            }
        }
        CHECK(objects == 3);
        CHECK(fs::exists(object_file(tmp.path / "a", ObjectKind::point, c.at(20), 20, 5000)));
        CHECK(tier->stats().writes == 4);
        CHECK(w.size() == 0);
    }

    // docs/formats.md § Prompt Cache files, Object file: the header field by field at its documented offset.
    TEST_CASE("ssd: an object header has the documented offsets") {
        TempDir tmp;
        Clock clock;
        Warnings w;
        auto store = ssd_store(clock);
        PreadReader reader;
        auto tier = std::make_unique<SsdTier>(*store, ssd_config({tmp.path}, clock, w), reader);
        const Chain c(test_ns(), ids(8, 100));
        Turn t = turn_of(*store, c, {.id = "e"}, 100);
        fill(t);
        std::vector<std::byte> payload(t.objects[0].payload.span().begin(), t.objects[0].payload.span().end());
        store->commit(std::move(t));
        tier->wait_idle();
        const auto b = slurp(object_file(tmp.path, ObjectKind::block, c.at(8), 8, 100));
        REQUIRE(b.size() == H + 4096);
        CHECK(std::memcmp(b.data(), "ttiompc1", 8) == 0);
        CHECK(at<std::uint32_t>(b, 8) == 1);   // version
        CHECK(at<std::uint8_t>(b, 12) == 0);   // kind: Block
        CHECK(at<std::uint32_t>(b, 16) == H);  // H
        CHECK(bytes_at(b, 20, canonical(test_ns())));
        CHECK(bytes_at(b, 36, canonical(c.at(8))));
        CHECK(at<std::int32_t>(b, 52) == 8);     // position
        CHECK(at<std::int32_t>(b, 56) == 0);     // first token position
        CHECK(at<std::int32_t>(b, 60) == 8);     // token count
        CHECK(at<std::uint64_t>(b, 64) == 100);  // payload bytes
        for (std::size_t i = 0; i < 8; ++i) {
            CHECK(at<std::int32_t>(b, 96 + 4 * i) == static_cast<std::int32_t>(100 + i));
        }
        CHECK(std::all_of(b.begin() + 13, b.begin() + 16, [](std::byte x) { return x == std::byte{0}; }));
        CHECK(std::all_of(b.begin() + 88, b.begin() + 96, [](std::byte x) { return x == std::byte{0}; }));
        CHECK(std::all_of(b.begin() + 128, b.begin() + H, [](std::byte x) { return x == std::byte{0}; }));
        CHECK(std::equal(payload.begin(), payload.end(), b.begin() + H));
        CHECK(std::all_of(b.begin() + H + 100, b.end(), [](std::byte x) { return x == std::byte{0}; }));
        // checksum: XXH3-128 of the header with the field zeroed, then the padded payload, canonical
        std::vector<std::byte> z = b;
        std::fill(z.begin() + 72, z.begin() + 88, std::byte{0});
        const XXH128_hash_t h = XXH3_128bits(z.data(), z.size());
        CHECK(bytes_at(b, 72, canonical(Key{.lo = h.low64, .hi = h.high64})));
    }

    TEST_CASE("ssd: round trip and restart") {
        TempDir tmp;
        Clock clock;
        Warnings w;
        const std::vector<fs::path> dirs{tmp.path / "a", tmp.path / "b"};
        const Chain ca(test_ns(), ids(32));
        const Chain cb(test_ns(), concat(ids(16), ids(16, 500)));
        std::map<std::pair<int, std::int32_t>, std::vector<std::byte>> payloads;  // (chain, position) → bytes
        const auto keep = [&](int chain, const Turn& t) {
            for (const NewObject& o : t.objects) {
                payloads[{chain, o.position}].assign(o.payload.span().begin(), o.payload.span().end());
            }
        };
        std::vector<EntryInfo> before;
        std::array<Match, 2> m0;
        {
            auto store = ssd_store(clock);
            PreadReader reader;
            auto tier = std::make_unique<SsdTier>(*store, ssd_config(dirs, clock, w), reader);
            Turn ta = turn_of(
                *store,
                ca,
                {.id = "a",
                 .points =
                     {{.position = 20, .kind = PointKind::prompt_end},
                      {.position = 30, .kind = PointKind::generation_end}}},
                3000);
            fill(ta, 1);
            keep(0, ta);
            store->commit(std::move(ta));
            clock.t += 1;
            Turn tb = turn_of(
                *store,
                cb,
                {.id = "b",
                 .points =
                     {{.position = 20, .kind = PointKind::prompt_end},
                      {.position = 28, .kind = PointKind::generation_end}}},
                3000);
            fill(tb, 2);
            keep(1, tb);
            store->commit(std::move(tb));
            tier->wait_idle();             // the Blocks, written at once
            CHECK(payloads.size() == 10);  // a: 4 Blocks, 2 points; b: 2 Blocks of its own, 2 points
            const FlushResult f = tier->flush();
            CHECK(f.objects == 4);  // the write-behind points; the Blocks were written at once
            CHECK(f.bytes == 4 * (H + 4096));
            CHECK(tier->stats().pending == 0);
            before = store->entries();
            m0[0] = store->lookup(ca, dry());
            m0[1] = store->lookup(cb, dry());
            CHECK(store->stats().blocks[1] == 6);
            CHECK(store->stats().points[1] == 4);
        }
        auto store = ssd_store(clock);
        PreadReader reader;
        auto tier = std::make_unique<SsdTier>(*store, ssd_config(dirs, clock, w), reader);
        const auto after = store->entries();
        REQUIRE(after.size() == 2);
        for (std::size_t i = 0; i < 2; ++i) {
            const Entry& x = before[i].entry;
            const Entry& y = after[i].entry;
            CHECK(x.id == y.id);
            CHECK(x.group == y.group);
            CHECK(x.prompt_tokens == y.prompt_tokens);
            CHECK(x.kv_tokens == y.kv_tokens);
            CHECK(x.created == y.created);
            CHECK(x.last_used == y.last_used);
            CHECK(x.turns.size() == y.turns.size());
            REQUIRE(x.points.size() == y.points.size());
            for (std::size_t j = 0; j < x.points.size(); ++j) {
                CHECK(x.points[j].position == y.points[j].position);
                CHECK(x.points[j].kind == y.points[j].kind);
            }
            CHECK(store->entry(x.id)->entry.tokens == (i == 0 ? ids(32) : concat(ids(16), ids(16, 500))));
        }
        CHECK(store->stats().blocks[1] == 6);
        CHECK(store->stats().points[1] == 4);
        for (int k = 0; k < 2; ++k) {
            const Chain& c = k == 0 ? ca : cb;
            Match m = store->lookup(c);
            CHECK(m.tier == Tier::ssd);
            CHECK(m.blocks == m0[static_cast<std::size_t>(k)].blocks);
            CHECK(m.cached_tokens == m0[static_cast<std::size_t>(k)].cached_tokens);
            const auto ssd_only = std::count_if(
                m.hold.objects().begin(), m.hold.objects().end(), [](const ObjectRef& o) { return !o.host; });
            CHECK(ssd_only == (k == 0 ? 4 : 2));  // b's shared Blocks came with a's load
            Fetched f;
            tier->fetch(m.hold, f.fn());
            REQUIRE(f.done);
            CHECK(static_cast<std::ptrdiff_t>(f.result.loaded.size()) == ssd_only);
            CHECK(f.result.failed.empty());
            for (const ObjectRef& o : m.hold.objects()) {
                REQUIRE(o.host);
                const int chain = o.kind == ObjectKind::block && o.position <= 16 ? 0 : k;
                const auto& want = payloads.at({chain, o.position});
                CHECK(std::equal(want.begin(), want.end(), o.host->span().begin(), o.host->span().end()));
            }
        }
        CHECK(w.size() == 0);
    }

    TEST_CASE("ssd: an Entry file keeps every field across a restart") {
        TempDir tmp;
        Clock clock;
        Warnings w;
        const Chain c1(test_ns(), ids(24));
        const auto long_ids = concat(ids(24), ids(16, 500));
        const Chain c2(test_ns(), long_ids);
        const std::vector<Segment> segments{
            {.begin = 0, .end = 10, .message = 0, .kind = "system"},
            {.begin = 10, .end = 30, .message = 1, .kind = "tool_call", .tool = "search"},
            {.begin = 30, .end = 36, .message = 2, .kind = "user"},
        };
        {
            auto store = ssd_store(clock);
            PreadReader reader;
            auto tier = std::make_unique<SsdTier>(*store, ssd_config({tmp.path}, clock, w), reader);
            Turn t1 = turn_of(
                *store,
                c1,
                {.id = "a",
                 .group = "g7",
                 .history_end = 12,
                 .prompt = 20,
                 .points = {{.position = 20, .kind = PointKind::prompt_end}},
                 .ttl = {.mode = Ttl::fixed, .seconds = 600}});
            store->commit(std::move(t1));
            clock.t += 3;
            Turn t2 = turn_of(
                *store,
                c2,
                {.id = "a",
                 .group = "g7",
                 .history_end = 30,
                 .prompt = 36,
                 .points =
                     {{.position = 36, .kind = PointKind::prompt_end},
                      {.position = 38, .kind = PointKind::mark},
                      {.position = 40, .kind = PointKind::generation_end}},
                 .ttl = {.mode = Ttl::fixed, .seconds = 600}});
            t2.segments = segments;
            t2.marks = {10, 30};
            store->commit(std::move(t2));
            clock.t += 2;
            REQUIRE(store->fork("f", "a", {.mode = Ttl::never}) == Status::ok);
            tier->wait_idle();
            tier->flush();
        }
        auto store = ssd_store(clock);
        PreadReader reader;
        auto tier = std::make_unique<SsdTier>(*store, ssd_config({tmp.path}, clock, w), reader);
        REQUIRE(store->entries().size() == 2);
        const auto a = store->entry("a");
        const auto f = store->entry("f");
        REQUIRE(a);
        REQUIRE(f);
        const Entry& x = a->entry;
        // The values the test set, not those read back before the restart.
        CHECK(x.group == "g7");
        CHECK(x.parent.empty());
        CHECK(x.tokens == long_ids);
        CHECK(x.prompt_tokens == 36);
        CHECK(x.kv_tokens == 40);
        REQUIRE(x.segments.size() == 3);
        for (std::size_t i = 0; i < 3; ++i) {
            CHECK(x.segments[i].begin == segments[i].begin);
            CHECK(x.segments[i].end == segments[i].end);
            CHECK(x.segments[i].message == segments[i].message);
            CHECK(x.segments[i].kind == segments[i].kind);
            CHECK(x.segments[i].tool == segments[i].tool);
        }
        CHECK(x.marks == std::vector<std::int32_t>{10, 30});
        CHECK(x.ttl.mode == Ttl::fixed);
        CHECK(x.ttl.seconds == 600);
        CHECK(x.created == 1000);
        CHECK(x.last_used == 1003);
        REQUIRE(x.turns.size() == 2);
        const std::vector<std::array<std::int32_t, 4>> turns{{12, 20, 24, -1}, {30, 36, 40, 24}};
        for (std::size_t i = 0; i < 2; ++i) {
            CHECK(x.turns[i].prompt_end == turns[i][0]);
            CHECK(x.turns[i].prompt_tokens == turns[i][1]);
            CHECK(x.turns[i].generation_end == turns[i][2]);
            CHECK(x.turns[i].matched == turns[i][3]);
        }
        REQUIRE(x.points.size() == 4);
        const std::vector<std::tuple<std::int32_t, PointKind, std::int32_t>> want{
            {20, PointKind::prompt_end, 0},
            {36, PointKind::prompt_end, 1},
            {38, PointKind::mark, 1},
            {40, PointKind::generation_end, 1},
        };
        for (std::size_t i = 0; i < 4; ++i) {
            CHECK(x.points[i].position == std::get<0>(want[i]));
            CHECK(x.points[i].kind == std::get<1>(want[i]));
            CHECK(x.points[i].turn == std::get<2>(want[i]));
        }
        const Entry& y = f->entry;
        CHECK(y.parent == "a");
        CHECK(y.ttl.mode == Ttl::never);
        CHECK(y.created == 1005);
        Entry fork_of_a = x;  // the fork is a's copy but for these
        fork_of_a.id = "f";
        fork_of_a.parent = "a";
        fork_of_a.ttl = y.ttl;
        fork_of_a.created = y.created;
        fork_of_a.last_used = y.last_used;
        check_same(y, fork_of_a);
        CHECK(w.size() == 0);
    }

    TEST_CASE("ssd: a removed or expired Entry's files are deleted") {
        TempDir tmp;
        Clock clock;
        Warnings w;
        const Chain ca(test_ns(), ids(16));
        const Chain cb(test_ns(), concat(ids(8), ids(8, 500)));
        const auto ent = [&](std::string_view id) { return ns_dir(tmp.path) / "entries" / entry_file_name(id); };
        {
            auto store = ssd_store(clock);
            PreadReader reader;
            auto tier = std::make_unique<SsdTier>(*store, ssd_config({tmp.path}, clock, w), reader);
            store->commit(turn_of(
                *store,
                ca,
                {.id = "a",
                 .points = {{.position = 12, .kind = PointKind::mark}},
                 .ttl = {.mode = Ttl::fixed, .seconds = 60}}));
            store->commit(turn_of(*store, cb, {.id = "b", .points = {{.position = 12, .kind = PointKind::mark}}}));
            tier->wait_idle();
            REQUIRE(fs::exists(ent("a")));
            REQUIRE(fs::exists(ent("b")));
            const fs::path shared = object_file(tmp.path, ObjectKind::block, ca.at(8), 8, payload);
            const fs::path a_block = object_file(tmp.path, ObjectKind::block, ca.at(16), 16, payload);
            const fs::path a_point = object_file(tmp.path, ObjectKind::point, ca.at(12), 12, payload);
            REQUIRE(fs::exists(shared));
            REQUIRE(fs::exists(a_block));
            REQUIRE(fs::exists(a_point));

            SUBCASE("removed: the Entry file and its sole objects' files") {
                REQUIRE(store->remove("a") == Status::ok);
                tier->wait_idle();
                CHECK_FALSE(fs::exists(ent("a")));
                CHECK_FALSE(fs::exists(a_block));
                CHECK_FALSE(fs::exists(a_point));
                CHECK(fs::exists(shared));  // b's too
            }
            SUBCASE("expired: the Entry file") {
                clock.t += 61;
                store->sweep();
                REQUIRE_FALSE(store->entry("a"));
                tier->wait_idle();
                CHECK_FALSE(fs::exists(ent("a")));
            }
            CHECK(fs::exists(ent("b")));
        }
        auto store = ssd_store(clock);
        PreadReader reader;
        auto tier = std::make_unique<SsdTier>(*store, ssd_config({tmp.path}, clock, w), reader);
        REQUIRE(store->entries().size() == 1);
        CHECK(store->entries()[0].entry.id == "b");
        CHECK(w.size() == 0);
    }

    TEST_CASE("ssd: persist false removes this namespace's directories only") {
        TempDir tmp;
        Clock clock;
        Warnings w;
        const std::vector<fs::path> dirs{tmp.path / "a", tmp.path / "b"};
        const fs::path sibling = tmp.path / "a" / std::string(32, 'f') / "blocks" / "x.blk";
        {
            auto store = ssd_store(clock);
            PreadReader reader;
            auto tier = std::make_unique<SsdTier>(*store, ssd_config(dirs, clock, w), reader);
            save(*store, Chain(test_ns(), ids(16)), "e", {});
            tier->wait_idle();
        }
        for (const fs::path& d : dirs) {
            std::ofstream(ns_dir(d) / "stray") << "x";
        }
        fs::create_directories(sibling.parent_path());
        std::ofstream(sibling) << "foreign";
        std::ofstream(tmp.path / "b" / "unrelated") << "u";
        REQUIRE(files_under(ns_dir(dirs[0])).size() >= 2);

        auto store = ssd_store(clock);
        PreadReader reader;
        SsdConfig cfg = ssd_config(dirs, clock, w);
        cfg.persist = false;
        auto tier = std::make_unique<SsdTier>(*store, cfg, reader);
        for (const fs::path& d : dirs) {
            CHECK(files_under(ns_dir(d)).empty());
            CHECK(fs::is_directory(ns_dir(d) / "blocks"));
        }
        CHECK(store->entries().empty());
        CHECK(store->stats().blocks[1] == 0);
        CHECK(fs::exists(sibling));
        CHECK(fs::exists(tmp.path / "b" / "unrelated"));
    }

    TEST_CASE("ssd: a corrupt or missing object is a miss and is deleted") {
        TempDir tmp;
        Clock clock;
        Warnings w;
        const Chain c(test_ns(), ids(20));
        const Chain other(test_ns(), ids(8, 300));
        {
            auto store = ssd_store(clock);
            PreadReader reader;
            auto tier = std::make_unique<SsdTier>(*store, ssd_config({tmp.path}, clock, w), reader);
            store->commit(turn_of(*store, c, {.id = "e", .points = {{.position = 20, .kind = PointKind::mark}}}));
            store->commit(turn_of(*store, other, {.id = "o"}));
            tier->wait_idle();
        }
        const fs::path file = object_file(tmp.path, ObjectKind::block, c.at(8), 8, payload);
        const fs::path other_file = object_file(tmp.path, ObjectKind::block, other.at(8), 8, payload);
        REQUIRE(fs::exists(file));
        auto store = ssd_store(clock);
        DeferReader reader;
        auto tier = std::make_unique<SsdTier>(*store, ssd_config({tmp.path}, clock, w), reader);
        auto bytes = slurp(file);
        FetchFailure cause = FetchFailure::corrupt;
        bool read_error = false;
        SUBCASE("a flipped payload byte") {
            bytes[H + 3] ^= std::byte{1};
            spit(file, bytes);
        }
        SUBCASE("a flipped header byte") {
            bytes[100] ^= std::byte{1};
            spit(file, bytes);
        }
        SUBCASE("a truncated file") { fs::resize_file(file, H); }
        SUBCASE("a deleted file") {
            fs::remove(file);
            cause = FetchFailure::missing;
        }
        SUBCASE("another key's file under its name") {
            fs::copy_file(other_file, file, fs::copy_options::overwrite_existing);
        }
        SUBCASE("a read error") {
            read_error = true;
            cause = FetchFailure::failed;
        }

        if (read_error) {
            reader.fail_file = file;
        }
        {
            Match m = store->lookup(c, {.max_position = 20});
            REQUIRE(m.hold.objects().size() == 3);
            Fetched f;
            tier->fetch(m.hold, f.fn());
            reader.release();
            REQUIRE(f.done);
            REQUIRE(f.result.failed.size() == 1);
            CHECK(f.result.failed[0].first == 0);
            CHECK(f.result.failed[0].second == cause);
            CHECK(f.result.first_failed_file == file);
            if (!read_error) {
                CHECK(f.result.loaded.size() == 2);
            }
        }
        CHECK_FALSE(fs::exists(file));
        CHECK(store->lookup(c, dry()).blocks == 0);
        CHECK_FALSE(store->object(ObjectKind::block, c.at(8)));
        // A read error is counted as neither (Review R1-10).
        CHECK(tier->stats().corrupt == (cause == FetchFailure::corrupt ? 1 : 0));
        CHECK(tier->stats().missing == (cause == FetchFailure::missing ? 1 : 0));
        CHECK(w.size() == 0);
    }

    TEST_CASE("ssd: a corrupt Entry file is deleted with one warning; the others load") {
        TempDir tmp;
        Clock clock;
        Warnings w;
        {
            auto store = ssd_store(clock);
            PreadReader reader;
            auto tier = std::make_unique<SsdTier>(*store, ssd_config({tmp.path}, clock, w), reader);
            save(*store, Chain(test_ns(), ids(16)), "a", {});
            save(*store, Chain(test_ns(), ids(16, 50)), "b", {});
            tier->wait_idle();
        }
        std::vector<fs::path> ents;
        for (const fs::path& f : files_under(ns_dir(tmp.path) / "entries")) {
            ents.push_back(f);
        }
        REQUIRE(ents.size() == 2);
        auto bytes = slurp(ents[0]);
        bytes[bytes.size() / 2] ^= std::byte{0x40};
        spit(ents[0], bytes);
        auto store = ssd_store(clock);
        PreadReader reader;
        auto tier = std::make_unique<SsdTier>(*store, ssd_config({tmp.path}, clock, w), reader);
        CHECK(w.count("prompt_cache_entry_corrupt") == 1);
        CHECK(w.size() == 1);
        CHECK_FALSE(fs::exists(ents[0]));
        CHECK(store->entries().size() == 1);
    }

    TEST_CASE("ssd: crash safety") {
        TempDir tmp;
        Clock clock;
        Warnings w;
        const Chain c(test_ns(), ids(24));
        {
            auto store = ssd_store(clock);
            PreadReader reader;
            auto tier = std::make_unique<SsdTier>(*store, ssd_config({tmp.path}, clock, w), reader);
            store->commit(turn_of(
                *store,
                c,
                {.id = "e",
                 .points = {
                     {.position = 16, .kind = PointKind::mark}, {.position = 24, .kind = PointKind::generation_end}}}));
            tier->wait_idle();
            std::ofstream(ns_dir(tmp.path) / "tmp" / "half-written.0.tmp") << "partial";
            CHECK(tier->stats().pending == 1);
        }  // no flush()
        auto store = ssd_store(clock);
        PreadReader reader;
        auto tier = std::make_unique<SsdTier>(*store, ssd_config({tmp.path}, clock, w), reader);
        CHECK(files_under(ns_dir(tmp.path) / "tmp").empty());
        CHECK_FALSE(fs::exists(object_file(tmp.path, ObjectKind::point, c.at(24), 24, payload)));
        CHECK_FALSE(store->object(ObjectKind::point, c.at(24)));
        Match m = store->lookup(c);
        CHECK(m.cached_tokens == 16);
        REQUIRE(m.hold.objects().size() == 3);
        Fetched f;
        tier->fetch(m.hold, f.fn());
        REQUIRE(f.done);
        CHECK(f.result.loaded.size() == 3);
        CHECK(f.result.failed.empty());
    }

    TEST_CASE("ssd: fsync") {
        TempDir tmp;
        Clock clock;
        Warnings w;
        auto store = ssd_store(clock);
        PreadReader reader;
        bool sync = false;
        SUBCASE("off") {}
        SUBCASE("on") { sync = true; }
        SsdConfig cfg = ssd_config({tmp.path}, clock, w);
        cfg.fsync = sync;
        auto tier = std::make_unique<SsdTier>(*store, cfg, reader);
        store->commit(turn_of(*store, Chain(test_ns(), ids(24)), {.id = "e"}));
        tier->wait_idle();
        const SsdStats s = tier->stats();
        CHECK(s.writes == 4);  // 3 Blocks and the Entry file
        CHECK(s.fsyncs == (sync ? 2 * s.writes : 0));
    }

    TEST_CASE("ssd: the startup scan of 2,000 objects and 50 Entries") {
        TempDir tmp;
        Clock clock;
        Warnings w;
        {
            auto store = ssd_store(clock);
            PreadReader reader;
            auto tier = std::make_unique<SsdTier>(*store, ssd_config({tmp.path}, clock, w), reader);
            for (int i = 0; i < 50; ++i) {  // Entries naming no stored object
                const Chain c(test_ns(), ids(16, 1000 * i));
                store->commit({.id = "e" + std::to_string(i), .chain = &c, .prompt_tokens = 16, .kv_tokens = 16});
            }
            tier->wait_idle();
        }
        const fs::path blocks = ns_dir(tmp.path) / "blocks";
        for (std::uint64_t i = 0; i < 2000; ++i) {
            std::ofstream(object_file(tmp.path, ObjectKind::block, Key{.lo = i + 1, .hi = i * 7919}, 8, 4096));
        }
        std::ofstream(blocks / "not-an-object.blk");
        auto store = ssd_store(clock);
        PreadReader reader;
        const auto t0 = std::chrono::steady_clock::now();
        auto tier = std::make_unique<SsdTier>(*store, ssd_config({tmp.path}, clock, w), reader);
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        CHECK(s <= 1.0);
        CHECK(store->stats().blocks[1] == 2000);
        CHECK(store->entries().size() == 50);
        CHECK_FALSE(fs::exists(blocks / "not-an-object.blk"));
        CHECK(tier->stats().dirs[0].objects == 2000);
    }

}  // TEST_SUITE
