// SPDX-License-Identifier: Apache-2.0

// The Prompt Cache's lookup and Session choice (006-CACHE/ENGINE-RESTORE spec §§ Lookup, Session choice) on a real
// prompt_cache::Store with 16-byte dummy payloads (STORE treats payloads as opaque); expected values from the
// Spec's rules, computed by hand per case.

#include <doctest/doctest.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "engine/cache_lookup.hpp"
#include "ttiom/engine/backend.hpp"
#include "ttiom/prompt_cache/key.hpp"
#include "ttiom/prompt_cache/store.hpp"
#include "ttiom/protocol/event.hpp"

namespace pc = ttiom::prompt_cache;
using ttiom::engine::KvLayout;
using ttiom::engine::KvSource;
using ttiom::engine::detail::CacheMatch;
using ttiom::engine::detail::choose_session;
using ttiom::engine::detail::lookup;
using ttiom::engine::detail::LookupMode;
using ttiom::engine::detail::MatchSource;
using ttiom::engine::detail::Resident;
using ttiom::engine::detail::slice_rows;
using Ids = std::vector<std::int32_t>;

namespace {

// n ids, the k-th 1000 + (k·7919 + salt) mod 50,000.
Ids seq(std::size_t n, std::int32_t salt = 0) {
    Ids out(n);
    for (std::size_t k = 0; k < n; ++k) {
        out[k] = 1000 + static_cast<std::int32_t>((static_cast<std::int64_t>(k) * 7919 + salt) % 50'000);
    }
    return out;
}

Ids cat(Ids a, const Ids& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

Ids head(const Ids& a, std::size_t n) { return {a.begin(), a.begin() + static_cast<std::ptrdiff_t>(n)}; }

Resident resident(const Ids& tokens, std::int64_t reach, std::int64_t last_used = 0, bool busy = false) {
    return {
        .tokens = std::make_shared<const Ids>(tokens),
        .position = static_cast<std::int64_t>(tokens.size()),
        .reach = reach,
        .busy = busy,
        .last_used = last_used};
}

Resident never_used() { return {}; }

struct Fixture {
    double now = 1;
    pc::Store store{
        pc::Key{.lo = 7, .hi = 9},
        pc::Config{.host_bytes = 64ull << 20, .block_tokens = 512, .now = [this] { return now; }, .sweeper = false}};

    // An Entry over `tokens` with these Blocks (end positions) and prompt_end points, payloads 16 dummy bytes;
    // `named`: points it names that the store holds already.
    void commit(
        const std::string& id,
        const Ids& tokens,
        const std::vector<std::int32_t>& blocks,
        const std::vector<std::int32_t>& points,
        const std::vector<std::int32_t>& named = {}) {
        const pc::Chain c(store.ns(), tokens);
        const auto kv = static_cast<std::int32_t>(tokens.size());
        pc::Turn t{.id = id, .chain = &c, .history_end = kv, .prompt_tokens = kv, .kv_tokens = kv};
        for (const std::int32_t b : blocks) {
            t.objects.push_back({.kind = pc::ObjectKind::block, .position = b, .payload = buffer()});
        }
        for (const std::int32_t p : points) {
            t.points.push_back({.position = p, .kind = pc::PointKind::prompt_end});
            t.objects.push_back({.kind = pc::ObjectKind::point, .position = p, .payload = buffer()});
        }
        for (const std::int32_t p : named) {
            t.points.push_back({.position = p, .kind = pc::PointKind::prompt_end});
        }
        REQUIRE(store.commit(std::move(t)).id == id);
    }
    pc::Buffer buffer() {
        auto b = store.allocate(16);
        REQUIRE(b);
        return std::move(*b);
    }
};

std::vector<std::int32_t> positions(const pc::Hold& h) {
    std::vector<std::int32_t> out;
    for (const pc::ObjectRef& o : h.objects()) {
        out.push_back(o.position);
    }
    return out;
}

}  // namespace

TEST_SUITE("cache_restore") {
    TEST_CASE("lookup: k stops at a missing Block; a point past it only for a Session whose rows cover it") {
        Fixture f;
        const Ids T = seq(2100);
        f.commit("a", T, {512, 1024, 1536, 2048}, {1000, 1800});
        // Block 2 ([1,024, 1,536)) dropped: Blocks 0, 1 and 3 present.
        REQUIRE(f.store.discard(pc::ObjectKind::block, pc::Chain(f.store.ns(), T).at(1536)) == pc::Status::ok);
        const std::vector<Resident> rs{
            resident(head(T, 1540), 1540),                       // rows reach 1,536
            resident(cat(head(T, 1000), seq(200, 5)), 1200, 3),  // diverges at 1,000
            never_used()};
        const CacheMatch m = lookup(T, f.store, rs, LookupMode::count);
        CHECK(m.prompt_tokens == 2100);
        CHECK(m.blocks == 2);
        CHECK(m.shared == std::vector<std::int64_t>{1540, 1000, 0});
        CHECK(m.best[0].R == 1800);
        CHECK(m.best[0].source == MatchSource::rows);
        CHECK(m.in_place[0].R == 1540);  // (a): the exact continuation
        CHECK(m.best[1].R == 1000);
        CHECK(m.best[1].source == MatchSource::snapshot);
        CHECK(m.best[2].R == 1000);
        CHECK(m.best[2].source == MatchSource::rows);
        CHECK(m.session == -1);
        CHECK(m.cached_tokens == 1800);
        CHECK(m.matched_tokens == 1800);  // max(2·512, 1,540, 1,800)

        // The store alone: matched k·B = 1,024 > cached 1,000.
        const CacheMatch alone = lookup(T, f.store, std::vector<Resident>{never_used()}, LookupMode::count);
        CHECK(alone.cached_tokens == 1000);
        CHECK(alone.matched_tokens == 1024);
    }

    TEST_CASE("lookup: R <= n - 1; a prompt equal to a stored chain gets the next point below n") {
        Fixture f;
        const Ids T = seq(1200, 3);
        f.commit("a", T, {512, 1024}, {1100, 1200});
        const CacheMatch m = lookup(T, f.store, std::vector<Resident>{never_used()}, LookupMode::admission);
        CHECK(m.session == 0);
        CHECK(m.cached_tokens == 1100);
        CHECK(m.matched_tokens == 1100);  // max(2·512, 1,100)
        CHECK(m.source == MatchSource::rows);
        CHECK(m.tier == ttiom::protocol::Tier::host);
        CHECK(m.upload.from == 0);
        CHECK(positions(m.upload.hold) == std::vector<std::int32_t>{512, 1024, 1100});
        // A Session holding the whole prompt cuts at most at n - 1 (even: 1,198), never n.
        const CacheMatch own = lookup(T, f.store, std::vector<Resident>{resident(T, 0)}, LookupMode::count);
        CHECK(own.in_place[0].R == 1198);
        CHECK(own.cached_tokens == 1198);
    }

    TEST_CASE("lookup: I_s (a) an odd exact continuation, (b) an even cut inside the reach, (c) a snapshot") {
        Fixture f;
        const Ids T = seq(1500, 11);
        SUBCASE("(a)") {
            const CacheMatch m =
                lookup(T, f.store, std::vector<Resident>{resident(head(T, 1001), 900)}, LookupMode::admission);
            CHECK(m.in_place[0].R == 1001);
            CHECK(m.cached_tokens == 1001);
            CHECK(m.source == MatchSource::in_place);
            CHECK(m.tier == ttiom::protocol::Tier::device);
            CHECK(m.point.live);
            CHECK(m.point.position == 1001);
            CHECK(m.upload.hold.empty());
        }
        SUBCASE("(b)") {
            const Ids tokens = cat(head(T, 801), seq(199, 4));  // m = 801, position 1,000
            for (const auto& [reach, want] :
                 std::vector<std::pair<std::int64_t, std::int64_t>>{{700, 800}, {800, 800}, {801, 0}, {900, 0}}) {
                CAPTURE(reach);
                const CacheMatch m =
                    lookup(T, f.store, std::vector<Resident>{resident(tokens, reach)}, LookupMode::admission);
                CHECK(m.in_place[0].R == want);
                CHECK(m.cached_tokens == want);
                CHECK(m.matched_tokens == 801);
                if (want > 0) {
                    CHECK(m.source == MatchSource::in_place);
                    CHECK(m.tier == ttiom::protocol::Tier::device);
                    CHECK(m.point.live);
                } else {
                    CHECK(m.source == MatchSource::none);
                    CHECK_FALSE(m.tier);
                }
            }
        }
        SUBCASE("(c)") {
            f.commit("a", head(T, 700), {512}, {600});
            const Ids tokens = cat(head(T, 801), seq(199, 4));
            const CacheMatch m =
                lookup(T, f.store, std::vector<Resident>{resident(tokens, 900)}, LookupMode::admission);
            CHECK(m.in_place[0].R == 600);
            CHECK(m.in_place[0].source == MatchSource::snapshot);
            CHECK(m.cached_tokens == 600);
            CHECK(m.source == MatchSource::snapshot);
            CHECK(m.tier == ttiom::protocol::Tier::host);
            CHECK_FALSE(m.point.live);
            CHECK(m.point.position == 600);
            CHECK(m.point.kind == pc::PointKind::prompt_end);
            CHECK(positions(m.upload.hold) == std::vector<std::int32_t>{600});  // the point alone: rows resident
        }
    }

    TEST_CASE("lookup: U_s uploads rows from e = m_s rounded down to even, only the Blocks past it") {
        Fixture f;
        const Ids T = seq(2200, 13);
        f.commit("a", T, {512, 1024, 1536, 2048}, {2100});
        const Ids tokens = cat(head(T, 1301), seq(100, 6));  // m = 1,301, e = 1,300
        const CacheMatch m = lookup(T, f.store, std::vector<Resident>{resident(tokens, 5000)}, LookupMode::admission);
        CHECK(m.in_place[0].R == 0);
        CHECK(m.best[0].R == 2100);
        CHECK(m.source == MatchSource::rows);
        CHECK(m.cached_tokens == 2100);
        CHECK(m.matched_tokens == 2100);
        CHECK(m.upload.from == 1300);
        CHECK(positions(m.upload.hold) == std::vector<std::int32_t>{1536, 2048, 2100});
        CHECK(m.tier == ttiom::protocol::Tier::host);
    }

    TEST_CASE("lookup: matched > cached when the Blocks reach past the deepest point") {
        Fixture f;
        const Ids T = seq(3000, 17);
        f.commit("a", T, {512, 1024, 1536, 2048, 2560}, {700});
        const CacheMatch m = lookup(T, f.store, std::vector<Resident>{never_used()}, LookupMode::admission);
        CHECK(m.blocks == 5);
        CHECK(m.cached_tokens == 700);
        CHECK(m.matched_tokens == 2560);
    }

    TEST_CASE("lookup: the reference is the named Entry, else the most recent holding the deepest object") {
        Fixture f;
        const Ids T = seq(1500, 19);
        f.commit("old", T, {512, 1024}, {1400});
        f.now = 2;
        f.commit("new", cat(T, seq(10, 2)), {}, {}, {1400});  // the same chain: its Blocks and point named again
        const Ids prompt = cat(T, seq(50, 3));
        const std::vector<Resident> rs{never_used()};
        const CacheMatch m = lookup(prompt, f.store, rs, LookupMode::admission);
        REQUIRE(m.reference);
        CHECK(m.reference->entry == "new");
        CHECK(m.reference->common == 1500);
        const CacheMatch named = lookup(prompt, f.store, rs, LookupMode::admission, "old");
        REQUIRE(named.reference);
        CHECK(named.reference->entry == "old");
        CHECK(named.reference->common == 1500);
        CHECK_FALSE(lookup(seq(900, 40), f.store, rs, LookupMode::admission).reference);
        CHECK_FALSE(lookup(prompt, f.store, rs, LookupMode::count).reference);
    }

    TEST_CASE("choose_session: the largest in-place match, else never used, then least recently used; never busy") {
        CacheMatch m;
        m.in_place = {{.R = 300}, {.R = 900}, {.R = 900}, {.R = 2000}};
        std::vector<Resident> rs{resident({}, 0, 5), resident({}, 0, 3), resident({}, 0, 4), resident({}, 0, 1, true)};
        CHECK(choose_session(m, rs) == 1);  // 2,000 is busy; 900 ties to the lower index
        m.in_place = {{}, {}, {}, {}};
        CHECK(choose_session(m, rs) == 1);  // last_used 3 is the smallest idle
        rs[2] = never_used();
        CHECK(choose_session(m, rs) == 2);
        rs[0] = never_used();
        CHECK(choose_session(m, rs) == 0);             // never used, ties to the lower index
        CHECK(choose_session(CacheMatch{}, rs) == 0);  // no plans (a score): the no-match rule
        for (Resident& r : rs) {
            r.busy = true;
        }
        CHECK(choose_session(m, rs) == -1);
    }

    TEST_CASE("slice_rows: rows [first, end) out of [begin, end), per source kv then key rows") {
        KvLayout l;
        l.sources = {
            KvSource{.layer = 2, .ratio = 2, .kv_row_bytes = 4, .key_row_bytes = 2},
            KvSource{.layer = 20, .ratio = 1, .kv_row_bytes = 3, .key_row_bytes = 1}};
        // Each byte names (source, kind, row index).
        const auto rows = [&](std::int64_t first, std::int64_t end) {
            std::vector<std::byte> out;
            for (std::size_t k = 0; k < l.sources.size(); ++k) {
                const KvSource& s = l.sources[k];
                for (const std::uint32_t kind : {0u, 1u}) {
                    for (std::int64_t j = first / s.ratio; j < end / s.ratio; ++j) {
                        for (std::uint32_t b = 0; b < (kind == 0 ? s.kv_row_bytes : s.key_row_bytes); ++b) {
                            out.push_back(static_cast<std::byte>(k * 64 + kind * 32 + static_cast<std::uint64_t>(j)));
                        }
                    }
                }
            }
            return out;
        };
        const std::vector<std::byte> all = rows(4, 21);
        CHECK(slice_rows(l, 4, 21, 10, all) == rows(10, 21));
        CHECK(slice_rows(l, 4, 21, 4, all) == all);
        CHECK(slice_rows(l, 4, 21, 20, all) == rows(20, 21));
        CHECK_THROWS_AS(slice_rows(l, 4, 21, 3, all), std::invalid_argument);
        CHECK_THROWS_AS(slice_rows(l, 4, 21, 10, rows(4, 20)), std::invalid_argument);
    }
}
