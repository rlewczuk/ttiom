// SPDX-License-Identifier: Apache-2.0

// The Prompt Cache's restore at admission (006-CACHE/ENGINE-RESTORE) through Engine with FakeBackend in process
// (support/engine_harness.hpp). A FakeBackend row depends only on (p, x, g), so a restored run's ids equal a cold run's
// (a fresh engine with the cache off) exactly when R and the sample counts are right; expected rows come from an
// independent FakeBackend fed the same ids.

#include <doctest/doctest.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <nlohmann/json.hpp>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "support/engine_harness.hpp"
#include "support/forwarding.hpp"
#include "ttiom/engine/backend.hpp"
#include "ttiom/engine/fake_backend.hpp"
#include "ttiom/hostcache/host_cache.hpp"
#include "ttiom/prompt_cache/key.hpp"
#include "ttiom/prompt_cache/store.hpp"

using nlohmann::json;
using ttiom::engine::FakeBackend;
using ttiom::test::engine::EngineHarness;
namespace pc = ttiom::prompt_cache;
using Ids = std::vector<std::int32_t>;
using Lines = std::vector<json>;
using Bytes = std::vector<std::byte>;

namespace {

struct Quiet final : ttiom::engine::Notices {
    void warning(std::string_view, std::string_view) override {}
    void cache_loaded(double, std::uint32_t, std::uint32_t) override {}
    void host_cache_loaded(const ttiom::HostCacheLoadReport&) override {}
    void diag(const json&) override {}
    void memory_ledger(const json&) override {}
};

// n byte ids, the k-th byte 'a' + (k·7 + salt) mod 26: ids 3 + byte.
Ids prompt_of(std::size_t n, std::size_t salt = 0) {
    Ids ids(n);
    for (std::size_t k = 0; k < n; ++k) {
        ids[k] = 3 + 'a' + static_cast<std::int32_t>((k * 7 + salt) % 26);
    }
    return ids;
}

Ids cat(Ids a, const Ids& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

json gen(const std::string& id, const Ids& tokens, std::int64_t max_tokens, const json& extra = json::object()) {
    json j{{"type", "generate"}, {"id", id}, {"tokens", tokens}, {"max_tokens", max_tokens}, {"temperature", 0}};
    j.update(extra);
    return j;
}

Lines of(const Lines& lines, std::string_view type, const std::string& id = "") {
    Lines out;
    std::copy_if(lines.begin(), lines.end(), std::back_inserter(out), [&](const json& l) {
        return l.at("type") == type && (id.empty() || (l.contains("id") && l.at("id") == id));
    });
    return out;
}

json final_of(const Lines& out, const std::string& id) {
    const Lines f = of(out, "final", id);
    REQUIRE(f.size() == 1);
    return f[0];
}

json admission_of(const Lines& out, const std::string& id) {
    const Lines p = of(out, "progress", id);
    REQUIRE_FALSE(p.empty());
    return p[0];
}

Ids token_ids(const Lines& out, const std::string& id) {
    Ids ids;
    for (const json& t : of(out, "token", id)) {
        ids.push_back(t.at("token").get<std::int32_t>());
    }
    return ids;
}

std::size_t warnings(const Lines& err, std::string_view code) {
    return static_cast<std::size_t>(std::count_if(
        err.begin(), err.end(), [&](const json& e) { return e.at("type") == "warning" && e.at("code") == code; }));
}

const std::vector<std::string> base{"fake.eos_after=-1", "fake.step_ms=0"};

std::vector<std::string> with(std::vector<std::string> extra) {
    std::vector<std::string> out = base;
    out.insert(out.end(), extra.begin(), extra.end());
    return out;
}

// A harness serving requests one at a time: each is sent after the previous final.
struct Live {
    std::unique_ptr<EngineHarness> h;
    explicit Live(const std::vector<std::string>& sets) : h(std::make_unique<EngineHarness>(sets)) { h->start(); }
    explicit Live(std::unique_ptr<EngineHarness> started) : h(std::move(started)) {}  // started by the caller
    json run(const json& request) {
        const std::string id = request.at("id");
        h->send(request);
        REQUIRE(h->out().wait_for([&](const Lines& out) { return !of(out, "final", id).empty(); }));
        return final_of(h->out().lines(), id);
    }
    Ids ids(const std::string& id) { return token_ids(h->out().lines(), id); }
    void close() {
        h->close();
        CHECK(h->join() == 0);
    }
};

// The ids of `request` in a fresh engine with the cache off.
Ids cold(const std::vector<std::string>& sets, const json& request) {
    std::vector<std::string> off = sets;
    off.emplace_back("prompt_cache.host.mib=0");
    Live c(off);
    c.run(request);
    c.close();
    return c.ids(request.at("id"));
}

// An independent FakeBackend's rows [0, end) of `ids` fed from a reset.
Bytes oracle_rows(std::span<const std::int32_t> ids, std::int64_t end) {
    Quiet quiet;
    const ttiom::engine::Config config = ttiom::test::engine::fake_config(base);
    FakeBackend b(config, quiet);
    for (std::int64_t at = 0; at < end; at += 2048) {
        b.prefill(
            0,
            ids.subspan(static_cast<std::size_t>(at), static_cast<std::size_t>(std::min<std::int64_t>(2048, end - at))),
            0);
    }
    Bytes out(ttiom::engine::rows_bytes(b.kv_layout(), 0, end));
    b.read_rows(0, 0, end, out);
    return out;
}

Bytes rows(ttiom::engine::Backend& b, std::int32_t s, std::int64_t end) {
    Bytes out(ttiom::engine::rows_bytes(b.kv_layout(), 0, end));
    b.read_rows(s, 0, end, out);
    return out;
}

const Ids A = prompt_of(1500);

// A (1,500 ids, n tokens) on `live`; returns B = A + its n ids + `more`.
Ids run_a(Live& live, std::int64_t n = 16, const Ids& more = prompt_of(40, 5), const json& extra = json::object()) {
    const json f = live.run(gen("a", A, n, extra));
    CHECK(f.at("finish_reason") == "length");
    return cat(cat(A, live.ids("a")), more);
}

// The admission's progress.cache, checked field by field.
void check_cache(const json& progress, std::int64_t matched, std::int64_t cached, const char* tier) {
    REQUIRE(progress.contains("cache"));
    const json& c = progress.at("cache");
    CHECK(c.at("matched_tokens") == matched);
    CHECK(c.at("cached_tokens") == cached);
    if (tier) {
        CHECK(c.at("tier") == tier);
    } else {
        CHECK_FALSE(c.contains("tier"));
    }
    CHECK(c.at("restore_ms").get<double>() >= 0);
    CHECK(progress.at("prefilled") == cached);
}

// Forwards to the FakeBackend; the first restore is followed by a cancel of `id`, read by the reader before the
// restore returns.
struct CancelAtRestore final : ttiom::test::engine::Forwarding {
    using Forwarding::Forwarding;
    std::string id;
    bool sent = false;
    void restore(
        std::int32_t s, std::int64_t R, std::span<const std::int32_t> tail, std::span<const std::byte> point) override {
        Forwarding::restore(s, R, tail, point);
        if (!sent) {
            sent = true;
            REQUIRE(h_.queue({json{{"type", "cancel"}, {"id", id}}}));
        }
    }
};

// Forwards to the FakeBackend for every Session; once armed, the next restore (on the Step Thread, inside an
// admission) waits until the reader has queued a sentinel cancel's unknown_cancel, i.e. every line sent before it.
struct HoldAtRestore final : ttiom::test::engine::Forwarding {
    using Forwarding::Forwarding;
    using Forwarding::prefill;
    void prefill(std::int32_t s, std::span<const std::int32_t> ids, std::size_t full_from) override {
        fake_.prefill(s, ids, full_from);
    }
    std::atomic<bool> armed{false};
    bool held = false;  // the Step Thread's alone; read after join
    void restore(
        std::int32_t s, std::int64_t R, std::span<const std::int32_t> tail, std::span<const std::byte> point) override {
        Forwarding::restore(s, R, tail, point);
        if (armed.exchange(false)) {
            held = h_.err().wait_for(
                [](const Lines& err) { return warnings(err, "unknown_cancel") > 0; }, ttiom::test::engine::Seconds(30));
        }
    }
};

// Forwards to the FakeBackend for every Session, logging every write_rows call's Session and rows.
struct RecordWrites final : ttiom::test::engine::Forwarding {
    using Forwarding::Forwarding;
    using Forwarding::prefill;
    void prefill(std::int32_t s, std::span<const std::int32_t> ids, std::size_t full_from) override {
        fake_.prefill(s, ids, full_from);
    }
    struct Write {
        std::int32_t session;
        std::int64_t first, end;
        bool operator==(const Write&) const = default;
    };
    std::vector<Write> writes;  // the Step Thread's alone; read after join
    void write_rows(std::int32_t s, std::int64_t first, std::int64_t end, std::span<const std::byte> in) override {
        writes.push_back({s, first, end});
        Forwarding::write_rows(s, first, end, in);
    }
};

// generate.cache for a tokens prompt (boundary b = position b): Entry "e", history_end H, the segments as
// {end, kind, message (−1: none)}.
struct Seg {
    std::int64_t end;
    const char* kind;
    std::int64_t message = -1;
};
json cache_of(std::int64_t H, const std::vector<Seg>& segs) {
    json segments = json::array();
    for (const Seg& s : segs) {
        json j{{"end", s.end}, {"kind", s.kind}};
        if (s.message >= 0) {
            j["message"] = s.message;
        }
        segments.push_back(j);
    }
    return {{"cache", {{"entry", "e"}, {"history_end", H}, {"segments", segments}}}};
}

// A first prompt: header, system m=0, tools and tool schemas up to the Anchor 1,600, `user` (m=1) to H = 1,800 and
// a 10-token generation prompt.
constexpr std::int64_t kAnchor = 1600;
const Ids kSystem = prompt_of(kAnchor, 0), kTrailer = prompt_of(10, 2);
const std::vector<Seg> kFirstSegs{
    {1, "header"},
    {400, "system", 0},
    {500, "tools"},
    {kAnchor, "tool_schema"},
    {1800, "user", 1},
    {1810, "generation_prompt"}};

// opencode's checkpoint on Entry e: T1 = H (Request 1's end of generation, 1,826) + a 600-token tool result (m=3);
// with `side`, S = H + a 300-token summarize user message (m=3); then T2 = T1's head + a 200-token user message (m=5).
struct SideRun {
    Ids t1_head;  // T1's prompt + its 16 ids
    json t2;      // T2's request
};
SideRun side_request_run(Live& live, bool side) {
    const Ids first = cat(cat(kSystem, prompt_of(200, 1)), kTrailer);
    live.run(gen("r1", first, 16, cache_of(1800, kFirstSegs)));
    const Ids history = cat(first, live.ids("r1"));
    REQUIRE(history.size() == 1826);
    std::vector<Seg> segs = kFirstSegs;
    segs.push_back({1826, "assistant", 2});
    std::vector<Seg> t1 = segs;
    t1.insert(t1.end(), {{2426, "tool_result", 3}, {2436, "generation_prompt"}});
    const Ids P1 = cat(cat(history, prompt_of(600, 4)), kTrailer);
    live.run(gen("t1", P1, 16, cache_of(2426, t1)));
    const Ids head = cat(P1, live.ids("t1"));
    REQUIRE(head.size() == 2452);
    if (side) {
        std::vector<Seg> s = segs;
        s.insert(s.end(), {{2126, "user", 3}, {2136, "generation_prompt"}});
        live.run(gen("s", cat(cat(history, prompt_of(300, 6)), kTrailer), 16, cache_of(2126, s)));
    }
    std::vector<Seg> t2 = t1;
    t2.insert(t2.end(), {{2452, "assistant", 4}, {2652, "user", 5}, {2662, "generation_prompt"}});
    return {head, gen("t2", cat(cat(head, prompt_of(200, 7)), kTrailer), 4, cache_of(2652, t2))};
}

}  // namespace

TEST_SUITE("cache_restore") {
    TEST_CASE("In place: B continues A's Session with no reset and prefills only its 41 new rows") {
        Live live(with({"sessions=2"}));
        const Ids B = run_a(live);
        REQUIRE(B.size() == 1556);
        const auto steps = live.h->fake().record().steps;
        const json f = live.run(gen("b", B, 8));
        const Lines out = live.h->out().lines();
        const json p = admission_of(out, "b");
        CHECK(p.at("session") == admission_of(out, "a").at("session"));
        check_cache(p, 1515, 1515, "device");
        CHECK(f.at("cached_tokens") == 1515);
        live.close();
        const auto record = live.h->fake().record();
        const std::int32_t s = p.at("session");
        CHECK(std::none_of(record.reset_log.begin(), record.reset_log.end(), [&](const auto& r) {
            return r.session == s && r.after_step >= steps;
        }));
        std::size_t rows = 0;
        for (const auto& c : record.chunks) {
            rows += c.session == s && c.step >= steps ? c.length : 0;
        }
        CHECK(rows == 41);
        REQUIRE_FALSE(record.prefills.empty());
        CHECK(record.prefills.back().start == 1515);
        CHECK(live.ids("b") == cold(with({"sessions=2"}), gen("b", B, 8)));

        // prefill_tok_s is over the computed rows.
        const json& t = f.at("timings");
        const double want = (1556.0 - 1515.0) / (t.at("prefill_ms").get<double>() / 1000);
        CHECK(std::abs(t.at("prefill_tok_s").get<double>() - want) <= 1e-9 * want);
    }

    TEST_CASE("From host: an unrelated F between, B restores A's rows into Session 0 from the host Tier") {
        Live live(base);
        const Ids B = run_a(live);
        live.run(gen("f", prompt_of(1200, 3), 4));
        const json f = live.run(gen("b", B, 8));
        check_cache(admission_of(live.h->out().lines(), "b"), 1515, 1515, "host");
        CHECK(f.at("cached_tokens") == 1515);
        live.close();
        CHECK(rows(live.h->fake(), 0, 1515) == oracle_rows(B, 1515));
        CHECK(live.ids("b") == cold(base, gen("b", B, 8)));
    }

    TEST_CASE("Rows from e > 0: Session 0 keeps 1,300 rows of B; the rest of A's point tail is sliced in from 1,300") {
        auto h = std::make_unique<EngineHarness>(with({"sessions=2"}));
        RecordWrites backend(*h);
        h->start(&backend);
        Live live(std::move(h));
        const Ids B = run_a(live);                  // A in Session 0, its point at 1,515 stored
        live.run(gen("f", prompt_of(1200, 3), 4));  // Session 1: Session 0's live ring is out of reach for 1,300
        const Ids P(A.begin(), A.begin() + 1300);
        live.run(gen("p", P, 1));  // Session 0 (least recently used) is reset and holds P's 1,300 rows
        const std::size_t before = backend.writes.size();
        const json f = live.run(gen("b", B, 8));
        const Lines out = live.h->out().lines();
        REQUIRE(admission_of(out, "p").at("session") == 0);
        const json p = admission_of(out, "b");
        CHECK(p.at("session") == 0);
        check_cache(p, 1515, 1515, "host");
        CHECK(f.at("cached_tokens") == 1515);
        live.close();
        // Blocks [0, 1,024) are resident; the point's tail [1,024, 1,515) is written from e = 1,300 only.
        const std::vector<RecordWrites::Write> want{{0, 1300, 1515}};
        CHECK(std::vector(backend.writes.begin() + static_cast<std::ptrdiff_t>(before), backend.writes.end()) == want);
        const auto& restores = live.h->fake().record().restore_log;
        REQUIRE_FALSE(restores.empty());
        CHECK(restores.back().session == 0);
        CHECK(restores.back().R == 1515);
        CHECK_FALSE(restores.back().in_place);
        CHECK(rows(live.h->fake(), 0, 1515) == oracle_rows(B, 1515));
        CHECK(live.ids("b") == cold(with({"sessions=2"}), gen("b", B, 8)));
    }

    TEST_CASE("Snapshot: a stored point at 1,300 below m_0 = 1,400, the live cut out of reach, no rows written") {
        auto h = std::make_unique<EngineHarness>(with({"sessions=2"}));
        RecordWrites backend(*h);
        h->start(&backend);
        Live live(std::move(h));
        const Ids P(A.begin(), A.begin() + 1300);
        live.run(gen("p", P, 1));                   // Session 0; its generation-end point at 1,300 is stored
        (void)run_a(live);                          // in place in Session 0 from 1,300
        live.run(gen("f", prompt_of(1200, 3), 4));  // Session 1: Session 0's live ring is out of reach for 1,400
        const Ids B = cat(Ids(A.begin(), A.begin() + 1400), prompt_of(200, 1));
        const std::size_t before = backend.writes.size();
        const json f = live.run(gen("b", B, 4));
        const Lines out = live.h->out().lines();
        REQUIRE(admission_of(out, "a").at("session") == 0);
        const json p = admission_of(out, "b");
        CHECK(p.at("session") == 0);
        check_cache(p, 1400, 1300, "host");
        CHECK(f.at("cached_tokens") == 1300);
        live.close();
        CHECK(backend.writes.size() == before);  // every row below 1,300 is resident
        const auto& restores = live.h->fake().record().restore_log;
        REQUIRE_FALSE(restores.empty());
        CHECK(restores.back().session == 0);
        CHECK(restores.back().R == 1300);
        CHECK_FALSE(restores.back().in_place);
        CHECK(rows(live.h->fake(), 0, 1300) == oracle_rows(B, 1300));
        CHECK(live.ids("b") == cold(with({"sessions=2"}), gen("b", B, 4)));
    }

    TEST_CASE("A prompt equal to a whole stored chain prefills at least one row") {
        Live live(base);
        (void)run_a(live);
        live.run(gen("f", prompt_of(1200, 3), 4));  // Session 0 holds F: B comes from the host Tier
        const json f = live.run(gen("b", A, 4));
        const json p = admission_of(live.h->out().lines(), "b");
        CHECK(f.at("cached_tokens").get<std::int64_t>() <= 1499);
        CHECK(p.at("prefilled").get<std::int64_t>() <= 1499);
        CHECK(f.at("finish_reason") == "length");
        live.close();
        CHECK(live.ids("b") == cold(base, gen("b", A, 4)));
    }

    TEST_CASE("Divergence at 1,300: an even live cut at sessions 1; at sessions 2, out of reach, nothing") {
        const Ids B = cat(Ids(A.begin(), A.begin() + 1300), prompt_of(300, 1));
        SUBCASE("sessions 1") {
            Live live(base);
            (void)run_a(live);
            const json f = live.run(gen("b", B, 4));
            check_cache(admission_of(live.h->out().lines(), "b"), 1300, 1300, "device");
            CHECK(f.at("cached_tokens") == 1300);
            live.close();
            CHECK(live.ids("b") == cold(base, gen("b", B, 4)));
        }
        SUBCASE("sessions 2") {
            Live live(with({"sessions=2"}));
            (void)run_a(live);
            live.run(gen("f", prompt_of(1200, 3), 4));  // in Session 1, its chunk takes the shared chunk ring
            const json f = live.run(gen("b", B, 4));
            const json p = admission_of(live.h->out().lines(), "b");
            check_cache(p, 1300, 0, nullptr);
            CHECK(f.at("cached_tokens") == 0);
            live.close();
            CHECK(live.ids("b") == cold(with({"sessions=2"}), gen("b", B, 4)));
        }
    }

    TEST_CASE("Choice at sessions 4: an extension in its chain's Session, unrelated ones never-used then LRU") {
        Live live(with({"sessions=4"}));
        std::vector<Ids> chains;
        for (std::size_t k = 0; k < 3; ++k) {
            chains.push_back(prompt_of(1200, k + 1));
            live.run(gen("c" + std::to_string(k), chains.back(), 1));
        }
        live.run(gen("x", cat(chains[1], prompt_of(50, 9)), 2));
        live.run(gen("u1", prompt_of(1200, 20), 1));
        live.run(gen("u2", prompt_of(1200, 21), 1));
        const Lines out = live.h->out().lines();
        for (std::size_t k = 0; k < 3; ++k) {
            CHECK(admission_of(out, "c" + std::to_string(k)).at("session") == k);
        }
        CHECK(admission_of(out, "x").at("session") == 1);
        CHECK(admission_of(out, "x").at("cache").at("cached_tokens") == 1200);
        CHECK(admission_of(out, "u1").at("session") == 3);
        CHECK(admission_of(out, "u2").at("session") == 0);
        live.close();
    }

    TEST_CASE("Score: progress.session, no cache; its Session then has no in-place match for its tokens") {
        Live live(base);
        const Ids S = prompt_of(200, 2);
        live.run(json{{"type", "score"}, {"id", "s"}, {"tokens", S}});
        const json f = live.run(gen("g", S, 2));
        const Lines out = live.h->out().lines();
        const json p = admission_of(out, "s");
        CHECK(p.at("session") == 0);
        CHECK_FALSE(p.contains("cache"));
        check_cache(admission_of(out, "g"), 0, 0, nullptr);
        CHECK(f.at("cached_tokens") == 0);
        live.close();
    }

    TEST_CASE("Cancel right after admission: final.cached_tokens = R") {
        auto h = std::make_unique<EngineHarness>(base);
        CancelAtRestore backend(*h);
        backend.id = "b";
        h->start(&backend);
        h->send(gen("a", A, 16));
        REQUIRE(h->out().wait_for([](const Lines& out) { return !of(out, "final", "a").empty(); }));
        const Ids B = cat(cat(A, token_ids(h->out().lines(), "a")), prompt_of(40, 5));
        h->send(gen("b", B, 8));
        REQUIRE(h->out().wait_for([](const Lines& out) { return !of(out, "final", "b").empty(); }));
        const json f = final_of(h->out().lines(), "b");
        CHECK(f.at("finish_reason") == "cancel");
        CHECK(f.at("cached_tokens") == 1515);
        h->close();
        CHECK(h->join() == 0);
    }

    TEST_CASE("Cache error: a point failing its check is dropped with a warning; B restores the next one") {
        Live live(base);
        const Ids B = run_a(live);
        live.run(gen("f", prompt_of(1200, 3), 4));
        pc::Store* store = live.h->engine().prompt_cache();
        REQUIRE(store != nullptr);
        {  // a wrong-sized point at 1,530 on B's chain, deeper than A's 1,515
            const Ids head(B.begin(), B.begin() + 1540);
            const pc::Chain c(store->ns(), head);
            auto bad = store->allocate(16);
            REQUIRE(bad);
            pc::Turn t{.id = "bad", .chain = &c, .history_end = 1540, .prompt_tokens = 1540, .kv_tokens = 1540};
            t.points.push_back({.position = 1530, .kind = pc::PointKind::prompt_end});
            t.objects.push_back({.kind = pc::ObjectKind::point, .position = 1530, .payload = std::move(*bad)});
            REQUIRE(store->commit(std::move(t)).id == "bad");
        }
        const json f = live.run(gen("b", B, 8));
        CHECK(f.at("finish_reason") == "length");
        CHECK(f.at("cached_tokens") == 1515);
        const Lines err = live.h->err().lines();
        CHECK(warnings(err, "prompt_cache_restore_failed") == 1);
        const auto w = std::find_if(err.begin(), err.end(), [](const json& e) {
            return e.at("type") == "warning" && e.at("code") == "prompt_cache_restore_failed";
        });
        REQUIRE(w != err.end());
        CHECK(w->at("message").get<std::string>().starts_with("b:"));
        live.close();
        CHECK(live.ids("b") == cold(base, gen("b", B, 8)));
    }

    TEST_CASE("count: after A, B's estimate is 1,515 and an unrelated prompt's 0; no object is touched") {
        Live live(base);
        const Ids B = run_a(live);
        live.run(gen("f", prompt_of(1200, 3), 1));
        const pc::Store& store = *live.h->engine().prompt_cache();
        const pc::Chain c(store.ns(), B);
        const auto used = [&] {
            return std::pair{
                store.object(pc::ObjectKind::point, c.at(1515))->last_used,
                store.object(pc::ObjectKind::block, c.at(512))->last_used};
        };
        const auto before = used();
        CHECK(live.run(json{{"type", "count"}, {"id", "c1"}, {"tokens", B}}).at("cached_tokens") == 1515);
        CHECK(live.run(json{{"type", "count"}, {"id", "c2"}, {"tokens", prompt_of(900, 11)}}).at("cached_tokens") == 0);
        CHECK(used() == before);
        live.close();
    }

    TEST_CASE("count concurrency: 200 counts while 4 generates run and end at sessions 4") {
        Live live(with({"sessions=4"}));
        std::string all;
        for (std::size_t k = 0; k < 4; ++k) {
            all += gen("g" + std::to_string(k), prompt_of(1500, k), 32).dump() + "\n";
        }
        live.h->send(all);
        for (int k = 0; k < 200; ++k) {
            live.h->send(json{
                {"type", "count"},
                {"id", "c" + std::to_string(k)},
                {"tokens", prompt_of(1600, static_cast<std::size_t>(k % 4))}});
        }
        REQUIRE(live.h->out().wait_for(
            [](const Lines& out) { return of(out, "final").size() == 204; }, ttiom::test::engine::Seconds(30)));
        const Lines out = live.h->out().lines();
        for (int k = 0; k < 200; ++k) {
            const json f = final_of(out, "c" + std::to_string(k));
            CHECK(f.at("cached_tokens").get<std::int64_t>() >= 0);
        }
        live.close();
    }

    TEST_CASE("Reproducible Mode: off without prompt_cache.reproducible; with it, B restores and equals cold") {
        const std::vector<std::string> repro = with({"reproducible=true"});
        {
            Live live(repro);
            const Ids B = run_a(live);
            const auto steps = live.h->fake().record().steps;
            const json f = live.run(gen("b", B, 8));
            CHECK(f.at("cached_tokens") == 0);
            CHECK_FALSE(admission_of(live.h->out().lines(), "b").contains("cache"));
            CHECK(live.run(json{{"type", "count"}, {"id", "c"}, {"tokens", B}}).at("cached_tokens") == 0);
            live.close();
            const auto record = live.h->fake().record();
            CHECK(std::any_of(record.reset_log.begin(), record.reset_log.end(), [&](const auto& r) {
                return r.session == 0 && r.after_step == steps;
            }));
            REQUIRE_FALSE(record.prefills.empty());
            CHECK(record.prefills.back().start == 0);
            CHECK(record.prefills.back().tokens == B.size());
        }
        const std::vector<std::string> on = with({"reproducible=true", "prompt_cache.reproducible=true"});
        Live live(on);
        const Ids B = run_a(live);
        const json f = live.run(gen("b", B, 8));
        CHECK(f.at("cached_tokens") == 1515);
        live.close();
        CHECK(live.ids("b") == cold(repro, gen("b", B, 8)));
    }

    TEST_CASE("engine_cache_exact's steps on FakeBackend: in place and from host give equal ids, rows and logits") {
        auto h = std::make_unique<EngineHarness>(with({"sessions=2"}));
        HoldAtRestore backend(*h);
        h->start(&backend);
        Live live(std::move(h));
        const Ids B = run_a(live, 32, prompt_of(16, 7), {{"ignore_eos", true}});
        // The reader queues b_rest only after its prompt check, so the Step Thread could admit and end b_ref alone:
        // b_ref's in-place restore is held until b_rest is queued, and both are admitted in one pass.
        backend.armed = true;
        live.h->send(
            gen("b_ref", B, 32).dump() + "\n" + gen("b_rest", B, 32).dump() + "\n" +
            json{{"type", "cancel"}, {"id", "sentinel"}}.dump() + "\n");
        REQUIRE(live.h->out().wait_for([](const Lines& out) {
            return !of(out, "final", "b_ref").empty() && !of(out, "final", "b_rest").empty();
        }));
        const Lines out = live.h->out().lines();
        const json ref = admission_of(out, "b_ref"), rest = admission_of(out, "b_rest");
        CHECK(ref.at("session") == 0);
        CHECK(rest.at("session") == 1);
        check_cache(ref, 1531, 1531, "device");
        check_cache(rest, 1531, 1531, "host");
        CHECK(final_of(out, "b_ref").at("cached_tokens") == final_of(out, "b_rest").at("cached_tokens"));
        CHECK(live.ids("b_ref") == live.ids("b_rest"));
        live.close();
        CHECK(backend.held);
        FakeBackend& b = live.h->fake();
        const std::int64_t P = b.position(0);
        REQUIRE(b.position(1) == P);
        CHECK(rows(b, 0, P) == rows(b, 1, P));
        Bytes r0(ttiom::engine::point_bytes(b.kv_layout(), P)), r1(r0.size());
        b.read_point(0, P, r0);
        b.read_point(1, P, r1);
        CHECK(r0 == r1);
        const Ids probe = prompt_of(16, 8);
        std::vector<std::vector<float>> logits;
        for (std::int32_t s = 0; s < 2; ++s) {
            logits.emplace_back(probe.size() * static_cast<std::size_t>(FakeBackend::vocab));
            const ttiom::engine::Part part{
                .session = s, .kind = ttiom::engine::PartKind::score, .ids = probe, .logits = logits.back()};
            b.window(std::span(&part, 1));
        }
        CHECK(logits[0] == logits[1]);
    }

    TEST_CASE("Anchor point: a new first user message restores from the Anchor, 200 tokens before H") {
        Live live(base);
        const Ids user = prompt_of(200, 1);
        live.run(gen("r1", cat(cat(kSystem, user), kTrailer), 4, cache_of(1800, kFirstSegs)));
        live.run(gen("f", prompt_of(1200, 3), 4));  // Session 0 no longer holds e's tokens
        // The same system and tools; the first user message differs at B = Anchor + 15.
        const Ids user2 = cat(Ids(user.begin(), user.begin() + 15), prompt_of(185, 9));
        const Ids P2 = cat(cat(kSystem, user2), kTrailer);
        const json f = live.run(gen("r2", P2, 4, cache_of(1800, kFirstSegs)));
        const json p = admission_of(live.h->out().lines(), "r2");
        check_cache(p, kAnchor, kAnchor, "host");  // the point found is the Anchor's: B − 1,600 = 15 recomputed
        CHECK(f.at("cached_tokens") == kAnchor);
        live.close();
        CHECK(live.ids("r2") == cold(base, gen("r2", P2, 4)));
    }

    TEST_CASE("Last message's point: a side Request's last user message start serves the next turn branching in it") {
        Live live(base);
        const Ids first = cat(cat(kSystem, prompt_of(200, 1)), kTrailer);
        live.run(gen("r1", first, 16, cache_of(1800, kFirstSegs)));
        const Ids history = cat(first, live.ids("r1"));  // 1,826: Request 1's end of generation
        REQUIRE(history.size() == 1826);
        // + 600 tokens of tool result (m=3, < segment_gap after 1,826) + a 300-token user message (m=4) at 2,426.
        const Ids tool = prompt_of(600, 4), instructions = prompt_of(300, 5);
        std::vector<Seg> segs = kFirstSegs;
        segs.insert(segs.end(), {{1826, "assistant", 2}, {2426, "tool_result", 3}, {2726, "user", 4}, {2736, "x"}});
        live.run(gen("r2", cat(cat(cat(history, tool), instructions), kTrailer), 4, cache_of(2726, segs)));
        live.run(gen("f", prompt_of(1200, 3), 4));
        // Request 3: the same history, a different last user message sharing its first 10 tokens.
        const Ids other = cat(Ids(instructions.begin(), instructions.begin() + 10), prompt_of(290, 11));
        const Ids P3 = cat(cat(cat(history, tool), other), kTrailer);
        const json f = live.run(gen("r3", P3, 4, cache_of(2726, segs)));
        // Without the point: Request 1's end of generation, 1,826.
        check_cache(admission_of(live.h->out().lines(), "r3"), 2426, 2426, "host");
        CHECK(f.at("cached_tokens") == 2426);
        live.close();
        CHECK(live.ids("r3") == cold(base, gen("r3", P3, 4)));
    }

    TEST_CASE("Pre-token point: a prompt that merges the last pre-token before H restores exactly at its start") {
        // Request 1, parts: BOS, 1,500 bytes of system text, <｜User｜>, a user text ending " stores." (H after it),
        // <｜Assistant｜> and a trailer. ByteCodec: one id per byte (3 + b) and per special, so Q, the '.' token's
        // start, is H − 1. Request 2 shares [0, Q) and differs from Q on, as a join's merged ".\n\n" does. An even
        // and an odd Q: both are read exactly.
        for (const std::size_t length : {200, 201}) {
            CAPTURE(length);
            const auto text = [](const Ids& ids) {
                std::string out;
                for (const std::int32_t id : ids) {
                    out += static_cast<char>(id - 3);
                }
                return out;
            };
            const std::string system = text(prompt_of(1500)), trailer = text(prompt_of(10, 2));
            const std::string user = text(prompt_of(length - 8, 1)) + " stores.";
            const json parts{
                {{"special", "<｜begin▁of▁sentence｜>"}},
                system,
                {{"special", "<｜User｜>"}},
                user,
                {{"special", "<｜Assistant｜>"}},
                trailer};
            const json segments{
                {{"end", 1}, {"kind", "header"}},
                {{"end", 2}, {"kind", "system"}, {"message", 0}},
                {{"end", 4}, {"kind", "user"}, {"message", 1}},
                {{"end", 6}, {"kind", "generation_prompt"}}};
            Ids first{0};
            for (const char c : system) {
                first.push_back(3 + c);
            }
            first.push_back(259);
            for (const char c : user) {
                first.push_back(3 + c);
            }
            const auto H = static_cast<std::int64_t>(first.size()), Q = H - 1;
            REQUIRE(Q == 1501 + static_cast<std::int64_t>(length));
            Live live(base);
            live.run(json{
                {"type", "generate"},
                {"id", "r1"},
                {"parts", parts},
                {"max_tokens", 4},
                {"temperature", 0},
                {"cache", {{"entry", "e"}, {"history_end", 4}, {"segments", segments}}}});
            const Lines err = live.h->err().lines();
            const auto diag = std::find_if(err.begin(), err.end(), [](const json& d) {
                return d.at("type") == "diag" && d.value("id", "") == "r1" && d.contains("prompt_tokens");
            });
            REQUIRE(diag != err.end());
            const json& points = diag->at("cache").at("points");
            CAPTURE(points);
            CHECK(std::find(points.begin(), points.end(), json{Q, "segment"}) != points.end());
            live.run(gen("f", prompt_of(1200, 3), 4));  // Session 0 no longer holds e's tokens
            const Ids P2 = cat(cat(Ids(first.begin(), first.begin() + Q), Ids{3 + '!', 3 + '\n'}), prompt_of(40, 6));
            const json f = live.run(gen("r2", P2, 4));
            // Without the point: the last message's start (the Anchor too), 1,501, read at 1,500 (odd).
            check_cache(admission_of(live.h->out().lines(), "r2"), Q, Q, "host");
            CHECK(f.at("cached_tokens") == Q);
            live.close();
            CHECK(live.ids("r2") == cold(base, gen("r2", P2, 4)));
        }
    }

    TEST_CASE("Side Request: T2 after S restores T1's end of generation from host, past S's branch point") {
        Live live(base);
        const SideRun run = side_request_run(live, true);
        const json f = live.run(run.t2);
        const std::int64_t end = static_cast<std::int64_t>(run.t1_head.size()) - 1;  // T1's end of generation
        check_cache(admission_of(live.h->out().lines(), "t2"), end, end, "host");
        CHECK(f.at("cached_tokens") == end);
        // The reference stays e's head, S's: D is S's branch point, and T1's point, which no Entry names, has no kind.
        const Lines breaks = of(live.h->err().lines(), "cache_break", "t2");
        REQUIRE(breaks.size() == 1);
        const json& b = breaks[0];
        CHECK(b.at("reference") == "e");
        CHECK(b.at("offset") == 1826);
        CHECK(b.at("cached_tokens") == end);
        CHECK(b.at("cached_tokens").get<std::int64_t>() > b.at("offset").get<std::int64_t>());
        CHECK_FALSE(b.contains("point"));
        live.close();
        CHECK(live.ids("t2") == cold(base, run.t2));
    }

    TEST_CASE("Side Request baseline: without S, T2 continues T1 in place in Session 0") {
        Live live(base);
        const SideRun run = side_request_run(live, false);
        const json f = live.run(run.t2);
        const std::int64_t end = static_cast<std::int64_t>(run.t1_head.size()) - 1;
        check_cache(admission_of(live.h->out().lines(), "t2"), end, end, "device");
        CHECK(f.at("cached_tokens") == end);
        CHECK(of(live.h->err().lines(), "cache_break", "t2").empty());
        live.close();
        CHECK(live.ids("t2") == cold(base, run.t2));
    }
}
