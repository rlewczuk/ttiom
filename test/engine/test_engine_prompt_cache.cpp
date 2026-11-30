// SPDX-License-Identifier: Apache-2.0

// The Prompt Cache's save side (006-CACHE/ENGINE-SAVE) through Engine with FakeBackend in process
// (support/engine_harness.hpp). Expected bytes come from an independent FakeBackend fed the same ids in one run;
// expected points from prompt_plan over targets the test computes itself (ByteCodec: one id per byte, so a
// boundary's position is the sum of the item lengths before it).

#include <doctest/doctest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <ctime>
#include <functional>
#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <regex>
#include <set>
#include <span>
#include <thread>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "../tokenizer/tiny_gguf.hpp"
#include "engine/prompt_cache.hpp"
#include "engine/scheduler.hpp"
#include "support/engine_harness.hpp"
#include "support/forwarding.hpp"
#include "support/poll.hpp"
#include "ttiom/engine/backend.hpp"
#include "ttiom/engine/codec.hpp"
#include "ttiom/engine/fake_backend.hpp"
#include "ttiom/hostcache/host_cache.hpp"
#include "ttiom/prompt_cache/key.hpp"
#include "ttiom/prompt_cache/store.hpp"
#include "ttiom/tokenizer.hpp"

using nlohmann::json;
using ttiom::engine::FakeBackend;
using ttiom::engine::KvLayout;
using ttiom::engine::detail::CacheTargets;
using ttiom::engine::detail::PlannedPoint;
using ttiom::engine::detail::PointKind;
using ttiom::test::engine::EngineHarness;
using ttiom::test::engine::poll;
namespace pc = ttiom::prompt_cache;
using Ids = std::vector<std::int32_t>;
using Lines = std::vector<json>;
using Bytes = std::vector<std::byte>;

namespace {

constexpr std::int64_t B = 512;

struct Quiet final : ttiom::engine::Notices {
    void warning(std::string_view, std::string_view) override {}
    void cache_loaded(double, std::uint32_t, std::uint32_t) override {}
    void host_cache_loaded(const ttiom::HostCacheLoadReport&) override {}
    void diag(const json&) override {}
    void memory_ledger(const json&) override {}
};

// The independent source of expected bytes: a FakeBackend of its own, fed [0, end) in chunks from a reset.
struct Oracle {
    Quiet quiet;
    ttiom::engine::Config config;
    FakeBackend b;
    explicit Oracle(const std::vector<std::string>& sets = {}) :
        // NOLINTNEXTLINE(clang-analyzer-optin.cplusplus.UninitializedObject): FakeBackend initializes every member
        config(ttiom::test::engine::fake_config(sets)), b(config, quiet) {}
    void feed(std::span<const std::int32_t> ids) {
        b.reset(0);
        for (std::size_t at = 0; at < ids.size(); at += 2048) {
            b.prefill(0, ids.subspan(at, std::min<std::size_t>(2048, ids.size() - at)), 0);
        }
    }
    Bytes rows(std::int64_t first, std::int64_t end) {
        Bytes out(ttiom::engine::rows_bytes(b.kv_layout(), first, end));
        b.read_rows(0, first, end, out);
        return out;
    }
    // A Restore Point's payload at R: the ring (and state), then the rows since the last Block boundary.
    Bytes point(std::span<const std::int32_t> ids, std::int64_t R) {
        feed(ids.first(static_cast<std::size_t>(R)));
        Bytes out(ttiom::engine::point_bytes(b.kv_layout(), R));
        b.read_point(0, R, out);
        if (R % B != 0) {
            const Bytes tail = rows(R / B * B, R);
            out.insert(out.end(), tail.begin(), tail.end());
        }
        return out;
    }
};

json gen(const std::string& id, const json& fields = json::object()) {
    json j{{"type", "generate"}, {"id", id}};
    j.update(fields);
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

// The request diag: the one with prompt_tokens.
json diag_of(const Lines& err, const std::string& id) {
    for (const json& d : of(err, "diag", id)) {
        if (d.contains("prompt_tokens")) {
            return d;
        }
    }
    FAIL("no request diag for ", id);
    return {};
}

std::size_t warnings(const Lines& err, std::string_view code) {
    return static_cast<std::size_t>(std::count_if(
        err.begin(), err.end(), [&](const json& e) { return e.at("type") == "warning" && e.at("code") == code; }));
}

Ids token_ids(const Lines& out, const std::string& id) {
    Ids ids;
    for (const json& t : of(out, "token", id)) {
        ids.push_back(t.at("token").get<std::int32_t>());
    }
    return ids;
}

// One run: `requests` queued before run(), then EOF. The harness stays for the store and the FakeRecord.
struct Run {
    std::unique_ptr<EngineHarness> h;
    Lines out, err;
    const pc::Store& store() const {
        REQUIRE(h->engine().prompt_cache() != nullptr);
        return *h->engine().prompt_cache();
    }
};

Run serve(const std::vector<std::string>& sets, const Lines& requests) {
    Run r{.h = std::make_unique<EngineHarness>(sets)};
    REQUIRE(r.h->queue(requests));
    r.h->close();
    r.h->start();
    CHECK(r.h->join() == 0);
    r.out = r.h->out().lines();
    r.err = r.h->err().lines();
    return r;
}

// n byte ids, the k-th byte 'a' + (k·7 + salt) mod 26: ids 3 + byte.
std::string letters(std::size_t n, std::size_t salt = 0) {
    std::string s(n, 'a');
    for (std::size_t k = 0; k < n; ++k) {
        s[k] = static_cast<char>('a' + (k * 7 + salt) % 26);
    }
    return s;
}

Ids ids_of(std::string_view text) {
    Ids ids;
    for (const char c : text) {
        ids.push_back(3 + static_cast<unsigned char>(c));
    }
    return ids;
}

Ids token_prompt(std::size_t n, std::size_t salt = 0) { return ids_of(letters(n, salt)); }

std::string kind_name(PointKind k) {
    switch (k) {
        case PointKind::segment: return "segment";
        case PointKind::prompt_end: return "prompt_end";
        case PointKind::mark: return "mark";
        case PointKind::generation_end: return "generation_end";
    }
    return "?";
}

std::string kind_name(pc::PointKind k) {
    switch (k) {
        case pc::PointKind::segment: return "segment";
        case pc::PointKind::mark: return "mark";
        case pc::PointKind::prompt_end: return "prompt_end";
        case pc::PointKind::generation_end: return "generation_end";
        case pc::PointKind::render: return "render";
    }
    return "?";
}

using Points = std::vector<std::pair<std::int64_t, std::string>>;

// prompt_plan's points for the prompt (sessions 1, chunk and sweep 2,048, no layer skip: the FakeBackend's ring
// reaches every point of its call), then the end of generation at F.
Points expected_points(std::int64_t P, const CacheTargets& t, std::int64_t F, std::int32_t sessions = 1) {
    Points out;
    for (const auto& c : ttiom::engine::detail::prompt_plan(P, 2048, 2048, sessions, 0, false, t)) {
        for (const PlannedPoint& p : c.points) {
            out.emplace_back(p.position, kind_name(p.kind));
        }
    }
    if (const auto end = ttiom::engine::detail::final_point(t, F, 0);
        end && std::none_of(out.begin(), out.end(), [&](const auto& p) { return p.first == F; })) {
        out.emplace_back(F, "generation_end");
    }
    return out;
}

Points entry_points(const pc::Store& s, const std::string& id) {
    const auto e = s.entry(id);
    REQUIRE(e);
    Points out;
    for (const pc::PointRef& p : e->entry.points) {
        out.emplace_back(p.position, kind_name(p.kind));
    }
    return out;
}

Points diag_points(const json& diag) {
    Points out;
    for (const json& p : diag.at("cache").at("points")) {
        out.emplace_back(p.at(0).get<std::int64_t>(), p.at(1).get<std::string>());
    }
    return out;
}

Bytes bytes_of(const pc::Payload& p) {
    REQUIRE(p);
    return {p->span().begin(), p->span().end()};
}

// Checks the store's host objects on `head`'s chain: exactly the Blocks of [0, ⌊F/B⌋·B) and the points `points`,
// each byte-equal to the oracle's.
void check_objects(const pc::Store& s, const Ids& head, std::int64_t F, const Points& points) {
    const pc::Chain c(s.ns(), head);
    Oracle o;
    o.feed(std::span(head).first(static_cast<std::size_t>(F)));
    for (std::int64_t end = B; end <= F; end += B) {
        CAPTURE(end);
        const auto block = s.object(pc::ObjectKind::block, c.at(static_cast<std::int32_t>(end)));
        REQUIRE(block);
        CHECK(bytes_of(block->object.host) == o.rows(end - B, end));
    }
    for (const auto& [R, kind] : points) {
        CAPTURE(R);
        const auto point = s.object(pc::ObjectKind::point, c.at(static_cast<std::int32_t>(R)));
        REQUIRE(point);
        CHECK(bytes_of(point->object.host) == o.point(head, R));
    }
}

// The Save criterion: `n` requests at `sessions`, each a parts prompt of 6,000 tokens (61 items: 59 of 100 bytes,
// one of 90 to 5,990, history_end, one of 10), one mark at 3,000 and 10 segment ends, 20 tokens; distinct first
// tokens.
void check_save(std::int32_t sessions, int n, const std::vector<std::string>& extra = {}) {
    std::vector<Ids> prompts;
    Lines requests;
    json segments = json::array();
    std::vector<std::int64_t> segment_ends;
    for (const int end : {6, 12, 18, 24, 30, 36, 42, 48, 54, 61}) {
        segments.push_back({{"end", end}, {"kind", "message"}, {"message", end}});
        segment_ends.push_back(end == 61 ? 6000 : end * 100);
    }
    const json cache{{"history_end", 60}, {"marks", {30}}, {"segments", segments}};
    for (int k = 0; k < n; ++k) {
        json parts = json::array();
        std::string text;
        for (int i = 0; i < 61; ++i) {
            const std::string item =
                letters(i < 59 ? 100 : (i == 59 ? 90 : 10), static_cast<std::size_t>(i + (100 * k)));
            parts.push_back(item);
            text += item;
        }
        prompts.push_back(ids_of(text));
        REQUIRE(prompts.back().size() == 6000);
        requests.push_back(gen("r" + std::to_string(k), {{"parts", parts}, {"max_tokens", 20}, {"cache", cache}}));
    }
    std::vector<std::string> sets{"fake.eos_after=-1", "sessions=" + std::to_string(sessions)};
    sets.insert(sets.end(), extra.begin(), extra.end());
    const Run r = serve(sets, requests);
    // keep: no Anchor (kind "message"); the last message ending at or before H = 5,990 ends at boundary 54 (5,400)
    // and starts at boundary 48 (4,800).
    const CacheTargets t{
        .on = true, .start = 0, .prompt_end = 5990, .segments = segment_ends, .marks = {3000}, .keep = {4800}};
    const Points want = expected_points(6000, t, 6019, sessions);
    CHECK(std::any_of(want.begin(), want.end(), [](const auto& p) { return p.second == "segment"; }));
    for (int k = 0; k < n; ++k) {
        const std::string id = "r" + std::to_string(k);
        CAPTURE(id);
        const json f = final_of(r.out, id);
        REQUIRE(f.contains("cache"));
        const std::string entry = f.at("cache").at("entry").get<std::string>();
        CHECK(entry.starts_with("~"));
        CHECK(f.at("cache").at("stored_tokens") == 6019);
        CHECK(f.at("cache").at("dropped_tokens") == 0);
        Ids head = prompts[static_cast<std::size_t>(k)];
        const Ids completion = token_ids(r.out, id);
        REQUIRE(completion.size() == 20);
        head.insert(head.end(), completion.begin(), completion.end());
        CHECK(entry_points(r.store(), entry) == want);
        CHECK(diag_points(diag_of(r.err, id)) == want);
        check_objects(r.store(), head, 6019, want);
        const json d = diag_of(r.err, id).at("cache");
        CHECK(d.at("dropped") == 0);
        CHECK(d.at("stored_bytes").get<std::uint64_t>() > 11 * 40'960);
        CHECK(d.at("snapshot_ms").is_number());
        CHECK(d.at("save_ms").is_number());
    }
    const pc::Stats st = r.store().stats();
    CHECK(st.blocks[0] == 11 * n);
    CHECK(st.points[0] == static_cast<std::int64_t>(want.size()) * n);
}

// Forwards to the FakeBackend; `entered` once a prefill call has started (before FakeBackend's step, which may hang).
struct Entered final : ttiom::test::engine::Forwarding {
    using Forwarding::Forwarding;
    using Forwarding::prefill;
    std::atomic<bool> entered{false};
    bool prefill(std::span<const std::int32_t> chunk, const ttiom::engine::Progress& p) override {
        entered = true;
        return Forwarding::prefill(chunk, p);
    }
};

// A 6,000-token generate cancelled while its first 2,048-row chunk runs (fake.hang_at_step=0): it ends at F = 2,048.
std::unique_ptr<EngineHarness> cancel_in_first_chunk(const Ids& prompt, std::vector<std::string> sets = {}) {
    sets.emplace_back("fake.hang_at_step=0");
    auto h = std::make_unique<EngineHarness>(sets);
    Entered backend(*h);
    h->send(gen("r", {{"tokens", prompt}}));
    h->start(&backend);
    REQUIRE(poll([&] { return backend.entered.load(); }));       // inside step 0: past the start checks
    REQUIRE(h->queue({json{{"type", "cancel"}, {"id", "r"}}}));  // the cancel, then the sentinel
    h->fake().release_hang();
    h->close();
    CHECK(h->join() == 0);
    return h;
}

}  // namespace

TEST_SUITE("prompt_cache") {
    TEST_CASE("boundary_positions: parts by bytes, a token across two strings after the boundary, tokens as b") {
        const ttiom::engine::ByteCodec bytes;
        using ttiom::engine::detail::boundary_positions;
        using ttiom::protocol::Parts;
        using ttiom::protocol::Special;
        const Parts parts{{std::string("ab"), Special{"<｜User｜>"}, std::string("c"), std::string("de")}};
        const Ids ids{3 + 'a', 3 + 'b', 259, 3 + 'c', 3 + 'd', 3 + 'e'};
        CHECK(boundary_positions(parts, ids, bytes) == std::vector<std::int64_t>{0, 2, 3, 4, 6});
        CHECK(
            boundary_positions(ttiom::protocol::Tokens{{5, 6, 7}}, {}, bytes) == std::vector<std::int64_t>{0, 1, 2, 3});
        CHECK(boundary_positions(ttiom::protocol::Text{"abc"}, ids_of("abc"), bytes).empty());

        // A codec whose id 1000 stands for "cd": it spans the strings "xc" and "dy", so it falls after their boundary.
        struct Pair final : ttiom::engine::Codec {
            ttiom::engine::ByteCodec b;
            std::vector<std::int32_t> encode(std::string_view t) const override { return b.encode(t); }
            std::vector<std::int32_t> encode_plain(std::string_view t) const override { return b.encode_plain(t); }
            std::optional<std::int32_t> special(std::string_view t) const override { return b.special(t); }
            bool is_special(std::int32_t id) const override { return id != 1000 && b.is_special(id); }
            std::string token_bytes(std::int32_t id) const override { return id == 1000 ? "cd" : b.token_bytes(id); }
            std::unique_ptr<ttiom::engine::PieceDecoder> decoder() const override { return b.decoder(); }
        } pair;
        const Parts split{{std::string("xc"), std::string("dy")}};
        CHECK(boundary_positions(split, Ids{3 + 'x', 1000, 3 + 'y'}, pair) == std::vector<std::int64_t>{0, 1, 3});
        // Bytes that do not add up (a normalizing tokenizer): no boundaries.
        CHECK(boundary_positions(split, Ids{3 + 'x', 3 + 'y'}, pair).empty());
    }

    TEST_CASE("segment_map: generate.cache.segments in token positions; no message −1, no tool \"\"") {
        using ttiom::engine::detail::segment_map;
        using ttiom::protocol::Segment;
        // Boundaries 0..4 at positions 0, 2, 3, 4, 6 (the case above's parts).
        const std::vector<std::int64_t> pos{0, 2, 3, 4, 6};
        const std::vector<Segment> segs{
            {.end = 1, .message = 0, .kind = "system"},
            {.end = 3, .kind = "tool_schema", .tool = "read"},
            {.end = 4, .message = 1, .kind = "user"}};
        const std::vector<pc::Segment> got = segment_map(segs, pos);
        REQUIRE(got.size() == 3);
        const auto row = [](const pc::Segment& s) { return std::tuple(s.begin, s.end, s.message, s.kind, s.tool); };
        CHECK(row(got[0]) == std::tuple(0, 2, 0, std::string("system"), std::string()));
        CHECK(row(got[1]) == std::tuple(2, 4, -1, std::string("tool_schema"), std::string("read")));
        CHECK(row(got[2]) == std::tuple(4, 6, 1, std::string("user"), std::string()));
        CHECK(segment_map(segs, {}).empty());
    }

    TEST_CASE("kept_points: the Anchor after the leading system and tools, the last message's start before H") {
        using ttiom::engine::detail::kept_points;
        const auto seg = [](std::int32_t begin, std::int32_t end, std::int32_t message, std::string kind) {
            return pc::Segment{.begin = begin, .end = end, .message = message, .kind = std::move(kind)};
        };
        // Run f's shape: two system messages around the tools; the Anchor is the user message's start.
        std::vector<pc::Segment> map{
            seg(0, 1, -1, "header"),
            seg(1, 3000, 0, "system"),
            seg(3000, 3100, -1, "tools"),
            seg(3100, 8000, -1, "tool_schema"),
            seg(8000, 8736, 1, "system"),
            seg(8736, 8940, 2, "user"),
            seg(8940, 8947, -1, "generation_prompt")};
        CHECK(kept_points(map, 8940) == std::vector<std::int64_t>{8736, 8736});
        // No system and no tools: no Anchor. A header alone: none either.
        CHECK(kept_points(std::vector{seg(0, 500, 0, "user")}, 500) == std::vector<std::int64_t>{0});
        CHECK(
            kept_points(std::vector{seg(0, 1, -1, "header"), seg(1, 500, 0, "user")}, 500) ==
            std::vector<std::int64_t>{1});
        // Tool results m=13 and 14, then the user message m=15 in two segments: m=15's first begin. A message-less
        // trailer after H, and a message with no segment ending at or before H, are ignored.
        map = {
            seg(0, 2000, 0, "system"),
            seg(2000, 15000, 12, "assistant"),
            seg(15000, 16000, 13, "tool_result"),
            seg(16000, 17704, 14, "tool_result"),
            seg(17704, 17800, 15, "user"),
            seg(17800, 18091, 15, "user"),
            seg(18091, 18100, -1, "generation_prompt")};
        CHECK(kept_points(map, 18091) == std::vector<std::int64_t>{2000, 17704});
        CHECK(kept_points(map, 17750) == std::vector<std::int64_t>{2000, 16000});
        CHECK(kept_points({}, 100).empty());
    }

    TEST_CASE("pre_token_point: Q at the last pre-token's first token in the run of strings before H") {
        using ttiom::engine::detail::boundary_positions;
        using ttiom::engine::detail::pre_token_point;
        using ttiom::protocol::Parts;
        using ttiom::protocol::Special;
        namespace tiny = ttiom::test::tokenizer::tiny;
        const ttiom::engine::TokenizerCodec codec(ttiom::test::tokenizer::tiny_vocab().tokenizer());
        // The ids as the engine encodes a parts prompt: each run of strings as one plain text (prompt_check.cpp).
        const auto encode = [&](const Parts& parts) {
            Ids ids;
            std::string run;
            const auto flush = [&] {
                const Ids r = codec.encode_plain(run);
                ids.insert(ids.end(), r.begin(), r.end());
                run.clear();
            };
            for (const auto& p : parts.parts) {
                if (const auto* str = std::get_if<std::string>(&p)) {
                    run += *str;
                } else {
                    flush();
                    ids.push_back(*codec.special(std::get<Special>(p).name));
                }
            }
            flush();
            return ids;
        };
        const auto q_of = [&](const Parts& parts, std::int64_t b) {
            const Ids ids = encode(parts);
            const std::vector<std::int64_t> pos = boundary_positions(parts, ids, codec);
            return pre_token_point(parts, ids, pos, codec, b);
        };
        // The run spans two strings; "." is the last pre-token, one byte token after <think> and 19 bytes.
        const Parts stores{
            {Special{"<think>"}, std::string("Read what it"), std::string(" stores."), Special{"<think>"}}};
        REQUIRE(encode(stores).size() == 22);
        CHECK(encode(stores)[20] == tiny::byte('.'));
        CHECK(q_of(stores, 3) == 20);
        // " abc" is two tokens, Ġ and abc: Q at Ġ, after <think> and "x". Text after H in the same run plays no part.
        const Parts abc{{Special{"<think>"}, std::string("x abc"), std::string("d")}};
        REQUIRE(encode(abc) == Ids{tiny::think, tiny::byte('x'), tiny::byte(' '), tiny::abc, tiny::byte('d')});
        CHECK(q_of(abc, 2) == 2);
        // A special before H, a tokens prompt, a text prompt: no Q.
        CHECK_FALSE(q_of(stores, 4));
        CHECK_FALSE(q_of(Parts{{std::string("ab"), Special{"<think>"}}}, 2));
        const Ids some{1, 2, 3};
        CHECK_FALSE(
            pre_token_point(ttiom::protocol::Tokens{some}, some, std::vector<std::int64_t>{0, 1, 2, 3}, codec, 3));
        CHECK_FALSE(pre_token_point(ttiom::protocol::Text{"ab"}, some, {}, codec, 0));
    }

    TEST_CASE("Defaults: ready carries ns and the fake's 4 GiB host Tier") {
        const Run r = serve({}, {});
        const Lines ready = of(r.err, "ready");
        REQUIRE(ready.size() == 1);
        const json& c = ready[0].at("prompt_cache");
        CHECK(std::regex_match(c.at("ns").get<std::string>(), std::regex("^[0-9a-f]{32}$")));
        CHECK(c.at("host") == json{{"bytes", 4'294'967'296ULL}, {"source", "host_cache"}});
        CHECK(c.at("device") == json{{"sessions", 0}, {"bytes", 0}});
        CHECK_FALSE(c.contains("ssd"));
        CHECK(c.at("ns") == r.store().ns().hex());
    }

    TEST_CASE("Save: Blocks of [0, 5,632) and the planned points, byte-equal; final.cache and the diag") {
        check_save(1, 1);
    }

    TEST_CASE("Save at sessions 4: three such requests at once") { check_save(4, 3); }

    // Regression (006-CACHE/CACHE-COMMANDS): the reader's arrival check moved a generate's prompt out for good, so a
    // generate read from `ready` on lost its boundary targets: no cut, no mark or end-of-prompt point.
    TEST_CASE("Cuts: a generate read after ready keeps its marks and history_end") {
        EngineHarness h({"fake.eos_after=-1"});
        h.start();
        REQUIRE(h.err().wait_for([](const Lines& l) { return !of(l, "ready").empty(); }));
        const json cache{{"history_end", 1501}, {"marks", {700}}};
        h.send(gen("r", {{"tokens", token_prompt(1600)}, {"max_tokens", 2}, {"cache", cache}}));
        REQUIRE(h.out().wait_for([](const Lines& l) { return !of(l, "final", "r").empty(); }));
        h.close();
        CHECK(h.join() == 0);
        std::vector<std::size_t> got;
        for (const auto& c : h.fake().record().chunks) {
            got.push_back(c.length);
        }
        CHECK(got == std::vector<std::size_t>{700, 801, 99});
        const std::string entry = final_of(h.out().lines(), "r").at("cache").at("entry").get<std::string>();
        REQUIRE(h.engine().prompt_cache());
        const Points points = entry_points(*h.engine().prompt_cache(), entry);
        CHECK(points == Points{{700, "mark"}, {1501, "prompt_end"}, {1601, "generation_end"}});
    }

    TEST_CASE("Cuts: two marks and an odd history_end end their calls; their points at their own positions") {
        const Ids prompt = token_prompt(6000);
        const json cache{{"history_end", 5991}, {"marks", {1500, 4100}}};
        const Run r =
            serve({"fake.eos_after=-1"}, {gen("r", {{"tokens", prompt}, {"max_tokens", 4}, {"cache", cache}})});
        const CacheTargets t{.on = true, .start = 0, .prompt_end = 5991, .segments = {}, .marks = {1500, 4100}};
        std::vector<std::size_t> want, got;
        for (const auto& c : ttiom::engine::detail::prompt_plan(6000, 2048, 2048, 1, 0, false, t)) {
            want.push_back(static_cast<std::size_t>(c.rows));
        }
        for (const auto& c : r.h->fake().record().chunks) {
            got.push_back(c.length);
        }
        CHECK(got == want);
        CHECK(want == std::vector<std::size_t>{1500, 2048, 552, 1891, 9});
        const std::string entry = final_of(r.out, "r").at("cache").at("entry").get<std::string>();
        const Points points = entry_points(r.store(), entry);
        for (const auto& p : Points{{1500, "mark"}, {4100, "mark"}, {5991, "prompt_end"}, {6003, "generation_end"}}) {
            CAPTURE(p.first);
            CHECK(std::find(points.begin(), points.end(), p) != points.end());
        }
        Ids head = prompt;
        const Ids completion = token_ids(r.out, "r");
        head.insert(head.end(), completion.begin(), completion.end());
        check_objects(r.store(), head, 6003, points);
    }

    TEST_CASE("Cancelled: after its first 2,048-row chunk, the 4 Blocks of [0, 2,048) and stored_tokens 2,048") {
        const Ids prompt = token_prompt(6000);
        const auto h = cancel_in_first_chunk(prompt);
        const Lines out = h->out().lines();
        const json f = final_of(out, "r");
        CHECK(f.at("finish_reason") == "cancel");
        CHECK(f.at("cache").at("stored_tokens") == 2048);
        const pc::Store& s = *h->engine().prompt_cache();
        CHECK(s.stats().blocks[0] == 4);
        check_objects(s, prompt, 2048, {{2048, "generation_end"}});
        CHECK(entry_points(s, f.at("cache").at("entry").get<std::string>()) == Points{{2048, "generation_end"}});
    }

    TEST_CASE("Cancelled before min_tokens rows: no KV read, nothing stored, no entry") {
        const auto h = cancel_in_first_chunk(token_prompt(6000), {"prompt_cache.min_tokens=3000"});
        const json f = final_of(h->out().lines(), "r");
        CHECK(f.at("finish_reason") == "cancel");
        CHECK_FALSE(f.at("cache").contains("entry"));
        CHECK(f.at("cache").at("stored_tokens") == 0);
        CHECK(h->fake().record().kv_reads == 0);
        CHECK(h->engine().prompt_cache()->stats().blocks[0] == 0);
    }

    TEST_CASE("min_tokens: a 1,023-token prompt stores nothing and leaves its Entry; 1,024 tokens are stored") {
        const Ids stored = token_prompt(1024), small = token_prompt(1023, 3);
        const Run r = serve(
            {"fake.eos_after=-1"},
            {gen("a", {{"tokens", stored}, {"max_tokens", 1}, {"cache", {{"entry", "e1"}}}}),
             gen("b", {{"tokens", small}, {"max_tokens", 1}, {"cache", {{"entry", "e1"}}}})});
        const json a = final_of(r.out, "a").at("cache");
        CHECK(a.at("entry") == "e1");
        CHECK(a.at("stored_tokens") == 1024);
        const json b = final_of(r.out, "b").at("cache");
        CHECK_FALSE(b.contains("entry"));
        CHECK(b.at("stored_tokens") == 0);
        CHECK(b.at("dropped_tokens") == 0);
        const auto e = r.store().entry("e1");
        REQUIRE(e);
        Ids head = stored;
        head.push_back(token_ids(r.out, "a").at(0));
        CHECK(e->entry.tokens == head);
        CHECK(r.store().stats().blocks[0] == 2);
        check_objects(r.store(), head, 1024, {{1024, "generation_end"}});
    }

    TEST_CASE("Entry update: a moved head's dropped_tokens, anonymous names, ttl_s and parent") {
        const Ids first = token_prompt(3000);
        Ids second(first.begin(), first.begin() + 2900);
        const Ids others = token_prompt(500, 5);
        REQUIRE(others[0] != first[2900]);
        second.insert(second.end(), others.begin(), others.end());
        const double now = static_cast<double>(std::time(nullptr));
        const Run r = serve(
            {"fake.eos_after=-1"},
            {gen("a", {{"tokens", first}, {"max_tokens", 20}, {"cache", {{"entry", "e1"}, {"parent", "p0"}}}}),
             gen("b", {{"tokens", second}, {"max_tokens", 2}, {"cache", {{"entry", "e1"}}}}),
             gen("c", {{"tokens", token_prompt(1100, 9)}, {"max_tokens", 2}}),
             gen("d", {{"tokens", token_prompt(1100, 11)}, {"max_tokens", 2}, {"cache", {{"ttl_s", 3600}}}}),
             gen("e", {{"tokens", token_prompt(1100, 13)}, {"max_tokens", 2}, {"cache", {{"ttl_s", nullptr}}}})});
        const json a = final_of(r.out, "a").at("cache");
        CHECK(a.at("entry") == "e1");
        CHECK(a.at("dropped_tokens") == 0);
        const json b = final_of(r.out, "b").at("cache");
        CHECK(b.at("entry") == "e1");
        CHECK(b.at("dropped_tokens") == 120);
        const auto e1 = r.store().entry("e1");
        REQUIRE(e1);
        CHECK(e1->entry.parent == "p0");
        CHECK(e1->entry.turns.size() == 2);
        CHECK(e1->entry.tokens.size() == 3402);
        CHECK(std::abs(a.at("expires_at").get<double>() - (now + 259'200)) <= 2);

        const json c = final_of(r.out, "c").at("cache");
        CHECK(std::regex_match(c.at("entry").get<std::string>(), std::regex("^~[0-9a-f]{32}$")));
        CHECK(std::abs(c.at("expires_at").get<double>() - (now + 259'200)) <= 2);
        const json d = final_of(r.out, "d").at("cache");
        CHECK(std::abs(d.at("expires_at").get<double>() - (now + 3'600)) <= 2);
        const json e = final_of(r.out, "e").at("cache");
        CHECK(e.contains("entry"));
        CHECK_FALSE(e.contains("expires_at"));
    }

    TEST_CASE("Reproducible Mode: off without prompt_cache.reproducible; with it, one warning before ready") {
        const Ids prompt = token_prompt(2000);
        const Lines requests{gen("r", {{"tokens", prompt}, {"max_tokens", 3}})};
        {
            const Run r = serve({"reproducible=true"}, requests);
            CHECK(r.h->engine().prompt_cache() == nullptr);
            CHECK_FALSE(of(r.err, "ready").at(0).contains("prompt_cache"));
            CHECK_FALSE(final_of(r.out, "r").contains("cache"));
            CHECK_FALSE(diag_of(r.err, "r").contains("cache"));
            CHECK(r.h->fake().record().kv_reads == 0);
            CHECK(warnings(r.err, "prompt_cache_reproducible") == 0);
        }
        const Run r = serve({"reproducible=true", "prompt_cache.reproducible=true", "fake.eos_after=-1"}, requests);
        CHECK(warnings(r.err, "prompt_cache_reproducible") == 1);
        const auto ready =
            std::find_if(r.err.begin(), r.err.end(), [](const json& e) { return e.at("type") == "ready"; });
        const auto warning = std::find_if(r.err.begin(), r.err.end(), [](const json& e) {
            return e.at("type") == "warning" && e.at("code") == "prompt_cache_reproducible";
        });
        CHECK(warning < ready);
        CHECK(final_of(r.out, "r").at("cache").at("stored_tokens") == 2002);
        check_save(1, 1, {"reproducible=true", "prompt_cache.reproducible=true"});
    }

    TEST_CASE("Save failure: a host Tier below one point drops it with one warning; the request ends as without") {
        const Ids prompt = token_prompt(1500);
        const Lines requests{
            gen("a", {{"tokens", prompt}, {"max_tokens", 4}, {"temperature", 0}}),
            gen("b", {{"tokens", token_prompt(1200, 2)}, {"max_tokens", 4}, {"temperature", 0}})};
        EngineHarness h({"fake.eos_after=-1"});
        ttiom::test::engine::Forwarding small(h);
        small.info_prompt_cache_host_bytes = 32'768;  // below one fake Block (40,960 B) and point (81,280 B)
        REQUIRE(h.queue(requests));
        h.close();
        h.start(&small);
        CHECK(h.join() == 0);
        const Lines out = h.out().lines(), err = h.err().lines();
        CHECK(warnings(err, "prompt_cache_save_failed") == 2);
        const Run off = serve({"fake.eos_after=-1", "prompt_cache.host.mib=0"}, requests);
        for (const char* id : {"a", "b"}) {
            CAPTURE(id);
            json f = final_of(out, id), g = final_of(off.out, id);
            CHECK(f.at("cache").at("stored_tokens") == 0);
            for (json* x : {&f, &g}) {  // the run-dependent fields
                for (const char* k : {"cache", "timings", "seed"}) {
                    x->erase(k);
                }
            }
            CHECK(f == g);
            CHECK(token_ids(out, id) == token_ids(off.out, id));
            CHECK(diag_of(err, id).at("cache").at("dropped").get<int>() >= 1);
        }
        CHECK(h.engine().prompt_cache()->stats().used_bytes[0] == 0);
    }

    TEST_CASE("Off: host.mib=0 reads nothing and writes no cache field; on without generate.cache, the same calls") {
        Lines requests;
        for (int k = 0; k < 3; ++k) {
            requests.push_back(
                gen("r" + std::to_string(k),
                    {{"tokens", token_prompt(1500 + (700 * static_cast<std::size_t>(k)), static_cast<std::size_t>(k))},
                     {"max_tokens", 5},
                     {"temperature", 0}}));
        }
        const std::vector<std::string> sets{"sessions=2", "fake.eos_after=-1"};
        std::vector<std::string> off_sets = sets;
        off_sets.emplace_back("prompt_cache.host.mib=0");
        const Run off = serve(off_sets, requests), on = serve(sets, requests);
        CHECK(off.h->engine().prompt_cache() == nullptr);
        CHECK_FALSE(of(off.err, "ready").at(0).contains("prompt_cache"));
        for (const json& l : off.out) {
            CHECK_FALSE(l.contains("cache"));
        }
        CHECK(off.h->fake().record().kv_reads == 0);
        CHECK(on.h->fake().record().kv_reads > 0);
        const auto a = off.h->fake().record(), b = on.h->fake().record();
        const auto chunks = [](const ttiom::engine::FakeRecord& r) {
            std::vector<std::tuple<std::int32_t, std::uint64_t, std::size_t>> v;
            for (const auto& c : r.chunks) {
                v.emplace_back(c.session, c.step, c.length);
            }
            return v;
        };
        const auto windows = [](const ttiom::engine::FakeRecord& r) {
            std::vector<std::tuple<std::int64_t, std::size_t, bool, std::int32_t, std::uint64_t>> v;
            for (const auto& w : r.windows) {
                v.emplace_back(w.start, w.length, w.all_logits, w.session, w.step);
            }
            return v;
        };
        const auto samples = [](const ttiom::engine::FakeRecord& r) {
            std::vector<std::pair<std::int32_t, std::uint64_t>> v;
            for (const auto& x : r.samples) {
                v.emplace_back(x.session, x.step);
            }
            return v;
        };
        CHECK(chunks(a) == chunks(b));
        CHECK(windows(a) == windows(b));
        CHECK(samples(a) == samples(b));
        for (int k = 0; k < 3; ++k) {
            const std::string id = "r" + std::to_string(k);
            CHECK(token_ids(on.out, id) == token_ids(off.out, id));
        }
    }

    TEST_CASE("Every Request end stores: 8 requests at sessions 4, stop, length and cancel finishes") {
        EngineHarness h({"sessions=4", "fake.eos_after=6", "fake.step_ms=2"});
        std::vector<Ids> prompts;
        h.start();
        for (int k = 0; k < 8; ++k) {
            prompts.push_back(token_prompt(1024 + (300 * static_cast<std::size_t>(k)), static_cast<std::size_t>(k)));
            json g = gen("r" + std::to_string(k), {{"tokens", prompts.back()}, {"max_tokens", k % 2 == 0 ? 20 : 3}});
            h.send(g);
        }
        // r2 and r5 are cancelled once they have fed rows.
        for (const char* id : {"r2", "r5"}) {
            REQUIRE(h.out().wait_for(
                [&](const Lines& out) {
                    const Lines p = of(out, "progress", id);
                    return !p.empty() && p.back().at("prefilled").get<std::int64_t>() > 0;
                },
                ttiom::test::engine::Seconds(20)));
            h.send(json{{"type", "cancel"}, {"id", id}});
        }
        h.close();
        CHECK(h.join() == 0);
        const Lines out = h.out().lines();
        const pc::Store& s = *h.engine().prompt_cache();
        std::set<std::string> reasons;
        std::vector<Ids> contexts;  // each request's [0, F)
        std::vector<std::int64_t> ends;
        for (int k = 0; k < 8; ++k) {
            const std::string id = "r" + std::to_string(k);
            CAPTURE(id);
            const json f = final_of(out, id);
            reasons.insert(f.at("finish_reason").get<std::string>());
            const auto P = f.at("prompt_tokens").get<std::int64_t>(), C = f.at("completion_tokens").get<std::int64_t>();
            const std::int64_t F =
                C > 0 ? P + C - 1 : of(out, "progress", id).back().at("prefilled").get<std::int64_t>();
            REQUIRE(F > 0);
            CHECK(f.at("cache").at("stored_tokens") == F);
            Ids head = prompts[static_cast<std::size_t>(k)];
            const Ids completion = token_ids(out, id);
            head.insert(head.end(), completion.begin(), completion.end());
            contexts.emplace_back(head.begin(), head.begin() + F);
            ends.push_back(F);
            // The store restores the whole context [0, F): the Session may be overwritten.
            const pc::Chain c(s.ns(), head);
            for (std::int64_t end = B; end <= F; end += B) {
                CHECK(s.object(pc::ObjectKind::block, c.at(static_cast<std::int32_t>(end))));
            }
            const auto point = s.object(pc::ObjectKind::point, c.at(static_cast<std::int32_t>(F)));
            CHECK(point);
        }
        CHECK(reasons.contains("stop"));
        CHECK(reasons.contains("length"));
        CHECK(reasons.contains("cancel"));
        // Each Session's chain is the context of a request it ran, stored to its end.
        for (std::int32_t session = 0; session < 4; ++session) {
            CAPTURE(session);
            const auto* chain = h.engine().prompt_cache_chain(session);
            REQUIRE(chain != nullptr);
            const auto k = std::find(contexts.begin(), contexts.end(), Ids(chain->ids().begin(), chain->ids().end())) -
                           contexts.begin();
            REQUIRE(k < 8);
            CHECK(chain->stored == ends[static_cast<std::size_t>(k)]);
        }
    }

    TEST_CASE("chain: a Session's last generate's [0, F), stored to F; a score request after it clears it") {
        const Ids a = token_prompt(1500), b = token_prompt(2100, 4);
        const Run r = serve(
            {"fake.eos_after=-1"},
            {gen("a", {{"tokens", a}, {"max_tokens", 3}}), gen("b", {{"tokens", b}, {"max_tokens", 5}})});
        const auto* chain = r.h->engine().prompt_cache_chain(0);
        REQUIRE(chain != nullptr);
        Ids head = b;
        const Ids completion = token_ids(r.out, "b");
        head.insert(head.end(), completion.begin(), completion.end() - 1);  // the last sampled id is not fed
        CHECK(Ids(chain->ids().begin(), chain->ids().end()) == head);
        CHECK(chain->stored == 2104);

        const Run scored = serve(
            {"fake.eos_after=-1"},
            {gen("a", {{"tokens", a}, {"max_tokens", 3}}),
             json{{"type", "score"}, {"id", "s"}, {"tokens", token_prompt(200, 1)}}});
        REQUIRE(scored.h->engine().prompt_cache_chain(0) != nullptr);
        CHECK(scored.h->engine().prompt_cache_chain(0)->ids().empty());
        CHECK(scored.h->engine().prompt_cache_chain(0)->stored == 0);

        const Run off = serve({"prompt_cache.host.mib=0"}, {});
        CHECK(off.h->engine().prompt_cache_chain(0) == nullptr);
    }

    TEST_CASE("A repeated prompt reads nothing the store holds: no KV read, the same points") {
        const Lines one{gen(
            "a",
            {{"tokens", token_prompt(3000)}, {"max_tokens", 4}, {"temperature", 0}, {"cache", {{"marks", {1000}}}}})};
        Lines two{one[0], one[0]};
        two[1]["id"] = "b";
        const Run first = serve({"fake.eos_after=-1"}, one), both = serve({"fake.eos_after=-1"}, two);
        CHECK(first.h->fake().record().kv_reads > 0);
        CHECK(both.h->fake().record().kv_reads == first.h->fake().record().kv_reads);
        CHECK(token_ids(both.out, "b") == token_ids(both.out, "a"));
        // b updates a's anonymous Entry (same group, a's prompt a prefix of b's): its commit keeps only the points
        // b's Turn names, so b must name the ones the store already holds, as the first run's a did.
        const std::string ea = final_of(both.out, "a").at("cache").at("entry"),
                          eb = final_of(both.out, "b").at("cache").at("entry");
        CHECK(eb == ea);
        const Points want = entry_points(first.store(), final_of(first.out, "a").at("cache").at("entry"));
        CHECK_FALSE(want.empty());
        CHECK(entry_points(both.store(), eb) == want);
        // b restores a's Session in place at R (ENGINE-RESTORE): its diag names a's points after R.
        const std::int64_t R = final_of(both.out, "b").at("cached_tokens");
        CHECK(R == 2998);
        Points after;
        for (const auto& p : diag_points(diag_of(both.err, "a"))) {
            if (p.first > R) {
                after.push_back(p);
            }
        }
        CHECK(diag_points(diag_of(both.err, "b")) == after);
        REQUIRE(both.h->engine().prompt_cache_chain(0) != nullptr);
        CHECK(both.h->engine().prompt_cache_chain(0)->stored == 3003);
        CHECK(diag_of(both.err, "b").at("cache").at("stored_bytes") == 0);
    }

    TEST_CASE("An explicit-TTL Entry evicted from the host Tier: prompt_cache_evict_explicit, a protocol 4 warning") {
        const Run r = serve(
            {"prompt_cache.host.mib=1", "fake.eos_after=-1"},
            {gen("a",
                 {{"tokens", token_prompt(2000)}, {"max_tokens", 2}, {"cache", {{"entry", "keep"}, {"ttl_s", 3600}}}}),
             gen("b", {{"tokens", token_prompt(30000, 1)}, {"max_tokens", 2}})});
        // The harness strict-checks every line it reads: the code is one protocol 4 knows.
        CHECK(warnings(r.err, "prompt_cache_evict_explicit") == 1);
        const auto w = std::find_if(r.err.begin(), r.err.end(), [](const json& e) {
            return e.at("type") == "warning" && e.at("code") == "prompt_cache_evict_explicit";
        });
        REQUIRE(w != r.err.end());
        CHECK(w->at("message").get<std::string>().find("Entry keep") != std::string::npos);
    }

    TEST_CASE("Limits: the host Tier's bytes stay within prompt_cache.host.mib after every final") {
        for (const int mib : {64, 1}) {
            CAPTURE(mib);
            EngineHarness h({"prompt_cache.host.mib=" + std::to_string(mib), "fake.eos_after=4"});
            h.start();
            for (int k = 0; k < 20; ++k) {
                const std::string id = "r" + std::to_string(k);
                h.send(gen(id, {{"tokens", token_prompt(5000, static_cast<std::size_t>(k))}, {"max_tokens", 8}}));
                REQUIRE(h.out().wait_for([&](const Lines& out) { return !of(out, "final", id).empty(); }));
                const json f = final_of(h.out().lines(), id);
                CHECK((f.at("finish_reason") == "stop" || f.at("finish_reason") == "length"));
                CHECK(h.engine().prompt_cache()->stats().used_bytes[0] <= static_cast<std::uint64_t>(mib) << 20);
            }
            h.close();
            CHECK(h.join() == 0);
            if (mib == 1) {
                CHECK(h.engine().prompt_cache()->stats().evictions > 0);
            }
        }
    }
}
