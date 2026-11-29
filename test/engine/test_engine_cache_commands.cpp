// SPDX-License-Identifier: Apache-2.0

// The Prompt Cache commands cache.stats, get, put and delete (006-CACHE/CACHE-COMMANDS): the answer builders from
// hand-made store records, then the wire answers through Engine with FakeBackend in process
// (support/engine_harness.hpp), whose every line is strict-parsed. Expected shapes come from 006-CACHE/PROTOCOL's
// result table, expected figures from the test's own token counts (Block 512) and from the store itself
// (Engine::prompt_cache()).

#include <doctest/doctest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <ctime>
#include <fstream>
#include <limits>
#include <nlohmann/json.hpp>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "engine/cache_commands.hpp"
#include "support/engine_harness.hpp"
#include "support/poll.hpp"
#include "ttiom/prompt_cache/key.hpp"
#include "ttiom/prompt_cache/store.hpp"

using nlohmann::json;
using ttiom::test::engine::EngineHarness;
using ttiom::test::engine::poll;
namespace pc = ttiom::prompt_cache;
namespace detail = ttiom::engine::detail;
using Ids = std::vector<std::int32_t>;
using Lines = std::vector<json>;

namespace {

constexpr std::int64_t B = 512;
constexpr double inf = std::numeric_limits<double>::infinity();

// ---- PROTOCOL § Interfaces, the result table, as a key/type schema ----

// Leaves: "int", "bool", "string", "?string" / "?int" (or null), "tier", "kind". An array holds one element
// schema; {"?": schema} is that object or null.
const json entry_schema = json::parse(R"({
    "entry": "string", "group": "?string", "parent": "?string", "tokens": "int", "created": "int",
    "last_used": "int", "expires_at": "?int", "explicit_ttl": "bool", "marks": ["int"],
    "bytes": {"shared": "int", "exclusive": "int"},
    "blocks": [{"start": "int", "end": "int", "tier": "tier"}],
    "points": [{"position": "int", "kind": "kind", "tier": "tier", "bytes": "int"}],
    "resident": {"?": {"session": "int"}}})");
const json tier_schema = json::parse(R"({"capacity_bytes": "int", "used_bytes": "int", "blocks": "int",
    "points": "int"})");
const json stats_schema = [] {
    json ssd = tier_schema;
    ssd["dirs"] = json::array({{{"path", "string"}, {"capacity_bytes", "int"}, {"used_bytes", "int"}}});
    return json{
        {"enabled", "bool"},
        {"ns", "?string"},
        {"tiers", {{"device", {{"sessions", "int"}}}, {"host", tier_schema}, {"ssd", ssd}}},
        {"counters",
         {{"lookups", "int"},
          {"hits", "int"},
          {"matched_tokens", "int"},
          {"cached_tokens", "int"},
          {"stored_tokens", "int"},
          {"evictions", "int"},
          {"evicted_bytes", "int"}}},
        {"entries",
         json::array(
             {{{"entry", "string"},
               {"group", "?string"},
               {"tokens", "int"},
               {"created", "int"},
               {"last_used", "int"},
               {"expires_at", "?int"}}})}};
}();
const json delete_schema = json::parse(R"({"entry": "string", "freed_bytes": "int"})");

void check_shape(const json& v, const json& schema, const std::string& at = "result") {
    CAPTURE(at);
    if (schema.is_string()) {
        const std::string t = schema.get<std::string>();
        if (t.starts_with('?') && v.is_null()) {
            return;
        }
        const std::string base = t.starts_with('?') ? t.substr(1) : t;
        if (base == "int") {
            CHECK(v.is_number_integer());
        } else if (base == "bool") {
            CHECK(v.is_boolean());
        } else if (base == "string") {
            CHECK(v.is_string());
        } else if (base == "tier") {
            CHECK((v == "host" || v == "ssd" || v == "missing"));
        } else if (base == "kind") {
            CHECK((v == "segment" || v == "mark" || v == "prompt_end" || v == "generation_end" || v == "render"));
        } else {
            FAIL("schema leaf ", t);
        }
    } else if (schema.is_array()) {
        REQUIRE(v.is_array());
        for (std::size_t i = 0; i < v.size(); ++i) {
            check_shape(v[i], schema[0], at + "[" + std::to_string(i) + "]");
        }
    } else if (schema.contains("?")) {
        if (!v.is_null()) {
            check_shape(v, schema.at("?"), at);
        }
    } else {
        REQUIRE(v.is_object());
        std::vector<std::string> want, got;
        for (const auto& [k, x] : schema.items()) {
            want.push_back(k);
        }
        for (const auto& [k, x] : v.items()) {
            got.push_back(k);
        }
        REQUIRE(got == want);  // both sorted (nlohmann's object order)
        for (const auto& [k, x] : schema.items()) {
            check_shape(v.at(k), x, at + "." + k);
        }
    }
}

// ---- harness helpers ----

json command(const std::string& type, const std::string& id, const json& fields = json::object()) {
    json j{{"type", type}, {"id", id}};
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

// n byte ids (ByteCodec: id 3 + byte), the k-th byte 'a' + (k·7 + salt) mod 26.
Ids prompt_ids(std::size_t n, std::size_t salt = 0) {
    Ids ids;
    for (std::size_t k = 0; k < n; ++k) {
        ids.push_back(3 + 'a' + static_cast<std::int32_t>((k * 7 + salt) % 26));
    }
    return ids;
}

Ids concat(Ids a, const Ids& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

const json off_stats = json::parse(R"({"enabled":false,"ns":null,
    "tiers":{"device":{"sessions":0},"host":{"capacity_bytes":0,"used_bytes":0,"blocks":0,"points":0},
             "ssd":{"capacity_bytes":0,"used_bytes":0,"blocks":0,"points":0,"dirs":[]}},
    "counters":{"lookups":0,"hits":0,"matched_tokens":0,"cached_tokens":0,"stored_tokens":0,"evictions":0,
                "evicted_bytes":0},
    "entries":[]})");

double load1() {
    std::ifstream f("/proc/loadavg");
    double l = -1;
    f >> l;
    return l;
}

// A running engine with the Prompt Cache on (FakeBackend's 4 GiB host Tier), one Session, no EOS.
struct Cache {
    EngineHarness h;
    int next = 0;

    explicit Cache(const std::vector<std::string>& extra = {}) : h(sets(extra)) {
        h.start();
        REQUIRE(h.err().wait_for([](const Lines& l) { return !of(l, "ready").empty(); }));
    }
    static std::vector<std::string> sets(const std::vector<std::string>& extra) {
        std::vector<std::string> s{"fake.eos_after=-1", "sessions=1"};
        s.insert(s.end(), extra.begin(), extra.end());
        return s;
    }
    ~Cache() {
        h.close();
        CHECK(h.join() == 0);
    }
    Cache(const Cache&) = delete;
    Cache& operator=(const Cache&) = delete;

    const pc::Store& store() {
        REQUIRE(h.engine().prompt_cache() != nullptr);
        return *h.engine().prompt_cache();
    }
    std::string id() { return "k" + std::to_string(next++); }

    json wait_final(const std::string& id) {
        REQUIRE(h.out().wait_for([&](const Lines& l) { return !of(l, "final", id).empty(); }));
        return of(h.out().lines(), "final", id).at(0);
    }
    // One command; its final.
    json run(const std::string& type, const json& fields = json::object()) {
        const std::string i = id();
        h.send(command(type, i, fields));
        return wait_final(i);
    }
    // One command's result, which must be done.
    json result(const std::string& type, const json& fields = json::object()) {
        const json f = run(type, fields);
        CAPTURE(f.dump());
        REQUIRE(f.at("finish_reason") == "done");
        return f.at("result");
    }
    json get(const std::string& entry) { return result("cache.get", {{"entry", entry}}); }

    // With history_end, the end-of-prompt Restore Point at that position (a tokens prompt: boundary b = position b);
    // marks, the harness marks at those boundaries.
    static json generate_line(
        const std::string& id,
        const Ids& prompt,
        std::optional<std::string> entry,
        int max_tokens,
        std::optional<std::int64_t> history_end = std::nullopt,
        const std::vector<std::int64_t>& marks = {}) {
        json g{{"type", "generate"}, {"id", id}, {"tokens", prompt}, {"max_tokens", max_tokens}, {"temperature", 0}};
        g["cache"] = entry ? json{{"entry", *entry}} : json::object();
        if (history_end) {
            g["cache"]["history_end"] = *history_end;
        }
        if (!marks.empty()) {
            g["cache"]["marks"] = marks;
        }
        return g;
    }
    // A generate bound to `entry` (anonymous without), to its end: its head (prompt + completion) and final.
    std::pair<Ids, json> generate(
        const Ids& prompt,
        std::optional<std::string> entry,
        int max_tokens = 4,
        std::optional<std::int64_t> history_end = std::nullopt,
        const std::vector<std::int64_t>& marks = {}) {
        const std::string i = id();
        h.send(generate_line(i, prompt, std::move(entry), max_tokens, history_end, marks));
        const json f = wait_final(i);
        Ids head = prompt;
        for (const json& t : of(h.out().lines(), "token", i)) {
            head.push_back(t.at("token").get<std::int32_t>());
        }
        REQUIRE(head.size() == prompt.size() + static_cast<std::size_t>(max_tokens));
        return {head, f};
    }
};

// Two Entries a and b whose 1,600-token prompts share their first 1,100 tokens: Blocks [0, 1024) shared, the
// Block [1024, 1536) each one's own; history_end 1501 (odd: its prompt call is cut there, so its point is read).
struct Shared : Cache {
    Ids pa = concat(prompt_ids(1100), prompt_ids(500, 1));
    Ids pb = concat(prompt_ids(1100), prompt_ids(500, 2));
    Ids ha, hb;
    explicit Shared(const std::vector<std::string>& extra = {}) : Cache(extra) {
        ha = generate(pa, "a", 4, 1501).first;
        hb = generate(pb, "b", 4, 1501).first;
    }
};

json blocks_to(std::int64_t end, const char* tier = "host") {
    return json::array({{{"start", 0}, {"end", end}, {"tier", tier}}});
}

std::int64_t now_s() { return static_cast<std::int64_t>(std::time(nullptr)); }

}  // namespace

TEST_SUITE("cache_commands") {
    // ---- the builders ----

    TEST_CASE("entry_result: Block runs by fastest Tier, points by position, bytes over both Tiers, nulls") {
        pc::EntryInfo info;
        info.entry.id = "a";
        info.entry.parent = "p";
        info.entry.tokens = Ids(2100, 7);
        info.entry.kv_tokens = 2099;
        info.entry.marks = {1000};
        info.entry.ttl = {.mode = pc::Ttl::never};
        info.entry.created = 100.4;
        info.entry.last_used = 200.6;
        info.entry.points = {
            {.position = 2000, .kind = pc::PointKind::generation_end},
            {.position = 1000, .kind = pc::PointKind::prompt_end},
            {.position = 1000, .kind = pc::PointKind::mark}};
        info.point_tiers = {{pc::tier_bit(pc::Tier::ssd), 30}, {pc::tier_bit(pc::Tier::host), 10}, {3, 20}};
        info.head_tokens = 2100;
        info.expires_at = inf;
        info.tiers[0] = {.shared = 5, .exclusive = 7};
        info.tiers[1] = {.shared = 11, .exclusive = 13};
        info.block_tiers = {3, pc::tier_bit(pc::Tier::host), pc::tier_bit(pc::Tier::ssd), 0};
        const json want = json::parse(R"({"entry":"a","group":null,"parent":"p","tokens":2100,"created":100,
            "last_used":201,"expires_at":null,"explicit_ttl":true,"marks":[1000],
            "bytes":{"shared":16,"exclusive":20},
            "blocks":[{"start":0,"end":1024,"tier":"host"},{"start":1024,"end":1536,"tier":"ssd"},
                      {"start":1536,"end":2048,"tier":"missing"}],
            "points":[{"position":1000,"kind":"mark","tier":"host","bytes":20},
                      {"position":1000,"kind":"prompt_end","tier":"host","bytes":10},
                      {"position":2000,"kind":"generation_end","tier":"ssd","bytes":30}],
            "resident":{"session":2}})");
        CHECK(detail::entry_result(info, 2, 512) == want);
        check_shape(want, entry_schema);

        info.entry.ttl = {.mode = pc::Ttl::fixed, .seconds = 9};
        info.expires_at = 209.5;
        info.block_tiers.clear();
        info.entry.group = "g";
        const json e = detail::entry_result(info, std::nullopt, 512);
        CHECK(e.at("explicit_ttl") == true);
        CHECK(e.at("expires_at") == 210);
        CHECK(e.at("blocks") == json::array());
        CHECK(e.at("resident").is_null());
        CHECK(e.at("group") == "g");
        info.entry.ttl = {};
        CHECK(detail::entry_result(info, std::nullopt, 512).at("explicit_ttl") == false);
    }

    TEST_CASE("stats_result: the store's figures, entries in byte order of their names") {
        pc::Stats s;
        s.ns = pc::namespace_key({.files = {{"m", "00"}}, .host_form = "test", .block_tokens = 512});
        s.used_bytes = {4096, 64};
        s.blocks = {3, 1};
        s.points = {2, 0};
        s.host_capacity = 1 << 20;
        s.evicted_bytes = 8192;
        s.lookups = 5;
        s.hits = 4;
        s.matched_tokens = 3;
        s.cached_tokens = 2;
        s.stored_tokens = 1;
        s.evictions = 6;
        std::vector<pc::EntryInfo> entries(4);
        const char* names[] = {"b", "~0f", "a", "B"};
        for (std::size_t i = 0; i < 4; ++i) {
            entries[i].entry.id = names[i];
            entries[i].entry.group = i == 0 ? "g" : "";
            entries[i].head_tokens = static_cast<std::int32_t>(10 * i);
            entries[i].entry.created = 1.0;
            entries[i].entry.last_used = 2.0;
            entries[i].expires_at = i == 2 ? 300.5 : inf;
        }
        const json r = detail::stats_result(s, entries, 0);
        check_shape(r, stats_schema);
        CHECK(r.at("enabled") == true);
        CHECK(r.at("ns") == s.ns.hex());
        CHECK(r.at("tiers") == json::parse(R"({"device":{"sessions":0},
            "host":{"capacity_bytes":1048576,"used_bytes":4096,"blocks":3,"points":2},
            "ssd":{"capacity_bytes":0,"used_bytes":64,"blocks":1,"points":0,"dirs":[]}})"));
        CHECK(r.at("counters") == json::parse(R"({"lookups":5,"hits":4,"matched_tokens":3,"cached_tokens":2,
            "stored_tokens":1,"evictions":6,"evicted_bytes":8192})"));
        CHECK(r.at("entries") == json::parse(R"([
            {"entry":"B","group":null,"tokens":30,"created":1,"last_used":2,"expires_at":null},
            {"entry":"a","group":null,"tokens":20,"created":1,"last_used":2,"expires_at":301},
            {"entry":"b","group":"g","tokens":0,"created":1,"last_used":2,"expires_at":null},
            {"entry":"~0f","group":null,"tokens":10,"created":1,"last_used":2,"expires_at":null}])"));
        check_shape(detail::off_stats_result(), stats_schema);
        CHECK(detail::off_stats_result() == off_stats);
    }

    // ---- through the engine ----

    TEST_CASE("Device Tier: 2 KV sets beyond sessions in ready.prompt_cache.device and cache.stats; 0 by default") {
        for (const int extra : {0, 2}) {
            CAPTURE(extra);
            Cache c({"prompt_cache.device.sessions=" + std::to_string(extra)});
            const json ready = of(c.h.err().lines(), "ready").at(0);
            CHECK(ready.at("sessions") == 1);
            // FakeBackend has no device bytes.
            CHECK(ready.at("prompt_cache").at("device") == json{{"sessions", extra}, {"bytes", 0}});
            CHECK(c.result("cache.stats").at("tiers").at("device") == json{{"sessions", extra}});
        }
    }

    TEST_CASE("Shapes: every result has PROTOCOL's keys and types, an anonymous Entry's too") {
        Shared c;
        const auto [head, f] = c.generate(prompt_ids(1200, 5), std::nullopt);
        const std::string anon = f.at("cache").at("entry").get<std::string>();
        CHECK(anon.size() == 33);
        CHECK(anon.starts_with('~'));
        const json first = c.result("cache.stats");
        check_shape(first, stats_schema);
        REQUIRE(first.at("entries").size() == 3);  // anonymous ones included, `~` after the letters
        CHECK(first.at("entries")[2].at("entry") == anon);
        for (const std::string& e : std::vector<std::string>{"a", "b", anon}) {
            CAPTURE(e);
            check_shape(c.get(e), entry_schema);
        }
        check_shape(c.result("cache.put", {{"entry", "c"}, {"from", anon}}), entry_schema);
        check_shape(c.result("cache.put", {{"entry", "c"}, {"ttl_s", 5}}), entry_schema);
        check_shape(c.result("cache.delete", {{"entry", anon}}), delete_schema);
        const json stats = c.result("cache.stats");
        REQUIRE(stats.at("entries").size() == 3);
        check_shape(stats, stats_schema);
    }

    TEST_CASE("Marks: a turn restored past its mark keeps it in get's marks, at its mark point's position") {
        Cache c;
        const auto mark_points = [](const json& e) {
            json out = json::array();
            for (const json& q : e.at("points")) {
                if (q.at("kind") == "mark") {
                    out.push_back(q.at("position"));
                }
            }
            return out;
        };
        const auto [head1, f1] = c.generate(prompt_ids(1600), "e", 4, std::nullopt, {700});
        const json e1 = c.get("e");
        CHECK(e1.at("marks") == json::array({700}));
        CHECK(mark_points(e1) == json::array({700}));
        // Turn 2 extends turn 1's context with the same mark, restoring past it.
        const auto [head2, f2] = c.generate(concat(head1, prompt_ids(600, 1)), "e", 4, std::nullopt, {700});
        CHECK(f2.at("cached_tokens").get<std::int64_t>() > 700);
        const json e2 = c.get("e");
        CAPTURE(e2.dump());
        CHECK(e2.at("marks") == json::array({700}));
        CHECK(mark_points(e2) == e2.at("marks"));
    }

    TEST_CASE("Sharing: get counts shared and own bytes, Blocks and points; stats lists both in name order") {
        Shared c;
        const json a = c.get("a");
        CHECK(a.at("entry") == "a");
        CHECK(a.at("tokens") == 1604);
        CHECK(a.at("group").is_null());
        CHECK(a.at("parent").is_null());
        CHECK(a.at("bytes").at("shared").get<std::uint64_t>() > 0);
        CHECK(a.at("bytes").at("exclusive").get<std::uint64_t>() > 0);
        CHECK(a.at("blocks") == blocks_to(3 * B));
        const json& points = a.at("points");
        const auto has = [&](std::int64_t position, const char* kind) {
            return std::any_of(points.begin(), points.end(), [&](const json& p) {
                return p.at("position") == position && p.at("kind") == kind && p.at("tier") == "host" &&
                       p.at("bytes").get<std::uint64_t>() > 0;
            });
        };
        CAPTURE(points.dump());
        CHECK(has(1501, "prompt_end"));
        CHECK(has(1603, "generation_end"));  // F: the last sampled token is not fed
        CHECK(a.at("resident").is_null());   // b ran after it in the one Session
        CHECK(c.get("b").at("resident") == json{{"session", 0}});

        // The two shared Blocks: a's shared bytes are those Blocks' payloads.
        const pc::Chain chain(c.store().ns(), c.ha);
        std::uint64_t shared = 0;
        for (const std::int32_t end : {512, 1024}) {
            const auto o = c.store().object(pc::ObjectKind::block, chain.at(end));
            REQUIRE(o);
            shared += o->object.bytes;
        }
        CHECK(a.at("bytes").at("shared") == shared);

        const json stats = c.result("cache.stats");
        REQUIRE(stats.at("entries").size() == 2);
        CHECK(stats.at("entries")[0].at("entry") == "a");
        CHECK(stats.at("entries")[1].at("entry") == "b");
        CHECK(stats.at("entries")[0].at("tokens") == 1604);
        CHECK(stats.at("tiers").at("host").at("used_bytes") == c.store().stats().used_bytes[0]);
        CHECK(stats.at("tiers").at("host").at("blocks") == 4);  // 2 shared + 1 each
        CHECK(stats.at("enabled") == true);
        CHECK(stats.at("ns") == c.store().ns().hex());
    }

    TEST_CASE("Fork: put from shares the chain for no bytes; deleting the source frees nothing, the fork its own") {
        Shared c;
        const json a = c.get("a");
        const auto used = [&] {
            return c.result("cache.stats").at("tiers").at("host").at("used_bytes").get<std::uint64_t>();
        };
        const std::uint64_t before = used();
        const json put = c.result("cache.put", {{"entry", "c"}, {"from", "a"}});
        const json fork = c.get("c");
        CHECK(put == fork);
        CHECK(fork.at("parent") == "a");
        CHECK(fork.at("explicit_ttl") == false);
        for (const char* k : {"tokens", "blocks", "points", "marks"}) {
            CAPTURE(k);
            CHECK(fork.at(k) == a.at(k));
        }
        CHECK(used() - before <= 64 * 1024);
        CHECK(fork.at("bytes").at("exclusive") == 0);

        const json del_a = c.result("cache.delete", {{"entry", "a"}});
        CHECK(del_a == json{{"entry", "a"}, {"freed_bytes", 0}});
        const std::uint64_t own = c.get("c").at("bytes").at("exclusive").get<std::uint64_t>();
        CHECK(own > 0);  // a's Block [1024, 1536) and points are now c's alone
        const json del_c = c.result("cache.delete", {{"entry", "c"}});
        CHECK(del_c.at("freed_bytes") == own);
        const json b = c.get("b");
        CHECK(b.at("blocks") == blocks_to(3 * B));
        CHECK(b.at("bytes").at("shared") == 0);
        CHECK(c.run("cache.get", {{"entry", "c"}}).at("error").at("code") == "unknown_entry");
    }

    TEST_CASE("TTL: an explicit ttl_s from now, null for none, a fork's default TTL, a put over an Entry") {
        Shared c;
        std::int64_t t = now_s();
        const json put = c.result("cache.put", {{"entry", "a"}, {"ttl_s", 60}});
        CHECK(put.at("explicit_ttl") == true);
        CHECK(std::abs(put.at("expires_at").get<std::int64_t>() - (t + 60)) <= 2);
        CHECK(std::abs(put.at("last_used").get<std::int64_t>() - t) <= 2);
        const json never = c.result("cache.put", {{"entry", "a"}, {"ttl_s", nullptr}});
        CHECK(never.at("explicit_ttl") == true);
        CHECK(never.at("expires_at").is_null());

        t = now_s();
        const json fork = c.result("cache.put", {{"entry", "c"}, {"from", "a"}});
        CHECK(fork.at("explicit_ttl") == false);
        CHECK(std::abs(fork.at("expires_at").get<std::int64_t>() - (t + 259200)) <= 2);
        CHECK(std::abs(fork.at("created").get<std::int64_t>() - t) <= 2);
        const json self = c.result("cache.put", {{"entry", "a"}, {"from", "a"}});  // back to the default TTL
        CHECK(self.at("explicit_ttl") == false);
        CHECK(self.at("tokens") == 1604);
        CHECK(self.at("parent").is_null());
        c.result("cache.delete", {{"entry", "c"}});

        // a over b: a's head is b's, and a's own suffix is orphaned (no references, its drop clock started).
        const json over = c.result("cache.put", {{"entry", "a"}, {"from", "b"}});
        const json b = c.get("b");
        for (const char* k : {"tokens", "blocks", "points"}) {
            CAPTURE(k);
            CHECK(over.at(k) == b.at(k));
        }
        CHECK(over.at("parent") == "b");
        const pc::Chain chain(c.store().ns(), c.ha);
        const auto own = c.store().object(pc::ObjectKind::block, chain.at(1536));
        REQUIRE(own);
        CHECK(own->refs == 0);
        CHECK(std::isfinite(own->unreferenced_since));
        const auto shared = c.store().object(pc::ObjectKind::block, chain.at(1024));
        REQUIRE(shared);
        CHECK(shared->refs == 2);
    }

    TEST_CASE("Unknown: get, delete, put ttl_s of an unknown Entry and put from an unknown source") {
        Shared c;
        const auto check = [&](const std::string& type, const json& fields, const std::string& message) {
            CAPTURE(type);
            const json f = c.run(type, fields);
            CHECK(f.at("finish_reason") == "error");
            CHECK(f.at("error").at("code") == "unknown_entry");
            CHECK(f.at("error").at("message") == message);
            CHECK(!f.contains("result"));
            CHECK(f.at("prompt_tokens") == 0);
            CHECK(f.at("seed") == 0);
        };
        check("cache.get", {{"entry", "x"}}, "entry: no Cache Entry");
        check("cache.delete", {{"entry", "x"}}, "entry: no Cache Entry");
        check("cache.put", {{"entry", "x"}, {"ttl_s", 10}}, "entry: no Cache Entry");
        check("cache.put", {{"entry", "x"}, {"from", "y"}}, "from: no Cache Entry");
        check("cache.put", {{"entry", "a"}, {"from", "y"}, {"ttl_s", 10}}, "from: no Cache Entry");
        check("cache.check_render", {{"entry", "x"}, {"tokens", Ids{5, 6}}}, "entry: no Cache Entry");
        CHECK(of(c.h.err().lines(), "error").empty());
        CHECK(c.get("a").at("tokens") == 1604);  // untouched
    }

    TEST_CASE("Concurrency: commands during a prefill are answered at once; a deleted running Entry comes back") {
        Cache c({"fake.step_ms=200"});
        c.generate(prompt_ids(1600), "a", 1);  // one 200 ms step
        const Ids pn = concat(prompt_ids(1100), prompt_ids(700, 3));
        // FakeRecord::steps counts from engine start and is raised before the step's sleep: steps > s0 is inside g's
        // prefill step, s0 + 2 its decode step, the last before its end(), save and commit.
        const std::uint64_t s0 = c.h.fake().record().steps;
        c.h.send(c.generate_line("g", pn, "a", 2));
        REQUIRE(poll([&] { return c.h.fake().record().steps > s0; }));
        CHECK(of(c.h.out().lines(), "token", "g").empty());
        const std::vector<std::pair<std::string, json>> commands{
            {"cache.stats", json::object()},
            {"cache.get", {{"entry", "a"}}},
            {"cache.put", {{"entry", "c"}, {"from", "a"}}},
            {"cache.put", {{"entry", "c"}, {"ttl_s", 30}}},
            {"cache.delete", {{"entry", "c"}}},
            {"cache.delete", {{"entry", "a"}}}};
        for (const auto& [type, fields] : commands) {
            CAPTURE(type);
            const std::size_t n = c.h.out().count();
            const std::string id = c.id();
            const auto sent = std::chrono::steady_clock::now();
            c.h.send(command(type, id, fields));
            REQUIRE(c.h.out().wait_count(n + 1));
            const double ms = std::chrono::duration<double, std::milli>(c.h.out().arrival(n) - sent).count();
            const json f = c.wait_final(id);
            CHECK(f.at("finish_reason") == "done");
            MESSAGE(type << " answered in " << ms << " ms, load " << load1());
            CHECK(ms <= 50);
            CHECK(of(c.h.out().lines(), "final", "g").empty());
        }
        CHECK(c.h.fake().record().steps == s0 + 1);  // all answered within the prefill step
        // From g's last step to its final, the reader keeps answering while the Step Thread runs end(): commit() and
        // then its publish() of g's Resident (a TSan run covers resident() against them). The loop scans every line
        // from before the poll exactly once (one position across passes), so g's final cannot fall between two scans.
        std::size_t scanned = c.h.out().count();
        REQUIRE(poll([&] { return c.h.fake().record().steps >= s0 + 2; }));
        int answered = 0;
        std::vector<std::string> sent;
        std::optional<std::size_t> g_final;  // its line index
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        for (; !g_final && std::chrono::steady_clock::now() < deadline; ++answered) {
            const std::size_t n = c.h.out().count();
            const std::string id = c.id();
            sent.push_back(id);
            c.h.send(answered % 2 == 0 ? command("cache.get", id, {{"entry", "a"}}) : command("cache.stats", id));
            REQUIRE(c.h.out().wait_count(n + 1));
            const std::vector<std::string> raw = c.h.out().raw();
            for (std::size_t i = scanned; i < raw.size(); ++i) {
                const json l = json::parse(raw[i]);
                if (l.at("type") == "final" && l.at("id") == "g") {
                    g_final = i;
                }
            }
            scanned = raw.size();
        }
        REQUIRE_MESSAGE(g_final, "g's final not seen within 5 s");
        REQUIRE(c.h.out().wait_for([&](const Lines& l) {
            return std::all_of(
                sent.begin(), sent.end(), [&](const std::string& id) { return !of(l, "final", id).empty(); });
        }));
        const Lines all = c.h.out().lines();
        // The reader answered the loop's first command while g still ran its last step or end().
        const auto first_final = std::find_if(all.begin(), all.end(), [&](const json& l) {
            return l.at("type") == "final" && l.at("id") == sent.front();
        });
        CHECK(static_cast<std::size_t>(first_final - all.begin()) < *g_final);
        for (const std::string& id : sent) {  // a get before the commit finds a deleted: unknown_entry
            const json f = of(all, "final", id).at(0);
            CAPTURE(f.dump());
            CHECK((f.at("finish_reason") == "done" || f.at("error").at("code") == "unknown_entry"));
        }
        MESSAGE(answered << " commands answered during g's last step and end");
        CHECK(answered > 1);
        const json g = c.wait_final("g");
        REQUIRE(g.contains("cache"));
        CHECK(g.at("cache").at("entry") == "a");
        const json a = c.get("a");
        CHECK(a.at("tokens") == 1802);
        CHECK(a.at("blocks") == blocks_to(3 * B));
        CHECK(a.at("resident") == json{{"session", 0}});
    }

    TEST_CASE("Scale: with 1,000 forks of one Entry, stats within 50 ms and get, put, delete within 5 ms") {
        Cache c;
        c.generate(prompt_ids(1100, 4), "a");
        std::string lines;
        for (int k = 0; k < 1000; ++k) {
            lines += command("cache.put", "f" + std::to_string(k), {{"entry", "c" + std::to_string(k)}, {"from", "a"}})
                         .dump() +
                     "\n";
        }
        const std::size_t n0 = c.h.out().count();
        c.h.send(lines);
        REQUIRE(c.h.out().wait_count(n0 + 1000, ttiom::test::engine::Seconds(20)));
        // The bounds are the normal build's; sanitizer builds (factor 3 TSan, 20 memcheck) scale them, as their
        // slowdown is uniform.
        const auto timed = [&](const std::string& type, const auto& fields_of, double bound_ms) {
            const double bound = bound_ms * TTIOM_TEST_TIMEOUT_FACTOR;
            std::vector<double> ms;
            for (int k = 0; k < 5; ++k) {
                const std::size_t n = c.h.out().count();
                const std::string id = c.id();
                const auto sent = std::chrono::steady_clock::now();
                c.h.send(command(type, id, fields_of(k)));
                REQUIRE(c.h.out().wait_count(n + 1));
                ms.push_back(std::chrono::duration<double, std::milli>(c.h.out().arrival(n) - sent).count());
                const json f = json::parse(c.h.out().raw().at(n));
                REQUIRE(f.at("id") == id);
                REQUIRE(f.at("finish_reason") == "done");
            }
            std::vector<double> sorted = ms;
            std::sort(sorted.begin(), sorted.end());
            std::ostringstream all;
            for (const double m : ms) {
                all << m << " ";
            }
            CAPTURE(type);
            MESSAGE(
                type << " ms: " << all.str() << "(median " << sorted[2] << ", bound " << bound << "), load "
                     << load1());
            CHECK(sorted[2] <= bound);
        };
        timed("cache.stats", [](int) { return json::object(); }, 50);
        timed("cache.get", [](int k) { return json{{"entry", "c" + std::to_string(k)}}; }, 5);
        timed("cache.put", [](int k) { return json{{"entry", "n" + std::to_string(k)}, {"from", "a"}}; }, 5);
        timed("cache.delete", [](int k) { return json{{"entry", "c" + std::to_string(k)}}; }, 5);
        const json stats = c.result("cache.stats");
        CHECK(stats.at("entries").size() == 1001);
        CHECK(c.get("c999").at("bytes").at("exclusive") == 0);
    }

    TEST_CASE("Off: in Reproducible Mode without prompt_cache.reproducible, the off-state answers") {
        EngineHarness h({"reproducible=true", "fake.eos_after=-1"});
        h.start();
        REQUIRE(h.err().wait_for([](const Lines& l) { return !of(l, "ready").empty(); }));
        h.send(Cache::generate_line("g", prompt_ids(1100), "a", 2));
        REQUIRE(h.out().wait_for([](const Lines& l) { return !of(l, "final", "g").empty(); }));
        h.send(command("cache.stats", "s"));
        h.send(command("cache.get", "g1", {{"entry", "a"}}));
        h.send(command("cache.put", "p1", {{"entry", "a"}, {"ttl_s", 10}}));
        h.send(command("cache.put", "p2", {{"entry", "c"}, {"from", "a"}}));
        h.send(command("cache.delete", "d1", {{"entry", "a"}}));
        h.close();
        CHECK(h.join() == 0);
        CHECK(h.engine().prompt_cache() == nullptr);
        const Lines out = h.out().lines();
        CHECK(of(out, "final", "s").at(0).at("result") == off_stats);
        for (const std::string id : {"g1", "p1", "p2", "d1"}) {
            CAPTURE(id);
            const json f = of(out, "final", id).at(0);
            CHECK(f.at("error").at("code") == "unknown_entry");
            CHECK(f.at("error").at("message") == (id == "p2" ? "from: no Cache Entry" : "entry: no Cache Entry"));
        }
    }
}
