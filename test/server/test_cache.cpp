// SPDX-License-Identifier: Apache-2.0

// 006-CACHE/SERVER-CACHE: suite cache_identity holds the unit cases (the Entry name rule, resolve_identity's
// precedence table, prepare()'s generate.cache against chat::render); suite cache_e2e runs the real run() on the fake
// engine (what the engine got, the usage fields, the access and debug lines, the rejections).

#include "server/cache_identity.hpp"

#include <doctest/doctest.h>

#include <chrono>
#include <nlohmann/json.hpp>
#include <optional>
#include <thread>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "e2e_helpers.hpp"
#include "fake_scripts.hpp"
#include "http_fixture.hpp"
#include "run_fixture.hpp"
#include "sse.hpp"
#include "server/config.hpp"
#include "server/generation.hpp"
#include "server/log.hpp"
#include "server/responses_compact.hpp"
#include "server/scheduler.hpp"
#include "server/supervisor.hpp"
#include "ttiom/chat/template.hpp"
#include "ttiom/protocol/request.hpp"

using namespace std::chrono_literals;
using nlohmann::json;
using nlohmann::ordered_json;
using ttiom::test::server::ClientResponse;
using ttiom::test::server::EOS;
using ttiom::test::server::InProcess;
using ttiom::test::server::LockedBuf;
using ttiom::test::server::parse_sse;
using ttiom::test::server::request;
using ttiom::test::server::roundtrip;
using ttiom::test::server::script;
using ttiom::test::server::wait_healthy;
namespace p = ttiom::protocol;
namespace srv = ttiom::server;
namespace gen = ttiom::server::generation;
namespace cache = ttiom::server::cache;
namespace chat = ttiom::chat;

namespace {

srv::Request http(srv::Headers headers = {}) {
    srv::Request q;
    q.headers = std::move(headers);
    return q;
}

struct Resolved {
    gen::CacheIdentity id;
    std::vector<std::string> ignored;
};
Resolved ok(const ordered_json& body, const srv::Request& q = http()) {
    Resolved r;
    auto x = cache::resolve_identity(body, q, &r.ignored);
    if (const auto* e = std::get_if<gen::ApiError>(&x)) {
        FAIL("rejected: " << e->param.value_or("") << ": " << e->message);
    }
    r.id = std::get<gen::CacheIdentity>(x);
    return r;
}
void rejected(const ordered_json& body, const srv::Request& q, const std::string& param) {
    auto x = cache::resolve_identity(body, q);
    REQUIRE(std::holds_alternative<gen::ApiError>(x));
    const auto& e = std::get<gen::ApiError>(x);
    CHECK(e.status == 400);
    CHECK(e.type == "invalid_request_error");
    CHECK(e.code == "invalid_value");
    CHECK(e.param == param);
}
using Opt = std::optional<std::string>;

srv::Config config(const std::vector<std::string>& sets) {
    srv::ConfigOptions o;
    o.server_dir = "/opt/ttiom-test/bin";
    srv::Config c(o);
    for (const auto& s : sets) {
        c.apply_set(s);
    }
    c.finish();
    return c;
}

// prepare() without an engine; chat mode and no Output Constraint, so a hand-built chat::Chat renders alike.
struct Unit {
    Unit() :
        cfg(config({"constraints.tool_calls=false", "constraints.response_format=false"})),
        os(&buf),
        log(os, srv::Level::debug),
        sup(srv::SupervisorOptions{}, log, {}),
        sched(srv::SchedulerOptions{}, sup, log),
        g(cfg, sched, log) {}
    srv::Config cfg;
    LockedBuf buf;
    std::ostream os;
    srv::Log log;
    srv::Supervisor sup;
    srv::Scheduler sched;
    gen::Generation g;

    p::Generate generate(const gen::Request& r) const {
        auto x = g.prepare(r);
        if (const auto* e = std::get_if<gen::ApiError>(&x)) {
            FAIL("prepare failed: " << e->param.value_or("") << ": " << e->message);
        }
        return std::get<gen::Prepared>(std::move(x)).generate;
    }
};

gen::Message msg(gen::Role role, std::string content) {
    gen::Message m;
    m.role = role;
    m.content = std::move(content);
    return m;
}
chat::Message chat_msg(chat::Role role, std::string text) {
    chat::Message m{role};
    m.content = {chat::Block{chat::Block::Kind::text, std::move(text)}};
    return m;
}

// The generate.cache segments of chat::render's own output.
std::vector<p::Segment> expected_segments(const chat::Rendered& r) {
    std::vector<p::Segment> out;
    for (const chat::Segment& s : r.segments) {
        p::Segment w;
        w.end = s.end;
        w.kind = std::string(chat::name(s.kind));
        if (s.message >= 0) {
            w.message = s.message;
        }
        if (!s.tool.empty()) {
            w.tool = s.tool;
        }
        out.push_back(std::move(w));
    }
    return out;
}

std::string utf8_repeat(const std::string& unit, int n) {
    std::string s;
    for (int i = 0; i < n; ++i) {
        s += unit;
    }
    return s;
}

// ---- end to end ----

const std::string model_id = "deepseek-v4.1-flash";
const std::string chat_path = "/v1/chat/completions", responses_path = "/v1/responses";
const std::string compact_path = "/v1/responses/compact";

json chat_body(const std::string& text, const json& extra = json::object()) {
    json b{
        {"model", model_id},
        {"messages", {{{"role", "user"}, {"content", text}}}},
        {"thinking", {{"type", "disabled"}}}};
    b.merge_patch(extra);
    return b;
}
json responses_body(const std::string& text, const json& extra = json::object()) {
    json b{{"model", model_id}, {"input", text}, {"reasoning", {{"effort", "none"}}}};
    b.merge_patch(extra);
    return b;
}
ClientResponse post(std::uint16_t port, const std::string& path, const json& body, const std::string& headers = "") {
    return roundtrip(port, request("POST", path, body.dump(), headers));
}

// The parts and generate.cache (segments, history_end) chat::render gives one user message in chat mode, on the wire.
json expected_wire(const std::string& text) {
    chat::Chat c;
    c.mode = chat::Mode::chat;
    c.messages = {chat_msg(chat::Role::user, text)};
    const chat::Rendered r = chat::render(c);
    p::Generate g;
    g.prompt = r.prompt;
    p::GenerateCache gc;
    gc.history_end = r.history_end;
    gc.segments = expected_segments(r);
    g.cache = gc;
    return json::parse(p::serialize(p::Request{g}));
}

// The usage of a response: Chat Completions' body or last usage chunk, Responses' body or response.completed.
json chat_usage(const ClientResponse& r, bool stream) {
    CAPTURE(r.raw);
    REQUIRE(r.status == 200);
    if (!stream) {
        return json::parse(r.body).at("usage");
    }
    json usage;
    for (const std::string& d : parse_sse(r.body).data()) {
        if (d != "[DONE]") {
            const json j = json::parse(d);
            if (j.contains("usage") && !j["usage"].is_null()) {
                usage = j["usage"];
            }
        }
    }
    return usage;
}
json responses_usage(const ClientResponse& r, bool stream) {
    CAPTURE(r.raw);
    REQUIRE(r.status == 200);
    if (!stream) {
        return json::parse(r.body).at("usage");
    }
    for (const auto& item : parse_sse(r.body, true).items) {
        if (item.event == "response.completed") {
            return json::parse(item.text).at("response").at("usage");
        }
    }
    FAIL("no response.completed");
    return {};
}

}  // namespace

TEST_SUITE("cache_identity") {
    TEST_CASE("valid_entry_name: 1-128 bytes of letters, digits and _ . : -") {
        CHECK(cache::valid_entry_name("a"));
        CHECK(cache::valid_entry_name("sid:ses_Ab-9.x_"));
        CHECK(cache::valid_entry_name(std::string(128, 'x')));
        CHECK(!cache::valid_entry_name(""));
        CHECK(!cache::valid_entry_name(std::string(129, 'x')));
        CHECK(!cache::valid_entry_name("a/b"));
        CHECK(!cache::valid_entry_name("a b"));
        CHECK(!cache::valid_entry_name("\xc3\xa9"));
    }

    TEST_CASE("resolve_identity: the precedence table") {
        const ordered_json none = ordered_json::object();
        SUBCASE("nothing: the anonymous Entry") {
            const auto r = ok(none);
            CHECK(r.id.entry == Opt());
            CHECK(r.id.group == Opt());
            CHECK(r.id.parent == Opt());
            CHECK(!r.id.ttl_s);
            CHECK(r.ignored.empty());
        }
        SUBCASE("rank 1: a body entry beats X-Ttiom-Cache-Entry and the session headers") {
            const auto r =
                ok({{"ttiom:cache", {{"entry", "body"}}}},
                   http({{"X-Ttiom-Cache-Entry", "hdr"}, {"x-opencode-session-id", "A"}}));
            CHECK(r.id.entry == "body");
        }
        SUBCASE("rank 1: the header, case-insensitive, beats the session headers") {
            CHECK(ok(none, http({{"x-ttiom-cache-entry", "hdr"}, {"X-Session-Id", "B"}})).id.entry == "hdr");
        }
        SUBCASE("rank 1: ttiom:cache null or entry null is none; other members are left to CACHE-API") {
            CHECK(ok({{"ttiom:cache", nullptr}}, http({{"X-Ttiom-Cache-Entry", "h"}})).id.entry == "h");
            CHECK(ok({{"ttiom:cache", {{"entry", nullptr}, {"ttl", 5}}}}).id.entry == Opt());
        }
        SUBCASE("rank 2: x-opencode-session-id before X-Session-Id before session-id") {
            CHECK(ok(none, http({{"X-Session-Id", "B"}, {"x-opencode-session-id", "A"}})).id.entry == "sid:A");
            CHECK(ok(none, http({{"session-id", "C"}, {"x-session-id", "B"}})).id.entry == "sid:B");
            CHECK(ok(none, http({{"Session-Id", "C"}})).id.entry == "sid:C");
        }
        SUBCASE("rank 2: a value failing the rule is ignored and no later header is tried") {
            const auto r = ok(none, http({{"x-opencode-session-id", "a/b"}, {"X-Session-Id", "B"}}));
            CHECK(r.id.entry == Opt());
            CHECK(r.ignored == std::vector<std::string>{"x-opencode-session-id"});
            // "sid:" + 125 bytes is 129: over the rule.
            const auto l = ok(none, http({{"X-Session-Id", std::string(125, 'x')}}));
            CHECK(l.id.entry == Opt());
            CHECK(l.ignored == std::vector<std::string>{"X-Session-Id"});
            CHECK(ok(none, http({{"X-Session-Id", std::string(124, 'x')}})).id.entry == "sid:" + std::string(124, 'x'));
            CHECK(ok(none, http({{"session-id", ""}})).ignored == std::vector<std::string>{"session-id"});
        }
        SUBCASE("parent: x-opencode-parent-session-id, else x-parent-session-id; lineage only") {
            const auto r = ok(none, http({{"x-parent-session-id", "Q"}, {"x-opencode-parent-session-id", "P"}}));
            CHECK(r.id.parent == "sid:P");
            CHECK(r.id.entry == Opt());
            CHECK(ok(none, http({{"X-Parent-Session-Id", "Q"}})).id.parent == "sid:Q");
            const auto bad = ok(none, http({{"x-opencode-parent-session-id", "a b"}, {"x-parent-session-id", "Q"}}));
            CHECK(bad.id.parent == Opt());
            CHECK(bad.ignored == std::vector<std::string>{"x-opencode-parent-session-id"});
        }
        SUBCASE("rank 3: prompt_cache_key is the group whatever ranks 1-2 gave") {
            const auto r =
                ok({{"prompt_cache_key", "k"}, {"ttiom:cache", {{"entry", "e"}}}}, http({{"X-Session-Id", "B"}}));
            CHECK(r.id.group == "k");
            CHECK(r.id.entry == "e");
            CHECK(ok({{"prompt_cache_key", "k"}}, http({{"X-Session-Id", "B"}})).id.group == "k");
            CHECK(ok({{"prompt_cache_key", std::string(256, 'k')}}).id.group == std::string(256, 'k'));
        }
        SUBCASE("rank 3: promptCacheKey only when prompt_cache_key is absent or null") {
            CHECK(ok({{"promptCacheKey", "c"}}).id.group == "c");
            CHECK(ok({{"prompt_cache_key", nullptr}, {"promptCacheKey", "c"}}).id.group == "c");
            CHECK(ok({{"prompt_cache_key", "s"}, {"promptCacheKey", "c"}}).id.group == "s");
        }
        SUBCASE("rank 3: an empty or 257-byte key is ignored, and decides rank 3") {
            const auto l = ok({{"prompt_cache_key", std::string(257, 'k')}, {"promptCacheKey", "c"}});
            CHECK(l.id.group == Opt());
            CHECK(l.ignored == std::vector<std::string>{"prompt_cache_key"});
            const auto e = ok({{"promptCacheKey", ""}});
            CHECK(e.id.group == Opt());
            CHECK(e.ignored == std::vector<std::string>{"promptCacheKey"});
        }
        SUBCASE("prompt_cache_retention: 24h is 86400 s; in_memory, others and absence none") {
            CHECK(ok({{"prompt_cache_retention", "24h"}}).id.ttl_s == 86400);
            CHECK(!ok({{"prompt_cache_retention", "in_memory"}}).id.ttl_s);
            CHECK(!ok({{"prompt_cache_retention", "1h"}}).id.ttl_s);
            CHECK(!ok({{"prompt_cache_retention", 24}}).id.ttl_s);
        }
        SUBCASE("the captured opencode 2.3.2 request (research/opencode-request-capture.md, setCacheKey true)") {
            // Its headers as the server received them (authorization left out) and its body's keys, trimmed.
            const std::string s = "ses_dded7a0adffeC7cbIPdXzezXb9";
            const srv::Request q = http(
                {{"Content-Type", "application/json"},
                 {"User-Agent", "opencode/latest/2.3.2/cli"},
                 {"b3", "5083e6ab88bae37c09f07f37bc640e39-8d94a223aad8503d-1-2dac6ea3a45beedd"},
                 {"traceparent", "00-5083e6ab88bae37c09f07f37bc640e39-8d94a223aad8503d-01"},
                 {"x-opencode-client", "cli"},
                 {"x-opencode-project", "a609d3dc5d4fd2352be96175790dba567eee0509"},
                 {"x-opencode-session", s},
                 {"x-opencode-session-id", s},
                 {"x-session-affinity", s},
                 {"x-session-id", s},
                 {"Connection", "keep-alive"},
                 {"Accept", "*/*"},
                 {"Host", "127.0.0.1:44919"},
                 {"Accept-Encoding", "gzip, deflate, br, zstd"}});
            const ordered_json body = {
                {"model", "deepseek-v4.1-flash"},
                {"messages", {{{"role", "system"}, {"content", "…"}}, {{"role", "user"}, {"content", "say hi"}}}},
                {"stream", true},
                {"stream_options", {{"include_usage", true}}},
                {"max_completion_tokens", 32768},
                {"prompt_cache_key", s}};
            const auto r = ok(body, q);
            CHECK(r.id.entry == "sid:" + s);
            CHECK(r.id.group == s);
            CHECK(r.id.parent == Opt());
            CHECK(!r.id.ttl_s);
            CHECK(r.ignored.empty());
        }
        SUBCASE("the two-argument call") {
            auto x = cache::resolve_identity({{"prompt_cache_key", ""}}, http());
            CHECK(std::holds_alternative<gen::CacheIdentity>(x));
        }
    }

    TEST_CASE("resolve_identity: rejections") {
        const ordered_json none = ordered_json::object();
        rejected({{"ttiom:cache", {{"entry", std::string(129, 'x')}}}}, http(), "ttiom:cache.entry");
        rejected({{"ttiom:cache", {{"entry", "a/b"}}}}, http(), "ttiom:cache.entry");
        rejected({{"ttiom:cache", {{"entry", ""}}}}, http(), "ttiom:cache.entry");
        rejected({{"ttiom:cache", {{"entry", 7}}}}, http(), "ttiom:cache.entry");
        rejected({{"ttiom:cache", "e"}}, http(), "ttiom:cache");
        rejected({{"ttiom:cache", ordered_json::array()}}, http(), "ttiom:cache");
        rejected(none, http({{"X-Ttiom-Cache-Entry", "a/b"}}), "X-Ttiom-Cache-Entry");
        rejected(none, http({{"X-Ttiom-Cache-Entry", std::string(129, 'x')}}), "X-Ttiom-Cache-Entry");
        rejected({{"prompt_cache_key", 5}}, http(), "prompt_cache_key");
        rejected({{"promptCacheKey", ordered_json::object()}}, http(), "promptCacheKey");
    }

    TEST_CASE("prepare: generate.cache for a chat with tools") {
        const Unit u;
        gen::Request r;
        r.thinking = false;
        r.messages = {
            msg(gen::Role::system, "Be brief."),
            msg(gen::Role::user, "Weather?"),
            msg(gen::Role::assistant, ""),
            msg(gen::Role::tool, "sunny"),
            msg(gen::Role::user, "Thanks")};
        r.messages[2].tool_calls = {{"call_1", "get_weather", R"({"city":"Paris"})"}};
        r.messages[3].tool_call_id = "call_1";
        const std::string long_name(300, 'w');
        const std::string wide_name = utf8_repeat("\xc3\xa9", 200);  // 200 code points, 400 bytes: kept
        for (const std::string& name : {std::string("get_weather"), long_name, wide_name}) {
            gen::Tool t;
            t.name = name;
            t.description = "d";
            t.parameters = ordered_json::parse(R"({"type": "object", "properties": {"city": {"type": "string"}}})");
            r.tools.push_back(std::move(t));
        }
        r.cache = {"sid:A", "grp", "sid:P", 86400};

        chat::Chat c;
        c.mode = chat::Mode::chat;
        c.messages = {
            chat_msg(chat::Role::system, "Be brief."),
            chat_msg(chat::Role::user, "Weather?"),
            chat_msg(chat::Role::assistant, ""),
            chat_msg(chat::Role::tool, "sunny"),
            chat_msg(chat::Role::user, "Thanks")};
        c.messages[2].reasoning = "";
        c.messages[2].tool_calls = {chat::ToolCall{"call_1", "get_weather", "", R"({"city":"Paris"})"}};
        c.messages[3].tool_call_id = "call_1";
        for (const auto& t : r.tools) {
            c.tools.push_back(
                {{"type", "function"},
                 {"function", {{"name", t.name}, {"description", t.description}, {"parameters", t.parameters}}}});
        }
        const chat::Rendered want = chat::render(c);

        const p::Generate g = u.generate(r);
        REQUIRE(g.prompt == want.prompt);  // the hand-built chat is the one prepare rendered
        REQUIRE(g.cache);
        const p::GenerateCache& gc = *g.cache;  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
        CHECK(gc.entry == "sid:A");
        CHECK(gc.group == "grp");
        CHECK(gc.parent == "sid:P");
        CHECK(gc.ttl_s == std::optional<p::Ttl>(p::Ttl{86400}));
        CHECK(gc.history_end == want.history_end);
        CHECK(gc.marks.empty());
        std::vector<p::Segment> segs = expected_segments(want);
        bool long_seen = false, wide_seen = false, header_seen = false, result_seen = false;
        for (p::Segment& s : segs) {
            if (s.tool == long_name) {
                s.tool.reset();  // over 256 code points: left out
                long_seen = true;
            }
            wide_seen = wide_seen || s.tool == wide_name;
            header_seen = header_seen || (s.kind == "header" && !s.message);
            result_seen = result_seen || (s.kind == "tool_result" && s.message == 3 && s.tool == "get_weather");
        }
        CHECK(long_seen);
        CHECK(wide_seen);
        CHECK(header_seen);
        CHECK(result_seen);
        CHECK(gc.segments == segs);
    }

    TEST_CASE("prepare: generate.cache for a Responses-shaped Request with instructions first") {
        const Unit u;
        gen::Request r;
        r.thinking = false;
        r.messages = {msg(gen::Role::system, "You are terse."), msg(gen::Role::user, "Hi")};

        chat::Chat c;
        c.mode = chat::Mode::chat;
        c.messages = {chat_msg(chat::Role::system, "You are terse."), chat_msg(chat::Role::user, "Hi")};
        const chat::Rendered want = chat::render(c);

        const p::Generate g = u.generate(r);
        REQUIRE(g.prompt == want.prompt);
        REQUIRE(g.cache);
        const p::GenerateCache& gc = *g.cache;  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
        CHECK(gc.entry == Opt());
        CHECK(gc.group == Opt());
        CHECK(gc.parent == Opt());
        CHECK(!gc.ttl_s);
        CHECK(gc.history_end == want.history_end);
        CHECK(gc.segments == expected_segments(want));
        REQUIRE(gc.segments.size() >= 3);
        CHECK(gc.segments[1].kind == "system");
        CHECK(gc.segments[1].message == 0);
        CHECK(gc.segments.back().kind == "generation_prompt");
        CHECK(!gc.segments.back().message);
        CHECK(!gc.segments.back().tool);
    }
}

TEST_SUITE("cache_e2e") {
    TEST_CASE(
        "generate.cache from session headers and prompt_cache_key: Chat Completions and Responses, streaming and not") {
        InProcess s({}, {script({{"rules", {{{"tokens", {"Hi", EOS}}}}}})});
        wait_healthy(s.port());
        const json want = expected_wire("hi");
        const std::string headers =
            "x-opencode-session-id: A\r\nX-Session-Id: B\r\nx-opencode-parent-session-id: P\r\n";
        const json extra = {{"prompt_cache_key", "grp"}, {"prompt_cache_retention", "24h"}};
        int n = 0;
        for (const bool chat : {true, false}) {
            for (const bool stream : {false, true}) {
                CAPTURE(chat);
                CAPTURE(stream);
                json body = chat ? chat_body("hi", extra) : responses_body("hi", extra);
                body["stream"] = stream;
                const ClientResponse r = post(s.port(), chat ? chat_path : responses_path, body, headers);
                CAPTURE(r.raw);
                CHECK(r.status == 200);
                const auto sent = s.sent("generate");
                REQUIRE(sent.size() == static_cast<std::size_t>(++n));
                const json& g = sent.back();
                CHECK(g["parts"] == want["parts"]);
                const json& c = g["cache"];
                CHECK(c["entry"] == "sid:A");
                CHECK(c["group"] == "grp");
                CHECK(c["parent"] == "sid:P");
                CHECK(c["ttl_s"] == 86400);
                CHECK(c["history_end"] == want["cache"]["history_end"]);
                CHECK(c["segments"] == want["cache"]["segments"]);
                CHECK(!c.contains("marks"));
            }
        }
        // Without identities: only the segment map and the end of history.
        const ClientResponse r = post(s.port(), chat_path, chat_body("hi"));
        CHECK(r.status == 200);
        CHECK(s.sent("generate").back()["cache"] == want["cache"]);
        CHECK(!s.sent("count").empty());
        for (const json& count : s.sent("count")) {
            CHECK(!count.contains("cache"));
        }
    }

    TEST_CASE("usage and the access line: a scripted cache of 900 at 1000 prompt tokens, and none") {
        const json cache = {{"matched_tokens", 900}, {"cached_tokens", 900}, {"tier", "host"}, {"restore_ms", 12.5}};
        InProcess s(
            {},
            {script(
                {{"rules",
                  {{{"when", {{"contains", "hit"}}},
                    {"prompt_tokens", 1000},
                    {"cache", cache},
                    {"tokens", {"Hi", EOS}}},
                   {{"prompt_tokens", 1000}, {"tokens", {"Hi", EOS}}}}}})});
        wait_healthy(s.port());
        const json include_usage = {{"stream_options", {{"include_usage", true}}}};
        std::size_t n = 0;
        for (const bool hit : {true, false}) {
            const std::int64_t c = hit ? 900 : 0;
            const std::string text = hit ? "hit" : "cold";
            for (const bool stream : {false, true}) {
                CAPTURE(hit);
                CAPTURE(stream);
                json cb = chat_body(text, stream ? include_usage : json::object());
                cb["stream"] = stream;
                const json cu = chat_usage(post(s.port(), chat_path, cb), stream);
                CHECK(cu["prompt_tokens"] == 1000);
                CHECK(cu["prompt_tokens_details"]["cached_tokens"] == c);
                CHECK(cu["prompt_cache_hit_tokens"] == c);
                CHECK(cu["prompt_cache_miss_tokens"] == 1000 - c);

                json rb = responses_body(text);
                rb["stream"] = stream;
                const json ru = responses_usage(post(s.port(), responses_path, rb), stream);
                CHECK(ru["input_tokens"] == 1000);
                CHECK(ru["input_tokens_details"]["cached_tokens"] == c);

                n += 2;
                std::vector<json> access;  // the API Requests' (wait_healthy's GET /health has its own lines)
                const auto deadline = ttiom::test::server::Clock::now() + ttiom::test::server::slack(5s);
                for (;;) {
                    access.clear();
                    for (json& a : s.logs("access")) {
                        if (a["path"] != "/health") {
                            access.push_back(std::move(a));
                        }
                    }
                    if (access.size() >= n || ttiom::test::server::Clock::now() > deadline) {
                        break;
                    }
                    std::this_thread::sleep_for(2ms);
                }
                REQUIRE(access.size() == n);
                for (std::size_t i = n - 2; i < n; ++i) {
                    const json& a = access.at(i);
                    CAPTURE(a);
                    CHECK(a["status"] == 200);
                    CHECK(a["cached_tokens"] == c);
                    if (hit) {
                        CHECK(a["cache_tier"] == "host");
                        CHECK(a["restore_ms"] == 12.5);
                    } else {
                        CHECK(!a.contains("cache_tier"));
                        CHECK(!a.contains("restore_ms"));
                    }
                }
            }
        }
    }

    TEST_CASE("compact: the segment map, no Entry even with session headers") {
        InProcess s({}, {script({{"rules", {{{"tokens", {{{"special", "</think>"}}, "Summary.", EOS}}}}}})});
        wait_healthy(s.port());
        const ClientResponse r = post(
            s.port(),
            compact_path,
            {{"model", model_id}, {"input", "hello"}, {"prompt_cache_key", "grp"}},
            "x-opencode-session-id: A\r\nX-Ttiom-Cache-Entry: e\r\n");
        CAPTURE(r.raw);
        CHECK(r.status == 200);
        const auto sent = s.sent("generate");
        REQUIRE(sent.size() == 1);
        const json& c = sent[0]["cache"];
        CHECK(!c.contains("entry"));
        CHECK(!c.contains("group"));
        CHECK(!c.contains("parent"));
        // The compact Request: its input, then the summarization prompt, in the default thinking mode.
        chat::Chat chat;
        chat.messages = {
            chat_msg(chat::Role::user, "hello"),
            chat_msg(chat::Role::user, std::string(ttiom::server::responses::summarization_prompt))};
        const chat::Rendered want = chat::render(chat);
        p::Generate g;
        g.prompt = want.prompt;
        g.cache = p::GenerateCache{.history_end = want.history_end, .segments = expected_segments(want)};
        const json wire = json::parse(p::serialize(p::Request{g}));
        CHECK(sent[0]["parts"] == wire["parts"]);
        CHECK(c == wire["cache"]);
        REQUIRE(c["segments"].is_array());
        REQUIRE(!c["segments"].empty());
        std::int64_t last = 0;
        for (const json& seg : c["segments"]) {
            CHECK(seg["end"].get<std::int64_t>() > last);
            last = seg["end"];
        }
        CHECK(last == static_cast<std::int64_t>(sent[0]["parts"].size()));
        CHECK(c["history_end"].get<std::int64_t>() <= last);
    }

    TEST_CASE("rejections: 400 invalid_value with its param, nothing sent to the engine") {
        InProcess s({}, {script({{"rules", {{{"tokens", {"Hi", EOS}}}}}})});
        wait_healthy(s.port());
        struct Case {
            std::string path;
            json extra;
            std::string headers, param;
        };
        const std::vector<Case> cases{
            {chat_path, {{"ttiom:cache", {{"entry", std::string(129, 'x')}}}}, "", "ttiom:cache.entry"},
            {chat_path, {{"ttiom:cache", {{"entry", "a/b"}}}}, "", "ttiom:cache.entry"},
            {chat_path, {{"ttiom:cache", 1}}, "", "ttiom:cache"},
            {chat_path, json::object(), "X-Ttiom-Cache-Entry: a/b\r\n", "X-Ttiom-Cache-Entry"},
            {chat_path, {{"prompt_cache_key", 5}}, "", "prompt_cache_key"},
            {chat_path, {{"promptCacheKey", true}}, "", "promptCacheKey"},
            {responses_path, {{"ttiom:cache", {{"entry", "a/b"}}}}, "", "ttiom:cache.entry"},
            {responses_path,
             json::object(),
             "x-ttiom-cache-entry: " + std::string(129, 'x') + "\r\n",
             "X-Ttiom-Cache-Entry"},
            {responses_path, {{"prompt_cache_key", 5}}, "", "prompt_cache_key"},
            {responses_path, {{"promptCacheKey", 5}}, "", "promptCacheKey"}};
        for (const Case& c : cases) {
            CAPTURE(c.path);
            CAPTURE(c.extra);
            CAPTURE(c.headers);
            const json body = c.path == chat_path ? chat_body("hi", c.extra) : responses_body("hi", c.extra);
            ttiom::test::server::check_error(
                post(s.port(), c.path, body, c.headers), 400, "invalid_request_error", "invalid_value", c.param);
        }
        // The request's own parse errors come first.
        json bad = chat_body("hi", {{"ttiom:cache", 1}});
        bad["messages"] = 5;
        ttiom::test::server::check_error(
            post(s.port(), chat_path, bad), 400, "invalid_request_error", "invalid_value", "messages");
        CHECK(s.sent("generate").empty());
        CHECK(s.sent("count").empty());
    }

    TEST_CASE("ignored values: a debug cache_identity_ignored line with id and source, and the Request served") {
        InProcess s({}, {script({{"rules", {{{"tokens", {"Hi", EOS}}}}}})}, true, srv::Level::debug);
        wait_healthy(s.port());
        CHECK(post(s.port(), chat_path, chat_body("hi", {{"prompt_cache_key", std::string(257, 'k')}})).status == 200);
        CHECK(post(s.port(), responses_path, responses_body("hi"), "x-opencode-session-id: a b\r\n").status == 200);
        const auto lines = s.logs("cache_identity_ignored");
        REQUIRE(lines.size() == 2);
        CHECK(lines[0]["source"] == "prompt_cache_key");
        CHECK(lines[0]["id"].get<std::string>().starts_with("chatcmpl-"));
        CHECK(lines[1]["source"] == "x-opencode-session-id");
        CHECK(lines[1]["id"].get<std::string>().starts_with("resp_"));
        const auto sent = s.sent("generate");
        REQUIRE(sent.size() == 2);
        CHECK(!sent[0]["cache"].contains("group"));
        CHECK(!sent[1]["cache"].contains("entry"));
    }
}
