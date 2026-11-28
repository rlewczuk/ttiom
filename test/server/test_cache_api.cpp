// SPDX-License-Identifier: Apache-2.0

// 006-CACHE/CACHE-API, suite cache_api: ttiom:cache's ttl and marks (parse_ttl, prepare()'s mark mapping, what the
// fake engine got), their 400s, the response's ttiom:cache object, the dry run's cached_tokens and the
// /v1/ttiom/cache endpoints, all on the scripted fake engine.

#include "server/cache_api.hpp"

#include <doctest/doctest.h>
#include <signal.h>

#include <chrono>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <thread>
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
#include "server/scheduler.hpp"
#include "server/supervisor.hpp"
#include "temp_dir.hpp"
#include "ttiom/protocol/request.hpp"

using namespace std::chrono_literals;
using nlohmann::json;
using nlohmann::ordered_json;
using ttiom::test::server::check_error;
using ttiom::test::server::ClientResponse;
using ttiom::test::server::Clock;
using ttiom::test::server::EOS;
using ttiom::test::server::InProcess;
using ttiom::test::server::LockedBuf;
using ttiom::test::server::parse_sse;
using ttiom::test::server::request;
using ttiom::test::server::roundtrip;
using ttiom::test::server::script;
using ttiom::test::server::slack;
using ttiom::test::server::wait_healthy;
namespace p = ttiom::protocol;
namespace srv = ttiom::server;
namespace gen = ttiom::server::generation;
namespace cache = ttiom::server::cache;

namespace {

const std::string model_id = "deepseek-v4.1-flash";
const std::string chat_path = "/v1/chat/completions", responses_path = "/v1/responses";
const std::string tokens_path = "/v1/responses/input_tokens", cache_path = "/v1/ttiom/cache";

// prepare() without an engine, in chat mode with no Output Constraint.
struct Unit {
    Unit() : os(&buf), log(os, srv::Level::info), sup({}, log, {}), sched({}, sup, log), g(cfg, sched, log) {}
    static srv::Config config() {
        srv::ConfigOptions o;
        o.server_dir = "/opt/ttiom-test/bin";
        srv::Config c(o);
        c.apply_set("constraints.tool_calls=false");
        c.finish();
        return c;
    }
    srv::Config cfg = config();
    LockedBuf buf;
    std::ostream os;
    srv::Log log;
    srv::Supervisor sup;
    srv::Scheduler sched;
    gen::Generation g;

    p::GenerateCache cache_of(const gen::Request& r) const {
        auto x = g.prepare(r);
        REQUIRE(std::holds_alternative<gen::Prepared>(x));
        const auto& c = std::get<gen::Prepared>(x).generate.cache;
        REQUIRE(c);
        return *c;  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
    }
};

gen::Message msg(gen::Role role, std::string content) {
    gen::Message m;
    m.role = role;
    m.content = std::move(content);
    return m;
}

// The end of message k: its last segment's (the segment map is chat::render's own, test_cache.cpp).
std::int64_t message_end(const std::vector<p::Segment>& segments, std::int64_t k) {
    std::int64_t end = -1;
    for (const p::Segment& s : segments) {
        if (s.message == k) {
            end = s.end;
        }
    }
    REQUIRE(end > 0);
    return end;
}
std::int64_t message_end(const json& cache, std::int64_t k) {
    std::int64_t end = -1;
    for (const json& s : cache.at("segments")) {
        if (s.value("message", std::int64_t{-1}) == k) {
            end = s["end"];
        }
    }
    REQUIRE(end > 0);
    return end;
}

json chat_messages(const json& messages, const json& extra = json::object()) {
    json b{{"model", model_id}, {"messages", messages}, {"thinking", {{"type", "disabled"}}}};
    b.update(extra);  // not merge_patch: it would drop a null ttl
    return b;
}
json chat_body(const std::string& text, const json& extra = json::object()) {
    return chat_messages(json::array({{{"role", "user"}, {"content", text}}}), extra);
}
json responses_body(const json& input, const json& extra = json::object()) {
    json b{{"model", model_id}, {"input", input}, {"reasoning", {{"effort", "none"}}}};
    b.update(extra);
    return b;
}
ClientResponse send(
    std::uint16_t port,
    const std::string& method,
    const std::string& path,
    const std::string& body = "",
    const std::string& headers = "") {
    return roundtrip(port, request(method, path, body, headers));
}
ClientResponse post(std::uint16_t port, const std::string& path, const json& body, const std::string& headers = "") {
    return send(port, "POST", path, body.dump(), headers);
}
json ok_json(const ClientResponse& r) {
    CAPTURE(r.raw);
    REQUIRE(r.status == 200);
    return json::parse(r.body);
}

// A command rule answering done with `result`.
json answer(const std::string& type, const json& result, const json& when = nullptr) {
    json rule{{"type", type}, {"final", {{"finish_reason", "done"}, {"error", nullptr}, {"result", result}}}};
    if (!when.is_null()) {
        rule["when"] = when;
    }
    return rule;
}

}  // namespace

TEST_SUITE("cache_api") {
    TEST_CASE("parse_ttl: <n><s|m|h|d> up to 365d, null no expiry") {
        const auto ttl = [](const ordered_json& v) {
            auto x = cache::parse_ttl(v, "ttl");
            return std::holds_alternative<p::Ttl>(x) ? std::optional<p::Ttl>(std::get<p::Ttl>(x)) : std::nullopt;
        };
        CHECK(ttl("12h") == std::optional<p::Ttl>(43200));
        CHECK(ttl("1s") == std::optional<p::Ttl>(1));
        CHECK(ttl("90m") == std::optional<p::Ttl>(5400));
        CHECK(ttl("365d") == std::optional<p::Ttl>(31536000));
        CHECK(ttl("31536000s") == std::optional<p::Ttl>(31536000));
        CHECK(ttl(nullptr) == std::optional<p::Ttl>(p::Ttl{}));  // engaged, no expiry
        for (const ordered_json& bad :
             {ordered_json("0h"),
              ordered_json("12"),
              ordered_json("1.5h"),
              ordered_json("366d"),
              ordered_json("31536001s"),
              ordered_json("h"),
              ordered_json(""),
              ordered_json("-1h"),
              ordered_json("1H"),
              ordered_json("99999999999999999999999d"),
              ordered_json(12),
              ordered_json::array()}) {
            CAPTURE(bad);
            auto x = cache::parse_ttl(bad, "ttiom:cache.ttl");
            REQUIRE(std::holds_alternative<gen::ApiError>(x));
            CHECK(std::get<gen::ApiError>(x).code == "invalid_value");
            CHECK(std::get<gen::ApiError>(x).param == "ttiom:cache.ttl");
        }
    }

    TEST_CASE("prepare: marks at their messages' ends, sorted and deduplicated; the Anchor; places that are none") {
        const Unit u;
        gen::Request r;
        r.thinking = false;
        r.messages = {
            msg(gen::Role::system, "S"),
            msg(gen::Role::user, "U1"),
            msg(gen::Role::assistant, "A"),
            msg(gen::Role::user, "U2")};
        r.cache.marks = {3, 1, -1, 0, 1};
        r.cache.ttl_s = p::Ttl{};
        const p::GenerateCache c = u.cache_of(r);
        // -1 is the Anchor, the end of the system prompt: message 0's end.
        CHECK(
            c.marks == std::vector<std::int64_t>{
                           message_end(c.segments, 0), message_end(c.segments, 1), message_end(c.segments, 3)});
        CHECK(c.ttl_s == std::optional<p::Ttl>(p::Ttl{}));
        CHECK(json::parse(p::serialize(p::Request{p::Generate{.prompt = p::Text{"x"}, .cache = c}}))["cache"]["ttl_s"]
                  .is_null());

        // No Anchor (no system prompt or tools): -1 is left out.
        r.messages = {msg(gen::Role::user, "U")};
        r.cache.marks = {-1};
        CHECK(u.cache_of(r).marks.empty());
        // An empty message still renders its part: the mark is at its own end.
        r.messages = {msg(gen::Role::user, "U"), msg(gen::Role::system, ""), msg(gen::Role::user, "V")};
        r.cache.marks = {1};
        const p::GenerateCache e = u.cache_of(r);
        CHECK(e.marks == std::vector<std::int64_t>{message_end(e.segments, 1)});
    }

    TEST_CASE("the request field: ttl_s and marks as the engine got them, Chat Completions and Responses") {
        InProcess s({}, {script({{"rules", {{{"tokens", {"Hi", EOS}}}}}})});
        wait_healthy(s.port());
        const auto last = [&] {
            const auto sent = s.sent("generate");
            REQUIRE(!sent.empty());
            return sent.back()["cache"];
        };
        for (const bool chat : {true, false}) {
            CAPTURE(chat);
            const auto go = [&](const json& extra) {
                const json body = chat ? chat_body("hi", extra) : responses_body("hi", extra);
                ok_json(post(s.port(), chat ? chat_path : responses_path, body));
                return last();
            };
            CHECK(go({{"ttiom:cache", {{"ttl", "12h"}}}})["ttl_s"] == 43200);
            const json none = go({{"ttiom:cache", {{"ttl", nullptr}}}});
            REQUIRE(none.contains("ttl_s"));
            CHECK(none["ttl_s"].is_null());
            CHECK(!go({{"ttiom:cache", {{"entry", "e"}}}}).contains("ttl_s"));
            CHECK(go({{"ttiom:cache", {{"ttl", "12h"}}}, {"prompt_cache_retention", "24h"}})["ttl_s"] == 43200);
            CHECK(go({{"ttiom:cache", {{"marks", {0}}}}})["marks"] == json::array({message_end(last(), 0)}));
        }

        // Chat Completions: message indexes.
        const json messages = {
            {{"role", "system"}, {"content", "S"}},
            {{"role", "user"}, {"content", "U1"}},
            {{"role", "assistant"}, {"content", "A"}},
            {{"role", "user"}, {"content", "U2"}}};
        ok_json(post(s.port(), chat_path, chat_messages(messages, {{"ttiom:cache", {{"marks", {3, 1}}}}})));
        CHECK(last()["marks"] == json::array({message_end(last(), 1), message_end(last(), 3)}));

        // Responses: instructions are message 0; the reasoning, assistant text and call fold into message 2; the
        // ignored item and the empty reasoning take message 3, the call output before them.
        const json input = {
            {{"role", "user"}, {"content", "U1"}},
            {{"type", "reasoning"}, {"content", {{{"type", "reasoning_text"}, {"text", "think"}}}}},
            {{"type", "message"}, {"role", "assistant"}, {"content", "A"}},
            {{"type", "function_call"}, {"call_id", "c1"}, {"name", "f"}, {"arguments", "{}"}},
            {{"type", "function_call_output"}, {"call_id", "c1"}, {"output", "out"}},
            {{"type", "web_search_call"}, {"id", "ws_1"}},
            {{"type", "reasoning"}, {"content", json::array()}},
            {{"role", "user"}, {"content", "U2"}}};
        const json tools = {{{"type", "function"}, {"name", "f"}, {"parameters", {{"type", "object"}}}}};
        ok_json(post(
            s.port(),
            responses_path,
            responses_body(
                input, {{"instructions", "S"}, {"tools", tools}, {"ttiom:cache", {{"marks", {7, 1, 5, 6, 2}}}}})));
        const json c = last();
        CHECK(c["marks"] == json::array({message_end(c, 2), message_end(c, 3), message_end(c, 4)}));
    }

    TEST_CASE("validation: 400 invalid_value with its param, nothing sent to the engine") {
        InProcess s({}, {script({{"rules", {{{"tokens", {"Hi", EOS}}}}}})});
        wait_healthy(s.port());
        std::vector<json> seventeen;
        for (int i = 0; i < 17; ++i) {
            seventeen.emplace_back(i);
        }
        struct Case {
            json cache;
            std::string param;
        };
        const std::vector<Case> cases{
            {{{"ttl", "0h"}}, "ttiom:cache.ttl"},
            {{{"ttl", "12"}}, "ttiom:cache.ttl"},
            {{{"ttl", "1.5h"}}, "ttiom:cache.ttl"},
            {{{"ttl", "366d"}}, "ttiom:cache.ttl"},
            {{{"ttl", 12}}, "ttiom:cache.ttl"},
            {{{"marks", {-1}}}, "ttiom:cache.marks[0]"},
            {{{"marks", {0, 1}}}, "ttiom:cache.marks[1]"},  // one item: 1 is n
            {{{"marks", {0, 0}}}, "ttiom:cache.marks[1]"},
            {{{"marks", {"0"}}}, "ttiom:cache.marks[0]"},
            {{{"marks", {0.5}}}, "ttiom:cache.marks[0]"},
            {{{"marks", seventeen}}, "ttiom:cache.marks"},
            {{{"marks", 0}}, "ttiom:cache.marks"},
            {5, "ttiom:cache"}};
        for (const std::string& path : {chat_path, responses_path, tokens_path}) {
            for (const Case& c : cases) {
                CAPTURE(path);
                CAPTURE(c.cache);
                const json extra = {{"ttiom:cache", c.cache}};
                const json body = path == chat_path ? chat_body("hi", extra) : responses_body("hi", extra);
                check_error(post(s.port(), path, body), 400, "invalid_request_error", "invalid_value", c.param);
            }
        }
        CHECK(s.sent("generate").empty());
        CHECK(s.sent("count").empty());
    }

    TEST_CASE("the response object: the four forms, the entry fallback, absent without the field or header") {
        const json final_cache = {
            {"entry", "e"}, {"dropped_tokens", 7}, {"stored_tokens", 40}, {"expires_at", 1800000000}};
        const json progress_cache = {{"matched_tokens", 4}, {"cached_tokens", 4}, {"tier", "host"}, {"restore_ms", 1}};
        InProcess s(
            {},
            {script(
                {{"rules",
                  {{{"when", {{"contains", "hit"}}},
                    {"cache", progress_cache},
                    {"tokens", {"Hi", "there", EOS}},
                    {"final", {{"cache", final_cache}}}},
                   {{"when", {{"contains", "late"}}},
                    {"tokens", {"Hi", "there", EOS}},
                    {"final", {{"finish_reason", "error"}, {"error", {{"code", "bad_request"}, {"message", "x"}}}}}},
                   {{"when", {{"contains", "fail"}}}, {"error", {{"code", "bad_request"}, {"message", "x"}}}},
                   {{"tokens", {"Hi", "there", EOS}},
                    {"final", {{"cache", {{"dropped_tokens", 0}, {"stored_tokens", 0}}}}}}}}})});
        wait_healthy(s.port());
        const json hit = {{"entry", "e"}, {"tier", "host"}, {"dropped_tokens", 7}, {"expires_at", 1800000000}};
        const json field = {{"ttiom:cache", {{"entry", "e"}}}};

        // Chat Completions: the body, and the finish_reason chunk with and without include_usage.
        CHECK(ok_json(post(s.port(), chat_path, chat_body("hit", field)))["ttiom:cache"] == hit);
        for (const bool usage : {false, true}) {
            CAPTURE(usage);
            json body = chat_body("hit", field);
            body["stream"] = true;
            if (usage) {
                body["stream_options"] = {{"include_usage", true}};
            }
            const ClientResponse r = post(s.port(), chat_path, body);
            REQUIRE(r.status == 200);
            int seen = 0;
            for (const std::string& d : parse_sse(r.body).data()) {
                if (d == "[DONE]") {
                    continue;
                }
                const json j = json::parse(d);
                const bool finish = !j["choices"].empty() && !j["choices"][0]["finish_reason"].is_null();
                CHECK(j.contains("ttiom:cache") == finish);
                if (finish) {
                    CHECK(j["ttiom:cache"] == hit);
                    ++seen;
                }
            }
            CHECK(seen == 1);
        }

        // Responses: the body, response.completed and response.incomplete, never the earlier events.
        CHECK(ok_json(post(s.port(), responses_path, responses_body("hit", field)))["ttiom:cache"] == hit);
        for (const bool cut : {false, true}) {
            CAPTURE(cut);
            json body = responses_body("hit", field);
            body["stream"] = true;
            if (cut) {
                body["max_output_tokens"] = 1;
            }
            const ClientResponse r = post(s.port(), responses_path, body);
            REQUIRE(r.status == 200);
            int seen = 0;
            for (const auto& item : parse_sse(r.body, true).items) {
                if (!item.event.starts_with("response.")) {
                    continue;
                }
                const json j = json::parse(item.text);
                if (!j.contains("response")) {
                    continue;
                }
                const bool last = item.event == (cut ? "response.incomplete" : "response.completed");
                CHECK(j["response"].contains("ttiom:cache") == last);
                if (last) {
                    CHECK(j["response"]["ttiom:cache"] == hit);
                    ++seen;
                }
            }
            CHECK(seen == 1);
        }

        // The header alone; no entry in final.cache: the bound one; no restore: tier null; no expiry: null.
        const json bound = {{"entry", "h"}, {"tier", nullptr}, {"dropped_tokens", 0}, {"expires_at", nullptr}};
        CHECK(
            ok_json(post(s.port(), chat_path, chat_body("cold"), "X-Ttiom-Cache-Entry: h\r\n"))["ttiom:cache"] ==
            bound);
        CHECK(
            ok_json(
                post(s.port(), responses_path, responses_body("cold"), "X-Ttiom-Cache-Entry: h\r\n"))["ttiom:cache"] ==
            bound);
        // Without either it is absent, also with session headers; on an error it is absent.
        CHECK(!ok_json(post(s.port(), chat_path, chat_body("hit"), "X-Session-Id: a\r\n")).contains("ttiom:cache"));
        CHECK(!ok_json(post(s.port(), responses_path, responses_body("hit"))).contains("ttiom:cache"));
        for (const std::string& path : {chat_path, responses_path}) {
            const ClientResponse r =
                post(s.port(), path, path == chat_path ? chat_body("fail", field) : responses_body("fail", field));
            CHECK(r.status == 500);
            CHECK(r.body.find("ttiom:cache") == std::string::npos);
            // Streamed, the error after the output began: Chat's in-stream error, Responses' response.failed.
            json streamed = path == chat_path ? chat_body("late", field) : responses_body("late", field);
            streamed["stream"] = true;
            const ClientResponse t = post(s.port(), path, streamed);
            CAPTURE(t.raw);
            CHECK(t.status == 200);
            CHECK(t.body.find(path == chat_path ? "\"error\"" : "response.failed") != std::string::npos);
            CHECK(t.body.find("ttiom:cache") == std::string::npos);
        }
    }

    TEST_CASE("the dry run: input_tokens_details.cached_tokens is the count's") {
        InProcess s({}, {script({{"rules", {{{"type", "count"}, {"final", {{"cached_tokens", 3}}}}}}})});
        wait_healthy(s.port());
        const json r = ok_json(
            post(s.port(), tokens_path, responses_body("hello", {{"ttiom:cache", {{"entry", "e"}, {"marks", {0}}}}})));
        CHECK(r["object"] == "response.input_tokens");
        CHECK(r["input_tokens"].get<std::int64_t>() > 0);
        CHECK(r["input_tokens_details"] == json{{"cached_tokens", 3}});
        CHECK(s.sent("count").size() == 1);
    }

    TEST_CASE("endpoints: each command and its relayed body") {
        const json stats = {{"enabled", true}, {"ns", "n"}, {"entries", json::array()}};
        const json got = {{"entry", "a:b"}, {"tokens", 12}, {"expires_at", nullptr}, {"marks", {4}}};
        const json put = {{"entry", "f"}, {"parent", nullptr}, {"tokens", 12}};
        const json deleted = {{"entry", "a:b"}, {"freed_bytes", 512}};
        InProcess s(
            {},
            {script(
                {{"rules",
                  {answer("cache.stats", stats),
                   answer("cache.get", got),
                   answer("cache.put", put),
                   answer("cache.delete", deleted)}}})});
        wait_healthy(s.port());

        json want = {{"object", "ttiom.cache"}};
        want.update(stats);
        CHECK(ok_json(send(s.port(), "GET", cache_path)) == want);
        CHECK(s.sent("cache.stats").size() == 1);

        want = {{"object", "ttiom.cache.entry"}, {"id", "a:b"}};
        want.update(got);
        const ClientResponse g = send(s.port(), "GET", cache_path + "/a%3Ab");
        CHECK(ok_json(g) == want);
        CHECK(ordered_json::parse(g.body).begin().key() == "object");
        CHECK(s.sent("cache.get").back()["entry"] == "a:b");
        CHECK(send(s.port(), "GET", cache_path + "/~" + std::string(28, 'a') + "0123").status == 200);
        CHECK(s.sent("cache.get").back()["entry"] == "~" + std::string(28, 'a') + "0123");

        want = {{"object", "ttiom.cache.entry"}, {"id", "f"}};
        want.update(put);
        CHECK(ok_json(send(s.port(), "PUT", cache_path + "/f", json{{"from", "p"}, {"ttl", "2h"}}.dump())) == want);
        json line = s.sent("cache.put").back();
        CHECK(line["entry"] == "f");
        CHECK(line["from"] == "p");
        CHECK(line["ttl_s"] == 7200);
        ok_json(send(s.port(), "PUT", cache_path + "/f", json{{"ttl", nullptr}, {"from", nullptr}, {"x", 1}}.dump()));
        line = s.sent("cache.put").back();
        CHECK(!line.contains("from"));
        REQUIRE(line.contains("ttl_s"));
        CHECK(line["ttl_s"].is_null());
        ok_json(send(s.port(), "PUT", cache_path + "/f", json{{"from", "~" + std::string(32, 'f')}}.dump()));
        line = s.sent("cache.put").back();
        CHECK(line["from"] == "~" + std::string(32, 'f'));
        CHECK(!line.contains("ttl_s"));

        want = {{"object", "ttiom.cache.entry.deleted"}, {"id", "a:b"}, {"deleted", true}};
        want.update(deleted);
        CHECK(ok_json(send(s.port(), "DELETE", cache_path + "/a%3Ab")) == want);
        CHECK(s.sent("cache.delete").back()["entry"] == "a:b");
    }

    TEST_CASE("endpoints: the error rows") {
        const std::string hex = std::string(32, 'a');
        SUBCASE("names, bodies, unknown Entries and the cache off") {
            InProcess s(
                {},
                {script(
                    {{"rules",
                      {answer("cache.stats", {{"enabled", true}}, {{"index", 3}}),
                       answer("cache.stats", {{"enabled", true}}, {{"index", 4}}),
                       {{"type", "cache.delete"},
                        {"when", {{"index", 1}}},
                        {"error", {{"code", "bad_request"}, {"message", "scripted"}}}},
                       {{"type", "cache.delete"},
                        {"when", {{"index", 2}}},
                        {"final",
                         {{"finish_reason", "error"}, {"error", {{"code", "gpu_melted"}, {"message", "x"}}}}}}}}})});
            wait_healthy(s.port());
            const auto bad = [&](const std::string& method,
                                 const std::string& target,
                                 const std::string& body,
                                 const std::string& param) {
                CAPTURE(method);
                CAPTURE(target);
                CAPTURE(body);
                check_error(send(s.port(), method, target, body), 400, "invalid_request_error", "invalid_value", param);
            };
            for (const char* m : {"GET", "DELETE", "PUT"}) {
                bad(m, cache_path + "/a%2Fb", "{}", "entry");
                bad(m, cache_path + "/" + std::string(129, 'x'), "{}", "entry");
                bad(m, cache_path + "/~" + std::string(32, 'A'), "{}", "entry");
            }
            bad("PUT", cache_path + "/~" + hex, R"({"ttl": "1h"})", "entry");
            bad("PUT", cache_path + "/e", R"({"ttl": "0h"})", "ttl");
            bad("PUT", cache_path + "/e", R"({"ttl": 60})", "ttl");
            bad("PUT", cache_path + "/e", R"({"from": 5})", "from");
            bad("PUT", cache_path + "/e", R"({"from": "a b"})", "from");
            const ClientResponse array = send(s.port(), "PUT", cache_path + "/e", "[]");
            CHECK(array.status == 400);
            CHECK(json::parse(array.body)["error"]["code"] == "invalid_value");
            check_error(
                send(s.port(), "PUT", cache_path + "/e", R"({"from": null, "y": 1})"),
                400,
                "invalid_request_error",
                "missing_required_parameter",
                std::nullopt);
            CHECK(s.sent("cache.put").empty());
            CHECK(s.sent("cache.get").empty());
            CHECK(s.sent("cache.delete").empty());

            // The fake's cache-off answers: GET and DELETE 404; PUT 400 cache_disabled after one cache.stats.
            check_error(
                send(s.port(), "GET", cache_path + "/e"),
                404,
                "invalid_request_error",
                "cache_entry_not_found",
                "entry");
            check_error(
                send(s.port(), "GET", cache_path + "/~" + hex),
                404,
                "invalid_request_error",
                "cache_entry_not_found",
                "entry");
            check_error(
                send(s.port(), "DELETE", cache_path + "/e"),
                404,
                "invalid_request_error",
                "cache_entry_not_found",
                "entry");
            check_error(
                send(s.port(), "PUT", cache_path + "/e", R"({"from": "p"})"),
                400,
                "invalid_request_error",
                "cache_disabled",
                std::nullopt);
            check_error(
                send(s.port(), "PUT", cache_path + "/e", R"({"ttl": "1h"})"),
                400,
                "invalid_request_error",
                "cache_disabled",
                std::nullopt);
            CHECK(s.sent("cache.stats").size() == 2);
            // GET /v1/ttiom/cache with the cache off: 200 with what cache.stats says.
            CHECK(ok_json(send(s.port(), "GET", cache_path))["enabled"] == false);
            // With the cache on (stats 3 and 4): PUT's unknown Entry, by from or by entry.
            check_error(
                send(s.port(), "PUT", cache_path + "/e", R"({"from": "p"})"),
                404,
                "invalid_request_error",
                "cache_entry_not_found",
                "from");
            check_error(
                send(s.port(), "PUT", cache_path + "/e", R"({"ttl": "1h"})"),
                404,
                "invalid_request_error",
                "cache_entry_not_found",
                "entry");
            // Other engine codes, bad_request and an unknown one (§ Errors' table): 500 internal_error.
            for (int i = 0; i < 2; ++i) {
                check_error(
                    send(s.port(), "DELETE", cache_path + "/e"), 500, "server_error", "internal_error", std::nullopt);
            }
        }
        SUBCASE("prompt_cache.api false: 404 not_found, while the field and the dry run work") {
            InProcess s({"prompt_cache.api=false"}, {script({{"rules", {{{"tokens", {"Hi", EOS}}}}}})});
            wait_healthy(s.port());
            for (const auto& [m, path] : std::vector<std::pair<std::string, std::string>>{
                     {"GET", cache_path},
                     {"GET", cache_path + "/e"},
                     {"PUT", cache_path + "/e"},
                     {"DELETE", cache_path + "/e"}}) {
                CAPTURE(m);
                check_error(
                    send(s.port(), m, path, R"({"ttl": "1h"})"),
                    404,
                    "invalid_request_error",
                    "not_found",
                    std::nullopt);
            }
            CHECK(s.sent("cache.stats").empty());
            const json field = {{"ttiom:cache", {{"ttl", "1h"}}}};
            CHECK(ok_json(post(s.port(), chat_path, chat_body("hi", field))).contains("ttiom:cache"));
            CHECK(s.sent("generate").back()["cache"]["ttl_s"] == 3600);
            CHECK(ok_json(post(s.port(), tokens_path, responses_body("hi", field))).contains("input_tokens_details"));
        }
        SUBCASE("auth.keys: 401 without a key") {
            InProcess s({R"(auth.keys=["sk-1"])"}, {});
            wait_healthy(s.port());
            const ClientResponse r = send(s.port(), "GET", cache_path);
            CHECK(r.status == 401);
            CHECK(send(s.port(), "GET", cache_path, "", "Authorization: Bearer sk-1\r\n").status == 200);
            CHECK(s.sent("cache.stats").size() == 1);
        }
    }

    TEST_CASE("endpoints: parked before ready, sent once more after an engine end, a disconnect while waiting") {
        SUBCASE("parked before ready") {
            InProcess s({}, {script({{"startup", {{"ready_ms", 1000}}}})});
            CHECK(send(s.port(), "GET", "/health").status != 200);  // not ready yet
            CHECK(ok_json(send(s.port(), "GET", cache_path))["object"] == "ttiom.cache");
            CHECK(s.sent("cache.stats").size() == 1);
        }
        SUBCASE("parked at shutdown: 503 engine_restarting") {
            InProcess s({"server.shutdown_grace_s=0"}, {script({{"startup", {{"ready_ms", nullptr}}}})});
            std::thread stop([&] {
                std::this_thread::sleep_for(200ms);  // the command parked
                s.signals().raise(SIGTERM);
            });
            check_error(
                send(s.port(), "GET", cache_path + "/e"), 503, "server_error", "engine_restarting", std::nullopt, true);
            stop.join();
            CHECK(s.sent("cache.get").empty());
        }
        SUBCASE("cut by an engine end: sent again once and answered") {
            ttiom::test::TempDir dir;
            const json slow = {{"rules", {{{"type", "cache.stats"}, {"delay_ms", 3000}}}}};
            InProcess s({}, {script({{"boots", {slow, json::object()}}}), "fake.boot_file=" + dir.path("boots")});
            wait_healthy(s.port());
            std::thread killer([&] {
                s.wait_sent("cache.stats");
                std::this_thread::sleep_for(20ms);  // the line read before the kill
                ::kill(s.engine_pid(), SIGKILL);
            });
            const ClientResponse r = roundtrip(s.port(), request("GET", cache_path, ""), 10s);
            killer.join();
            CHECK(ok_json(r)["object"] == "ttiom.cache");
            const auto sent = s.sent("cache.stats");
            REQUIRE(sent.size() == 2);
            CHECK(sent[0]["id"] != sent[1]["id"]);
        }
        SUBCASE("a disconnect while waiting: the handler ends with nothing written") {
            InProcess s({}, {script({{"rules", {{{"type", "cache.get"}, {"delay_ms", 3000}}}}})});
            wait_healthy(s.port());
            ttiom::test::server::send_and_close(s.port(), request("GET", cache_path + "/e", ""), 300ms);
            const auto closed = Clock::now();
            const auto access = [&] {
                std::vector<json> out;
                for (json& a : s.logs("access")) {
                    if (a["path"] == cache_path + "/e") {
                        out.push_back(std::move(a));
                    }
                }
                return out;
            };
            while (access().empty()) {
                REQUIRE_MESSAGE(Clock::now() - closed < slack(1s), "no access line:\n" << s.log_text());
                std::this_thread::sleep_for(5ms);
            }
            const json a = access().at(0);
            CAPTURE(a);
            CHECK(a["status"] == 499);  // Response::abort() before any response
            CHECK(a.value("aborted", false));
            CHECK(s.logs("error").empty());  // no handler_failed (nor any other error line)
            CHECK(s.sent("cache.get").size() == 1);
        }
    }
}
