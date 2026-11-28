// SPDX-License-Identifier: Apache-2.0

// The server's cache_break and cache lines (006-CACHE/BREAK-LOG/BREAK-RECORD): CacheRecord fed hand-built engine
// events, its Log on a stringstream; then the real run() on the scripted fake engine, whose rule field cache_break
// feeds facts the fake model cannot produce (the log.cache and log.traffic matrix, ordering against the final, a
// cancelled Request, a generated-span tool-call break).

#include <doctest/doctest.h>

#include <chrono>
#include <memory>
#include <thread>
#include <nlohmann/json.hpp>
#include <optional>
#include <sstream>
#include <string>
#include <variant>
#include <vector>

#include "e2e_helpers.hpp"
#include "fake_scripts.hpp"
#include "run_fixture.hpp"
#include "server_render.hpp"
#include "server/cache_log.hpp"
#include "server/log.hpp"
#include "ttiom/chat/template.hpp"
#include "ttiom/protocol/event.hpp"

namespace {

namespace p = ttiom::protocol;
namespace srv = ttiom::server;
namespace chat = ttiom::chat;
using namespace std::chrono_literals;
using nlohmann::json;
using ttiom::test::server::EOS;
using ttiom::test::server::InProcess;
using ttiom::test::server::request;
using ttiom::test::server::roundtrip;
using ttiom::test::server::script;
using ttiom::test::server::server_render;
using ttiom::test::server::wait_healthy;

std::vector<json> lines_of(const std::ostringstream& os, const std::string& type) {
    std::vector<json> r;
    std::istringstream in(os.str());
    for (std::string line; std::getline(in, line);) {
        json j = json::parse(line);
        if (j["type"] == type) {
            j.erase("t");
            r.push_back(std::move(j));
        }
    }
    return r;
}

// A break on a tool_result of message 3, the engine's facts as the wire gives them, without type, t and id.
json break_fields() {
    return {
        {"kind", "break"},
        {"entry", "chat-1"},
        {"reference", "chat-1"},
        {"offset", 120},
        {"matched_tokens", 120},
        {"cached_tokens", 100},
        {"dropped_tokens", 80},
        {"point", {{"position", 100}, {"kind", "segment"}}},
        {"before", "<ctx>"},
        {"old",
         {{"tokens", 200},
          {"segment",
           {{"index", 5}, {"start", 110}, {"end", 190}, {"message", 3}, {"kind", "tool_result"}, {"tool", "read"}}},
          {"segments", json::array()},
          {"token_offset", 10},
          {"char_offset", 9},
          {"after", "old tail"}}},
        {"new",
         {{"tokens", 150},
          {"segment",
           {{"index", 5}, {"start", 110}, {"end", 130}, {"message", 3}, {"kind", "tool_result"}, {"tool", "read"}}},
          {"segments", json::array()},
          {"token_offset", 10},
          {"char_offset", 9},
          {"after", "new tail"}}},
        {"dumps", {{"old", "/d/x.old.txt"}, {"new", "/d/x.new.txt"}, {"diff", "/d/x.diff.txt"}}}};
}

p::CacheBreakEvent tool_result_break(const std::string& id = "b-1") {
    json line = break_fields();
    line["type"] = "cache_break";
    line["t"] = 1.5;
    line["id"] = id;
    auto parsed = p::parse_event(line.dump(), p::Mode::strict, p::Stream::err);
    REQUIRE(std::holds_alternative<p::Event>(parsed));
    return std::get<p::CacheBreakEvent>(std::get<p::Event>(parsed));
}

p::ProgressEvent admission(const std::string& id = "b-1") {
    return {
        .id = id,
        .prompt_tokens = 150,
        .prefilled = 100,
        .session = 0,
        .cache =
            p::ProgressCache{.matched_tokens = 120, .cached_tokens = 100, .tier = p::Tier::host, .restore_ms = 2.5}};
}

p::FinalEvent final_of(const std::string& id = "b-1") {
    p::FinalEvent f;
    f.id = id;
    f.finish_reason = p::FinishReason::stop;
    f.prompt_tokens = 150;
    f.cached_tokens = 100;
    f.cache = p::FinalCache{.entry = "chat-1", .dropped_tokens = 80, .stored_tokens = 160};
    return f;
}

struct Rec {
    std::ostringstream os;
    srv::Log log{os, srv::Level::info};
    srv::CacheRecord record;
    explicit Rec(srv::LogCache mode, bool log_text = false, std::optional<std::string> entry = "chat-1") :
        record(log, mode, log_text, nullptr, std::move(entry)) {}
    void feed() {
        record.observe(tool_result_break());
        record.observe(admission());
        record.observe(final_of());
    }
};

const std::string chat_path = "/v1/chat/completions";

json chat_body(const std::string& text) {
    return {
        {"model", "deepseek-v4.1-flash"},
        {"messages", {{{"role", "user"}, {"content", text}}}},
        {"thinking", {{"type", "disabled"}}}};
}

json hit_cache() { return {{"matched_tokens", 120}, {"cached_tokens", 100}, {"tier", "host"}, {"restore_ms", 2.5}}; }

// One breaking Request ("brk") and one that is not, on a script whose caches the lines must carry.
struct Logs {
    std::vector<json> breaks, caches, engine;
};
Logs two_requests(const std::vector<std::string>& sets, srv::Level level = srv::Level::info) {
    const json final_cache = {{"cache", {{"entry", "chat-1"}, {"dropped_tokens", 80}, {"stored_tokens", 160}}}};
    const json rules = json::array(
        {{{"when", {{"contains", "brk"}}},
          {"prompt_tokens", 150},
          {"cache_break", break_fields()},
          {"cache", hit_cache()},
          {"tokens", json::array({"Hi", EOS})},
          {"final", final_cache}},
         {{"prompt_tokens", 150},
          {"cache", {{"matched_tokens", 64}, {"cached_tokens", 50}, {"tier", "device"}, {"restore_ms", 1.0}}},
          {"tokens", json::array({"Hi", EOS})},
          {"final", {{"cache", {{"entry", "chat-1"}, {"dropped_tokens", 0}, {"stored_tokens", 60}}}}}}});
    InProcess s(sets, {script({{"rules", rules}})}, true, level);
    wait_healthy(s.port());
    for (const std::string text : {"brk", "plain"}) {
        REQUIRE(roundtrip(s.port(), request("POST", chat_path, chat_body(text).dump())).status == 200);
    }
    return {s.logs("cache_break"), s.logs("cache"), s.logs("engine")};
}

TEST_SUITE("cache_break") {
    TEST_CASE("CacheRecord: breaks writes the cache_break line with the event's facts in wire order, no cache line") {
        Rec r(srv::LogCache::breaks);
        r.feed();
        const auto lines = lines_of(r.os, "cache_break");
        REQUIRE(lines.size() == 1);
        // nullptr render: the classifier cannot see the new side's segment, so the cause is unknown.
        const json expected = json::parse(R"({
            "type": "cache_break", "id": "b-1", "entry": "chat-1", "kind": "break", "cause": "unknown",
            "reference": "chat-1", "prompt_tokens": 150, "reference_tokens": 200, "matched_tokens": 120,
            "dropped_tokens": 80, "cached_tokens": 100, "point": {"position": 100, "kind": "segment"},
            "old": {"message": 3, "kind": "tool_result", "tool": "read", "token_offset": 10, "char_offset": 9},
            "new": {"message": 3, "kind": "tool_result", "tool": "read", "token_offset": 10, "char_offset": 9},
            "files": {"old": "/d/x.old.txt", "new": "/d/x.new.txt", "diff": "/d/x.diff.txt"}})");
        CHECK(lines[0] == expected);
        std::vector<std::string> keys;
        const auto first = nlohmann::ordered_json::parse(r.os.str().substr(0, r.os.str().find('\n')));
        for (const auto& [k, v] : first.items()) {
            keys.push_back(k);
        }
        CHECK(
            keys == std::vector<std::string>{
                        "t",
                        "type",
                        "id",
                        "entry",
                        "kind",
                        "cause",
                        "reference",
                        "prompt_tokens",
                        "reference_tokens",
                        "matched_tokens",
                        "dropped_tokens",
                        "cached_tokens",
                        "point",
                        "old",
                        "new",
                        "files"});
        CHECK(lines_of(r.os, "cache").empty());
    }

    TEST_CASE("CacheRecord: the excerpts only with log_text") {
        Rec r(srv::LogCache::breaks, true);
        r.feed();
        const auto lines = lines_of(r.os, "cache_break");
        REQUIRE(lines.size() == 1);
        CHECK(lines[0]["context"] == "<ctx>");
        CHECK(lines[0]["old_text"] == "old tail");
        CHECK(lines[0]["new_text"] == "new tail");
    }

    TEST_CASE("CacheRecord: optional facts absent on the event are absent on the line") {
        Rec r(srv::LogCache::breaks);
        p::CacheBreakEvent e = tool_result_break();
        e.entry.reset();
        e.point.reset();
        e.dumps.reset();
        e.old_side.segment.reset();
        e.generated_span = p::Span{110, 200};
        r.record.observe(e);
        const auto lines = lines_of(r.os, "cache_break");
        REQUIRE(lines.size() == 1);
        CHECK_FALSE(lines[0].contains("entry"));
        CHECK_FALSE(lines[0].contains("point"));
        CHECK_FALSE(lines[0].contains("files"));
        CHECK_FALSE(lines[0].contains("detail"));
        CHECK(lines[0]["old"] == json{{"token_offset", 10}, {"char_offset", 9}});
        CHECK(lines[0]["generated_span"] == json{{"start", 110}, {"end", 200}});
    }

    TEST_CASE("CacheRecord: all writes one cache line at the final, with break and recomputed tokens") {
        Rec r(srv::LogCache::all);
        r.feed();
        CHECK(lines_of(r.os, "cache_break").size() == 1);
        const auto lines = lines_of(r.os, "cache");
        REQUIRE(lines.size() == 1);
        const json expected = json::parse(R"({
            "type": "cache", "id": "b-1", "entry": "chat-1", "prompt_tokens": 150, "matched_tokens": 120,
            "cached_tokens": 100, "recomputed_tokens": 20, "dropped_tokens": 80, "stored_tokens": 160,
            "tier": "host", "restore_ms": 2.5, "break": "break"})");
        CHECK(lines[0] == expected);
    }

    TEST_CASE("CacheRecord: a cache line without a break or the cache fields, entry from the Request") {
        Rec r(srv::LogCache::all, false, "mine");
        p::ProgressEvent pr = admission();
        pr.cache.reset();
        p::FinalEvent f = final_of();
        f.cache.reset();
        r.record.observe(pr);
        r.record.observe(f);
        const auto lines = lines_of(r.os, "cache");
        REQUIRE(lines.size() == 1);
        const json expected = json::parse(R"({
            "type": "cache", "id": "b-1", "entry": "mine", "prompt_tokens": 150, "matched_tokens": 0,
            "cached_tokens": 0, "recomputed_tokens": 0, "dropped_tokens": 0, "stored_tokens": 0})");
        CHECK(lines[0] == expected);
    }

    TEST_CASE("CacheRecord: no cache line for a final without admission") {
        Rec r(srv::LogCache::all);
        r.record.observe(final_of());
        CHECK(lines_of(r.os, "cache").empty());
    }

    TEST_CASE("CacheRecord: a requeued generate's new id starts over") {
        Rec r(srv::LogCache::all);
        r.record.observe(tool_result_break("b-1"));
        r.record.observe(srv::EngineEnded{false});
        r.record.observe(admission("b-2"));
        r.record.observe(final_of("b-2"));
        const auto lines = lines_of(r.os, "cache");
        REQUIRE(lines.size() == 1);
        CHECK(lines[0]["id"] == "b-2");
        CHECK_FALSE(lines[0].contains("break"));
    }

    TEST_CASE("CacheRecord: both lines are written at log.level warning") {
        std::ostringstream os;
        srv::Log log(os, srv::Level::warning);
        srv::CacheRecord record(log, srv::LogCache::all, false, nullptr, std::nullopt);
        record.observe(tool_result_break());
        record.observe(admission());
        record.observe(final_of());
        CHECK(lines_of(os, "cache_break").size() == 1);
        CHECK(lines_of(os, "cache").size() == 1);
    }

    // ---- the real run() on the scripted fake ----

    TEST_CASE("server: log.cache by log.traffic: the lines, their excerpts and the cache line's values") {
        for (const std::string mode : {"off", "breaks", "all"}) {
            for (const std::string traffic : {"off", "http", "all"}) {
                CAPTURE(mode);
                CAPTURE(traffic);
                const Logs l = two_requests({"log.cache=" + mode, "log.traffic=" + traffic});
                if (mode == "off") {
                    CHECK(l.breaks.empty());
                    CHECK(l.caches.empty());
                    continue;
                }
                REQUIRE(l.breaks.size() == 1);
                const json& b = l.breaks[0];
                CHECK(b["kind"] == "break");
                CHECK(b["reference"] == "chat-1");
                CHECK(b["matched_tokens"] == 120);
                CHECK(b["prompt_tokens"] == 150);
                CHECK(b["files"]["diff"] == "/d/x.diff.txt");
                const bool text = traffic != "off";
                CHECK(b.contains("context") == text);
                CHECK(b.contains("old_text") == text);
                CHECK(b.contains("new_text") == text);
                if (text) {
                    CHECK(b["new_text"] == "new tail");
                }
                if (mode == "breaks") {
                    CHECK(l.caches.empty());
                    continue;
                }
                REQUIRE(l.caches.size() == 2);
                CHECK(l.caches[0]["id"] == b["id"]);
                CHECK(l.caches[0]["break"] == "break");
                CHECK(l.caches[0]["prompt_tokens"] == 150);
                CHECK(l.caches[0]["matched_tokens"] == 120);
                CHECK(l.caches[0]["cached_tokens"] == 100);
                CHECK(l.caches[0]["recomputed_tokens"] == 20);
                CHECK(l.caches[0]["dropped_tokens"] == 80);
                CHECK(l.caches[0]["stored_tokens"] == 160);
                CHECK(l.caches[0]["tier"] == "host");
                CHECK(l.caches[0]["restore_ms"] == 2.5);
                CHECK(l.caches[0]["entry"] == "chat-1");
                CHECK_FALSE(l.caches[1].contains("break"));
                CHECK(l.caches[1]["matched_tokens"] == 64);
                CHECK(l.caches[1]["cached_tokens"] == 50);
                CHECK(l.caches[1]["recomputed_tokens"] == 14);
                CHECK(l.caches[1]["stored_tokens"] == 60);
            }
        }
    }

    TEST_CASE("server: both lines at log.level warning; log.engine all writes no engine line for a cache_break") {
        const Logs w = two_requests({"log.cache=all"}, srv::Level::warning);
        CHECK(w.breaks.size() == 1);
        CHECK(w.caches.size() == 2);
        const Logs e = two_requests({"log.cache=all", "log.engine=all"});
        CHECK(e.breaks.size() == 1);
        CHECK_FALSE(e.engine.empty());  // the engine's other stderr events are logged
        for (const json& line : e.engine) {
            CHECK(line.value("event", json::object()).value("type", "") != "cache_break");
        }
    }

    TEST_CASE("server: ordering: every cache_break written back to back with its final reaches its Request first") {
        constexpr int n = 50;
        // A long line, so the stderr reader is often still inside it when the final comes on stdout.
        json brk = break_fields();
        brk["before"] = std::string(96 * 1024, 'x');
        const json rules = json::array(
            {{{"when", {{"contains", "brk"}}},
              {"cache_break", brk},
              {"cache", hit_cache()},
              {"tokens", json::array()}}});
        InProcess s({"log.cache=all", "log.level=debug"}, {script({{"rules", rules}})}, false, srv::Level::debug);
        wait_healthy(s.port());
        for (int i = 0; i < n; ++i) {
            const auto r =
                roundtrip(s.port(), request("POST", chat_path, chat_body("brk " + std::to_string(i)).dump()));
            REQUIRE(r.status == 200);
        }
        CHECK(s.logs("cache_break").size() == n);
        const auto caches = s.logs("cache");
        CHECK(caches.size() == n);
        for (const json& c : caches) {
            CHECK(c.value("break", "") == "break");
        }
        CHECK(s.logs("engine_unknown_id").empty());
    }

    TEST_CASE("server: a cancelled Request's cache_break is logged, and its cache line written at the cancel final") {
        const json rules = json::array(
            {{{"when", {{"contains", "brk"}}},
              {"cache_break", break_fields()},
              {"cache", hit_cache()},
              {"token_ms", 200},
              {"tokens", json::array({"a", "b", "c", "d", "e", "f", "g", "h", "i", "j", EOS})}}});
        InProcess s({"log.cache=all"}, {script({{"rules", rules}})});
        wait_healthy(s.port());
        json body = chat_body("brk");
        body["stream"] = true;
        {
            ttiom::test::server::TestClient c(s.port());
            REQUIRE(c.connected());
            REQUIRE(c.send(request("POST", chat_path, body.dump())));
            s.wait_log("cache_break");
            c.reset();  // the client is gone before the reply ends: the Scheduler cancels
        }
        s.wait_sent("cancel");
        s.wait_log("cache");
        const auto caches = s.logs("cache");
        REQUIRE(caches.size() == 1);
        CHECK(caches[0]["break"] == "break");
        CHECK(s.logs("cache_break").size() == 1);
    }

    TEST_CASE("server: a cache_break the engine writes after the Request was cancelled is still logged") {
        // The engine pauses 1 s after admission, then writes the cache_break; the client is gone and the Scheduler
        // has sent its cancel well before that, so the break reaches a dropped Request.
        const json rules = json::array(
            {{{"when", {{"contains", "brk"}}},
              {"cache", hit_cache()},
              {"actions",
               json::array(
                   {{{"at", "admission"}, {"sleep_ms", 1000}},
                    {{"at", "admission"}, {"cache_break", break_fields()}}})},
              {"tokens", json::array({"a", EOS})}}});
        InProcess s({"log.cache=all"}, {script({{"rules", rules}})});
        wait_healthy(s.port());
        json body = chat_body("brk");
        body["stream"] = true;
        {
            ttiom::test::server::TestClient c(s.port());
            REQUIRE(c.connected());
            REQUIRE(c.send(request("POST", chat_path, body.dump())));
            s.wait_sent("generate");
            c.reset();
        }
        s.wait_sent("cancel");
        CHECK(s.logs("cache_break").empty());  // the engine is still in its pause
        s.wait_log("cache");
        const auto breaks = s.logs("cache_break");
        REQUIRE(breaks.size() == 1);
        CHECK(breaks[0]["kind"] == "break");
        const auto caches = s.logs("cache");
        REQUIRE(caches.size() == 1);
        CHECK(caches[0]["break"] == "break");
    }

    TEST_CASE(
        "server: a generated-span break inside a tool call ([1,2] generated, [1, 2] rendered) is "
        "tool_args_reserialized") {
        const json tools = json::array(
            {{{"type", "function"},
              {"function",
               {{"name", "get_weather"},
                {"description", "Get the weather"},
                {"parameters", {{"type", "object"}, {"properties", {{"days", {{"type", "array"}}}}}}}}}}});
        json body = chat_body("Q1");
        body["tools"] = tools;
        body["messages"].push_back(
            {{"role", "assistant"},
             {"content", ""},
             {"tool_calls",
              {{{"id", "c1"},
                {"type", "function"},
                {"function", {{"name", "get_weather"}, {"arguments", R"({"days": [1,2]})"}}}}}}});
        body["messages"].push_back({{"role", "tool"}, {"tool_call_id", "c1"}, {"content", "sunny-result"}});

        // The tool_call segment of the server's own render of this Request.
        const std::shared_ptr<const chat::Rendered> render = server_render(body);
        std::optional<std::size_t> at;
        for (std::size_t i = 0; i < render->segments.size(); ++i) {
            if (render->segments[i].kind == chat::Segment::Kind::tool_call) {
                at = i;
            }
        }
        REQUIRE(at);
        const chat::Segment& seg = render->segments[*at];
        const std::string before =
            "</think>\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n<｜DSML｜ parameter "
            "name=\"days\" string=\"false\">[1,";
        const std::string tail = "2]</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
        const json brk{
            {"kind", "break"},
            {"reference", "e"},
            {"offset", 230},
            {"matched_tokens", 230},
            {"cached_tokens", 200},
            {"dropped_tokens", 20},
            {"generated_span", {{"start", 200}, {"end", 250}}},
            {"before", before},
            {"old",
             {{"tokens", 250},
              {"segment", {{"index", 9}, {"start", 200}, {"end", 250}, {"kind", "generated"}}},
              {"segments", json::array({{{"index", 9}, {"start", 200}, {"end", 250}, {"kind", "generated"}}})},
              {"token_offset", 30},
              {"char_offset", 30},
              {"after", tail}}},
            {"new",
             {{"tokens", 300},
              {"segment",
               {{"index", *at},
                {"start", 200},
                {"end", 260},
                {"message", seg.message},
                {"kind", "tool_call"},
                {"tool", seg.tool}}},
              {"segments", json::array()},
              {"token_offset", 30},
              {"char_offset", 30},
              {"after", " " + tail}}}};
        const json rules = json::array(
            {{{"when", {{"contains", "sunny-result"}}}, {"cache_break", brk}, {"tokens", json::array({"Ok", EOS})}}});
        InProcess s({}, {script({{"rules", rules}})});
        wait_healthy(s.port());
        REQUIRE(roundtrip(s.port(), request("POST", chat_path, body.dump())).status == 200);
        const auto breaks = s.logs("cache_break");
        REQUIRE(breaks.size() == 1);
        CHECK(breaks[0]["cause"] == "tool_args_reserialized");
        CHECK(breaks[0]["old"]["kind"] == "generated");
        CHECK(breaks[0]["new"]["kind"] == "tool_call");
        CHECK(breaks[0]["new"]["tool"] == "get_weather");
        CHECK(breaks[0]["generated_span"] == json{{"start", 200}, {"end", 250}});
    }
}

}  // namespace
