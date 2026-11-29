// SPDX-License-Identifier: Apache-2.0

// The server's render check after a bound turn (006-CACHE/RENDER-CHECK/CHECK-RECORD): log_render_check fed
// hand-built answers, its Log on a stringstream; then the real run() on the scripted fake engine (the sends, their
// parts and order, and the record end to end).

#include <doctest/doctest.h>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <map>
#include <thread>
#include <nlohmann/json.hpp>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "e2e_helpers.hpp"
#include "fake_scripts.hpp"
#include "run_fixture.hpp"
#include "server/cache_log.hpp"
#include "temp_dir.hpp"
#include "server/log.hpp"
#include "ttiom/chat/cache_cause.hpp"
#include "ttiom/chat/template.hpp"
#include "ttiom/protocol/event.hpp"

namespace {

namespace p = ttiom::protocol;
namespace srv = ttiom::server;
namespace chat = ttiom::chat;
using namespace std::chrono_literals;
using nlohmann::json;
using ttiom::test::server::call;
using ttiom::test::server::cat;
using ttiom::test::server::close_calls;
using ttiom::test::server::EOS;
using ttiom::test::server::InProcess;
using ttiom::test::server::open_calls;
using ttiom::test::server::request;
using ttiom::test::server::roundtrip;
using ttiom::test::server::script;
using ttiom::test::server::wait_healthy;

std::vector<json> lines_of(const std::ostringstream& os, const std::string& type) {
    std::vector<json> r;
    std::istringstream in(os.str());
    for (std::string line; std::getline(in, line);) {
        json j = json::parse(line);
        if (j["type"] == type || (j["type"] == "warning" && j.value("code", "") == type)) {
            j.erase("t");
            r.push_back(std::move(j));
        }
    }
    return r;
}

chat::Message msg(chat::Role role, std::string text) {
    return chat::Message{role, {chat::Block{chat::Block::Kind::text, std::move(text)}}};
}

// A chat-mode turn ("Hi" → "Hello") and its next-shaped render.
struct Turn {
    chat::Rendered prompt, next;
    chat::Message turn = msg(chat::Role::assistant, "Hello");
    Turn() {
        chat::Chat c;
        c.mode = chat::Mode::chat;
        c.messages = {msg(chat::Role::user, "Hi")};
        prompt = chat::render(c);
        c.messages.push_back(turn);
        c.messages.push_back(msg(chat::Role::user, ""));
        next = chat::render(c);
    }
    srv::RenderCheckFacts facts() const { return {"g-1", "e", 20, 5, next, prompt.history_end, turn}; }
};

json mismatch_answer() {
    return json::parse(R"({
        "entry": "e", "result": "mismatch", "start": 10, "offset": 3, "before": "ctx",
        "old": {"tokens": 12, "after": "old tail"},
        "new": {"tokens": 14, "after": "new tail", "part": 0, "char_offset": 0},
        "point": 9, "point_status": "saved",
        "dumps": {"old": "/d/a.old.txt", "new": "/d/a.new.txt", "diff": "/d/a.diff.txt"}
    })");
}

p::FinalEvent done(json result) {
    p::FinalEvent f;
    f.id = "g-1";
    f.finish_reason = p::FinishReason::done;
    f.result = std::move(result);
    return f;
}
p::FinalEvent error_final(p::ErrorCode code) {
    p::FinalEvent f;
    f.id = "g-1";
    f.finish_reason = p::FinishReason::error;
    f.error = p::FinalError{code, "scripted"};
    return f;
}

struct Rec {
    std::ostringstream os;
    srv::Log log;
    explicit Rec(srv::Level level = srv::Level::info) : log(os, level) {}
    void run(srv::LogCache mode, const srv::CheckAnswer& answer, bool log_text = false) {
        const Turn t;
        srv::log_render_check(log, mode, log_text, t.facts(), answer);
    }
};

// ---- run() on the scripted fake ----

const std::string chat_path = "/v1/chat/completions";

json check_rule(const json& result, const json& when = json::object()) {
    json r{
        {"type", "cache.check_render"}, {"final", {{"finish_reason", "done"}, {"error", nullptr}, {"result", result}}}};
    if (!when.empty()) {
        r["when"] = when;
    }
    return r;
}
json match_result() {
    return {{"entry", "e"}, {"result", "match"}, {"start", 0}, {"old", {{"tokens", 1}}}, {"new", {{"tokens", 1}}}};
}
// The engine's --sets: ready.prompt_cache (unless off) and rules, a match answer for every check last.
std::vector<std::string> engine(json rules, bool prompt_cache = true) {
    rules.push_back(check_rule(match_result()));
    json startup = json::object();
    if (prompt_cache) {
        startup["ready"] = {{"prompt_cache", json::object()}};
    }
    return {script({{"startup", startup}, {"rules", rules}})};
}

json weather_tool() {
    return {
        {"type", "function"},
        {"function",
         {{"name", "get_weather"},
          {"description", "Get the weather"},
          {"parameters", {{"type", "object"}, {"properties", {{"city", {{"type", "string"}}}}}}}}}};
}
json body_of(const std::string& text, bool thinking = false) {
    return {
        {"model", "deepseek-v4.1-flash"},
        {"messages", {{{"role", "user"}, {"content", text}}}},
        {"thinking", {{"type", thinking ? "enabled" : "disabled"}}}};
}
// bind: "entry" (ttiom:cache.entry chat-1), "sid" (X-Session-Id s-1) or "" (anonymous).
std::string post(json body, const std::string& bind = "entry") {
    std::string extra;
    if (bind == "entry") {
        body["ttiom:cache"] = {{"entry", "chat-1"}};
    } else if (bind == "sid") {
        extra = "X-Session-Id: s-1\r\n";
    }
    return request("POST", chat_path, body.dump(), extra);
}

// The produced turn as the client got it (a held Chat Completions body), as a chat::Message.
chat::Message turn_of(const ttiom::test::server::ClientResponse& r) {
    const json m = json::parse(r.body)["choices"][0]["message"];
    chat::Message t = msg(chat::Role::assistant, m["content"].is_string() ? m["content"].get<std::string>() : "");
    t.reasoning = m.value("reasoning_content", "");
    for (const json& c : m.value("tool_calls", json::array())) {
        t.tool_calls.push_back(chat::ToolCall{c["id"], c["function"]["name"], "", c["function"]["arguments"]});
    }
    return t;
}
// The parts [from, the turn's end) of the request's chat c plus the turn plus an empty user message, as sent.
json expected_parts(chat::Chat c, const chat::Message& turn, std::int64_t from) {
    const std::size_t at = c.messages.size();
    c.messages.push_back(turn);
    c.messages.push_back(msg(chat::Role::user, ""));
    const chat::Rendered r = chat::render(c);
    const auto& parts = std::get<p::Parts>(r.prompt).parts;
    p::Parts slice;
    slice.parts.assign(parts.begin() + from, parts.begin() + r.message_ends.at(at));
    return json::parse(p::serialize(p::Request{p::CheckRender{"x", "e", std::move(slice)}}))["parts"];
}
chat::Chat chat_of(const std::string& text, bool thinking = false, bool tools = false) {
    chat::Chat c;
    c.mode = thinking ? chat::Mode::thinking : chat::Mode::chat;
    c.effort = 75;
    c.messages = {msg(chat::Role::user, text)};
    if (tools) {
        c.tools = chat::ordered_json::array({chat::ordered_json(weather_tool())});
    }
    return c;
}

// The engine's cache.check_render lines once n have come (each is sent after its response ended).
std::vector<json> wait_checks(InProcess& s, std::size_t n) {
    const auto deadline = ttiom::test::server::Clock::now() + ttiom::test::server::slack(5s);
    std::vector<json> checks;
    while ((checks = s.sent("cache.check_render")).size() < n) {
        REQUIRE_MESSAGE(
            ttiom::test::server::Clock::now() < deadline,
            "checks: " << checks.size() << " of " << n << "\n"
                       << s.log_text());
        std::this_thread::sleep_for(2ms);
    }
    return checks;
}

// The log's lines in order, parsed.
std::vector<json> all_lines(InProcess& s) {
    std::vector<json> r;
    std::istringstream in(s.log_text());
    for (std::string line; std::getline(in, line);) {
        r.push_back(json::parse(line));
    }
    return r;
}
// The engine's stdin lines (log.traffic all), parsed, in order.
std::vector<json> engine_in(InProcess& s) {
    std::vector<json> r;
    for (const json& j : s.logs("engine_traffic")) {
        if (j["dir"] == "in") {
            r.push_back(json::parse(j["line"].get<std::string>()));
        }
    }
    return r;
}

}  // namespace

TEST_SUITE("render_check") {
    TEST_CASE("log_render_check: a mismatch is one render_mismatch line, its fields in order, under breaks and all") {
        const Turn t;
        const chat::RenderCause cause =
            chat::classify_render(chat::read_render_check(mismatch_answer()), t.next, t.prompt.history_end, 20, t.turn);
        json segment{{"kind", cause.segment.kind}};
        if (cause.segment.message >= 0) {
            segment["message"] = cause.segment.message;
        }
        for (const auto mode : {srv::LogCache::breaks, srv::LogCache::all}) {
            Rec r(srv::Level::warning);  // never filtered by log.level
            r.run(mode, done(mismatch_answer()));
            const auto lines = lines_of(r.os, "render_mismatch");
            REQUIRE(lines.size() == 1);
            const json expected{
                {"type", "render_mismatch"},
                {"id", "g-1"},
                {"entry", "e"},
                {"position", 13},  // D = start + offset
                {"offset", -7},    // D - P
                {"segment", segment},
                {"cause", chat::name(cause.cause)},
                {"render_tokens", 14},
                {"generated_tokens", 5},
                {"point", "saved"},
                {"files", {{"old", "/d/a.old.txt"}, {"new", "/d/a.new.txt"}, {"diff", "/d/a.diff.txt"}}}};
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
                            "position",
                            "offset",
                            "segment",
                            "cause",
                            "render_tokens",
                            "generated_tokens",
                            "point",
                            "files"});
        }
    }

    TEST_CASE("log_render_check: the excerpts only with log_text; no files without dumps; nothing under off") {
        Rec r;
        r.run(srv::LogCache::breaks, done(mismatch_answer()), true);
        auto lines = lines_of(r.os, "render_mismatch");
        REQUIRE(lines.size() == 1);
        CHECK(lines[0]["context"] == "ctx");
        CHECK(lines[0]["old_text"] == "old tail");
        CHECK(lines[0]["new_text"] == "new tail");

        Rec bare;
        json a = mismatch_answer();
        a.erase("dumps");
        a["point_status"] = "dropped";
        a["point"] = nullptr;
        bare.run(srv::LogCache::all, done(a));
        lines = lines_of(bare.os, "render_mismatch");
        REQUIRE(lines.size() == 1);
        CHECK_FALSE(lines[0].contains("files"));
        CHECK_FALSE(lines[0].contains("context"));
        CHECK(lines[0]["point"] == "dropped");

        Rec off(srv::Level::debug);
        off.run(srv::LogCache::off, done(mismatch_answer()), true);
        CHECK(off.os.str().empty());
    }

    TEST_CASE("log_render_check: match writes nothing; stale and unknown_entry a debug render_check_stale") {
        Rec match(srv::Level::debug);
        match.run(
            srv::LogCache::all,
            done(
                {{"entry", "e"},
                 {"result", "match"},
                 {"start", 10},
                 {"old", {{"tokens", 12}}},
                 {"new", {{"tokens", 12}}}}));
        CHECK(match.os.str().empty());
        for (const auto mode : {srv::LogCache::off, srv::LogCache::all}) {
            for (const srv::CheckAnswer& a :
                 {srv::CheckAnswer{done({{"entry", "e"}, {"result", "stale"}})},
                  srv::CheckAnswer{error_final(p::ErrorCode::unknown_entry)}}) {
                Rec debug(srv::Level::debug);
                debug.run(mode, a);
                const auto lines = lines_of(debug.os, "render_check_stale");
                REQUIRE(lines.size() == 1);
                CHECK(lines[0] == json{{"type", "render_check_stale"}, {"id", "g-1"}});
                Rec info;
                info.run(mode, a);
                CHECK(info.os.str().empty());
            }
        }
    }

    TEST_CASE("log_render_check: another error, a Failure, a cancel or a malformed answer is render_check_failed") {
        p::FinalEvent cancel;
        cancel.id = "g-1";
        cancel.finish_reason = p::FinishReason::cancel;
        json bad = mismatch_answer();
        bad["new"]["part"] = "two";
        const std::vector<std::pair<srv::CheckAnswer, std::string>> cases{
            {error_final(p::ErrorCode::bad_request), "bad_request"},
            {srv::Failure{srv::Failure::Kind::engine_restarting}, "engine_restarting"},
            {srv::Failure{srv::Failure::Kind::queue_timeout}, "queue_timeout"},
            {cancel, "cancel"},
            {done(bad), "malformed"},
            {done(nullptr), "malformed"},
        };
        for (const auto& [answer, reason] : cases) {
            CAPTURE(reason);
            Rec r(srv::Level::warning);
            r.run(srv::LogCache::off, answer);  // whatever log.cache says
            const auto lines = lines_of(r.os, "render_check_failed");
            REQUIRE(lines.size() == 1);
            CHECK(lines[0]["id"] == "g-1");
            CHECK(lines[0]["reason"] == reason);
            CHECK(lines_of(r.os, "render_mismatch").empty());
        }
    }
}

TEST_SUITE("render_check") {
    TEST_CASE("server: one check after stop and after length, named and sid:, also with log.cache off") {
        const json rules = json::array(
            {{{"when", {{"contains", "len-turn"}}}, {"tokens", json::array({"Hello", " world", EOS})}},
             {{"tokens", json::array({"Hello", EOS})}}});
        for (const std::string mode : {"off", "breaks"}) {
            CAPTURE(mode);
            InProcess s({"log.cache=" + mode}, engine(rules));
            wait_healthy(s.port());
            json len = body_of("len-turn");
            len["max_tokens"] = 1;
            for (const auto& [b, bind] : std::vector<std::pair<json, std::string>>{
                     {body_of("stop-turn"), "entry"}, {body_of("stop-turn"), "sid"}, {len, "entry"}}) {
                CAPTURE(bind);
                const auto r = roundtrip(s.port(), post(b, bind));
                REQUIRE(r.status == 200);
            }
            const auto gens = s.sent("generate");
            const auto checks = wait_checks(s, 3);
            REQUIRE(gens.size() == 3);
            for (std::size_t i = 0; i < 3; ++i) {
                CHECK(checks[i]["id"] == gens[i]["id"]);
                CHECK(checks[i]["entry"] == gens[i]["cache"]["entry"]);
            }
            CHECK(checks[1]["entry"] == "sid:s-1");
            CHECK(json::parse(roundtrip(s.port(), post(len)).body)["choices"][0]["finish_reason"] == "length");
        }
    }

    TEST_CASE("server: no check for an anonymous, a cancelled or a failed Request, or without ready.prompt_cache") {
        const json rules = json::array(
            {{{"when", {{"contains", "fail-turn"}}}, {"error", {{"code", "bad_request"}, {"message", "scripted"}}}},
             {{"when", {{"contains", "slow-turn"}}},
              {"token_ms", 100},
              {"tokens", json::array({"a", "b", "c", "d", "e", "f", "g", "h", EOS})}},
             {{"tokens", json::array({"Hello", EOS})}}});
        {
            InProcess s({}, engine(rules));
            wait_healthy(s.port());
            CHECK(roundtrip(s.port(), post(body_of("anon-turn"), "")).status == 200);
            CHECK(roundtrip(s.port(), post(body_of("fail-turn"))).status == 500);
            json slow = body_of("slow-turn");
            slow["stream"] = true;
            {
                ttiom::test::server::TestClient c(s.port());
                REQUIRE(c.connected());
                REQUIRE(c.send(post(slow)));
                s.wait_sent("generate");
                std::this_thread::sleep_for(150ms);
                c.reset();  // gone before the response ended
            }
            s.wait_sent("cancel");
            CHECK(roundtrip(s.port(), post(body_of("after"))).status == 200);  // its check comes, the others' never
            const auto checks = wait_checks(s, 1);
            std::this_thread::sleep_for(100ms);
            REQUIRE(s.sent("cache.check_render").size() == 1);
            CHECK(checks[0]["id"] == s.sent("generate").back()["id"]);
        }
        InProcess off({}, engine(rules, false));
        wait_healthy(off.port());
        CHECK(roundtrip(off.port(), post(body_of("plain"))).status == 200);
        CHECK(roundtrip(off.port(), post(body_of("plain"))).status == 200);
        CHECK(off.sent("cache.check_render").empty());
    }

    TEST_CASE("server: the parts are the next render's slice for a content, a reasoning and a tool-call turn") {
        const json rules = json::array(
            {{{"when", {{"contains", "content-turn"}}}, {"tokens", json::array({"Hello", " there", EOS})}},
             {{"when", {{"contains", "reason-turn"}}},
              {"tokens", json::array({"Hmm", {{"special", "</think>"}}, "Yes", EOS})}},
             {{"when", {{"contains", "tool-turn"}}},
              {"tokens",
               cat({open_calls(), call("get_weather", "city", "Paris"), close_calls(), json::array({EOS})})}}});
        InProcess s({}, engine(rules));
        wait_healthy(s.port());
        struct Case {
            std::string text;
            bool thinking, tools;
        };
        std::size_t n_checks = 0;
        for (const Case& c :
             {Case{"content-turn", false, false}, Case{"reason-turn", true, false}, Case{"tool-turn", false, true}}) {
            CAPTURE(c.text);
            json b = body_of(c.text, c.thinking);
            if (c.tools) {
                b["tools"] = json::array({weather_tool()});
            }
            const auto r = roundtrip(s.port(), post(b));
            REQUIRE(r.status == 200);
            const chat::Message turn = turn_of(r);
            if (c.tools) {
                REQUIRE(turn.tool_calls.size() == 1);
            }
            if (c.thinking) {
                CHECK(turn.reasoning == "Hmm");
            }
            const json gen = s.sent("generate").back();
            const json check = wait_checks(s, ++n_checks).back();
            CHECK(check["id"] == gen["id"]);
            const std::int64_t from = gen["cache"]["history_end"];
            chat::Chat request = chat_of(c.text, c.thinking, c.tools);
            if (!c.tools) {
                CHECK(from == chat::render(request).history_end);
            }
            CHECK(check["parts"] == expected_parts(request, turn, from));
            // The parts end with the turn's EOS.
            CHECK(check["parts"].back() == json{{"special", "<｜end▁of▁sentence｜>"}});
        }
    }

    TEST_CASE("server: with sessions 1, each check line precedes the next generate, 20 of 20") {
        const json rules = json::array({{{"prefill_ms", 20}, {"tokens", json::array({"Hi", EOS})}}});
        std::vector<std::string> sets = engine(rules);
        sets.emplace_back("sessions=1");
        InProcess s({"log.traffic=all"}, sets);
        wait_healthy(s.port());
        for (int run = 0; run < 20; ++run) {
            std::thread other(
                [&] { CHECK(roundtrip(s.port(), post(body_of("B" + std::to_string(run)), "sid")).status == 200); });
            CHECK(roundtrip(s.port(), post(body_of("A" + std::to_string(run)))).status == 200);
            other.join();
        }
        wait_checks(s, 40);
        const auto lines = engine_in(s);
        std::string open;  // the generate whose check is due
        int gens = 0, checks = 0;
        for (const json& l : lines) {
            if (l["type"] == "generate") {
                CHECK_MESSAGE(open.empty(), "a generate before the check of " << open);
                open = l["id"];
                ++gens;
            } else if (l["type"] == "cache.check_render") {
                CHECK(l["id"] == open);
                open.clear();
                ++checks;
            }
        }
        CHECK(gens == 40);
        CHECK(checks == 40);
    }

    TEST_CASE("server: the response ends before the check is sent, streamed and held") {
        const json rules = json::array({{{"tokens", json::array({"Hello", EOS})}}});
        for (const bool stream : {true, false}) {
            CAPTURE(stream);
            InProcess s({"log.traffic=all"}, engine(rules));
            wait_healthy(s.port());
            json b = body_of("turn");
            b["stream"] = stream;
            REQUIRE(roundtrip(s.port(), post(b)).status == 200);
            s.wait_sent("cache.check_render");
            const auto lines = all_lines(s);
            long last_out = -1, check_in = -1;
            for (std::size_t i = 0; i < lines.size(); ++i) {
                const json& l = lines[i];
                if (l["type"] == "traffic" && l["dir"] == "out" && l.contains("conn")) {
                    if (l.contains("body") || l.contains("data") || l.contains("end")) {
                        last_out = static_cast<long>(i);  // the /health probe's lines come first
                    }
                } else if (
                    l["type"] == "engine_traffic" && l["dir"] == "in" && check_in < 0 &&
                    json::parse(l["line"].get<std::string>()).value("type", "") == "cache.check_render") {
                    check_in = static_cast<long>(i);
                }
            }
            REQUIRE(check_in >= 0);
            // The response's last out piece is before the check's line; nothing of the response follows it.
            long response_last = -1;
            for (long i = 0; i < check_in; ++i) {
                const json& l = lines[static_cast<std::size_t>(i)];
                if (l["type"] == "traffic" && l["dir"] == "out") {
                    response_last = i;
                }
            }
            CHECK(response_last >= 0);
            CHECK(last_out < check_in);
        }
    }
}

TEST_SUITE("render_check") {
    TEST_CASE("server: the record per answer, by log.cache and log.traffic") {
        // Each reply holds a marker that its check's parts hold too, so a check rule picks the answer.
        json mm = mismatch_answer();
        mm["start"] = 40;
        mm["offset"] = 8;  // D = 48, P = 50: offset -2
        const json stale{{"entry", "e"}, {"result", "stale"}};
        const auto error_rule = [](const std::string& marker, const std::string& code) {
            return json{
                {"type", "cache.check_render"},
                {"when", {{"contains", marker}}},
                {"error", {{"code", code}, {"message", "scripted"}}}};
        };
        json rules = json::array(
            {check_rule(mm, {{"contains", "mm-reply"}}),
             check_rule(stale, {{"contains", "stale-reply"}}),
             error_rule("gone-reply", "unknown_entry"),
             error_rule("bad-reply", "bad_request")});
        for (const std::string r : {"mm-reply", "match-reply", "stale-reply", "gone-reply", "bad-reply"}) {
            rules.push_back(
                {{"when", {{"contains", "ask " + r}}},
                 {"prompt_tokens", 50},
                 {"tokens", json::array({r, EOS})},
                 {"final", {{"completion_tokens", 7}}}});
        }
        for (const std::string mode : {"off", "breaks", "all"}) {
            for (const std::string traffic : {"off", "http"}) {
                CAPTURE(mode);
                CAPTURE(traffic);
                InProcess s({"log.cache=" + mode, "log.traffic=" + traffic}, engine(rules), true, srv::Level::debug);
                wait_healthy(s.port());
                std::map<std::string, std::string> ids;  // reply → generate id
                for (const std::string r : {"mm-reply", "match-reply", "stale-reply", "gone-reply", "bad-reply"}) {
                    REQUIRE(roundtrip(s.port(), post(body_of("ask " + r))).status == 200);
                    ids[r] = s.sent("generate").back()["id"];
                    wait_checks(s, ids.size());
                }
                // The last check's record is written after its answer.
                const auto deadline = ttiom::test::server::Clock::now() + ttiom::test::server::slack(5s);
                while (s.logs("warning").empty()) {
                    REQUIRE(ttiom::test::server::Clock::now() < deadline);
                    std::this_thread::sleep_for(2ms);
                }
                const auto mismatches = s.logs("render_mismatch");
                if (mode == "off") {
                    CHECK(mismatches.empty());
                } else {
                    REQUIRE(mismatches.size() == 1);
                    const json& m = mismatches[0];
                    CHECK(m["id"] == ids["mm-reply"]);
                    CHECK(m["entry"] == "chat-1");
                    CHECK(m["position"] == 48);
                    CHECK(m["offset"] == -2);
                    CHECK(m["generated_tokens"] == 7);
                    CHECK(m["render_tokens"] == 14);
                    CHECK(m["point"] == "saved");
                    CHECK(m["files"]["diff"] == "/d/a.diff.txt");
                    CHECK(m.contains("segment"));
                    CHECK(m.contains("cause"));
                    const bool text = traffic != "off";
                    CHECK(m.contains("context") == text);
                    CHECK(m.contains("old_text") == text);
                    CHECK(m.contains("new_text") == text);
                }
                const auto stales = s.logs("render_check_stale");
                REQUIRE(stales.size() == 2);
                CHECK(stales[0]["id"] == ids["stale-reply"]);
                CHECK(stales[1]["id"] == ids["gone-reply"]);
                std::vector<json> failed;
                for (const json& w : s.logs("warning")) {
                    if (w["code"] == "render_check_failed") {
                        failed.push_back(w);
                    }
                }
                REQUIRE(failed.size() == 1);
                CHECK(failed[0]["id"] == ids["bad-reply"]);
                CHECK(failed[0]["reason"] == "bad_request");
            }
        }
    }

    TEST_CASE("server: a generated [1,2] against a rendered [1, 2] is args_reserialized in a tool_call segment") {
        const json tool{
            {"type", "function"},
            {"function",
             {{"name", "get_weather"},
              {"description", "Get the weather"},
              {"parameters", {{"type", "object"}, {"properties", {{"days", {{"type", "array"}}}}}}}}}};
        // The request's chat and the next render, built by hand, give the tool-call segment's part index.
        chat::Chat request = chat_of("days-turn");
        request.tools = chat::ordered_json::array({chat::ordered_json(tool)});
        request.constrain_calls = true;
        const std::int64_t sent_from = chat::render(request).history_end;
        chat::Message turn{chat::Role::assistant};
        turn.tool_calls.push_back(chat::ToolCall{"c1", "get_weather", "", R"({"days": [1,2]})"});
        chat::Chat next = request;
        next.constrain_calls = false;
        next.messages.push_back(turn);
        next.messages.push_back(msg(chat::Role::user, ""));
        const chat::Rendered rendered = chat::render(next);
        std::int64_t part = -1, start = 0;
        for (const chat::Segment& seg : rendered.segments) {
            if (seg.kind == chat::Segment::Kind::tool_call && start >= sent_from) {
                part = start - sent_from;
                break;
            }
            start = seg.end;
        }
        REQUIRE(part >= 0);

        const std::string before =
            "<｜DSML｜ invoke name=\"get_weather\">\n<｜DSML｜ parameter name=\"days\" string=\"false\">[1,";
        const std::string tail = "2]</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
        json answer{
            {"entry", "chat-1"},
            {"result", "mismatch"},
            {"start", 90},
            {"offset", 25},  // D = 115: the character after the `,`
            {"before", before},
            {"old", {{"tokens", 60}, {"after", tail}}},
            {"new", {{"tokens", 61}, {"after", " " + tail}, {"part", part}, {"char_offset", 3}}},
            {"point", nullptr},
            {"point_status", "out_of_reach"}};
        const json tokens = cat(
            {open_calls(),
             json::array(
                 {"<",
                  ttiom::test::server::DSML,
                  " invoke name=\"get_weather\">\n<",
                  ttiom::test::server::DSML,
                  " parameter name=\"days\" string=\"false\">[1,2]</",
                  ttiom::test::server::DSML,
                  " parameter>\n</",
                  ttiom::test::server::DSML,
                  " invoke>\n"}),
             close_calls(),
             json::array({EOS})});
        const json rules = json::array(
            {check_rule(answer), {{"when", {{"contains", "days-turn"}}}, {"prompt_tokens", 100}, {"tokens", tokens}}});
        InProcess s({}, engine(rules));
        wait_healthy(s.port());
        json b = body_of("days-turn");
        b["tools"] = json::array({tool});
        const auto r = roundtrip(s.port(), post(b));
        REQUIRE(r.status == 200);
        CHECK(json::parse(r.body)["choices"][0]["finish_reason"] == "tool_calls");
        CHECK(s.sent("generate").back()["cache"]["history_end"] == sent_from);
        s.wait_log("render_mismatch");
        const json m = s.logs("render_mismatch").at(0);
        CHECK(m["cause"] == "args_reserialized");
        CHECK(m["segment"]["kind"] == "tool_call");
        CHECK(m["segment"]["tool"] == "get_weather");
        CHECK(m["segment"]["argument"] == "days");
        CHECK(m["offset"] == 15);
        CHECK(m["point"] == "out_of_reach");
    }
}

// The chain (Epic AC Logs, render side): run() on build/ttiom --fake-backend, whose Prompt Cache, check and dumps are
// the real ones.
TEST_SUITE("render_check_e2e") {
    TEST_CASE("a thinking-mode turn without tools: render_mismatch in the trailer, reasoning_dropped, three files") {
        ttiom::test::TempDir dir;
        InProcess s(
            {"engine.command=" + json::array({TTIOM_BIN, "--fake-backend"}).dump(), "log.cache=all"},
            {"prompt_cache.min_tokens=64",
             "prompt_cache.host.mib=64",
             "prompt_cache.log.dir=" + dir.path("dumps"),
             "fake.eos_after=8"},
            false);
        wait_healthy(s.port());
        // The fake model writes no </think>: its whole reply is reasoning, which the next render drops.
        json b = body_of("Tell me a story about a lighthouse keeper and the sea, in a few sentences please.", true);
        b["max_tokens"] = 8;
        b["seed"] = 7;
        const auto r = roundtrip(
            s.port(), request("POST", chat_path, b.dump(), "X-Session-Id: chain-1\r\n"), std::chrono::seconds(30));
        REQUIRE(r.status == 200);
        s.wait_log("render_mismatch");
        const json m = s.logs("render_mismatch").at(0);
        INFO(m);
        CHECK(m["entry"] == "sid:chain-1");
        CHECK(m["segment"]["kind"] == "trailer");
        CHECK(m["offset"] == -1);
        CHECK(m["cause"] == "reasoning_dropped");
        REQUIRE(m.contains("files"));
        for (const char* side : {"old", "new", "diff"}) {
            const std::string path = m["files"][side];
            const auto deadline = ttiom::test::server::Clock::now() + ttiom::test::server::slack(5s);
            while (!std::filesystem::exists(path) && ttiom::test::server::Clock::now() < deadline) {
                std::this_thread::sleep_for(5ms);
            }
            CHECK_MESSAGE(std::filesystem::exists(path), path);
        }
    }
}
