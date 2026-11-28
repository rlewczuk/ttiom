// SPDX-License-Identifier: Apache-2.0

// read_render_check and classify_render (006-CACHE/RENDER-CHECK/CHECK-CAUSE). The reader gets literal answer objects;
// the classifier gets answers that render_check.hpp builds, as the engine does on ByteCodec, from a real prompt render,
// a completion and a real next-shaped render, so segment kinds and D are the template's own.

#include <doctest/doctest.h>

#include <array>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <nlohmann/json.hpp>

#include "render_check.hpp"
#include "ttiom/chat/cache_cause.hpp"
#include "ttiom/chat/template.hpp"

namespace {

using namespace ttiom::chat;
using nlohmann::json;
using R = RenderCheck::Result;
using ttiom::test::chat::CheckCase;
using ttiom::test::chat::render_check;

Message msg(Role role, std::string text) { return Message{role, {Block{Block::Kind::text, std::move(text)}}}; }

Message assistant(std::string content, std::optional<std::string> reasoning = std::nullopt) {
    Message m = msg(Role::assistant, std::move(content));
    m.reasoning = std::move(reasoning);
    return m;
}

Message calling(std::string arguments, std::optional<std::string> reasoning = std::nullopt) {
    Message m{Role::assistant};
    m.reasoning = std::move(reasoning);
    m.tool_calls.push_back(ToolCall{"c1", "get_weather", "", std::move(arguments)});
    return m;
}

ordered_json weather() {
    return ordered_json{
        {"type", "function"},
        {"function",
         {{"name", "get_weather"}, {"description", "Get the weather"}, {"parameters", {{"type", "object"}}}}}};
}

// A generate's prompt (user Hi; with tools, a system message first) and its next-shaped render: the produced turn
// appended, then a placeholder user message.
struct Turn {
    Rendered prompt, next;
    Message turn;
};
Turn turn_of(Mode mode, Message turn, bool tools = false) {
    Chat c;
    c.mode = mode;
    c.messages = {msg(Role::user, "Hi")};
    if (tools) {
        c.messages.insert(c.messages.begin(), msg(Role::system, "You are helpful."));
        c.tools = ordered_json::array({weather()});
    }
    Turn t{render(c), {}, turn};
    c.messages.push_back(std::move(turn));
    c.messages.push_back(msg(Role::user, "Next"));
    t.next = render(c);
    return t;
}

std::string joined(const Rendered& r, std::int64_t from, std::int64_t to) {
    const auto& parts = std::get<ttiom::protocol::Parts>(r.prompt).parts;
    std::string text;
    for (auto i = from; i < to; ++i) {
        const auto& p = parts.at(static_cast<std::size_t>(i));
        text += std::holds_alternative<std::string>(p) ? std::get<std::string>(p)
                                                       : std::get<ttiom::protocol::Special>(p).name;
    }
    return text;
}

// The completion that reproduces next's sent turn exactly: its sent text minus the prompt's trailer.
std::string completion_of(const Turn& t) {
    const std::string trailer =
        joined(t.prompt, t.prompt.history_end, std::ssize(std::get<ttiom::protocol::Parts>(t.prompt.prompt).parts));
    const std::string sent =
        joined(t.next, t.prompt.history_end, t.next.message_ends.at(t.next.message_ends.size() - 2));
    REQUIRE(sent.starts_with(trailer));
    return sent.substr(trailer.size());
}

RenderCause classified(const Turn& t, const std::string& completion) {
    const CheckCase c = render_check(t.prompt, completion, t.next);
    const RenderCheck r = read_render_check(c.result);
    REQUIRE(r.result == R::mismatch);
    return classify_render(r, t.next, c.sent_from, c.P, t.turn);
}

// s with its first `from` replaced by `to`.
std::string edited(std::string s, const std::string& from, const std::string& to) {
    const auto at = s.find(from);
    REQUIRE(at != std::string::npos);
    return s.replace(at, from.size(), to);
}

json mismatch_answer() {
    return json::parse(R"({
        "entry": "e1", "result": "mismatch", "start": 40, "offset": 3, "before": "abc",
        "old": {"tokens": 12, "after": "old text"},
        "new": {"tokens": 14, "after": "new text", "part": 2, "char_offset": 1},
        "point": 42, "point_status": "saved",
        "dumps": {"old": "/d/a.old.txt", "new": "/d/a.new.txt", "diff": "/d/a.diff.txt"}
    })");
}

// The message of read_render_check's std::invalid_argument for j, or "" when it reads.
std::string error_of(const json& j) {
    try {
        (void)read_render_check(j);
    } catch (const std::invalid_argument& e) {
        return e.what();
    }
    return "";
}

}  // namespace

TEST_CASE("read_render_check: match") {
    const RenderCheck c = read_render_check(json::parse(R"({
        "entry": "e1", "result": "match", "start": 40, "offset": null,
        "old": {"tokens": 12}, "new": {"tokens": 12}, "point": null, "point_status": null
    })"));
    CHECK(c.result == R::match);
    CHECK(c.entry == "e1");
    CHECK(c.start == 40);
    CHECK_FALSE(c.offset);
    CHECK(c.old_side.tokens == 12);
    CHECK(c.new_side.tokens == 12);
    CHECK_FALSE(c.point);
    CHECK(c.point_status.empty());
    CHECK_FALSE(c.dumps);
}

TEST_CASE("read_render_check: mismatch, every field") {
    json j = mismatch_answer();
    RenderCheck c = read_render_check(j);
    CHECK(c.result == R::mismatch);
    CHECK(c.entry == "e1");
    CHECK(c.start == 40);
    CHECK(c.offset == 3);
    CHECK(c.before == "abc");
    CHECK(c.old_side.tokens == 12);
    CHECK(c.old_side.after == "old text");
    CHECK(c.new_side.tokens == 14);
    CHECK(c.new_side.after == "new text");
    CHECK(c.part == 2);
    CHECK(c.char_offset == 1);
    CHECK(c.point == 42);
    CHECK(c.point_status == "saved");
    REQUIRE(c.dumps);
    CHECK(*c.dumps == std::array<std::string, 3>{"/d/a.old.txt", "/d/a.new.txt", "/d/a.diff.txt"});

    SUBCASE("without dumps, point null") {
        j.erase("dumps");
        j["point"] = nullptr;
        j["point_status"] = "out_of_reach";
        c = read_render_check(j);
        CHECK_FALSE(c.dumps);
        CHECK_FALSE(c.point);
        CHECK(c.point_status == "out_of_reach");
        CHECK(c.offset == 3);
    }
}

TEST_CASE("read_render_check: stale has entry and result only") {
    const RenderCheck c = read_render_check(json{{"entry", "e1"}, {"result", "stale"}});
    CHECK(c.result == R::stale);
    CHECK(c.entry == "e1");
    CHECK_FALSE(c.offset);
}

TEST_CASE("read_render_check: a malformed answer names the field") {
    json j = mismatch_answer();
    SUBCASE("no result") {
        j.erase("result");
        CHECK(error_of(j).starts_with("result: missing"));
    }
    SUBCASE("unknown result") {
        j["result"] = "bogus";
        CHECK(error_of(j).starts_with("result: unknown value \"bogus\""));
    }
    SUBCASE("new.part a string") {
        j["new"]["part"] = "2";
        CHECK(error_of(j).starts_with("new.part: not an integer"));
    }
    SUBCASE("offset missing on a mismatch") {
        j.erase("offset");
        CHECK(error_of(j).starts_with("offset: missing"));
    }
    SUBCASE("dumps.diff not a string") {
        j["dumps"]["diff"] = 7;
        CHECK(error_of(j).starts_with("dumps.diff: not a string"));
    }
    SUBCASE("entry missing on a stale") { CHECK(error_of(json{{"result", "stale"}}).starts_with("entry: missing")); }
    SUBCASE("not an object") { CHECK_THROWS_AS(read_render_check(json::array()), std::invalid_argument); }
}

TEST_CASE("render_check: a completion equal to the sent turn matches") {
    const Turn t = turn_of(Mode::chat, assistant("Hello"));
    const CheckCase c = render_check(t.prompt, completion_of(t), t.next);
    const RenderCheck r = read_render_check(c.result);
    CHECK(r.result == R::match);
    CHECK(r.old_side.tokens == r.new_side.tokens);
    CHECK(r.start + 2 == c.P);  // the chat trailer: <｜Assistant｜></think>
}

TEST_CASE("classify_render: eos, a generation stopped on a stop string against the render's EOS") {
    const Turn t = turn_of(Mode::chat, assistant("Hello"));
    REQUIRE(completion_of(t) == "Hello<｜end▁of▁sentence｜>");
    const RenderCause c = classified(t, "Hello");
    CHECK(c.segment.kind == "eos");
    CHECK(c.segment.message == 1);
    CHECK(c.segment.tool.empty());
    CHECK(c.segment.argument.empty());
    CHECK(c.cause == RenderCauseKind::eos);
    CHECK(name(c.cause) == "eos");
}

TEST_CASE("classify_render: out of range answers") {
    const Turn t = turn_of(Mode::chat, assistant("Hello world"));
    const CheckCase cc = render_check(t.prompt, edited(completion_of(t), "world", "there"), t.next);
    RenderCheck r = read_render_check(cc.result);
    REQUIRE(r.result == R::mismatch);
    SUBCASE("offset past both ends") {
        r.offset = 1'000'000;
        const RenderCause c = classify_render(r, t.next, cc.sent_from, cc.P, t.turn);
        CHECK(c.segment.kind == "eos");
        CHECK(c.cause == RenderCauseKind::eos);
    }
    SUBCASE("part past the render's parts") {
        REQUIRE(r.start + *r.offset >= cc.P);
        r.part = 999;
        const RenderCause c = classify_render(r, t.next, cc.sent_from, cc.P, t.turn);
        CHECK(c.segment.kind.empty());
        CHECK(c.segment.message == -1);
        CHECK(c.cause == RenderCauseKind::other);
    }
    SUBCASE("no offset, empty render and turn") {
        CHECK_NOTHROW((void)classify_render(RenderCheck{}, Rendered{}, 0, 0, Message{}));
        const RenderCause c = classify_render(RenderCheck{}, Rendered{}, 0, 0, Message{});
        CHECK(c.segment.kind.empty());
        CHECK(c.cause == RenderCauseKind::other);
    }
}

TEST_CASE("classify_render: reasoning_dropped, the trailer's <think> rendered as </think>") {
    const Turn t = turn_of(Mode::thinking, assistant("Hello", "Let me think."));
    const std::string completion = "Let me think.</think>Hello<｜end▁of▁sentence｜>";
    const CheckCase cc = render_check(t.prompt, completion, t.next);
    const RenderCheck r = read_render_check(cc.result);
    REQUIRE(r.result == R::mismatch);
    CHECK(r.start + *r.offset == cc.P - 1);
    const RenderCause c = classify_render(r, t.next, cc.sent_from, cc.P, t.turn);
    CHECK(c.segment.kind == "trailer");
    CHECK(c.segment.message == 1);
    CHECK(c.segment.tool.empty());
    CHECK(c.segment.argument.empty());
    CHECK(c.cause == RenderCauseKind::reasoning_dropped);
    CHECK(name(c.cause) == "reasoning_dropped");
}

TEST_CASE("classify_render: args_reserialized, generated [1,2] against the rendered [1, 2]") {
    const Turn t = turn_of(Mode::thinking, calling(R"({"x": [1, 2]})", "Call it."), true);
    const std::string exact = completion_of(t);
    REQUIRE(
        exact.find(R"(<｜DSML｜ parameter name="x" string="false">[1, 2]</｜DSML｜ parameter>)") != std::string::npos);
    const CheckCase cc = render_check(t.prompt, edited(exact, "[1, 2]", "[1,2]"), t.next);
    const RenderCheck r = read_render_check(cc.result);
    REQUIRE(r.result == R::mismatch);
    CHECK(r.before.ends_with("[1,"));
    const RenderCause c = classify_render(r, t.next, cc.sent_from, cc.P, t.turn);
    CHECK(c.segment.kind == "tool_call");
    CHECK(c.segment.message == 2);
    CHECK(c.segment.tool == "get_weather");
    CHECK(c.segment.argument == "x");
    CHECK(c.cause == RenderCauseKind::args_reserialized);
    CHECK(name(c.cause) == "args_reserialized");
}

TEST_CASE("classify_render: whitespace") {
    const Turn t = turn_of(Mode::chat, assistant("Hello world"));
    const RenderCause c = classified(t, edited(completion_of(t), "Hello world", "Hello  world"));
    CHECK(c.segment.kind == "content");
    CHECK(c.segment.message == 1);
    CHECK(c.segment.tool.empty());
    CHECK(c.segment.argument.empty());
    CHECK(c.cause == RenderCauseKind::whitespace);
    CHECK(name(c.cause) == "whitespace");
}

TEST_CASE("classify_render: other") {
    const Turn t = turn_of(Mode::chat, assistant("Hello there"));
    const RenderCause c = classified(t, edited(completion_of(t), "there", "world"));
    CHECK(c.segment.kind == "content");
    CHECK(c.segment.message == 1);
    CHECK(c.segment.tool.empty());
    CHECK(c.segment.argument.empty());
    CHECK(c.cause == RenderCauseKind::other);
    CHECK(name(c.cause) == "other");
}
