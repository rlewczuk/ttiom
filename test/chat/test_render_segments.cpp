// SPDX-License-Identifier: Apache-2.0

// render()'s segment map, Anchor, end of history and message ends (006-CACHE/RENDER-MARKS). Expected maps are written
// as each segment's text from encoding.py's templates; a segment's end is the item count of the texts so far, split on
// the special tokens, since each segment starts a new item and is coalesced within.

#include <doctest/doctest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "cases.hpp"
#include "ttiom/chat/template.hpp"

namespace {

using namespace ttiom::chat;
using ttiom::protocol::Part;
using ttiom::protocol::Parts;
using ttiom::test::chat::split;
using K = Segment::Kind;

const std::string BOS = "<｜begin▁of▁sentence｜>";
const std::string EOS = "<｜end▁of▁sentence｜>";
const std::string USER = "<｜User｜>";
const std::string ASSISTANT = "<｜Assistant｜>";
const std::string SYSTEM = "<｜System｜>";
const std::string EFFORT_75 =
    "Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n";
const std::string JSON_ONLY = "Reply with one valid JSON value only, with no other text and no code fences.";
const std::string RESPONSE_FORMAT =
    "\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n";
const std::string TOOLS_HEAD =
    "\n\n## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by "
    "writing a \"<｜DSML｜ calls>\" block like the following:\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke "
    "name=\"$TOOL_NAME\">\n<｜DSML｜ parameter name=\"$PARAMETER_NAME\" "
    "string=\"true|false\">$PARAMETER_VALUE</｜DSML｜ parameter>\n...\n</｜DSML｜ invoke>\n<｜DSML｜ invoke "
    "name=\"$TOOL_NAME2\">\n...\n</｜DSML｜ invoke>\n</｜DSML｜ calls>\n\nString parameters should be specified "
    "as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value "
    "in JSON format and set `string=\"false\"`.\n\nIf thinking_mode is enabled (triggered by <think>), you MUST "
    "output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.\n\n"
    "Otherwise, output directly after </think> with tool calls or final response.\n\n### Available Tool "
    "Schemas\n\n";
const std::string TOOLS_TAIL =
    "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n";
const std::string WEATHER_SCHEMA =
    R"({"name": "get_weather", "description": "Get the weather", "parameters": {"type": "object"}})";
const std::string TIME_SCHEMA = R"({"name": "get_time", "parameters": {"type": "object"}})";
const std::string CALLS_OPEN = "\n\n<｜DSML｜ calls>\n";
const std::string CALLS_CLOSE = "\n</｜DSML｜ calls>";

ordered_json weather() {
    return ordered_json::parse(
        R"({"type": "function", "function": {"name": "get_weather", "description": "Get the weather",)"
        R"( "parameters": {"type": "object"}}})");
}
ordered_json time_tool() {
    return ordered_json::parse(
        R"({"type": "function", "function": {"name": "get_time", "parameters": {"type": "object"}}})");
}

Message msg(Role role, std::string text) { return Message{role, {Block{Block::Kind::text, std::move(text)}}}; }

Message tool(std::string id, std::string text) {
    Message m = msg(Role::tool, std::move(text));
    m.tool_call_id = std::move(id);
    return m;
}

ToolCall call(std::string id, std::string name, std::string arguments) {
    return ToolCall{std::move(id), std::move(name), "", std::move(arguments)};
}

// One invoke as encode_arguments_to_dsml renders it, without the calls block around it.
std::string invoke(const std::string& name, const std::string& params) {
    return "<｜DSML｜ invoke name=\"" + name + "\">\n" + params + "\n</｜DSML｜ invoke>";
}
std::string param(const std::string& name, const std::string& value) {
    return "<｜DSML｜ parameter name=\"" + name + "\" string=\"true\">" + value + "</｜DSML｜ parameter>";
}

struct Exp {
    K kind;
    std::string text;
    int message = -1;
    std::string tool{};
};

const Parts& parts_of(const Rendered& r) { return std::get<Parts>(r.prompt); }

std::string describe(const std::vector<Segment>& segments) {
    std::ostringstream s;
    for (const Segment& seg : segments) {
        s << name(seg.kind) << " " << seg.end << " " << seg.message << " " << seg.tool << "\n";
    }
    return s.str();
}

Parts slice(const Parts& p, std::int64_t from, std::int64_t to) {
    return Parts{{p.parts.begin() + from, p.parts.begin() + to}};
}

// Checks r's segment list against the expected texts and returns the expected ends.
std::vector<std::int64_t> check_map(const Rendered& r, const std::vector<Exp>& exp) {
    std::vector<Segment> want;
    std::vector<std::int64_t> ends;
    std::int64_t end = 0;
    for (const Exp& e : exp) {
        end += static_cast<std::int64_t>(split(e.text).parts.size());
        want.push_back(Segment{e.kind, end, e.message, e.tool});
        ends.push_back(end);
    }
    CHECK(describe(r.segments) == describe(want));
    const Parts& p = parts_of(r);
    if (r.segments == want) {
        std::int64_t from = 0;
        for (const Exp& e : exp) {
            const std::int64_t to = want[&e - exp.data()].end;
            CAPTURE(e.text);
            CHECK(slice(p, from, to) == split(e.text));
            from = to;
        }
        CHECK(static_cast<std::int64_t>(p.parts.size()) == end);
    }
    return ends;
}

std::string joined(const Parts& p, std::int64_t from, std::int64_t to) {
    return ttiom::protocol::joined(slice(p, from, to));
}

// Whether t has the form of a segment of seg's kind (the plan's slice forms); prev: the segment's text before it.
bool has_form(const Segment& seg, std::string_view t, std::string_view prev) {
    auto eat = [&t](std::string_view p) {
        if (!t.starts_with(p)) {
            return false;
        }
        t.remove_prefix(p.size());
        return true;
    };
    const std::string invoke_open = "<｜DSML｜ invoke name=\"";
    switch (seg.kind) {
        case K::header:
            return t == BOS || (t.starts_with(BOS + SYSTEM + "Reasoning Effort: ") &&
                                t.ends_with(" the more thorough the reasoning)\n\n"));
        case K::system:
            return t.starts_with(SYSTEM) || t.starts_with(RESPONSE_FORMAT) ||
                   prev.find("Reasoning Effort: ") != std::string_view::npos;
        case K::tools: return t.starts_with("\n\n## Tools\n") || t.starts_with("\n\nYou MUST strictly follow");
        case K::tool_schema: {
            eat("\n");
            const auto j = ordered_json::parse(t, nullptr, false);
            return j.is_object() && j.value("name", "") == seg.tool;
        }
        case K::user: return t.starts_with(USER) || t.starts_with("\n\n");
        case K::tool_result:
            return (t.starts_with(USER + "<tool_result>") || t.starts_with("\n\n<tool_result>")) &&
                   t.ends_with("</tool_result>");
        case K::latest_reminder: return t.starts_with("<｜latest_reminder｜>");
        case K::reasoning:
            return t.ends_with("</think>") && (!t.starts_with(ASSISTANT) || t.starts_with(ASSISTANT + "<think>"));
        case K::content: return !t.starts_with("<think>");
        case K::tool_call:
            if (!eat(CALLS_OPEN)) {
                eat("\n");
            }
            return t.starts_with(invoke_open + seg.tool + "\">\n") &&
                   (t.ends_with("</｜DSML｜ invoke>") || t.ends_with("</｜DSML｜ invoke>" + CALLS_CLOSE));
        case K::eos: return t == EOS;
        case K::turn_instruction: return t.starts_with(SYSTEM);
        case K::generation_prompt: {
            if (t.empty()) {
                return false;
            }
            if (eat(ASSISTANT) && !eat("<think>") && !eat("</think>")) {
                return false;
            }
            if (eat(CALLS_OPEN) && eat(invoke_open)) {
                const auto close = t.find("\">\n");
                return close != std::string_view::npos && close + 3 == t.size();
            }
            return t.empty();
        }
    }
    return false;
}

// The invariants of every render(): items in exactly one segment, each of its kind's form.
void check_invariants(const Rendered& r, std::size_t n_messages) {
    const Parts& p = parts_of(r);
    const auto n = static_cast<std::int64_t>(p.parts.size());
    for (const Part& part : p.parts) {
        if (const auto* s = std::get_if<std::string>(&part)) {
            CHECK_FALSE(s->empty());
        }
    }
    std::int64_t from = 0;
    std::string prev;
    for (const Segment& seg : r.segments) {
        CAPTURE(name(seg.kind));
        REQUIRE(seg.end > from);
        REQUIRE(seg.end <= n);
        const std::string text = joined(p, from, seg.end);
        CAPTURE(text);
        CHECK(has_form(seg, text, prev));
        if (seg.kind == K::header || seg.kind == K::generation_prompt) {
            CHECK(seg.message == -1);
        }
        prev = text;
        from = seg.end;
    }
    CHECK(from == n);
    CHECK(r.message_ends.size() == n_messages);
    for (const std::int64_t end : r.message_ends) {  // an empty segment ends where the one before it does
        CHECK(std::any_of(r.segments.begin(), r.segments.end(), [end](const Segment& s) { return s.end == end; }));
    }
    CHECK(r.history_end >= 0);
    CHECK(r.history_end <= n);
}

// Turn N's history is N + 1's prefix: item for item, and with the same segments.
void check_prefix(const Rendered& a, const Rendered& b) {
    const Parts& pa = parts_of(a);
    const Parts& pb = parts_of(b);
    const std::int64_t h = a.history_end;
    REQUIRE(h <= static_cast<std::int64_t>(pb.parts.size()));
    CHECK(ttiom::protocol::joined(pb).starts_with(joined(pa, 0, h)));
    CHECK(slice(pa, 0, h) == slice(pb, 0, h));
    std::vector<Segment> before;
    for (const Segment& s : a.segments) {
        if (s.end <= h) {
            before.push_back(s);
        }
    }
    REQUIRE(before.size() <= b.segments.size());
    CHECK(
        describe(before) ==
        describe({b.segments.begin(), b.segments.begin() + static_cast<std::ptrdiff_t>(before.size())}));
}

Chat chat_of(const ttiom::test::chat::Case& c) {
    Chat chat;
    chat.messages = c.messages;
    chat.mode = c.mode;
    chat.effort = c.effort;
    chat.drop_thinking = c.drop_thinking;
    return chat;
}

}  // namespace

// The suites stand outside the anonymous namespace: cppcheck 2.13 fails to parse a TEST_SUITE inside one.
TEST_SUITE("render_segments") {
    TEST_CASE("the wire names of the segment kinds") {
        CHECK(name(K::header) == "header");
        CHECK(name(K::system) == "system");
        CHECK(name(K::tools) == "tools");
        CHECK(name(K::tool_schema) == "tool_schema");
        CHECK(name(K::user) == "user");
        CHECK(name(K::tool_result) == "tool_result");
        CHECK(name(K::latest_reminder) == "latest_reminder");
        CHECK(name(K::reasoning) == "reasoning");
        CHECK(name(K::content) == "content");
        CHECK(name(K::tool_call) == "tool_call");
        CHECK(name(K::eos) == "eos");
        CHECK(name(K::turn_instruction) == "turn_instruction");
        CHECK(name(K::generation_prompt) == "generation_prompt");
    }

    TEST_CASE("system, tools and user: the Anchor after the tools") {
        Chat chat;
        chat.mode = Mode::thinking;
        chat.tools = ordered_json::array({weather(), time_tool()});
        chat.messages = {msg(Role::system, "S"), msg(Role::user, "Hi")};
        const Rendered r = render(chat);
        const auto e = check_map(
            r,
            {{K::header, BOS + SYSTEM + EFFORT_75},
             {K::system, "S", 0},
             {K::tools, TOOLS_HEAD, 0},
             {K::tool_schema, WEATHER_SCHEMA, 0, "get_weather"},
             {K::tool_schema, "\n" + TIME_SCHEMA, 0, "get_time"},
             {K::tools, TOOLS_TAIL, 0},
             {K::user, USER + "Hi", 1},
             {K::generation_prompt, ASSISTANT + "<think>"}});
        CHECK(r.anchor == e[5]);
        CHECK(r.history_end == e[6]);
        CHECK(r.message_ends == std::vector<std::int64_t>{e[5], e[6]});
    }

    TEST_CASE("request tools on an inserted empty system message") {
        Chat chat;
        chat.mode = Mode::chat;
        chat.tools = ordered_json::array({weather()});
        chat.messages = {msg(Role::user, "Hi")};
        const Rendered r = render(chat);
        const auto e = check_map(
            r,
            {{K::header, BOS},
             {K::system, SYSTEM},
             {K::tools, TOOLS_HEAD},
             {K::tool_schema, WEATHER_SCHEMA, -1, "get_weather"},
             {K::tools, TOOLS_TAIL},
             {K::user, USER + "Hi", 0},
             {K::generation_prompt, ASSISTANT + "</think>"}});
        CHECK(r.anchor == e[4]);
        CHECK(r.history_end == e[5]);
        CHECK(r.message_ends == std::vector<std::int64_t>{e[5]});
    }

    TEST_CASE("no system message and no tools: no Anchor") {
        Chat chat;
        chat.mode = Mode::chat;
        chat.messages = {msg(Role::user, "Hi")};
        const Rendered r = render(chat);
        const auto e =
            check_map(r, {{K::header, BOS}, {K::user, USER + "Hi", 0}, {K::generation_prompt, ASSISTANT + "</think>"}});
        CHECK_FALSE(r.anchor.has_value());
        CHECK(r.history_end == e[1]);
        CHECK(r.message_ends == std::vector<std::int64_t>{e[1]});
    }

    TEST_CASE("an assistant turn with reasoning, content, two calls and EOS") {
        Chat chat;
        chat.mode = Mode::thinking;
        chat.tools = ordered_json::array({weather(), time_tool()});
        Message a = msg(Role::assistant, "C");
        a.reasoning = "R";
        a.tool_calls = {call("a", "get_weather", R"({"city": "Paris"})"), call("b", "get_time", "{}")};
        chat.messages = {msg(Role::user, "Q"), a};
        const Rendered r = render(chat);
        // The inserted system message renders nothing of its own: its <｜System｜> is the header's.
        const auto e = check_map(
            r,
            {{K::header, BOS + SYSTEM + EFFORT_75},
             {K::tools, TOOLS_HEAD},
             {K::tool_schema, WEATHER_SCHEMA, -1, "get_weather"},
             {K::tool_schema, "\n" + TIME_SCHEMA, -1, "get_time"},
             {K::tools, TOOLS_TAIL},
             {K::user, USER + "Q", 0},
             {K::reasoning, ASSISTANT + "<think>R</think>", 1},
             {K::content, "C", 1},
             {K::tool_call, CALLS_OPEN + invoke("get_weather", param("city", "Paris")), 1, "get_weather"},
             {K::tool_call, "\n" + invoke("get_time", "") + CALLS_CLOSE, 1, "get_time"},
             {K::eos, EOS, 1},
             {K::generation_prompt, ASSISTANT + "<think>"}});
        CHECK(r.anchor == e[4]);
        CHECK(r.history_end == e[10]);
        CHECK(r.message_ends == std::vector<std::int64_t>{e[5], e[10]});
    }

    TEST_CASE("tool results given out of call order: render order, message indexes and tool names") {
        Chat chat;
        chat.mode = Mode::chat;
        Message a = msg(Role::assistant, "");
        a.tool_calls = {
            call("a", "get_weather", R"({"city": "Paris"})"),
            call("b", "get_time", "{}"),
            call("c", "get_weather", R"({"city": "Rome"})")};
        chat.messages = {msg(Role::user, "Q"), a, tool("c", "C"), tool("a", "A"), tool("b", "B")};
        const Rendered r = render(chat);
        const auto e = check_map(
            r,
            {{K::header, BOS},
             {K::user, USER + "Q", 0},
             {K::content, ASSISTANT + "</think>", 1},
             {K::tool_call, CALLS_OPEN + invoke("get_weather", param("city", "Paris")), 1, "get_weather"},
             {K::tool_call, "\n" + invoke("get_time", ""), 1, "get_time"},
             {K::tool_call, "\n" + invoke("get_weather", param("city", "Rome")) + CALLS_CLOSE, 1, "get_weather"},
             {K::eos, EOS, 1},
             {K::tool_result, USER + "<tool_result>A</tool_result>", 3, "get_weather"},
             {K::tool_result, "\n\n<tool_result>B</tool_result>", 4, "get_time"},
             {K::tool_result, "\n\n<tool_result>C</tool_result>", 2, "get_weather"},
             {K::generation_prompt, ASSISTANT + "</think>"}});
        CHECK_FALSE(r.anchor.has_value());
        CHECK(r.history_end == e[9]);
        CHECK(r.message_ends == std::vector<std::int64_t>{e[1], e[6], e[9], e[7], e[8]});
    }

    TEST_CASE("a tool result without a matching call names no tool") {
        Chat chat;
        chat.mode = Mode::chat;
        Message a = msg(Role::assistant, "");
        a.tool_calls = {call("a", "get_time", "{}")};
        chat.messages = {msg(Role::user, "Q"), a, tool("zz", "Z")};
        const Rendered r = render(chat);
        REQUIRE(r.segments.size() >= 2);
        const Segment& result = r.segments[r.segments.size() - 2];
        CHECK(result.kind == K::tool_result);
        CHECK(result.message == 2);
        CHECK(result.tool.empty());
    }

    TEST_CASE("merged consecutive user messages keep their own segments") {
        Chat chat;
        chat.mode = Mode::chat;
        chat.messages = {msg(Role::user, "A"), msg(Role::user, "B")};
        const Rendered r = render(chat);
        const auto e = check_map(
            r,
            {{K::header, BOS},
             {K::user, USER + "A", 0},
             {K::user, "\n\nB", 1},
             {K::generation_prompt, ASSISTANT + "</think>"}});
        CHECK_FALSE(r.anchor.has_value());
        CHECK(r.history_end == e[2]);
        CHECK(r.message_ends == std::vector<std::int64_t>{e[1], e[2]});
    }

    TEST_CASE("a user turn with no content blocks keeps its <｜User｜>") {
        Chat chat;
        chat.mode = Mode::chat;
        chat.messages = {Message{Role::user, {}}};
        const Rendered r = render(chat);
        CHECK(ttiom::protocol::joined(parts_of(r)) == BOS + USER + ASSISTANT + "</think>");
        const auto e =
            check_map(r, {{K::header, BOS}, {K::user, USER, 0}, {K::generation_prompt, ASSISTANT + "</think>"}});
        CHECK(r.history_end == e[1]);
        CHECK(r.message_ends == std::vector<std::int64_t>{e[1]});
    }

    TEST_CASE("a block-less user message merged with the next: the <｜User｜> goes with the first that renders") {
        Chat chat;
        chat.mode = Mode::chat;
        SUBCASE("then a user message with text") {
            chat.messages = {Message{Role::user, {}}, msg(Role::user, "hi")};
            const Rendered r = render(chat);
            const auto e = check_map(
                r, {{K::header, BOS}, {K::user, USER + "hi", 1}, {K::generation_prompt, ASSISTANT + "</think>"}});
            CHECK_FALSE(r.anchor.has_value());
            CHECK(r.history_end == e[1]);
            CHECK(r.message_ends == std::vector<std::int64_t>{e[0], e[1]});
        }
        SUBCASE("then another block-less one") {
            chat.messages = {Message{Role::user, {}}, Message{Role::user, {}}};
            const Rendered r = render(chat);
            const auto e =
                check_map(r, {{K::header, BOS}, {K::user, USER, 0}, {K::generation_prompt, ASSISTANT + "</think>"}});
            CHECK_FALSE(r.anchor.has_value());
            CHECK(r.history_end == e[1]);
            CHECK(r.message_ends == std::vector<std::int64_t>{e[1], e[1]});
        }
    }

    TEST_CASE("a block-less user message after sorted tool results ends where the last result does") {
        Chat chat;
        chat.mode = Mode::chat;
        Message a = msg(Role::assistant, "");
        a.tool_calls = {call("a", "get_time", "{}"), call("b", "get_time", "{}")};
        chat.messages = {msg(Role::user, "Q"), a, tool("b", "B"), tool("a", "A"), Message{Role::user, {}}};
        const Rendered r = render(chat);
        const auto e = check_map(
            r,
            {{K::header, BOS},
             {K::user, USER + "Q", 0},
             {K::content, ASSISTANT + "</think>", 1},
             {K::tool_call, CALLS_OPEN + invoke("get_time", ""), 1, "get_time"},
             {K::tool_call, "\n" + invoke("get_time", "") + CALLS_CLOSE, 1, "get_time"},
             {K::eos, EOS, 1},
             {K::tool_result, USER + "<tool_result>A</tool_result>", 3, "get_time"},
             {K::tool_result, "\n\n<tool_result>B</tool_result>", 2, "get_time"},
             {K::generation_prompt, ASSISTANT + "</think>"}});
        CHECK(r.message_ends == std::vector<std::int64_t>{e[1], e[5], e[7], e[6], e[7]});
    }

    TEST_CASE("dropped thinking without tools: the earlier turn opens with content") {
        Chat chat;
        chat.mode = Mode::thinking;
        Message a = msg(Role::assistant, "A1");
        a.reasoning = "R1";
        chat.messages = {msg(Role::user, "Q1"), a, msg(Role::user, "Q2")};
        const Rendered r = render(chat);
        const auto e = check_map(
            r,
            {{K::header, BOS + SYSTEM + EFFORT_75},
             {K::user, USER + "Q1", 0},
             {K::content, ASSISTANT + "</think>A1", 1},
             {K::eos, EOS, 1},
             {K::user, USER + "Q2", 2},
             {K::generation_prompt, ASSISTANT + "<think>"}});
        CHECK_FALSE(r.anchor.has_value());
        CHECK(r.history_end == e[4]);
        CHECK(r.message_ends == std::vector<std::int64_t>{e[1], e[3], e[4]});
    }

    TEST_CASE("chat mode: the system message holds its own <｜System｜>") {
        Chat chat;
        chat.mode = Mode::chat;
        chat.messages = {
            msg(Role::system, "S"), msg(Role::user, "Hi"), msg(Role::assistant, "A"), msg(Role::user, "Q")};
        const Rendered r = render(chat);
        const auto e = check_map(
            r,
            {{K::header, BOS},
             {K::system, SYSTEM + "S", 0},
             {K::user, USER + "Hi", 1},
             {K::content, ASSISTANT + "</think>A", 2},
             {K::eos, EOS, 2},
             {K::user, USER + "Q", 3},
             {K::generation_prompt, ASSISTANT + "</think>"}});
        CHECK(r.anchor == e[1]);
        CHECK(r.history_end == e[5]);
        CHECK(r.message_ends == std::vector<std::int64_t>{e[1], e[2], e[4], e[5]});
    }

    TEST_CASE("the turn instruction is one segment of the trailer") {
        Chat chat;
        chat.mode = Mode::chat;
        chat.response_format.kind = ResponseFormat::Kind::json_schema;
        chat.response_format.schema = ordered_json::parse(R"({"type": "object"})");
        chat.messages = {msg(Role::user, "Hi")};
        const Rendered r = render(chat);
        const auto e = check_map(
            r,
            {{K::header, BOS},
             {K::user, USER + "Hi", 0},
             {K::turn_instruction, SYSTEM + JSON_ONLY + RESPONSE_FORMAT + R"({"type": "object"})"},
             {K::generation_prompt, ASSISTANT + "</think>"}});
        CHECK_FALSE(r.anchor.has_value());
        CHECK(r.history_end == e[1]);
        CHECK(r.message_ends == std::vector<std::int64_t>{e[1]});
    }

    TEST_CASE("a closed trailing assistant message: the generation prompt after its EOS") {
        Chat chat;
        chat.mode = Mode::thinking;
        Message a = msg(Role::assistant, "A");
        a.reasoning = "T";
        chat.messages = {msg(Role::user, "Q"), a};
        const Rendered r = render(chat);
        const auto e = check_map(
            r,
            {{K::header, BOS + SYSTEM + EFFORT_75},
             {K::user, USER + "Q", 0},
             {K::reasoning, ASSISTANT + "<think>T</think>", 1},
             {K::content, "A", 1},
             {K::eos, EOS, 1},
             {K::generation_prompt, ASSISTANT + "<think>"}});
        CHECK_FALSE(r.anchor.has_value());  // the header's <｜System｜> is not a system message
        CHECK(r.history_end == e[4]);
        CHECK(r.message_ends == std::vector<std::int64_t>{e[1], e[4]});
    }

    TEST_CASE("an open prefix: no EOS and no trailer") {
        Chat chat;
        chat.mode = Mode::thinking;
        Message a = msg(Role::assistant, "The answer is");
        a.reasoning = "T";
        a.prefix = true;
        chat.messages = {msg(Role::user, "Q"), a};
        const Rendered r = render(chat);
        const auto e = check_map(
            r,
            {{K::header, BOS + SYSTEM + EFFORT_75},
             {K::user, USER + "Q", 0},
             {K::reasoning, ASSISTANT + "<think>T</think>", 1},
             {K::content, "The answer is", 1}});
        CHECK_FALSE(r.anchor.has_value());
        CHECK(r.history_end == e[3]);
        CHECK(r.message_ends == std::vector<std::int64_t>{e[1], e[3]});
    }

    TEST_CASE("a forced named call") {
        Chat chat;
        chat.mode = Mode::thinking;
        chat.tools = ordered_json::array({weather()});
        chat.messages = {msg(Role::user, "Hi")};
        chat.tool_choice = ToolChoice{ToolChoice::Kind::named, "get_weather"};

        SUBCASE("with the opener, in chat mode") {
            const Rendered r = render(chat);
            const auto e = check_map(
                r,
                {{K::header, BOS},
                 {K::system, SYSTEM},
                 {K::tools, TOOLS_HEAD},
                 {K::tool_schema, WEATHER_SCHEMA, -1, "get_weather"},
                 {K::tools, TOOLS_TAIL},
                 {K::user, USER + "Hi", 0},
                 {K::generation_prompt,
                  ASSISTANT + "</think>" + CALLS_OPEN + "<｜DSML｜ invoke name=\"get_weather\">\n"}});
            CHECK(r.anchor == e[4]);
            CHECK(r.history_end == e[5]);
            CHECK(r.message_ends == std::vector<std::int64_t>{e[5]});
        }
        SUBCASE("under constrain_calls: no opener") {
            chat.constrain_calls = true;
            const Rendered r = render(chat);
            const auto e = check_map(
                r,
                {{K::header, BOS + SYSTEM + EFFORT_75},
                 {K::tools, TOOLS_HEAD},
                 {K::tool_schema, WEATHER_SCHEMA, -1, "get_weather"},
                 {K::tools, TOOLS_TAIL},
                 {K::user, USER + "Hi", 0},
                 {K::generation_prompt, ASSISTANT + "<think>"}});
            CHECK(r.anchor == e[3]);
            CHECK(r.history_end == e[4]);
            CHECK(r.message_ends == std::vector<std::int64_t>{e[4]});
        }
    }

    TEST_CASE("a forced call after an open prefix: history ends before the ｜DSML｜ special") {
        Chat chat;
        chat.mode = Mode::thinking;
        chat.tools = ordered_json::array({weather()});
        chat.messages = {msg(Role::user, "Hi"), msg(Role::assistant, "Let me check.")};
        chat.messages.back().prefix = true;
        const std::vector<Exp> history{
            {K::header, BOS},
            {K::system, SYSTEM},
            {K::tools, TOOLS_HEAD},
            {K::tool_schema, WEATHER_SCHEMA, -1, "get_weather"},
            {K::tools, TOOLS_TAIL},
            {K::user, USER + "Hi", 0},
            {K::content, ASSISTANT + "</think>Let me check.", 1}};
        std::vector<Exp> exp = history;

        SUBCASE("required: the calls opener") {
            chat.tool_choice.kind = ToolChoice::Kind::required;
            exp.push_back({K::generation_prompt, CALLS_OPEN});
        }
        SUBCASE("named: the calls opener and the invoke") {
            chat.tool_choice = ToolChoice{ToolChoice::Kind::named, "get_weather"};
            exp.push_back({K::generation_prompt, CALLS_OPEN + "<｜DSML｜ invoke name=\"get_weather\">\n"});
        }
        const Rendered r = render(chat);
        const auto e = check_map(r, exp);
        CHECK(r.anchor == e[4]);
        CHECK(r.history_end == e[6] + 1);  // "\n\n<" is history
        CHECK(r.message_ends == std::vector<std::int64_t>{e[5], e[6]});
    }

    TEST_CASE("invariants over the oracle cases and DeepSeek's golden pairs") {
        using ttiom::test::chat::load_case;
        using ttiom::test::chat::read_file;
        std::istringstream in(read_file(TTIOM_SOURCE_DIR "/test/data/chat/encoding_cases.jsonl"));
        int n = 0;
        for (std::string line; std::getline(in, line); ++n) {
            const auto j = ordered_json::parse(line);
            CAPTURE(j.at("name").get<std::string>());
            const Chat chat = chat_of(load_case(j.at("case")));
            check_invariants(render(chat), chat.messages.size());
        }
        CHECK(n == 26);
        const std::string dir = TTIOM_SOURCE_DIR "/python/tests/client/encoding/";
        for (int g = 1; g <= 5; ++g) {
            CAPTURE(g);
            const Chat chat =
                chat_of(load_case(ordered_json::parse(read_file(dir + "test_input_" + std::to_string(g) + ".json"))));
            check_invariants(render(chat), chat.messages.size());
        }
    }

    TEST_CASE("the history of turn N is a prefix of turn N + 1") {
        Chat chat;
        chat.mode = Mode::thinking;
        SUBCASE("tools in thinking mode") {
            chat.tools = ordered_json::array({weather()});
            chat.messages = {msg(Role::system, "S"), msg(Role::user, "Q")};
            const Rendered a = render(chat);
            Message reply = msg(Role::assistant, "");
            reply.reasoning = "R";
            reply.tool_calls = {call("a", "get_weather", R"({"city": "Paris"})")};
            chat.messages.insert(chat.messages.end(), {reply, tool("a", "Sunny"), msg(Role::user, "Thanks")});
            const Rendered b = render(chat);
            check_prefix(a, b);
            check_invariants(b, chat.messages.size());
        }
        SUBCASE("no tools: the reasoning is dropped") {
            chat.messages = {msg(Role::user, "Q")};
            const Rendered a = render(chat);
            Message reply = msg(Role::assistant, "A");
            reply.reasoning = "R";
            chat.messages.insert(chat.messages.end(), {reply, msg(Role::user, "Q2")});
            const Rendered b = render(chat);
            check_prefix(a, b);
        }
        SUBCASE("a turn instruction in turn N only") {
            chat.response_format.kind = ResponseFormat::Kind::json_object;
            chat.messages = {msg(Role::user, "Q")};
            const Rendered a = render(chat);
            REQUIRE(std::any_of(
                a.segments.begin(), a.segments.end(), [](const Segment& s) { return s.kind == K::turn_instruction; }));
            chat.response_format.kind = ResponseFormat::Kind::text;
            chat.messages.insert(chat.messages.end(), {msg(Role::assistant, "{}"), msg(Role::user, "Q2")});
            const Rendered b = render(chat);
            check_prefix(a, b);
        }
    }
}
