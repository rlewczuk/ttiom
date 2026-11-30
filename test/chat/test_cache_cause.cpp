// SPDX-License-Identifier: Apache-2.0

// classify_break (006-CACHE/BREAK-LOG/BREAK-CAUSE): each case renders two chats with chat::render and builds the
// cache_break event from them as the engine does on ByteCodec (break_event.hpp), so segment kinds and where the break
// lands are the real template's.

#include <doctest/doctest.h>

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "break_event.hpp"
#include "ttiom/chat/cache_cause.hpp"
#include "ttiom/chat/template.hpp"

namespace {

using namespace ttiom::chat;
using ttiom::protocol::CacheBreakEvent;
using ttiom::protocol::SegmentAt;
using ttiom::test::chat::break_event;
using ttiom::test::chat::break_event_generated;

const std::string EFFORT_75 =
    "Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n";

Message msg(Role role, std::string text) { return Message{role, {Block{Block::Kind::text, std::move(text)}}}; }

Chat chat_of(std::vector<Message> messages) {
    Chat c;
    c.messages = std::move(messages);
    return c;
}

Message assistant(std::string content, std::optional<std::string> reasoning = std::nullopt) {
    Message m = msg(Role::assistant, std::move(content));
    m.reasoning = std::move(reasoning);
    return m;
}

Message tool(std::string id, std::string text) {
    Message m = msg(Role::tool, std::move(text));
    m.tool_call_id = std::move(id);
    return m;
}

Message calling(std::string arguments, std::optional<std::string> reasoning = std::nullopt) {
    Message m{Role::assistant};
    m.reasoning = std::move(reasoning);
    m.tool_calls.push_back(ToolCall{"c1", "get_weather", "", std::move(arguments)});
    return m;
}

ordered_json function_tool(const std::string& name, const std::string& description) {
    return ordered_json{
        {"type", "function"},
        {"function", {{"name", name}, {"description", description}, {"parameters", {{"type", "object"}}}}}};
}
ordered_json weather(const std::string& description = "Get the weather") {
    return function_tool("get_weather", description);
}
ordered_json time_tool() { return function_tool("get_time", "Get the time"); }
ordered_json read_tool() { return function_tool("read_file", "Read a file"); }

// A system message holding the request tools, and a user turn.
Rendered with_tools(std::vector<ordered_json> tools) {
    Chat c = chat_of({msg(Role::system, "You are helpful."), msg(Role::user, "Hi")});
    c.tools = ordered_json(std::move(tools));
    return render(c);
}

Chat no_drop(std::vector<Message> messages) {
    Chat c = chat_of(std::move(messages));
    c.drop_thinking = false;
    return c;
}

Chat tool_chat(std::vector<Message> messages) {
    Chat c = chat_of(std::move(messages));
    c.tools = ordered_json::array({weather()});
    return c;
}

const std::string LONG_1(80, 'a');
const std::string LONG_2(80, 'b');
const std::string LONG_3 = "Tell me, in a few sentences and plain words, how the cache of this server works.";

std::string cause(const CacheBreakEvent& e, const Rendered& new_render) {
    const BreakCause c = classify_break(e, new_render);
    return std::string(name(c.kind)) + (c.detail.empty() ? "" : "/" + c.detail);
}

TEST_CASE("classify_break: name gives every enumerator's name") {
    const std::vector<std::pair<CauseKind, std::string>> all{
        {CauseKind::tools_added, "tools_added"},
        {CauseKind::tools_removed, "tools_removed"},
        {CauseKind::tools_reordered, "tools_reordered"},
        {CauseKind::tools_edited, "tools_edited"},
        {CauseKind::system_edited, "system_edited"},
        {CauseKind::reasoning_dropped, "reasoning_dropped"},
        {CauseKind::reasoning_changed, "reasoning_changed"},
        {CauseKind::tool_args_reserialized, "tool_args_reserialized"},
        {CauseKind::tool_result_edited, "tool_result_edited"},
        {CauseKind::instruction_moved, "instruction_moved"},
        {CauseKind::history_compacted, "history_compacted"},
        {CauseKind::message_inserted, "message_inserted"},
        {CauseKind::message_removed, "message_removed"},
        {CauseKind::side_request, "side_request"},
        {CauseKind::token_merge, "token_merge"},
        {CauseKind::unknown, "unknown"},
    };
    for (const auto& [kind, text] : all) {
        CHECK(name(kind) == text);
    }
}

TEST_CASE("classify_break: no segment on a side, or an index out of the render's range, is unknown") {
    const Rendered r = render(chat_of({msg(Role::user, "Hello")}));
    CacheBreakEvent e;
    SegmentAt at{0, 0, 3};
    at.kind = "user";
    SUBCASE("neither side") { CHECK(cause(e, r) == "unknown"); }
    SUBCASE("old side only") {
        e.old_side.segment = at;
        CHECK(cause(e, r) == "unknown");
    }
    SUBCASE("new side only") {
        e.new_side.segment = at;
        CHECK(cause(e, r) == "unknown");
    }
    SUBCASE("index out of range") {
        e.old_side.segment = at;
        at.index = static_cast<std::int64_t>(r.segments.size());
        e.new_side.segment = at;
        CHECK(cause(e, r) == "unknown");
        at.index = -1;
        e.new_side.segment = at;
        CHECK(cause(e, r) == "unknown");
    }
    SUBCASE("offsets past the texts") {
        e.old_side.segment = at;
        e.new_side.segment = at;
        e.old_side.char_offset = e.new_side.char_offset = 1000;
        e.old_side.token_offset = e.new_side.token_offset = 1000;
        CHECK(cause(e, r) == "unknown");
    }
}

TEST_CASE("break_event: a user text edit gives B, offsets and the message's entries") {
    const Rendered old_r = render(chat_of({msg(Role::user, "Hello world")}));
    const Rendered new_r = render(chat_of({msg(Role::user, "Hello there")}));
    const CacheBreakEvent e = break_event(old_r, new_r);
    // header: BOS, <｜System｜>, the effort text; then <｜User｜> and "Hello ".
    const auto header = static_cast<std::int64_t>(2 + EFFORT_75.size());
    CHECK(e.offset == header + 1 + 6);
    CHECK(e.before.ends_with(EFFORT_75 + "<｜User｜>Hello "));
    CHECK(e.old_side.after.starts_with("world<｜Assistant｜><think>"));
    CHECK(e.new_side.after.starts_with("there<｜Assistant｜><think>"));
    CHECK(e.old_side.tokens == e.offset + 5 + 2);
    CHECK(e.dropped_tokens == 7);
    REQUIRE(e.old_side.segment);
    CHECK(e.old_side.segment->kind == "user");
    CHECK(e.old_side.segment->index == 1);
    CHECK(e.old_side.segment->start == header);
    CHECK(e.old_side.segment->message == 0);
    CHECK(e.old_side.token_offset == 7);
    CHECK(e.old_side.char_offset == 8 + 6);  // <｜User｜> is 8 code points
    REQUIRE(e.new_side.segments.size() == 2);
    CHECK(e.new_side.segments[0].kind == "user");
    CHECK(e.new_side.segments[1].kind == "generation_prompt");
    CHECK(!e.new_side.segments[1].message);
    CHECK(!e.generated_span);
}

TEST_CASE("break_event: a merge across a message join puts B at the merged token, in the next message's segment") {
    const Rendered old_r = render(chat_of({msg(Role::user, "x.")}));
    const Rendered new_r = render(chat_of({msg(Role::user, "x."), msg(Role::user, "Hi")}));
    const CacheBreakEvent e = break_event(old_r, new_r, {".\n\n"});
    CHECK(e.before.ends_with("<｜User｜>x"));
    CHECK(e.old_side.after.starts_with(".<｜Assistant｜>"));
    CHECK(e.new_side.after.starts_with(".\n\nHi<｜Assistant｜>"));
    REQUIRE(e.old_side.segment);
    CHECK(e.old_side.segment->kind == "user");
    CHECK(e.old_side.segment->message == 0);
    CHECK(e.old_side.token_offset == 2);  // <｜User｜>, x
    REQUIRE(e.new_side.segment);
    CHECK(e.new_side.segment->kind == "user");
    CHECK(e.new_side.segment->message == 1);
    CHECK(e.new_side.token_offset == 0);
    CHECK(e.new_side.char_offset == 0);
    // Without merges the join adds bytes after the shared ".": B is past it, at the old side's <｜Assistant｜>.
    CHECK(break_event(old_r, new_r).old_side.after.starts_with("<｜Assistant｜>"));
}

TEST_CASE("classify_break: tools added, removed, reordered and edited") {
    CHECK(
        cause(
            break_event(with_tools({weather(), time_tool()}), with_tools({weather(), time_tool(), read_tool()})),
            with_tools({weather(), time_tool(), read_tool()})) == "tools_added");
    const Rendered prepended = with_tools({read_tool(), weather(), time_tool()});
    CHECK(cause(break_event(with_tools({weather(), time_tool()}), prepended), prepended) == "tools_added");
    const Rendered two = with_tools({weather(), time_tool()});
    CHECK(cause(break_event(with_tools({weather(), time_tool(), read_tool()}), two), two) == "tools_removed");
    const Rendered swapped = with_tools({time_tool(), weather()});
    CHECK(cause(break_event(two, swapped), swapped) == "tools_reordered");
    const Rendered edited = with_tools({weather("Get the forecast"), time_tool()});
    CHECK(cause(break_event(two, edited), edited) == "tools_edited");
}

// Regression (BREAK-CAUSE r-001 R1-1): with no system message the request tools sit on no message, so `segments`
// once held only the holding tool and the next entry, and a name further on looked added.
TEST_CASE("classify_break: tools reordered and removed with no system message") {
    const auto only_user = [](std::vector<ordered_json> tools) {
        Chat c = chat_of({msg(Role::user, "Hi")});
        c.tools = ordered_json(std::move(tools));
        return render(c);
    };
    const ordered_json list = function_tool("list_dir", "List a directory");
    const Rendered abc = only_user({weather(), time_tool(), read_tool()});
    const Rendered cab = only_user({read_tool(), weather(), time_tool()});
    const CacheBreakEvent reordered = break_event(abc, cab);
    REQUIRE(reordered.old_side.segment);
    CHECK(reordered.old_side.segment->kind == "tool_schema");
    CHECK_FALSE(reordered.old_side.segment->message);
    CHECK(cause(reordered, cab) == "tools_reordered");
    const Rendered acd = only_user({weather(), read_tool(), list});
    CHECK(cause(break_event(only_user({weather(), time_tool(), read_tool(), list}), acd), acd) == "tools_removed");
}

TEST_CASE("classify_break: system edited, its timestamp and the effort") {
    const auto sys = [](const std::string& text) {
        return render(chat_of({msg(Role::system, text), msg(Role::user, "Hi")}));
    };
    const Rendered terse = sys("You are terse.");
    CHECK(cause(break_event(sys("You are helpful."), terse), terse) == "system_edited");
    const Rendered later = sys("Now: 2026-11-29T11:30:00Z. Be brief.");
    CHECK(cause(break_event(sys("Now: 2026-11-28T10:00:00Z. Be brief."), later), later) == "system_edited/timestamp");
    Chat c = chat_of({msg(Role::user, "Hi")});
    const Rendered e75 = render(c);
    c.effort = 70;
    const Rendered e70 = render(c);
    CHECK(cause(break_event(e75, e70), e70) == "system_edited/effort");
    c.effort = 100;
    const Rendered e100 = render(c);
    CHECK(cause(break_event(e75, e100), e100) == "system_edited/effort");
}

TEST_CASE("classify_break: reasoning dropped, in history and in a generated span") {
    // History: drop_thinking removes the reasoning once a new user turn follows.
    const Rendered before = render(chat_of({msg(Role::user, "Q1"), assistant("A1", "R1")}));
    const Rendered after = render(chat_of({msg(Role::user, "Q1"), assistant("A1", "R1"), msg(Role::user, "Q2")}));
    CHECK(cause(break_event(before, after), after) == "reasoning_dropped");
    // Generated: the client returns the answer without its reasoning.
    const Rendered prompt = render(no_drop({msg(Role::user, "Q1")}));
    const Rendered next = render(no_drop({msg(Role::user, "Q1"), assistant("A1"), msg(Role::user, "Q2")}));
    const CacheBreakEvent e = break_event_generated(prompt, "R1</think>A1<｜end▁of▁sentence｜>", next);
    REQUIRE(e.old_side.segment);
    CHECK(e.old_side.segment->kind == "generated");
    CHECK(cause(e, next) == "reasoning_dropped");
}

TEST_CASE("classify_break: reasoning changed, in history and in a generated span") {
    const Rendered before = render(no_drop({msg(Role::user, "Q1"), assistant("A1", "Let me think A.")}));
    const Rendered after =
        render(no_drop({msg(Role::user, "Q1"), assistant("A1", "Let me think B."), msg(Role::user, "Q2")}));
    CHECK(cause(break_event(before, after), after) == "reasoning_changed");
    const Rendered prompt = render(no_drop({msg(Role::user, "Q1")}));
    const CacheBreakEvent e = break_event_generated(prompt, "Let me think A.</think>A1<｜end▁of▁sentence｜>", after);
    CHECK(e.generated_span);
    CHECK(cause(e, after) == "reasoning_changed");
}

TEST_CASE("classify_break: tool arguments re-serialized, in history and in a generated span") {
    // History: the client's 1.0 re-serialized as 1 by its JSON library; equal JSON values.
    const auto history = [](const std::string& args) {
        return render(tool_chat({msg(Role::system, "S"), msg(Role::user, "Q1"), calling(args, "R"), tool("c1", "ok")}));
    };
    const Rendered one = history(R"({"n": 1})");
    CHECK(cause(break_event(history(R"({"n": 1.0})"), one), one) == "tool_args_reserialized");
    // Generated: the model wrote [1,2], the template renders [1, 2].
    const Rendered prompt = render(tool_chat({msg(Role::system, "S"), msg(Role::user, "Q1")}));
    const std::string completion =
        "Hmm.</think>\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n<｜DSML｜ parameter name=\"days\" "
        "string=\"false\">[1,2]</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls><｜end▁of▁sentence｜>";
    const Rendered next = render(tool_chat(
        {msg(Role::system, "S"), msg(Role::user, "Q1"), calling(R"({"days": [1,2]})", "Hmm."), tool("c1", "ok")}));
    const CacheBreakEvent e = break_event_generated(prompt, completion, next);
    REQUIRE(e.old_side.segment);
    CHECK(e.old_side.segment->kind == "generated");
    CHECK(e.new_side.segment->kind == "tool_call");
    CHECK(cause(e, next) == "tool_args_reserialized");
}

TEST_CASE("classify_break: tool arguments re-sent with their keys in another order are re-serialized") {
    const auto history = [](const std::string& args) {
        return render(tool_chat({msg(Role::system, "S"), msg(Role::user, "Q1"), calling(args, "R"), tool("c1", "ok")}));
    };
    const Rendered reordered = history(R"({"days": [1, 2], "city": "Oslo"})");
    CHECK(
        cause(break_event(history(R"({"city": "Oslo", "days": [1,2]})"), reordered), reordered) ==
        "tool_args_reserialized");
    // Another value is not a re-serialization.
    const Rendered other = history(R"({"days": [1, 2], "city": "Rome"})");
    CHECK(cause(break_event(history(R"({"city": "Oslo", "days": [1,2]})"), other), other) != "tool_args_reserialized");
}

TEST_CASE("classify_break: a parallel call dropped or added after a whole earlier one is not re-serialized") {
    // B lies after the first invoke, which both sides share whole in before: its parameters are no evidence.
    const auto history = [](bool both) {
        Message m{Role::assistant};
        m.reasoning = "R";
        m.tool_calls.push_back(ToolCall{"c1", "get_time", "", R"({"city": "Rome"})"});
        if (both) {
            m.tool_calls.push_back(ToolCall{"c2", "get_weather", "", R"({"city": "Rome"})"});
        }
        Chat c = chat_of({msg(Role::system, "S"), msg(Role::user, "Q1"), m, tool("c1", "noon")});
        if (both) {
            c.messages.push_back(tool("c2", "sunny"));
        }
        c.tools = ordered_json::array({weather(), time_tool()});
        return render(c);
    };
    const Rendered two = history(true), one = history(false);
    const CacheBreakEvent dropped = break_event(two, one), added = break_event(one, two);
    REQUIRE(dropped.new_side.segment);
    CHECK(dropped.new_side.segment->kind == "tool_call");
    CHECK(cause(dropped, one) != "tool_args_reserialized");
    REQUIRE(added.new_side.segment);
    CHECK(added.new_side.segment->kind == "tool_call");
    CHECK(cause(added, two) != "tool_args_reserialized");
}

TEST_CASE("classify_break: the same arguments to another tool are not re-serialized") {
    const auto history = [](const std::string& name) {
        Message m{Role::assistant};
        m.reasoning = "R";
        m.tool_calls.push_back(ToolCall{"c1", name, "", R"({"city": "Rome"})"});
        Chat c = chat_of({msg(Role::system, "S"), msg(Role::user, "Q1"), m, tool("c1", "ok")});
        c.tools = ordered_json::array({weather(), time_tool()});
        return render(c);
    };
    const Rendered time = history("get_time");
    CHECK(cause(break_event(history("get_weather"), time), time) != "tool_args_reserialized");
}

TEST_CASE("classify_break: tool result edited, and pruned") {
    const auto result = [](const std::string& text) {
        return render(tool_chat({msg(Role::system, "S"), msg(Role::user, "Q1"), calling("{}"), tool("c1", text)}));
    };
    const std::string full = "The weather is sunny and warm today, " + LONG_1 + ", with a light breeze.";
    const Rendered edited = result("The weather is sunny and cold today, " + LONG_1 + ", with a light breeze.");
    CHECK(cause(break_event(result(full), edited), edited) == "tool_result_edited");
    const Rendered pruned = result("[pruned]");
    CHECK(cause(break_event(result(full), pruned), pruned) == "tool_result_edited/pruned");
}

TEST_CASE("classify_break: a turn instruction moved, before a message that could be inserted (Order)") {
    const auto json_reply = [](std::vector<Message> messages) {
        Chat c = chat_of(std::move(messages));
        c.response_format.kind = ResponseFormat::Kind::json_object;
        return render(c);
    };
    const Rendered before = json_reply({msg(Role::system, "S"), msg(Role::user, "Q1")});
    const Rendered after =
        json_reply({msg(Role::system, "S"), msg(Role::user, "Q1"), assistant("{}"), msg(Role::user, "Q2")});
    CacheBreakEvent e = break_event(before, after);
    CHECK(cause(e, after) == "instruction_moved");
    // B is at a message start and the old text occurs later in the new render: message_inserted fits too.
    e.old_side.segment->kind = "user";
    CHECK(cause(e, after) == "message_inserted");
}

TEST_CASE("classify_break: history compacted, and truncated") {
    const Message sys = msg(Role::system, "S");
    const Rendered old_r = render(chat_of(
        {sys,
         msg(Role::user, LONG_1),
         assistant(LONG_2),
         msg(Role::user, "Q2"),
         assistant("A2"),
         msg(Role::user, "Q3")}));
    const Rendered summary =
        render(chat_of({sys, msg(Role::user, "Summary of the talk so far."), assistant("Ok."), msg(Role::user, "Q3")}));
    CHECK(cause(break_event(old_r, summary), summary) == "history_compacted");
    const Rendered dropped = render(chat_of({sys, msg(Role::user, "Q2"), assistant("A2"), msg(Role::user, "Q3")}));
    CHECK(cause(break_event(old_r, dropped), dropped) == "history_compacted/truncated");
}

// 006-CACHE/BREAK-CAUSE-SIDE-REQUEST shape 3 (omp's compaction): the first user message now holds the summary, and
// its date moved on, so B lies a few tokens into it.
TEST_CASE("classify_break: history compacted inside the first message, at its date") {
    const Message sys = msg(Role::system, "S");
    const auto first = [](const std::string& date, const std::string& dir) {
        return "Today: " + date + "; current working directory: '" + dir + "'.\n\n";
    };
    const Rendered old_r = render(chat_of(
        {sys,
         msg(Role::user, first("2026-11-29", "/repo") + "Task 1 " + LONG_1),
         assistant(LONG_2),
         msg(Role::user, "Q2"),
         assistant("A2"),
         msg(Role::user, "Q3")}));
    const auto compacted = [&](const std::string& date, const std::string& dir) {
        return render(
            chat_of({sys, msg(Role::user, first(date, dir) + "Context replaced: a summary."), msg(Role::user, "Q3")}));
    };
    const Rendered next_day = compacted("2026-11-30", "/repo");
    const CacheBreakEvent e = break_event(old_r, next_day);
    REQUIRE(e.old_side.segment);
    CHECK(e.old_side.segment->message == 1);
    CHECK(e.old_side.char_offset > 8);  // inside the message, past <｜User｜>
    CHECK(e.new_side.after.starts_with("30;"));
    CHECK(cause(e, next_day) == "history_compacted/timestamp");
    const Rendered other_dir = compacted("2026-11-29", "/src");
    CHECK(cause(break_event(old_r, other_dir), other_dir) == "history_compacted");
}

TEST_CASE("classify_break: a message inserted, and removed") {
    const Message sys = msg(Role::system, "S");
    const Rendered short_r = render(chat_of({sys, msg(Role::user, "Q1"), assistant("A1"), msg(Role::user, LONG_3)}));
    const Rendered long_r = render(chat_of(
        {sys,
         msg(Role::user, "Q1"),
         assistant("A1"),
         msg(Role::user, "Q2"),
         assistant("A2"),
         msg(Role::user, LONG_3)}));
    CHECK(cause(break_event(short_r, long_r), long_r) == "message_inserted");
    CHECK(cause(break_event(long_r, short_r), short_r) == "message_removed");
}

TEST_CASE("classify_break: a user text edited mid-message is unknown") {
    const Rendered old_r = render(chat_of({msg(Role::user, "Hello world")}));
    const Rendered new_r = render(chat_of({msg(Role::user, "Hello there")}));
    CHECK(cause(break_event(old_r, new_r), new_r) == "unknown");
}

// 006-CACHE/FORK-USER-JOIN-TOKEN-MERGE: a fork at a user entry appends a user message after it; the render joins them
// with "\n\n", and the tokenizer merges the earlier message's last "." with it (the E2E record's shape).
const std::string READ = "Read the file and explain what the SSD Tier stores.";
const std::string SCRIPTED = "This is a scripted test of the fork.";

TEST_CASE("classify_break: a token merged across a message join is token_merge") {
    const Rendered old_r =
        render(chat_of({msg(Role::user, "Q"), assistant("A"), msg(Role::user, READ), assistant("It stores blocks.")}));
    const Rendered new_r =
        render(chat_of({msg(Role::user, "Q"), assistant("A"), msg(Role::user, READ), msg(Role::user, SCRIPTED)}));
    // The E2E record was a fork, a branch event; on a break event this shape is a side Request's (side_request).
    CacheBreakEvent e = break_event(old_r, new_r, {".\n\n"});
    e.kind = "branch";
    REQUIRE(e.old_side.segment);
    CHECK(e.old_side.segment->kind == "user");
    CHECK(e.old_side.segment->message == 2);
    CHECK(e.old_side.token_offset > 0);
    REQUIRE(e.new_side.segment);
    CHECK(e.new_side.segment->kind == "user");
    CHECK(e.new_side.segment->message == 3);
    CHECK(e.new_side.token_offset == 0);
    CHECK(e.new_side.char_offset == 0);
    CHECK(e.new_side.after.starts_with(".\n\n" + SCRIPTED));
    CHECK(cause(e, new_r) == "token_merge");
    // Without the merge, B is past the shared ".", where the old side's assistant turn starts: the cause it got before.
    CacheBreakEvent unmerged = break_event(old_r, new_r);
    unmerged.kind = "branch";
    CHECK(cause(unmerged, new_r) == "reasoning_dropped");
}

TEST_CASE("classify_break: a tool result's end merged with the user message after it is token_merge") {
    const auto chat = [](Message last) {
        return render(
            tool_chat({msg(Role::system, "S"), msg(Role::user, "Q1"), calling("{}"), tool("c1", "ok"), last}));
    };
    const Rendered old_r = chat(assistant("Done."));
    const Rendered new_r = chat(msg(Role::user, "Next."));
    CacheBreakEvent e = break_event(old_r, new_r, {"</tool_result>\n\n"});
    e.kind = "branch";  // the E2E record was a fork
    REQUIRE(e.old_side.segment);
    CHECK(e.old_side.segment->kind == "tool_result");
    REQUIRE(e.new_side.segment);
    CHECK(e.new_side.segment->kind == "user");
    CHECK(e.new_side.token_offset == 0);
    CHECK(cause(e, new_r) == "token_merge");
}

TEST_CASE("classify_break: a merge with no message join after B is not token_merge") {
    const Rendered old_r = render(chat_of({msg(Role::user, "Q"), assistant("A"), msg(Role::user, READ)}));
    const Rendered new_r = render(chat_of({msg(Role::user, "Q"), assistant("A"), msg(Role::user, READ + "\n\nPS")}));
    const CacheBreakEvent e = break_event(old_r, new_r, {".\n\n"});
    CHECK(e.new_side.after.starts_with(".\n\nPS"));
    CHECK(cause(e, new_r) == "unknown");
}

// 006-CACHE/BREAK-CAUSE-SIDE-REQUEST: a side Request (opencode's checkpoint, omp's handoff) on the Entry's own key.
// Shape 1, its own record: the history less the newest turn pair, plus one user message.
const std::string SUMMARIZE = "Update the existing checkpoint in the conversation above.";

CacheBreakEvent as_branch(CacheBreakEvent e) {
    e.kind = "branch";
    return e;
}

TEST_CASE("classify_break: a side Request dropping the newest turn pair for a user message is side_request") {
    const Message sys = msg(Role::system, "S");
    const Rendered old_r = render(tool_chat({sys, msg(Role::user, "Q1."), calling("{}"), tool("c1", "ok")}));
    const Rendered side = render(tool_chat({sys, msg(Role::user, "Q1."), msg(Role::user, SUMMARIZE)}));
    const CacheBreakEvent e = break_event(old_r, side);
    REQUIRE(e.old_side.segment);
    CHECK(e.old_side.segment->message == 2);
    CHECK(cause(e, side) == "side_request");
    // The merge shift: B a token earlier, at the "." that ends the previous message on the old side.
    const CacheBreakEvent merged = break_event(old_r, side, {".\n\n"});
    REQUIRE(merged.old_side.segment);
    CHECK(merged.old_side.segment->message == 1);
    CHECK(merged.old_side.segment->kind == "user");
    CHECK(cause(merged, side) == "side_request");
    // A tool result's end merged with the summarize message's join.
    const Rendered longer = render(tool_chat(
        {sys, msg(Role::user, "Q1."), calling("{}"), tool("c1", "ok"), calling(R"({"n": 2})"), tool("c1", "ok2")}));
    const Rendered after_result =
        render(tool_chat({sys, msg(Role::user, "Q1."), calling("{}"), tool("c1", "ok"), msg(Role::user, SUMMARIZE)}));
    const CacheBreakEvent joined = break_event(longer, after_result, {"</tool_result>", "</tool_result>\n\n"});
    REQUIRE(joined.old_side.segment);
    CHECK(joined.old_side.segment->kind == "tool_result");
    CHECK(cause(joined, after_result) == "side_request");
    // A fork (a branch event) of the same shape is not.
    CHECK(cause(as_branch(e), side) != "side_request");
    CHECK(cause(as_branch(merged), side) != "side_request");
}

// Shape 2, the next main turn: the reference is the side Request's head, its last user message of instructions and the
// summary generated after it; the new prompt replaces or cuts that message.
TEST_CASE("classify_break: the turn after a side Request is side_request/branch") {
    const Message sys = msg(Role::system, "S");
    const std::string HANDOFF = "Write a handoff document for another instance of yourself.";
    const std::string summary = "R</think>## Goal\n" + LONG_2 + "<｜end▁of▁sentence｜>";
    const auto chat = [&](std::vector<Message> tail) {
        std::vector<Message> m{sys, msg(Role::user, "Q1."), calling("{}"), tool("c1", "ok")};
        m.insert(m.end(), tail.begin(), tail.end());
        return render(tool_chat(std::move(m)));
    };
    SUBCASE("B at the message start") {
        const Rendered side = chat({assistant("Done."), msg(Role::user, HANDOFF)});
        const Rendered next = chat({assistant("Done."), msg(Role::user, "Task 2: fix the parser.")});
        const CacheBreakEvent e = break_event_generated(side, summary, next);
        REQUIRE(e.old_side.segment);
        CHECK(e.old_side.segment->kind == "user");
        CHECK(e.old_side.char_offset == 8);  // <｜User｜>
        CHECK(cause(e, next) == "side_request/branch");
        CHECK(cause(as_branch(e), next) == "history_compacted");  // what it read before
        // With no generation after the reference's last message, an edited last message is not a side Request's.
        CHECK(cause(break_event(side, next), next) != "side_request/branch");
    }
    SUBCASE("B inside the message") {
        const Rendered side = chat({msg(Role::user, "Today: x.\n\n" + HANDOFF)});
        const Rendered next = chat({msg(Role::user, "Today: x.")});
        const CacheBreakEvent e = break_event_generated(side, summary, next);
        REQUIRE(e.old_side.segment);
        CHECK(e.old_side.segment->kind == "user");
        CHECK(e.old_side.char_offset > 8);
        CHECK(cause(e, next) == "side_request/branch");
        CHECK(cause(as_branch(e), next) != "side_request/branch");
    }
    SUBCASE("the full history continued past the reference's last turn (opencode)") {
        const Rendered side = chat({msg(Role::user, HANDOFF)});
        const Rendered next = chat({calling(R"({"n": 2})"), tool("c1", "ok2"), msg(Role::user, "Q2.")});
        const CacheBreakEvent e = break_event_generated(side, summary, next);
        REQUIRE(e.old_side.segment);
        CHECK(e.old_side.segment->kind == "user");
        CHECK(e.old_side.token_offset == 0);
        CHECK(cause(e, next) == "side_request/branch");
    }
}

}  // namespace
