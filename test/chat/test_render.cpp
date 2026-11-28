// SPDX-License-Identifier: Apache-2.0

// render(): the server additions, start, client text holding special-token strings, RenderError and determinism.
// Expected parts are written from the Spec's texts and encoding.py's templates.

#include <doctest/doctest.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <variant>
#include <vector>

#include "cases.hpp"
#include "chat/python_json.hpp"
#include "ttiom/chat/template.hpp"

namespace {

using namespace ttiom::chat;
using ttiom::protocol::Part;
using ttiom::protocol::Parts;
using ttiom::protocol::Special;
using ttiom::test::chat::coalesced;
using ttiom::test::chat::split;

const Special BOS{"<｜begin▁of▁sentence｜>"};
const Special EOS{"<｜end▁of▁sentence｜>"};
const Special USER{"<｜User｜>"};
const Special ASSISTANT{"<｜Assistant｜>"};
const Special SYSTEM{"<｜System｜>"};
const Special THINK{"<think>"};
const Special END_THINK{"</think>"};
const Special DSML{"｜DSML｜"};

const std::string EFFORT_75 =
    "Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n";
const std::string NO_TOOLS = "Do not call any tools in your next reply; answer directly.";
const std::string JSON_ONLY = "Reply with one valid JSON value only, with no other text and no code fences.";
const std::string RESPONSE_FORMAT =
    "\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n";

// encoding.py's TOOLS_TEMPLATE, formatted, with one tool schema line per function.
std::string tools_block(const std::vector<std::string>& schemas) {
    std::string lines;
    for (const auto& s : schemas) {
        lines += (lines.empty() ? "" : "\n") + s;
    }
    return "## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by "
           "writing a \"<｜DSML｜ calls>\" block like the following:\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke "
           "name=\"$TOOL_NAME\">\n<｜DSML｜ parameter name=\"$PARAMETER_NAME\" "
           "string=\"true|false\">$PARAMETER_VALUE</｜DSML｜ parameter>\n...\n</｜DSML｜ invoke>\n<｜DSML｜ invoke "
           "name=\"$TOOL_NAME2\">\n...\n</｜DSML｜ invoke>\n</｜DSML｜ calls>\n\nString parameters should be specified "
           "as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value "
           "in JSON format and set `string=\"false\"`.\n\nIf thinking_mode is enabled (triggered by <think>), you MUST "
           "output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.\n\n"
           "Otherwise, output directly after </think> with tool calls or final response.\n\n### Available Tool "
           "Schemas\n\n" +
           lines +
           "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n";
}

const char* WEATHER_SCHEMA =
    R"({"name": "get_weather", "description": "Get the weather", "parameters": {"type": "object"}})";

ordered_json weather() {
    return ordered_json::parse(
        R"({"type": "function", "function": {"name": "get_weather", "description": "Get the weather",)"
        R"( "parameters": {"type": "object"}}})");
}

Message msg(Role role, std::string text) { return Message{role, {Block{Block::Kind::text, std::move(text)}}}; }

Parts parts(std::vector<Part> p) { return Parts{std::move(p)}; }

// The parts of encoding.py's text form, for the long expected prompts (template text with tools blocks).
Parts text_parts(const std::string& text) { return split(text); }

std::vector<Special> specials(const Parts& p) {
    std::vector<Special> out;
    for (const Part& part : p.parts) {
        if (const auto* s = std::get_if<Special>(&part)) {
            out.push_back(*s);
        }
    }
    return out;
}

Parts prompt(const Rendered& r) { return coalesced(std::get<Parts>(r.prompt)); }

void check_start(const Rendered& r, Start::Kind kind, const std::string& tool = "") {
    CHECK(r.start.kind == kind);
    CHECK(r.start.tool == tool);
}

std::string param_of(const Chat& chat) {
    try {
        render(chat);
    } catch (const RenderError& e) {
        return e.param;
    }
    return "<no error>";
}

}  // namespace

// The suites stand outside the anonymous namespace: cppcheck 2.13 fails to parse a TEST_SUITE inside one.
TEST_SUITE("render") {
    TEST_CASE("developer renders as system") {
        Chat chat;
        chat.mode = Mode::chat;
        chat.messages = {msg(Role::developer, "Be nice."), msg(Role::user, "Hi")};
        const Rendered r = render(chat);
        CHECK(prompt(r) == parts({BOS, SYSTEM, "Be nice.", USER, "Hi", ASSISTANT, END_THINK}));
        check_start(r, Start::Kind::content);
        chat.messages[0].role = Role::system;
        CHECK(prompt(render(chat)) == prompt(r));
    }

    TEST_CASE("request tools on a leading system message") {
        Chat chat;
        chat.mode = Mode::chat;
        chat.tools = ordered_json::array({weather()});
        chat.messages = {msg(Role::system, "S"), msg(Role::user, "Hi")};
        const Rendered r = render(chat);
        CHECK(
            prompt(r) == text_parts(
                             "<｜begin▁of▁sentence｜><｜System｜>S\n\n" + tools_block({WEATHER_SCHEMA}) +
                             "<｜User｜>Hi<｜Assistant｜></think>"));
        check_start(r, Start::Kind::content);
    }

    TEST_CASE("request tools without a system message") {
        Chat chat;
        chat.mode = Mode::chat;
        chat.tools = ordered_json::array({weather()});
        chat.messages = {msg(Role::user, "Hi")};
        const Rendered c = render(chat);
        CHECK(
            prompt(c) == text_parts(
                             "<｜begin▁of▁sentence｜><｜System｜>\n\n" + tools_block({WEATHER_SCHEMA}) +
                             "<｜User｜>Hi<｜Assistant｜></think>"));
        check_start(c, Start::Kind::content);

        chat.mode = Mode::thinking;
        const Rendered r = render(chat);
        CHECK(
            prompt(r) == text_parts(
                             "<｜begin▁of▁sentence｜><｜System｜>" + EFFORT_75 + "\n\n" +
                             tools_block({WEATHER_SCHEMA}) + "<｜User｜>Hi<｜Assistant｜><think>"));
        check_start(r, Start::Kind::reasoning);
    }

    TEST_CASE("turn instructions, one at a time") {
        Chat chat;
        chat.mode = Mode::chat;
        chat.messages = {msg(Role::user, "Hi")};

        SUBCASE("tool_choice none with tools") {
            chat.messages.insert(chat.messages.begin(), msg(Role::system, "S"));
            chat.tools = ordered_json::array({weather()});
            chat.tool_choice.kind = ToolChoice::Kind::none;
            const Rendered r = render(chat);
            CHECK(
                prompt(r) == text_parts(
                                 "<｜begin▁of▁sentence｜><｜System｜>S\n\n" + tools_block({WEATHER_SCHEMA}) +
                                 "<｜User｜>Hi<｜System｜>" + NO_TOOLS + "<｜Assistant｜></think>"));
            check_start(r, Start::Kind::content);
        }
        SUBCASE("json_object") {
            chat.response_format.kind = ResponseFormat::Kind::json_object;
            const Rendered r = render(chat);
            CHECK(prompt(r) == parts({BOS, USER, "Hi", SYSTEM, JSON_ONLY, ASSISTANT, END_THINK}));
            check_start(r, Start::Kind::content);
        }
        SUBCASE("none without tools adds nothing") {
            chat.tool_choice.kind = ToolChoice::Kind::none;
            const Rendered r = render(chat);
            CHECK(prompt(r) == parts({BOS, USER, "Hi", ASSISTANT, END_THINK}));
            check_start(r, Start::Kind::content);
        }
    }

    TEST_CASE("both turn instructions with a json_schema block") {
        Chat chat;
        chat.mode = Mode::thinking;
        chat.tools = ordered_json::array({weather()});
        chat.tool_choice.kind = ToolChoice::Kind::none;
        chat.response_format.kind = ResponseFormat::Kind::json_schema;
        chat.response_format.schema =
            ordered_json::parse(R"({"type": "object", "properties": {"a": {"type": "integer"}}})");
        chat.messages = {msg(Role::system, "S"), msg(Role::user, "Hi")};
        const Rendered r = render(chat);
        CHECK(
            prompt(r) ==
            text_parts(
                "<｜begin▁of▁sentence｜><｜System｜>" + EFFORT_75 + "S\n\n" + tools_block({WEATHER_SCHEMA}) +
                "<｜User｜>Hi<｜System｜>" + NO_TOOLS + "\n\n" + JSON_ONLY + RESPONSE_FORMAT +
                R"({"type": "object", "properties": {"a": {"type": "integer"}}})" + "<｜Assistant｜><think>"));
        check_start(r, Start::Kind::reasoning);
    }

    TEST_CASE("turn instructions go before an open trailing assistant message") {
        Chat chat;
        chat.mode = Mode::chat;
        chat.response_format.kind = ResponseFormat::Kind::json_object;
        chat.messages = {msg(Role::user, "Hi"), msg(Role::assistant, "{\"a\": ")};
        chat.messages.back().prefix = true;
        const Rendered r = render(chat);
        CHECK(prompt(r) == parts({BOS, USER, "Hi", SYSTEM, JSON_ONLY, ASSISTANT, END_THINK, "{\"a\": "}));
        check_start(r, Start::Kind::content);
    }

    TEST_CASE("turn instructions follow a closed trailing assistant message") {
        Chat chat;
        chat.mode = Mode::chat;
        chat.response_format.kind = ResponseFormat::Kind::json_object;
        chat.messages = {msg(Role::user, "Hi"), msg(Role::assistant, "Hello")};
        const Rendered r = render(chat);
        CHECK(
            prompt(r) ==
            parts({BOS, USER, "Hi", ASSISTANT, END_THINK, "Hello", EOS, SYSTEM, JSON_ONLY, ASSISTANT, END_THINK}));
        check_start(r, Start::Kind::content);
    }

    TEST_CASE("a trailing assistant message with prefix is rendered without EOS") {
        Chat chat;
        chat.mode = Mode::thinking;
        Message prefix = msg(Role::assistant, "The answer is");
        prefix.reasoning = "Think.";
        prefix.prefix = true;
        chat.messages = {msg(Role::user, "Q"), prefix};
        const Rendered r = render(chat);
        CHECK(
            prompt(r) ==
            parts({BOS, SYSTEM, EFFORT_75, USER, "Q", ASSISTANT, THINK, "Think.", END_THINK, "The answer is"}));
        check_start(r, Start::Kind::content);

        chat.mode = Mode::chat;
        const Rendered c = render(chat);
        CHECK(prompt(c) == parts({BOS, USER, "Q", ASSISTANT, END_THINK, "The answer is"}));
        check_start(c, Start::Kind::content);
    }

    TEST_CASE("a trailing assistant message without prefix is closed and a new assistant turn follows") {
        Chat chat;
        chat.mode = Mode::thinking;
        Message closed = msg(Role::assistant, "The answer is");
        closed.reasoning = "Think.";
        chat.messages = {msg(Role::user, "Q"), closed};
        const Rendered r = render(chat);
        CHECK(
            prompt(r) == parts(
                             {BOS,
                              SYSTEM,
                              EFFORT_75,
                              USER,
                              "Q",
                              ASSISTANT,
                              THINK,
                              "Think.",
                              END_THINK,
                              "The answer is",
                              EOS,
                              ASSISTANT,
                              THINK}));
        check_start(r, Start::Kind::reasoning);

        chat.mode = Mode::chat;
        const Rendered c = render(chat);
        CHECK(prompt(c) == parts({BOS, USER, "Q", ASSISTANT, END_THINK, "The answer is", EOS, ASSISTANT, END_THINK}));
        check_start(c, Start::Kind::content);
    }

    TEST_CASE("forced calls render in chat mode") {
        Chat chat;
        chat.mode = Mode::thinking;
        chat.tools = ordered_json::array({weather()});
        chat.messages = {msg(Role::user, "Hi")};
        const std::string head = "<｜begin▁of▁sentence｜><｜System｜>\n\n" + tools_block({WEATHER_SCHEMA}) +
                                 "<｜User｜>Hi<｜Assistant｜></think>\n\n<｜DSML｜ calls>\n";

        chat.tool_choice.kind = ToolChoice::Kind::required;
        Rendered r = render(chat);
        CHECK(prompt(r) == text_parts(head));
        check_start(r, Start::Kind::calls);

        chat.tool_choice = ToolChoice{ToolChoice::Kind::named, "get_weather"};
        r = render(chat);
        CHECK(prompt(r) == text_parts(head + "<｜DSML｜ invoke name=\"get_weather\">\n"));
        check_start(r, Start::Kind::invoke, "get_weather");
        const Parts& p = prompt(r);
        CHECK(p.parts.back() == Part{std::string(" invoke name=\"get_weather\">\n")});
        CHECK(p.parts[p.parts.size() - 2] == Part{DSML});
    }

    TEST_CASE("a forced call follows the open assistant content") {
        Chat chat;
        chat.mode = Mode::thinking;
        chat.tools = ordered_json::array({weather()});
        chat.messages = {msg(Role::user, "Hi"), msg(Role::assistant, "Let me check.")};
        chat.messages.back().prefix = true;
        const std::string head = "<｜begin▁of▁sentence｜><｜System｜>\n\n" + tools_block({WEATHER_SCHEMA}) +
                                 "<｜User｜>Hi<｜Assistant｜></think>Let me check.\n\n<｜DSML｜ calls>\n";

        chat.tool_choice.kind = ToolChoice::Kind::required;
        Rendered r = render(chat);
        CHECK(prompt(r) == text_parts(head));
        check_start(r, Start::Kind::calls);

        chat.tool_choice = ToolChoice{ToolChoice::Kind::named, "get_weather"};
        r = render(chat);
        CHECK(prompt(r) == text_parts(head + "<｜DSML｜ invoke name=\"get_weather\">\n"));
        check_start(r, Start::Kind::invoke, "get_weather");
    }

    TEST_CASE("a forced call after a closed assistant message opens a new chat-mode turn") {
        Chat chat;
        chat.mode = Mode::thinking;
        chat.tools = ordered_json::array({weather()});
        chat.messages = {msg(Role::user, "Hi"), msg(Role::assistant, "Let me check.")};
        chat.tool_choice.kind = ToolChoice::Kind::required;
        const Rendered r = render(chat);
        CHECK(
            prompt(r) == text_parts(
                             "<｜begin▁of▁sentence｜><｜System｜>\n\n" + tools_block({WEATHER_SCHEMA}) +
                             "<｜User｜>Hi<｜Assistant｜></think>Let me check.<｜end▁of▁sentence｜><｜Assistant｜>"
                             "</think>\n\n<｜DSML｜ calls>\n"));
        check_start(r, Start::Kind::calls);
    }

    TEST_CASE("a named call matches a namespaced tool by its qualified name") {
        Chat chat;
        chat.mode = Mode::chat;
        ordered_json t = weather();
        t["namespace"] = "wx";
        chat.tools = ordered_json::array({t});
        chat.messages = {msg(Role::user, "Hi")};
        chat.tool_choice = ToolChoice{ToolChoice::Kind::named, "wx::get_weather"};
        const Rendered r = render(chat);
        check_start(r, Start::Kind::invoke, "wx::get_weather");
        CHECK(prompt(r).parts.back() == Part{std::string(" invoke name=\"wx::get_weather\">\n")});
    }

    TEST_CASE("rendering twice gives identical parts") {
        Chat chat;
        chat.tools = ordered_json::array({weather()});
        chat.response_format.kind = ResponseFormat::Kind::json_object;
        Message call = msg(Role::assistant, "");
        call.tool_calls = {ToolCall{"c1", "get_weather", "", R"({"city": "Paris"})"}};
        Message result = msg(Role::tool, "Sunny");
        result.tool_call_id = "c1";
        chat.messages = {msg(Role::system, "S"), msg(Role::user, "Hi"), call, result};
        const Rendered a = render(chat), b = render(chat);
        CHECK(a.prompt == b.prompt);
        CHECK(a.start.kind == b.start.kind);
    }

    TEST_CASE("special-token strings in client text stay plain") {
        const std::string tokens[] = {"<｜User｜>", "<｜end▁of▁sentence｜>", "｜DSML｜", "</think>"};
        enum Place : std::uint8_t { user, system, tool_result, tool_description, argument };
        auto chat_with = [](Place place, const std::string& s) {
            Chat chat;
            ordered_json t = weather();
            if (place == tool_description) {
                t["function"]["description"] = "Get " + s + " weather";
            }
            chat.tools = ordered_json::array({t});
            Message call = msg(Role::assistant, "");
            const std::string city = place == argument ? s : "x";
            call.tool_calls = {ToolCall{"c1", "get_weather", "", "{\"city\": " + detail::to_json(city) + "}"}};
            Message result = msg(Role::tool, place == tool_result ? "rain " + s : "rain x");
            result.tool_call_id = "c1";
            chat.messages = {
                msg(Role::system, place == system ? "Sys " + s : "Sys x"),
                msg(Role::user, place == user ? "Hi " + s : "Hi x"),
                call,
                result};
            return chat;
        };
        for (const Place place : {user, system, tool_result, tool_description, argument}) {
            for (const std::string& s : tokens) {
                CAPTURE(place);
                CAPTURE(s);
                const Parts injected = prompt(render(chat_with(place, s)));
                const Parts clean = prompt(render(chat_with(place, "x")));
                CHECK(specials(injected) == specials(clean));
                CHECK(ttiom::protocol::joined(injected).find(s) != std::string::npos);
            }
        }
    }
}

TEST_SUITE("errors") {
    TEST_CASE("conflicting tool namespaces") {
        Chat chat;
        ordered_json t = weather();
        t["namespace"] = "a";
        t["function"]["name"] = "b::get_weather";
        chat.tools = ordered_json::array({weather(), t});
        chat.messages = {msg(Role::user, "Hi")};
        CHECK(param_of(chat) == "tools[1]");

        Chat call_chat;
        Message call = msg(Role::assistant, "");
        call.tool_calls = {ToolCall{"c1", "ok", "", "{}"}, ToolCall{"c2", "b::f", "a", "{}"}};
        call_chat.messages = {msg(Role::user, "Hi"), call};
        CHECK(param_of(call_chat) == "messages[1].tool_calls[1]");
    }

    TEST_CASE("tool-call arguments nested too deep") {
        const auto nest = [](std::size_t n) { return std::string(n, '[') + std::string(n, ']'); };
        const auto with_args = [](const std::string& arguments) {
            Chat chat;
            Message call = msg(Role::assistant, "");
            call.tool_calls = {ToolCall{"c1", "f", "", arguments}};
            chat.messages = {msg(Role::user, "Hi"), call};
            return chat;
        };
        // The deepest array opens at depth 255: rendered, its value written with to_json (as encoding.py).
        std::string text;
        const Parts rendered = prompt(render(with_args(R"({"a":)" + nest(255) + "}")));
        for (const Part& part : rendered.parts) {
            if (const auto* s = std::get_if<std::string>(&part)) {
                text += *s;
            }
        }
        CHECK(text.find(nest(255) + "</") != std::string::npos);

        const std::string param = "messages[1].tool_calls[0].function.arguments";
        CHECK(param_of(with_args(R"({"a":)" + nest(256) + "}")) == param);
        CHECK(param_of(with_args(nest(300000))) == param);
        CHECK(param_of(with_args(ordered_json(nest(300000)).dump())) == param);  // double-encoded
    }

    TEST_CASE("'::' in a bare name") {
        Chat chat;
        ordered_json t = weather();
        t["function"]["name"] = "a::b::c";
        chat.messages = {msg(Role::system, "S"), msg(Role::user, "Hi")};
        chat.messages[0].tools = ordered_json::array({t});
        CHECK(param_of(chat) == "messages[0].tools[0]");

        chat.messages[0].tools = ordered_json::array({weather()});
        chat.tools = ordered_json::array({weather(), t});  // appended after the message's own
        CHECK(param_of(chat) == "tools[1]");

        Chat call_chat;
        Message call = msg(Role::assistant, "");
        call.tool_calls = {ToolCall{"c1", "a::b::c", "", "{}"}};
        call_chat.messages = {msg(Role::user, "Hi"), call};
        CHECK(param_of(call_chat) == "messages[1].tool_calls[0]");
    }

    TEST_CASE("'::' in a namespace") {
        Chat chat;
        ordered_json t = weather();
        t["namespace"] = "a::b";
        chat.tools = ordered_json::array({t});
        chat.messages = {msg(Role::user, "Hi")};
        CHECK(param_of(chat) == "tools[0]");
    }

    TEST_CASE("a namespace description that is not a string") {
        Chat chat;
        ordered_json t = weather();
        t["namespace"] = ordered_json::parse(R"({"name": "n", "description": 5})");
        chat.tools = ordered_json::array({t});
        chat.messages = {msg(Role::user, "Hi")};
        CHECK(param_of(chat) == "tools[0]");
    }

    TEST_CASE("tools that are not an array") {
        Chat chat;
        chat.tools = ordered_json::parse(R"({"a": {"type": "function"}})");
        chat.messages = {msg(Role::user, "Hi")};
        CHECK(param_of(chat) == "tools");
        chat.messages.insert(chat.messages.begin(), msg(Role::system, "S"));
        CHECK(param_of(chat) == "tools");

        Chat own;
        own.messages = {msg(Role::system, "S"), msg(Role::user, "Hi")};
        own.messages[0].tools = ordered_json::parse(R"({"a": 1})");
        CHECK(param_of(own) == "messages[0].tools");
        own.tools = ordered_json::array({weather()});
        CHECK(param_of(own) == "messages[0].tools");
    }

    TEST_CASE("required with no tools") {
        Chat chat;
        chat.messages = {msg(Role::user, "Hi")};
        chat.tool_choice.kind = ToolChoice::Kind::required;
        CHECK(param_of(chat) == "tool_choice");
    }

    TEST_CASE("a named tool not declared") {
        Chat chat;
        chat.tools = ordered_json::array({weather()});
        chat.messages = {msg(Role::user, "Hi")};
        chat.tool_choice = ToolChoice{ToolChoice::Kind::named, "get_time"};
        CHECK(param_of(chat) == "tool_choice");
        chat.tool_choice.name = "wx::get_weather";
        CHECK(param_of(chat) == "tool_choice");
    }

    TEST_CASE("constrain_calls: no none sentence, forced calls keep thinking mode without an opener") {
        Chat chat;
        chat.mode = Mode::thinking;
        chat.tools = ordered_json::array({weather()});
        chat.messages = {msg(Role::system, "S"), msg(Role::user, "Hi")};
        chat.constrain_calls = true;
        const std::string thinking = "<｜begin▁of▁sentence｜><｜System｜>" + EFFORT_75 + "S\n\n" +
                                     tools_block({WEATHER_SCHEMA}) + "<｜User｜>Hi<｜Assistant｜><think>";

        chat.tool_choice.kind = ToolChoice::Kind::none;
        Rendered r = render(chat);
        CHECK(prompt(r) == text_parts(thinking));
        check_start(r, Start::Kind::reasoning);

        chat.tool_choice.kind = ToolChoice::Kind::required;
        r = render(chat);
        CHECK(prompt(r) == text_parts(thinking));
        check_start(r, Start::Kind::reasoning);

        chat.tool_choice = ToolChoice{ToolChoice::Kind::named, "get_weather"};
        r = render(chat);
        CHECK(prompt(r) == text_parts(thinking));
        check_start(r, Start::Kind::reasoning);

        chat.mode = Mode::chat;
        r = render(chat);
        CHECK(
            prompt(r) == text_parts(
                             "<｜begin▁of▁sentence｜><｜System｜>S\n\n" + tools_block({WEATHER_SCHEMA}) +
                             "<｜User｜>Hi<｜Assistant｜></think>"));
        check_start(r, Start::Kind::content);

        // The forced-call errors stay.
        chat.tool_choice.name = "get_time";
        CHECK(param_of(chat) == "tool_choice");
        chat.tools = ordered_json::array();
        chat.tool_choice.kind = ToolChoice::Kind::required;
        CHECK(param_of(chat) == "tool_choice");
    }

    TEST_CASE("constrain_json: no JSON sentence; the Response Format block on an empty system message") {
        Chat chat;
        chat.mode = Mode::chat;
        chat.messages = {msg(Role::user, "Hi")};
        chat.constrain_json = true;

        chat.response_format.kind = ResponseFormat::Kind::json_object;
        Rendered r = render(chat);
        // encoding.py's system message: its content (empty), then "\n\n## Response Format:…" and the schema.
        CHECK(
            prompt(r) ==
            text_parts("<｜begin▁of▁sentence｜><｜User｜>Hi<｜System｜>\n\n## Response Format:\n\nYou MUST "
                       "strictly adhere to the following schema to reply:\n{\"type\": \"json_object\"}"
                       "<｜Assistant｜></think>"));
        check_start(r, Start::Kind::content);

        chat.response_format = {
            ResponseFormat::Kind::json_schema,
            ordered_json::parse(R"({"type": "object", "properties": {"a": {"type": "integer"}}})")};
        r = render(chat);
        CHECK(
            prompt(r) ==
            text_parts(
                "<｜begin▁of▁sentence｜><｜User｜>Hi<｜System｜>" + RESPONSE_FORMAT +
                R"({"type": "object", "properties": {"a": {"type": "integer"}}})" + "<｜Assistant｜></think>"));

        // With tools and none, the none sentence stays unless the calls are constrained too.
        chat.tools = ordered_json::array({weather()});
        chat.tool_choice.kind = ToolChoice::Kind::none;
        r = render(chat);
        CHECK(
            prompt(r) ==
            text_parts(
                "<｜begin▁of▁sentence｜><｜System｜>\n\n" + tools_block({WEATHER_SCHEMA}) + "<｜User｜>Hi<｜System｜>" +
                NO_TOOLS + RESPONSE_FORMAT + R"({"type": "object", "properties": {"a": {"type": "integer"}}})" +
                "<｜Assistant｜></think>"));
    }

    TEST_CASE("Rendered::tools: every declared tool in render order, qualified, with its parameters") {
        Chat chat;
        chat.mode = Mode::chat;
        ordered_json wx = weather();
        wx["namespace"] = "wx";
        ordered_json bare = ordered_json::parse(R"({"type": "function", "function": {"name": "now"}})");
        chat.tools = ordered_json::array({wx, bare});
        Message system = msg(Role::system, "S");
        system.tools = ordered_json::array(
            {ordered_json::parse(R"({"type": "function", "function": {"name": "sys", "parameters": {"type": "object",)"
                                 R"( "properties": {"q": {"type": "string"}}}}})")});
        chat.messages = {system, msg(Role::user, "Hi")};
        const Rendered r = render(chat);
        REQUIRE(r.tools.size() == 3);
        CHECK(r.tools[0].name == "sys");
        CHECK(
            r.tools[0].parameters ==
            ordered_json::parse(R"({"type": "object", "properties": {"q": {"type": "string"}}})"));
        CHECK(r.tools[1].name == "wx::get_weather");
        CHECK(r.tools[1].parameters == ordered_json::parse(R"({"type": "object"})"));
        CHECK(r.tools[2].name == "now");
        CHECK(r.tools[2].parameters.is_null());

        chat.tools = ordered_json::array();
        chat.messages = {msg(Role::user, "Hi")};
        CHECK(render(chat).tools.empty());
    }

    TEST_CASE("effort outside 1..100") {
        Chat chat;
        chat.messages = {msg(Role::user, "Hi")};
        chat.effort = 0;
        CHECK(param_of(chat) == "reasoning_effort");
        chat.effort = 101;
        CHECK(param_of(chat) == "reasoning_effort");
    }
}
