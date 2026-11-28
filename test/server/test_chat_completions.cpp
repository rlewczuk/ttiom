// SPDX-License-Identifier: Apache-2.0

// 003-SERVER/CHAT-COMPLETIONS: suite chat_completions holds the unit cases (the request parser row by row, the
// chunks and the chat.completion as golden JSON) and the Models routes; suite chat_completions_e2e runs the real
// run() on the fake engine over a loopback socket (happy paths, keep-alives, the error table) and three cases on
// build/ttiom --fake-backend.

#include "server/chat_completions.hpp"

#include <doctest/doctest.h>

#include <chrono>
#include <map>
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
#include "test_client.hpp"

using namespace std::chrono_literals;
using nlohmann::json;
using nlohmann::ordered_json;
using ttiom::test::server::call;
using ttiom::test::server::cat;
using ttiom::test::server::check_abort;
using ttiom::test::server::check_error;
using ttiom::test::server::ClientResponse;
using ttiom::test::server::close_calls;
using ttiom::test::server::EOS;
using ttiom::test::server::InProcess;
using ttiom::test::server::nest;
using ttiom::test::server::open_calls;
using ttiom::test::server::parse_sse;
using ttiom::test::server::request;
using ttiom::test::server::roundtrip;
using ttiom::test::server::script;
using ttiom::test::server::send_and_close;
using ttiom::test::server::slack;
using ttiom::test::server::TestClient;
using ttiom::test::server::wait_healthy;
namespace srv = ttiom::server;
namespace gen = ttiom::server::generation;
namespace cc = ttiom::server::chat_completions;

namespace {

// ---- unit helpers ----

json base(const json& extra = json::object()) {
    json b{{"model", "m"}, {"messages", {{{"role", "user"}, {"content", "Hi"}}}}};
    b.merge_patch(extra);
    return b;
}

cc::WireRequest ok(const json& body) {
    auto x = cc::parse_request(body.dump());
    if (const auto* e = std::get_if<gen::ApiError>(&x)) {
        FAIL("parse failed: " << e->code << " " << e->param.value_or("") << ": " << e->message);
    }
    return std::get<cc::WireRequest>(std::move(x));
}
gen::ApiError bad_text(const std::string& body) {
    auto x = cc::parse_request(body);
    REQUIRE(std::holds_alternative<gen::ApiError>(x));
    return std::get<gen::ApiError>(x);
}
gen::ApiError bad(const json& body) { return bad_text(body.dump()); }

void check_400(const gen::ApiError& e, const std::string& code, const std::optional<std::string>& param) {
    CHECK(e.status == 400);
    CHECK(e.type == "invalid_request_error");
    CHECK(e.code == code);
    CHECK(e.param == param);
    CHECK(!e.message.empty());
}

// A body with one message (replacing the default).
json with_messages(const json& messages, const json& extra = json::object()) {
    json b = base(extra);
    b["messages"] = messages;
    return b;
}

const std::string fn_tool = R"({"type":"function","function":{"name":"f","parameters":{"type":"object"}}})";

// ---- e2e helpers ----

const std::string model_id = "deepseek-v4.1-flash";

json chat(const std::string& text, const json& extra = json::object()) {
    json b{{"model", model_id}, {"messages", {{{"role", "user"}, {"content", text}}}}};
    b.merge_patch(extra);
    return b;
}
ClientResponse post_chat(std::uint16_t port, const json& body, const std::string& extra = "") {
    return roundtrip(port, request("POST", "/v1/chat/completions", body.dump(), extra));
}
// A streaming Request that fails after the headers: the response, and whether the connection then closed.
ClientResponse post_chat_failing(std::uint16_t port, const json& body) {
    return roundtrip(port, request("POST", "/v1/chat/completions", body.dump()), 5s, true);
}

const json chat_mode = {{"thinking", {{"type", "disabled"}}}};
const json streaming = {{"stream", true}};
const json with_usage = {{"stream", true}, {"stream_options", {{"include_usage", true}}}};

const json tools_fg = json::parse(
    R"([{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{"k":{"type":"string"}}}}},
        {"type":"function","function":{"name":"g","parameters":{"type":"object","properties":{"k":{"type":"string"}}}}},
        {"type":"custom","custom":{"name":"patch","description":"Apply a patch"}}])");

struct Stream {
    std::vector<json> chunks;  // every data payload but [DONE], parsed
    std::vector<std::string> comments;
    std::string reasoning, content;
    struct Call {
        std::string id, type, name, arguments, input;
    };
    std::map<int, Call> calls;
    std::optional<std::string> finish;
    std::optional<json> usage;  // the usage chunk after the finish
    std::vector<json> keepalives;
};

bool is_keepalive(const json& c) { return c["choices"].empty() && c.contains("usage") && c["usage"].is_object(); }

// A complete successful stream, checked with the openai SDK's, omp's and opencode's reading rules
// (research/clients.md); the parsed pieces returned.
Stream check_stream(const ClientResponse& r, bool include_usage) {
    Stream s;
    REQUIRE(r.status == 200);
    CHECK(r.header("Content-Type") == "text/event-stream");
    CHECK(r.complete);
    const auto sse = parse_sse(r.body);
    CHECK_MESSAGE(sse.problem.empty(), sse.problem);
    s.comments = sse.comments();
    const auto data = sse.data();
    REQUIRE(!data.empty());
    CHECK(data.back() == "[DONE]");
    bool first_output = true, after_finish = false;
    int finishes = 0, usages = 0;
    for (std::size_t i = 0; i + 1 < data.size(); ++i) {
        const json c = json::parse(data[i]);
        CAPTURE(data[i]);
        s.chunks.push_back(c);
        CHECK(c["object"] == "chat.completion.chunk");
        CHECK(c["id"] == s.chunks.front()["id"]);
        CHECK(c["created"] == s.chunks.front()["created"]);
        CHECK(c["model"] == s.chunks.front()["model"]);
        CHECK(!c.contains("error"));
        if (!include_usage) {
            CHECK((!c.contains("usage") || c["usage"].is_null()));
        }
        if (c["choices"].empty()) {
            REQUIRE(include_usage);
            if (after_finish) {
                ++usages;
                s.usage = c["usage"];
                CHECK(i + 2 == data.size());  // the last before [DONE]
            } else {
                REQUIRE(is_keepalive(c));
                s.keepalives.push_back(c);
            }
            continue;
        }
        CHECK(!after_finish);
        const json& choice = c["choices"][0];
        CHECK(choice["index"] == 0);
        CHECK(choice["logprobs"].is_null());
        const json& d = choice["delta"];
        if (!choice["finish_reason"].is_null()) {
            ++finishes;
            after_finish = true;
            s.finish = choice["finish_reason"];
            CHECK(d == json::object());
            continue;
        }
        CHECK(d.contains("role") == first_output);
        first_output = false;
        CHECK(d.size() >= (d.contains("role") ? 2U : 1U));  // never an empty delta
        s.reasoning += d.value("reasoning_content", "");
        s.content += d.value("content", "");
        if (d.contains("tool_calls")) {
            for (const json& f : d["tool_calls"]) {
                Stream::Call& call = s.calls[f["index"].get<int>()];
                if (f.contains("id")) {
                    CHECK(call.id.empty());
                    call.id = f["id"];
                    call.type = f["type"];
                    if (call.type == "custom") {
                        call.name = f["custom"]["name"];
                        call.input = f["custom"]["input"];
                    } else {
                        call.name = f["function"]["name"];
                        CHECK(f["function"]["arguments"] == "");
                    }
                } else {
                    CHECK(!call.id.empty());
                    call.arguments += f["function"]["arguments"].get<std::string>();
                }
            }
        }
    }
    CHECK(finishes == 1);
    CHECK(usages == (include_usage ? 1 : 0));
    if (s.usage) {
        CHECK((*s.usage)["prompt_tokens_details"]["cached_tokens"] == 0);
        CHECK(
            (*s.usage)["total_tokens"] ==
            (*s.usage)["prompt_tokens"].get<int>() + (*s.usage)["completion_tokens"].get<int>());
    }
    const std::string id = s.chunks.front()["id"];
    CHECK(id.starts_with("chatcmpl-"));
    CHECK(id.size() == 9 + 24);
    return s;
}

// After the headers, streaming: one data: {"error":…} last, the stream ended, no [DONE], no finish_reason.
json check_stream_error(const ClientResponse& r, const std::string& code) {
    CAPTURE(r.raw);
    REQUIRE(r.status == 200);
    CHECK(r.closed);
    const auto sse = parse_sse(r.body);
    CHECK_MESSAGE(sse.problem.empty(), sse.problem);
    const auto data = sse.data();
    REQUIRE(!data.empty());
    int errors = 0;
    for (const auto& d : data) {
        CHECK(d != "[DONE]");
        const json c = json::parse(d);
        if (c.contains("error")) {
            ++errors;
        } else if (!c["choices"].empty()) {
            CHECK(c["choices"][0]["finish_reason"].is_null());
        }
    }
    CHECK(errors == 1);
    const json last = json::parse(data.back());
    REQUIRE(last.contains("error"));
    CHECK(last.size() == 1);
    CHECK(last["error"]["code"] == code);
    CHECK(last["error"].contains("message"));
    CHECK(last["error"].contains("type"));
    CHECK(last["error"].contains("param"));
    return last["error"];
}

}  // namespace

TEST_SUITE("chat_completions") {
    // ---- the request parser, spec § Request row by row ----

    TEST_CASE("request: bad JSON, not an object, null is absent, unknown and ignored fields") {
        check_400(bad_text("{\"model\": "), "invalid_value", std::nullopt);
        check_400(bad_text("[1, 2]"), "invalid_value", std::nullopt);
        // The unknown field's deepest array opens at depth 255 (accepted), then at 256 (refused).
        const std::string head = R"({"model":"m","messages":[{"role":"user","content":"Hi"}],"x":)";
        CHECK(std::holds_alternative<cc::WireRequest>(cc::parse_request(head + nest(255) + "}")));
        const auto deep = bad_text(head + nest(256) + "}");
        check_400(deep, "invalid_value", std::nullopt);
        CHECK(deep.message == "The body is nested deeper than 256 levels.");
        const auto w = ok(base(
            {{"temperature", nullptr},
             {"tools", nullptr},
             {"stop", nullptr},
             {"surprise", {{"x", 1}}},
             {"metadata", {{"a", "b"}}},
             {"user", "u"},
             {"store", true},
             {"service_tier", "auto"},
             {"prompt_cache_key", "k"},
             {"safety_identifier", "s"},
             {"verbosity", "low"},
             {"prediction", {{"type", "content"}}},
             {"web_search_options", json::object()},
             {"functions", json::array({{{"name", "legacy"}}})},
             {"function_call", "auto"},
             {"stream", true},
             {"stream_options", {{"include_obfuscation", true}}}}));
        CHECK(!w.request.temperature);
        CHECK(w.request.tools.empty());
        CHECK(w.request.stop.empty());
        CHECK(!w.include_usage);
        CHECK(w.request.stream);
    }

    TEST_CASE("request: model") {
        const auto w = ok(base({{"model", "my-alias"}}));
        CHECK(w.model == "my-alias");
        CHECK(w.request.model == "my-alias");
        json missing = base();
        missing.erase("model");
        check_400(bad(missing), "invalid_value", "model");
        check_400(bad(base({{"model", 7}})), "invalid_value", "model");
    }

    TEST_CASE("request: messages and roles") {
        const auto w = ok(with_messages(
            {{{"role", "system"}, {"content", "S"}},
             {{"role", "developer"}, {"content", "D"}},
             {{"role", "user"}, {"content", "U"}},
             {{"role", "assistant"}, {"content", "A"}},
             {{"role", "tool"}, {"content", "T"}, {"tool_call_id", "call_1"}}}));
        REQUIRE(w.request.messages.size() == 5);
        CHECK(w.request.messages[0].role == gen::Role::system);
        CHECK(w.request.messages[1].role == gen::Role::developer);
        CHECK(w.request.messages[2].role == gen::Role::user);
        CHECK(w.request.messages[3].role == gen::Role::assistant);
        CHECK(w.request.messages[4].role == gen::Role::tool);
        CHECK(w.request.messages[4].tool_call_id == "call_1");
        CHECK(w.request.messages[1].content == "D");
        // Empty messages are GENERATION's (its own 400).
        CHECK(ok(with_messages(json::array())).request.messages.empty());
        json missing = base();
        missing.erase("messages");
        check_400(bad(missing), "invalid_value", "messages");
        check_400(bad(with_messages("hi")), "invalid_value", "messages");
        check_400(bad(with_messages({"hi"})), "invalid_value", "messages[0]");
        check_400(bad(with_messages({{{"role", "function"}, {"content", "x"}}})), "invalid_value", "messages[0].role");
        check_400(bad(with_messages({{{"role", "robot"}, {"content", "x"}}})), "invalid_value", "messages[0].role");
        check_400(bad(with_messages({{{"content", "x"}}})), "invalid_value", "messages[0].role");
        check_400(
            bad(with_messages({{{"role", "user"}, {"content", "x"}}, {{"role", "tool"}, {"content", "r"}}})),
            "invalid_value",
            "messages[1].tool_call_id");
    }

    TEST_CASE("request: content strings and parts") {
        const auto w = ok(with_messages(
            {{{"role", "user"},
              {"content", {{{"type", "text"}, {"text", "Hello"}}, {{"type", "text"}, {"text", " world"}}}}},
             {{"role", "assistant"},
              {"content", {{{"type", "text"}, {"text", "No"}}, {{"type", "refusal"}, {"refusal", "pe"}}}}},
             {{"role", "assistant"}, {"content", nullptr}, {"tool_calls", json::array()}},
             {{"role", "assistant"}}}));
        CHECK(w.request.messages[0].content == "Hello world");
        CHECK(w.request.messages[1].content == "Nope");
        CHECK(w.request.messages[2].content.empty());
        CHECK(w.request.messages[3].content.empty());
        for (const char* type : {"image_url", "input_audio", "file"}) {
            CAPTURE(type);
            check_400(
                bad(with_messages(
                    {{{"role", "user"}, {"content", {{{"type", "text"}, {"text", "x"}}, {{"type", type}}}}}})),
                "unsupported_value",
                "messages[0].content[1].type");
        }
        check_400(
            bad(with_messages({{{"role", "user"}, {"content", {{{"type", "refusal"}, {"refusal", "x"}}}}}})),
            "invalid_value",
            "messages[0].content[0].type");
        check_400(
            bad(with_messages({{{"role", "user"}, {"content", {{{"type", "video"}}}}}})),
            "invalid_value",
            "messages[0].content[0].type");
        check_400(
            bad(with_messages({{{"role", "user"}, {"content", {{{"type", "text"}}}}}})),
            "invalid_value",
            "messages[0].content[0].text");
        check_400(bad(with_messages({{{"role", "user"}}})), "invalid_value", "messages[0].content");
        check_400(bad(with_messages({{{"role", "user"}, {"content", 3}}})), "invalid_value", "messages[0].content");
    }

    TEST_CASE("request: assistant tool_calls and reasoning") {
        const auto w = ok(with_messages(
            {{{"role", "user"}, {"content", "x"}},
             {{"role", "assistant"},
              {"content", ""},
              {"reasoning_content", "thought"},
              {"reasoning", "other"},
              {"tool_calls",
               {{{"id", "c1"},
                 {"type", "function"},
                 {"function", {{"name", "f"}, {"arguments", "{\"z\": 1, \"a\": not json"}}}},
                {{"id", "c2"}, {"type", "custom"}, {"custom", {{"name", "patch"}, {"input", "*** raw ***"}}}}}}},
             {{"role", "assistant"}, {"content", "a"}, {"reasoning", "alt"}},
             {{"role", "assistant"}, {"content", "b"}, {"reasoning_content", ""}}}));
        const auto& a = w.request.messages[1];
        CHECK(a.reasoning == "thought");
        REQUIRE(a.tool_calls.size() == 2);
        CHECK(a.tool_calls[0].id == "c1");
        CHECK(a.tool_calls[0].name == "f");
        CHECK(a.tool_calls[0].arguments == "{\"z\": 1, \"a\": not json");  // unparsed
        CHECK(!a.tool_calls[0].custom);
        CHECK(a.tool_calls[1].custom);
        CHECK(a.tool_calls[1].name == "patch");
        CHECK(a.tool_calls[1].arguments == "*** raw ***");
        CHECK(w.request.messages[2].reasoning == "alt");
        CHECK(w.request.messages[3].reasoning.empty());
        const auto call_msg = [](const json& c) {
            return with_messages({{{"role", "assistant"}, {"content", ""}, {"tool_calls", {c}}}});
        };
        check_400(
            bad(call_msg({{"id", "c"}, {"type", "mcp"}, {"mcp", json::object()}})),
            "invalid_value",
            "messages[0].tool_calls[0].type");
        check_400(
            bad(call_msg({{"id", "c"}, {"type", "function"}, {"function", {{"name", "f"}}}})),
            "invalid_value",
            "messages[0].tool_calls[0].function.arguments");
        check_400(
            bad(call_msg({{"type", "function"}, {"function", {{"name", "f"}, {"arguments", "{}"}}}})),
            "invalid_value",
            "messages[0].tool_calls[0].id");
        check_400(
            bad(with_messages({{{"role", "assistant"}, {"content", ""}, {"tool_calls", "x"}}})),
            "invalid_value",
            "messages[0].tool_calls");
        check_400(
            bad(with_messages({{{"role", "assistant"}, {"content", ""}, {"reasoning_content", 1}}})),
            "invalid_value",
            "messages[0].reasoning_content");
    }

    TEST_CASE("request: an assistant message's prefix") {
        const auto w = ok(with_messages(
            {{{"role", "user"}, {"content", "x"}},
             {{"role", "assistant"}, {"content", "a"}},
             {{"role", "assistant"}, {"content", "b"}, {"prefix", true}}}));
        CHECK(!w.request.messages[1].prefix);
        CHECK(w.request.messages[2].prefix);
        check_400(
            bad(with_messages(
                {{{"role", "user"}, {"content", "x"}}, {{"role", "assistant"}, {"content", "b"}, {"prefix", 1}}})),
            "invalid_value",
            "messages[1].prefix");
    }

    TEST_CASE("request: tools") {
        const auto w = ok(base(
            {{"tools",
              {{{"type", "function"},
                {"function", {{"name", "f"}, {"description", "F"}, {"parameters", {{"type", "object"}}}}},
                {"strict", true}},
               {{"type", "custom"},
                {"custom", {{"name", "patch"}, {"description", "P"}, {"format", {{"type", "grammar"}}}}}},
               {{"type", "web_search"}},
               {{"type", "function"}, {"function", {{"name", "bare"}}}}}}}));
        REQUIRE(w.request.tools.size() == 3);
        CHECK(w.request.tools[0].name == "f");
        CHECK(w.request.tools[0].description == "F");
        CHECK(w.request.tools[0].parameters == ordered_json{{"type", "object"}});
        CHECK(!w.request.tools[0].custom);
        CHECK(w.request.tools[1].name == "patch");
        CHECK(w.request.tools[1].description == "P");
        CHECK(w.request.tools[1].custom);
        CHECK(w.request.tools[2].parameters.is_null());
        CHECK(w.dropped_tools == std::vector<std::string>{"web_search"});
        check_400(bad(base({{"tools", {{{"type", "function"}}}}})), "invalid_value", "tools[0].function");
        check_400(
            bad(base({{"tools", {{{"type", "function"}, {"function", {{"name", "f"}, {"parameters", "x"}}}}}}})),
            "invalid_value",
            "tools[0].function.parameters");
        check_400(bad(base({{"tools", {{{"function", json::object()}}}}})), "invalid_value", "tools[0].type");
        check_400(bad(base({{"tools", "f"}})), "invalid_value", "tools");
    }

    TEST_CASE("request: tool_choice and parallel_tool_calls") {
        using Kind = gen::ToolChoice::Kind;
        CHECK(ok(base()).request.tool_choice.kind == Kind::auto_);
        CHECK(ok(base({{"tool_choice", "auto"}})).request.tool_choice.kind == Kind::auto_);
        CHECK(ok(base({{"tool_choice", "none"}})).request.tool_choice.kind == Kind::none);
        CHECK(ok(base({{"tool_choice", "required"}})).request.tool_choice.kind == Kind::required);
        const auto named = ok(base({{"tool_choice", {{"type", "function"}, {"function", {{"name", "f"}}}}}}));
        CHECK(named.request.tool_choice.kind == Kind::named);
        CHECK(named.request.tool_choice.name == "f");
        const auto custom = ok(base({{"tool_choice", {{"type", "custom"}, {"custom", {{"name", "patch"}}}}}}));
        CHECK(custom.request.tool_choice.kind == Kind::named);
        CHECK(custom.request.tool_choice.name == "patch");
        const auto allowed = ok(base(
            {{"tool_choice",
              {{"type", "allowed_tools"},
               {"allowed_tools",
                {{"mode", "required"},
                 {"tools",
                  {{{"type", "function"}, {"function", {{"name", "f"}}}},
                   {{"type", "custom"}, {"custom", {{"name", "patch"}}}}}}}}}}}));
        CHECK(allowed.request.tool_choice.kind == Kind::allowed);
        CHECK(allowed.request.tool_choice.allowed_required);
        CHECK(allowed.request.tool_choice.allowed == std::vector<std::string>{"f", "patch"});
        CHECK(!ok(base(
                      {{"tool_choice",
                        {{"type", "allowed_tools"}, {"allowed_tools", {{"mode", "auto"}, {"tools", json::array()}}}}}}))
                   .request.tool_choice.allowed_required);
        check_400(bad(base({{"tool_choice", {{"type", "web_search"}}}})), "unsupported_tool", "tool_choice");
        check_400(bad(base({{"tool_choice", {{"type", "file_search"}}}})), "unsupported_tool", "tool_choice");
        check_400(bad(base({{"tool_choice", "sometimes"}})), "invalid_value", "tool_choice");
        check_400(bad(base({{"tool_choice", 1}})), "invalid_value", "tool_choice");
        check_400(
            bad(base({{"tool_choice", {{"type", "function"}, {"function", json::object()}}}})),
            "invalid_value",
            "tool_choice.function.name");
        check_400(
            bad(base(
                {{"tool_choice",
                  {{"type", "allowed_tools"},
                   {"allowed_tools", {{"mode", "auto"}, {"tools", {{{"type", "mcp"}}}}}}}}})),
            "invalid_value",
            "tool_choice.allowed_tools.tools[0].type");
        check_400(
            bad(base(
                {{"tool_choice",
                  {{"type", "allowed_tools"}, {"allowed_tools", {{"mode", "any"}, {"tools", json::array()}}}}}})),
            "invalid_value",
            "tool_choice.allowed_tools.mode");

        CHECK(!ok(base()).request.parallel_tool_calls);
        CHECK(ok(base({{"parallel_tool_calls", false}})).request.parallel_tool_calls == false);
        CHECK(ok(base({{"parallel_tool_calls", true}})).request.parallel_tool_calls == true);
        check_400(bad(base({{"parallel_tool_calls", "no"}})), "invalid_value", "parallel_tool_calls");
    }

    TEST_CASE("request: reasoning_effort and thinking") {
        for (const char* e : {"none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra"}) {
            CAPTURE(e);
            CHECK(ok(base({{"reasoning_effort", e}})).request.effort == gen::parse_effort(e));
        }
        check_400(bad(base({{"reasoning_effort", "extreme"}})), "invalid_value", "reasoning_effort");
        check_400(bad(base({{"reasoning_effort", 3}})), "invalid_value", "reasoning_effort");
        CHECK(ok(base({{"thinking", {{"type", "enabled"}}}})).request.thinking == true);
        const auto both = ok(base({{"thinking", {{"type", "disabled"}}}, {"reasoning_effort", "high"}}));
        CHECK(both.request.thinking == false);  // both passed: GENERATION resolves
        CHECK(both.request.effort == gen::Effort::high);
        check_400(bad(base({{"thinking", json::object()}})), "invalid_value", "thinking.type");
        check_400(bad(base({{"thinking", {{"type", "auto"}}}})), "invalid_value", "thinking.type");
        check_400(bad(base({{"thinking", true}})), "invalid_value", "thinking");
    }

    TEST_CASE("request: max tokens, sampling, penalties, stop, seed") {
        const auto both = ok(base({{"max_completion_tokens", 100}, {"max_tokens", 50}}));
        CHECK(both.request.max_tokens == 100);
        CHECK(both.max_completion_tokens);
        const auto old = ok(base({{"max_tokens", 50}}));
        CHECK(old.request.max_tokens == 50);
        CHECK(!old.max_completion_tokens);
        CHECK(ok(base({{"max_tokens", -3}})).request.max_tokens == -3);  // the range is GENERATION's
        check_400(bad(base({{"max_tokens", 5.5}})), "invalid_value", "max_tokens");
        check_400(bad(base({{"max_completion_tokens", "9"}})), "invalid_value", "max_completion_tokens");

        const auto s = ok(base({{"temperature", 0.3}, {"top_p", 1}}));
        CHECK(s.request.temperature == 0.3);
        CHECK(s.request.top_p == 1.0);
        check_400(bad(base({{"temperature", "hot"}})), "invalid_value", "temperature");
        check_400(bad(base({{"top_p", true}})), "invalid_value", "top_p");

        CHECK(!ok(base({{"presence_penalty", 0}, {"frequency_penalty", 0}, {"logit_bias", json::object()}}))
                   .request.penalties);
        CHECK(ok(base({{"presence_penalty", 0.5}})).request.penalties);
        CHECK(ok(base({{"frequency_penalty", -1}})).request.penalties);
        CHECK(ok(base({{"logit_bias", {{"42", 5}}}})).request.penalties);
        check_400(bad(base({{"presence_penalty", "x"}})), "invalid_value", "presence_penalty");
        check_400(bad(base({{"logit_bias", 1}})), "invalid_value", "logit_bias");

        CHECK(ok(base({{"stop", "END"}})).request.stop == std::vector<std::string>{"END"});
        CHECK(ok(base({{"stop", {"a", "", "b"}}})).request.stop == std::vector<std::string>{"a", "", "b"});
        check_400(bad(base({{"stop", {"a", 1}}})), "invalid_value", "stop[1]");
        check_400(bad(base({{"stop", 1}})), "invalid_value", "stop");

        CHECK(ok(base({{"seed", 42}})).request.seed == 42U);
        CHECK(ok(base({{"seed", -1}})).request.seed == static_cast<std::uint64_t>(-1));
        check_400(bad(base({{"seed", 1.5}})), "invalid_value", "seed");
    }

    TEST_CASE("request: response_format, stream and stream_options") {
        using Kind = gen::ResponseFormat::Kind;
        CHECK(ok(base({{"response_format", {{"type", "text"}}}})).request.response_format.kind == Kind::text);
        CHECK(
            ok(base({{"response_format", {{"type", "json_object"}}}})).request.response_format.kind ==
            Kind::json_object);
        const auto js = ok(base(
            {{"response_format",
              {{"type", "json_schema"},
               {"json_schema", {{"name", "answer"}, {"schema", {{"type", "object"}}}, {"strict", true}}}}}}));
        CHECK(js.request.response_format.kind == Kind::json_schema);
        CHECK(js.request.response_format.name == "answer");
        CHECK(js.request.response_format.strict);
        CHECK(js.request.response_format.schema == ordered_json{{"type", "object"}});
        check_400(bad(base({{"response_format", {{"type", "xml"}}}})), "invalid_value", "response_format.type");
        check_400(
            bad(base({{"response_format", {{"type", "json_schema"}}}})),
            "invalid_value",
            "response_format.json_schema");
        check_400(
            bad(base({{"response_format", {{"type", "json_schema"}, {"json_schema", {{"schema", json::object()}}}}}})),
            "invalid_value",
            "response_format.json_schema.name");

        CHECK(!ok(base()).request.stream);
        const auto u = ok(base({{"stream", true}, {"stream_options", {{"include_usage", true}}}}));
        CHECK(u.request.stream);
        CHECK(u.include_usage);
        CHECK(!ok(base({{"stream_options", {{"include_usage", true}}}})).include_usage);  // without stream: ignored
        check_400(bad(base({{"stream", "yes"}})), "invalid_value", "stream");
        check_400(
            bad(base({{"stream", true}, {"stream_options", {{"include_usage", 1}}}})),
            "invalid_value",
            "stream_options.include_usage");
    }

    TEST_CASE("request: n, logprobs, audio, modalities") {
        ok(base({{"n", 1}}));
        check_400(bad(base({{"n", 2}})), "unsupported_value", "n");
        check_400(bad(base({{"n", 0}})), "invalid_value", "n");
        ok(base({{"logprobs", false}, {"top_logprobs", 0}}));
        check_400(bad(base({{"logprobs", true}})), "unsupported_value", "logprobs");
        check_400(bad(base({{"top_logprobs", 2}})), "unsupported_value", "top_logprobs");
        check_400(bad(base({{"audio", {{"voice", "alloy"}}}})), "unsupported_parameter", "audio");
        ok(base({{"modalities", {"text"}}}));
        check_400(bad(base({{"modalities", {"text", "audio"}}})), "unsupported_value", "modalities");
    }

    TEST_CASE("request: schemas keep the client's key order") {
        const std::string body =
            R"({"model":"m","messages":[{"role":"user","content":"x"}],)"
            R"("tools":[{"type":"function","function":{"name":"f","parameters":{"z":1,"a":{"y":2,"b":3}}}}],)"
            R"("response_format":{"type":"json_schema","json_schema":{"name":"n","schema":{"z":true,"a":false}}}})";
        auto x = cc::parse_request(body);
        REQUIRE(std::holds_alternative<cc::WireRequest>(x));
        const auto& w = std::get<cc::WireRequest>(x);
        CHECK(w.request.tools.at(0).parameters.dump() == R"({"z":1,"a":{"y":2,"b":3}})");
        CHECK(w.request.response_format.schema.dump() == R"({"z":true,"a":false})");
    }

    TEST_CASE("wire_error renames max_tokens when max_completion_tokens was given") {
        const gen::ApiError e = gen::invalid_value("max_tokens", "max_tokens must be at least 1, got 0");
        CHECK(cc::wire_error(e, ok(base({{"max_completion_tokens", 0}}))).param == "max_completion_tokens");
        CHECK(cc::wire_error(e, ok(base({{"max_tokens", 0}}))).param == "max_tokens");
        const gen::ApiError other = gen::invalid_value("temperature", "x");
        CHECK(cc::wire_error(other, ok(base({{"max_completion_tokens", 0}}))).param == "temperature");
    }

    // ---- golden chunks ----

    TEST_CASE("chunks: reasoning then content, role only on the first, empty pieces, finish") {
        cc::ChunkStream s("chatcmpl-X", 1700000000, "m", false);
        const std::string head =
            R"({"id":"chatcmpl-X","object":"chat.completion.chunk","created":1700000000,"model":"m",)";
        CHECK(!s.reasoning(""));
        CHECK(
            s.reasoning("Hm") ==
            head +
                R"("choices":[{"index":0,"delta":{"role":"assistant","reasoning_content":"Hm"},"logprobs":null,"finish_reason":null}]})");
        CHECK(
            s.reasoning(" so") ==
            head +
                R"("choices":[{"index":0,"delta":{"reasoning_content":" so"},"logprobs":null,"finish_reason":null}]})");
        CHECK(!s.content(""));
        CHECK(
            s.content("Yes") ==
            head + R"("choices":[{"index":0,"delta":{"content":"Yes"},"logprobs":null,"finish_reason":null}]})");
        for (const auto f : {gen::Finish::stop, gen::Finish::length, gen::Finish::tool_calls}) {
            const auto out = s.finish(f, {});
            REQUIRE(out.size() == 1);
            CHECK(
                out[0] == head + R"("choices":[{"index":0,"delta":{},"logprobs":null,"finish_reason":")" +
                              std::string(gen::name(f)) + R"("}]})");
        }
        CHECK(!s.keepalive(12));  // without include_usage: an SSE comment
    }

    TEST_CASE("chunks: two function calls by index, id and name first, then argument deltas") {
        cc::ChunkStream s("chatcmpl-X", 5, "m", false);
        const std::string head = R"({"id":"chatcmpl-X","object":"chat.completion.chunk","created":5,"model":"m",)";
        const std::string tail = R"(]},"logprobs":null,"finish_reason":null}]})";
        CHECK(
            s.tool_call_start({0, "call_a", "f", false}) ==
            head +
                R"("choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"call_a","type":"function","function":{"name":"f","arguments":""}})" +
                tail);
        CHECK(
            s.tool_call_arguments(0, "{\"k\":") ==
            head + R"("choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"k\":"}})" +
                tail);
        CHECK(!s.tool_call_arguments(0, ""));
        CHECK(!s.tool_call_done(0, ""));
        CHECK(
            s.tool_call_start({1, "call_b", "g", false}) ==
            head +
                R"("choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"id":"call_b","type":"function","function":{"name":"g","arguments":""}})" +
                tail);
        CHECK(
            s.tool_call_arguments(1, "{}") ==
            head + R"("choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"function":{"arguments":"{}"}})" + tail);
        CHECK(!s.tool_call_done(1, ""));
    }

    TEST_CASE("chunks: a custom call is held until done, then one fragment") {
        cc::ChunkStream s("chatcmpl-X", 5, "m", true);
        CHECK(!s.tool_call_start({0, "call_c", "patch", true}));
        CHECK(!s.tool_call_arguments(0, "ignored"));
        CHECK(
            s.tool_call_done(0, "*** raw\n***") ==
            R"({"id":"chatcmpl-X","object":"chat.completion.chunk","created":5,"model":"m","choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"call_c","type":"custom","custom":{"name":"patch","input":"*** raw\n***"}}]},"logprobs":null,"finish_reason":null}],"usage":null})");
    }

    TEST_CASE("chunks: include_usage, the usage chunk, the keep-alive chunk, the in-stream error") {
        cc::ChunkStream s("chatcmpl-X", 5, "alias/m", true);
        const std::string head =
            R"({"id":"chatcmpl-X","object":"chat.completion.chunk","created":5,"model":"alias/m",)";
        CHECK(
            s.keepalive(0) ==
            head + R"("choices":[],"usage":{"prompt_tokens":0,"completion_tokens":0,"total_tokens":0}})");
        const auto k = s.keepalive(321);
        CHECK(k == head + R"("choices":[],"usage":{"prompt_tokens":321,"completion_tokens":0,"total_tokens":321}})");
        const json kj = json::parse(*k);  // NOLINT(bugprone-unchecked-optional-access)
        for (const char* key : {"error", "status", "code", "message", "type"}) {
            CHECK(!kj.contains(key));
            CHECK(!kj["usage"].contains(key));
        }
        CHECK(
            s.content("Hi") ==
            head +
                R"("choices":[{"index":0,"delta":{"role":"assistant","content":"Hi"},"logprobs":null,"finish_reason":null}],"usage":null})");
        const auto out = s.finish(gen::Finish::stop, {10, 7, 3, 4});
        REQUIRE(out.size() == 2);
        CHECK(
            out[0] ==
            head + R"("choices":[{"index":0,"delta":{},"logprobs":null,"finish_reason":"stop"}],"usage":null})");
        CHECK(
            out[1] ==
            head +
                R"("choices":[],"usage":{"prompt_tokens":10,"completion_tokens":7,"total_tokens":17,"prompt_cache_hit_tokens":4,"prompt_cache_miss_tokens":6,"prompt_tokens_details":{"cached_tokens":4},"completion_tokens_details":{"reasoning_tokens":3}}})");

        gen::ApiError e{
            503, "server_error", "engine_restarting", std::nullopt, "The engine is restarting; retry later.", 10};
        CHECK(
            cc::ChunkStream::error(e) ==
            R"({"error":{"message":"The engine is restarting; retry later.","type":"server_error","param":null,"code":"engine_restarting"}})");
        e.param = "messages";
        CHECK(cc::ChunkStream::error(e).find(R"("param":"messages")") != std::string::npos);
    }

    TEST_CASE("chunks: the finish chunk with no output before it") {
        cc::ChunkStream s("chatcmpl-X", 5, "m", false);
        CHECK(
            s.finish(gen::Finish::length, {}).at(0) ==
            R"({"id":"chatcmpl-X","object":"chat.completion.chunk","created":5,"model":"m","choices":[{"index":0,"delta":{},"logprobs":null,"finish_reason":"length"}]})");
    }

    // ---- golden chat.completion ----

    TEST_CASE("completion: reasoning, content and two calls; the mode; content null; no arguments; custom") {
        const std::string usage =
            R"("usage":{"prompt_tokens":10,"completion_tokens":20,"total_tokens":30,"prompt_cache_hit_tokens":0,"prompt_cache_miss_tokens":10,"prompt_tokens_details":{"cached_tokens":0},"completion_tokens_details":{"reasoning_tokens":4}}})";
        const std::string head = R"({"id":"chatcmpl-X","object":"chat.completion","created":5,"model":"m",)";
        const gen::Usage u{10, 20, 4, 0};
        {
            cc::Completion c;
            c.reasoning("Hm");
            c.reasoning(" ok");
            c.content("Calling");
            c.tool_call_start({0, "call_a", "f", false});
            c.tool_call_arguments(0, "{\"k\":");
            c.tool_call_arguments(0, "\"v\"}");
            c.tool_call_done(0, "");
            c.tool_call_start({1, "call_b", "g", false});
            c.tool_call_done(1, "");
            CHECK(
                c.body("chatcmpl-X", 5, "m", gen::Finish::tool_calls, u, true) ==
                head +
                    R"("choices":[{"index":0,"message":{"role":"assistant","content":"Calling","reasoning_content":"Hm ok","tool_calls":[{"id":"call_a","type":"function","function":{"name":"f","arguments":"{\"k\":\"v\"}"}},{"id":"call_b","type":"function","function":{"name":"g","arguments":"{}"}}],"refusal":null},"logprobs":null,"finish_reason":"tool_calls"}],)" +
                    usage);
        }
        {
            cc::Completion c;  // thinking with no reasoning; chat mode has no key
            c.content("Yes");
            CHECK(
                c.body("chatcmpl-X", 5, "m", gen::Finish::stop, u, true) ==
                head +
                    R"("choices":[{"index":0,"message":{"role":"assistant","content":"Yes","reasoning_content":"","refusal":null},"logprobs":null,"finish_reason":"stop"}],)" +
                    usage);
            CHECK(
                c.body("chatcmpl-X", 5, "m", gen::Finish::stop, u, false) ==
                head +
                    R"("choices":[{"index":0,"message":{"role":"assistant","content":"Yes","refusal":null},"logprobs":null,"finish_reason":"stop"}],)" +
                    usage);
        }
        {
            cc::Completion c;  // tool calls only: content null; a custom call
            c.tool_call_start({0, "call_c", "patch", true});
            c.tool_call_done(0, "*** raw ***");
            CHECK(
                c.body("chatcmpl-X", 5, "m", gen::Finish::tool_calls, u, false) ==
                head +
                    R"("choices":[{"index":0,"message":{"role":"assistant","content":null,"tool_calls":[{"id":"call_c","type":"custom","custom":{"name":"patch","input":"*** raw ***"}}],"refusal":null},"logprobs":null,"finish_reason":"tool_calls"}],)" +
                    usage);
        }
        {
            cc::Completion c;  // an incomplete call at length is left out
            c.content("Part");
            c.tool_call_start({0, "call_d", "f", false});
            c.tool_call_arguments(0, "{\"k\":\"a lo");
            CHECK(
                c.body("chatcmpl-X", 5, "m", gen::Finish::length, u, false) ==
                head +
                    R"("choices":[{"index":0,"message":{"role":"assistant","content":"Part","refusal":null},"logprobs":null,"finish_reason":"length"}],)" +
                    usage);
        }
    }

    // ---- Models ----

    TEST_CASE("models: list, get by id, alias and alias with a slash, 404, 401") {
        InProcess s({R"(model.aliases=["short","org/long-name"])"}, {});
        const auto list = roundtrip(s.port(), "GET /v1/models HTTP/1.1\r\nHost: x\r\n\r\n");
        REQUIRE(list.status == 200);
        const json l = json::parse(list.body);
        CHECK(l["object"] == "list");
        REQUIRE(l["data"].size() == 3);
        const auto created = l["data"][0]["created"].get<std::int64_t>();
        CHECK(created > 1700000000);
        std::vector<std::string> ids;
        for (const json& m : l["data"]) {
            ids.push_back(m["id"]);
            CHECK(m == json{{"id", m["id"]}, {"object", "model"}, {"created", created}, {"owned_by", "ttiom"}});
        }
        CHECK(ids == std::vector<std::string>{model_id, "short", "org/long-name"});
        CHECK(list.body.find(R"({"id":")" + model_id + R"(","object":"model","created":)") != std::string::npos);

        const std::vector<std::pair<std::string, std::string>> gets{
            {"/v1/models/" + model_id, model_id},
            {"/v1/models/short", "short"},
            {"/v1/models/org/long-name", "org/long-name"},
            {"/v1/models/org%2Flong-name", "org/long-name"}};
        for (const auto& [path, id] : gets) {
            CAPTURE(path);
            const auto r = roundtrip(s.port(), "GET " + path + " HTTP/1.1\r\nHost: x\r\n\r\n");
            REQUIRE(r.status == 200);
            CHECK(
                json::parse(r.body) ==
                json{{"id", id}, {"object", "model"}, {"created", created}, {"owned_by", "ttiom"}});
        }
        const auto nf = roundtrip(s.port(), "GET /v1/models/gpt-4o HTTP/1.1\r\nHost: x\r\n\r\n");
        check_error(nf, 404, "invalid_request_error", "model_not_found", "model");

        InProcess a({"auth.keys=[\"k1\"]"}, {});
        for (const char* path : {"/v1/models", "/v1/models/deepseek-v4.1-flash"}) {
            CAPTURE(path);
            const auto wrong = roundtrip(
                a.port(), "GET " + std::string(path) + " HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer k2\r\n\r\n");
            check_error(wrong, 401, "authentication_error", "invalid_api_key", std::nullopt);
            const auto right = roundtrip(
                a.port(), "GET " + std::string(path) + " HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer k1\r\n\r\n");
            CHECK(right.status == 200);
        }
    }
}

TEST_SUITE("chat_completions_e2e") {
    TEST_CASE("happy paths: reasoning and content, two calls, a custom call; streaming and not") {
        const json two = cat({open_calls(), call("f", "k", "v1"), call("g", "k", "v2"), close_calls(), json{EOS}});
        const json custom = cat({open_calls(), call("patch", "input", "*** raw\nedit ***"), close_calls(), json{EOS}});
        const json repeat = cat({open_calls(), call("f", {{"k", "v1"}, {"k", "v2"}}), close_calls(), json{EOS}});
        InProcess s(
            {},
            {script(
                {{"rules",
                  {{{"when", {{"contains", "ponder"}}},
                    {"tokens", {"Hm", " so", {{"special", "</think>"}}, "Yes", " indeed", EOS}}},
                   {{"when", {{"contains", "twice"}}}, {"tokens", two}},
                   {{"when", {{"contains", "custom"}}}, {"tokens", custom}},
                   {{"when", {{"contains", "repeat"}}}, {"tokens", repeat}}}}})});
        wait_healthy(s.port());

        SUBCASE("reasoning and content") {
            const Stream st = check_stream(post_chat(s.port(), chat("ponder", with_usage)), true);
            CHECK(st.reasoning == "Hm so");
            CHECK(st.content == "Yes indeed");
            CHECK(st.finish == "stop");
            REQUIRE(st.usage);
            CHECK((*st.usage)["completion_tokens_details"]["reasoning_tokens"] == 2);  // NOLINT
            CHECK((*st.usage)["completion_tokens"] == 6);                              // NOLINT
            CHECK(st.chunks.front()["model"] == model_id);

            const Stream plain = check_stream(post_chat(s.port(), chat("ponder", streaming)), false);
            CHECK(plain.content == "Yes indeed");
            CHECK(!plain.usage);

            const auto r = post_chat(s.port(), chat("ponder"));
            REQUIRE(r.status == 200);
            CHECK(r.header("Content-Type") == "application/json");
            const json b = json::parse(r.body);
            CHECK(std::string(b["id"]).starts_with("chatcmpl-"));
            CHECK(b["object"] == "chat.completion");
            CHECK(b["model"] == model_id);
            CHECK(b["choices"][0]["message"]["reasoning_content"] == "Hm so");
            CHECK(b["choices"][0]["message"]["content"] == "Yes indeed");
            CHECK(b["choices"][0]["finish_reason"] == "stop");
            CHECK(b["usage"]["completion_tokens_details"]["reasoning_tokens"] == 2);
            CHECK(b["usage"]["prompt_tokens_details"]["cached_tokens"] == 0);
        }
        SUBCASE("two calls") {
            json body = chat("call twice", chat_mode);
            body["tools"] = tools_fg;
            body.merge_patch(with_usage);
            const Stream st = check_stream(post_chat(s.port(), body), true);
            CHECK(st.finish == "tool_calls");
            REQUIRE(st.calls.size() == 2);
            CHECK(st.calls.at(0).name == "f");
            CHECK(st.calls.at(1).name == "g");
            CHECK(st.calls.at(0).type == "function");
            CHECK(st.calls.at(0).id != st.calls.at(1).id);
            CHECK(json::parse(st.calls.at(0).arguments) == json{{"k", "v1"}});
            CHECK(json::parse(st.calls.at(1).arguments) == json{{"k", "v2"}});
            CHECK((*st.usage)["completion_tokens_details"]["reasoning_tokens"] == 0);  // NOLINT

            body.erase("stream");
            body.erase("stream_options");
            const auto r = post_chat(s.port(), body);
            REQUIRE(r.status == 200);
            const json m = json::parse(r.body)["choices"][0]["message"];
            CHECK(m["content"].is_null());
            CHECK(!m.contains("reasoning_content"));
            REQUIRE(m["tool_calls"].size() == 2);
            CHECK(json::parse(m["tool_calls"][1]["function"]["arguments"].get<std::string>()) == json{{"k", "v2"}});
        }
        SUBCASE("a custom call") {
            json body = chat("custom please", chat_mode);
            body["tools"] = tools_fg;
            body.merge_patch(streaming);
            const Stream st = check_stream(post_chat(s.port(), body), false);
            REQUIRE(st.calls.size() == 1);
            CHECK(st.calls.at(0).type == "custom");
            CHECK(st.calls.at(0).name == "patch");
            CHECK(st.calls.at(0).input == "*** raw\nedit ***");
            CHECK(st.calls.at(0).arguments.empty());

            body.erase("stream");
            const auto r = post_chat(s.port(), body);
            REQUIRE(r.status == 200);
            const json c = json::parse(r.body)["choices"][0]["message"]["tool_calls"][0];
            CHECK(c["type"] == "custom");
            CHECK(c["custom"] == json{{"name", "patch"}, {"input", "*** raw\nedit ***"}});
        }
        SUBCASE("a repeated parameter: both pairs in order, JSON readers keep the last") {
            const std::string text = R"({"k": "v1", "k": "v2"})";
            json body = chat("call repeat", chat_mode);
            body["tools"] = tools_fg;
            body.merge_patch(streaming);
            const Stream st = check_stream(post_chat(s.port(), body), false);
            CHECK(st.finish == "tool_calls");
            REQUIRE(st.calls.size() == 1);
            CHECK(st.calls.at(0).arguments == text);
            CHECK(json::parse(st.calls.at(0).arguments) == json{{"k", "v2"}});

            body.erase("stream");
            const auto r = post_chat(s.port(), body);
            REQUIRE(r.status == 200);
            const json b = json::parse(r.body);
            CHECK(b["choices"][0]["finish_reason"] == "tool_calls");
            const json& calls = b["choices"][0]["message"]["tool_calls"];
            REQUIRE(calls.size() == 1);
            CHECK(calls[0]["function"]["arguments"] == text);
            CHECK(json::parse(calls[0]["function"]["arguments"].get<std::string>()) == json{{"k", "v2"}});
        }
    }

    TEST_CASE("keep-alives: usage chunks with include_usage, comments without") {
        InProcess s(
            {"stream.keepalive_s=0.05"},
            {script(
                {{"rules",
                  {{{"type", "count"}, {"prompt_tokens", 123}},
                   {{"prefill_ms", 300}, {"prompt_tokens", 123}, {"tokens", {"Hi", EOS}}}}}})});
        wait_healthy(s.port());
        const Stream st = check_stream(post_chat(s.port(), chat("x", with_usage)), true);
        REQUIRE(!st.keepalives.empty());
        for (const json& k : st.keepalives) {
            CHECK(k["id"] == st.chunks.front()["id"]);
            CHECK(k["usage"] == json{{"prompt_tokens", 123}, {"completion_tokens", 0}, {"total_tokens", 123}});
            for (const char* key : {"error", "status", "code", "message", "type"}) {
                CHECK(!k.contains(key));
            }
        }
        CHECK(st.comments.empty());
        CHECK((*st.usage)["prompt_tokens"] == 123);  // NOLINT

        const Stream plain = check_stream(post_chat(s.port(), chat("x", streaming)), false);
        CHECK(!plain.comments.empty());
        for (const auto& c : plain.comments) {
            CHECK(c == "keep-alive");
        }
        CHECK(plain.keepalives.empty());
        CHECK(plain.reasoning == "Hi");  // thinking mode by default
    }

    TEST_CASE("errors before headers: JSON nested 300,000 levels, then a valid request") {
        // Default limits.body_bytes (32 MiB), so the 600 KB bodies reach the parser; the bodies stay text.
        InProcess s({}, {script({{"rules", {{{"tokens", {"Hi", EOS}}}}}})}, false);
        wait_healthy(s.port());
        const auto p = s.port();
        const std::string path = "/v1/chat/completions";
        const std::string deep = nest(300000);
        const std::string head = R"({"model":")" + model_id + R"(","messages":[{"role":"user","content":"x"}],)";
        const std::vector<std::string> bodies{
            head + R"("tools":[{"type":"function","function":{"name":"f","parameters":)" + deep + "}}]}",
            head + R"("response_format":{"type":"json_schema","json_schema":{"name":"s","schema":)" + deep + "}}}",
            head + R"("surprise":)" + deep + "}"};
        for (const std::string& body : bodies) {
            const auto r = roundtrip(p, request("POST", path, body));
            check_error(r, 400, "invalid_request_error", "invalid_value", std::nullopt);
            CHECK(json::parse(r.body)["error"]["message"] == "The body is nested deeper than 256 levels.");
        }
        // History: the depth hides in a call's arguments string.
        const std::string history = R"({"model":")" + model_id +
                                    R"(","messages":[{"role":"assistant","content":"","tool_calls":[{"id":"c1",)"
                                    R"("type":"function","function":{"name":"f","arguments":")" +
                                    deep +
                                    R"("}}]},{"role":"tool","tool_call_id":"c1","content":"r"},)"
                                    R"({"role":"user","content":"x"}]})";
        check_error(
            roundtrip(p, request("POST", path, history)),
            400,
            "invalid_request_error",
            "invalid_value",
            "messages[0].tool_calls[0].function.arguments");
        const auto r = post_chat(p, chat("x", chat_mode));
        CHECK(r.status == 200);
        CHECK(json::parse(r.body)["choices"][0]["message"]["content"] == "Hi");
    }

    TEST_CASE("errors before headers: request rows, model, HTTP rows, prompt too long, engine rows") {
        const auto final_error = [](const char* code) {
            return json{{"finish_reason", "error"}, {"error", {{"code", code}, {"message", "scripted"}}}};
        };
        InProcess s(
            {"limits.body_bytes=65536"},
            {"context_length=4096",
             "input.max_line_bytes=4096",
             script(
                 {{"rules",
                   {{{"type", "count"}, {"when", {{"contains", "bigcount"}}}, {"prompt_tokens", 9000}},
                    {{"when", {{"contains", "biggen"}}}, {"prompt_tokens", 5000}},
                    {{"when", {{"contains", "backend"}}}, {"final", final_error("backend_error")}},
                    {{"when", {{"contains", "steptime"}}}, {"final", final_error("step_timeout")}},
                    {{"when", {{"contains", "startfail"}}}, {"final", final_error("startup_failed")}},
                    {{"when", {{"contains", "badreq"}}}, {"final", final_error("bad_request")}},
                    {{"when", {{"contains", "cancelme"}}}, {"final", {{"finish_reason", "cancel"}}}}}}})});
        wait_healthy(s.port());
        const auto p = s.port();
        const std::string path = "/v1/chat/completions";

        for (const bool stream : {false, true}) {
            CAPTURE(stream);
            const json st = stream ? streaming : json::object();
            check_error(
                roundtrip(p, request("POST", path, "{\"model\": ")),
                400,
                "invalid_request_error",
                "invalid_value",
                std::nullopt);
            check_error(
                post_chat(p, chat("x", {{"stream", stream}, {"temperature", "hot"}})),
                400,
                "invalid_request_error",
                "invalid_value",
                "temperature");
            check_error(
                post_chat(p, chat("x", {{"stream", stream}, {"temperature", 5}})),
                400,
                "invalid_request_error",
                "invalid_value",
                "temperature");  // GENERATION's range
            check_error(
                post_chat(p, chat("x", {{"stream", stream}, {"max_completion_tokens", 0}})),
                400,
                "invalid_request_error",
                "invalid_value",
                "max_completion_tokens");
            check_error(
                post_chat(p, chat("x", {{"stream", stream}, {"n", 2}})),
                400,
                "invalid_request_error",
                "unsupported_value",
                "n");
            check_error(
                post_chat(p, chat("x", {{"stream", stream}, {"logprobs", true}})),
                400,
                "invalid_request_error",
                "unsupported_value",
                "logprobs");
            json image = chat("x", st);
            image["messages"][0]["content"] = {{{"type", "image_url"}, {"image_url", {{"url", "data:,"}}}}};
            check_error(
                post_chat(p, image), 400, "invalid_request_error", "unsupported_value", "messages[0].content[0].type");
            check_error(
                post_chat(p, chat("x", {{"stream", stream}, {"audio", {{"voice", "x"}}}})),
                400,
                "invalid_request_error",
                "unsupported_parameter",
                "audio");
            check_error(
                post_chat(p, chat("x", {{"stream", stream}, {"tool_choice", {{"type", "web_search"}}}})),
                400,
                "invalid_request_error",
                "unsupported_tool",
                "tool_choice");
            check_error(
                post_chat(p, chat("x", {{"stream", stream}, {"model", "gpt-4o"}})),
                404,
                "invalid_request_error",
                "model_not_found",
                "model");
            check_error(
                post_chat(p, chat("bigcount", st)),
                400,
                "invalid_request_error",
                "context_length_exceeded",
                "messages");
            check_error(
                post_chat(p, chat(std::string(5000, 'y'), st)),
                400,
                "invalid_request_error",
                "context_length_exceeded",
                "messages");
        }
        check_error(post_chat(p, chat("biggen")), 400, "invalid_request_error", "context_length_exceeded", "messages");
        for (const char* kw : {"backend", "steptime", "startfail", "cancelme"}) {
            CAPTURE(kw);
            check_error(post_chat(p, chat(kw)), 503, "server_error", "engine_restarting", std::nullopt, true);
        }
        check_error(post_chat(p, chat("badreq")), 500, "server_error", "internal_error", std::nullopt);

        // The HTTP rows on this API's paths.
        check_error(
            roundtrip(p, request("POST", path + "/x", chat("x").dump())),
            404,
            "invalid_request_error",
            "not_found",
            std::nullopt);
        check_error(
            roundtrip(p, request("POST", path, chat(std::string(70000, 'z')).dump())),
            413,
            "invalid_request_error",
            "request_too_large",
            std::nullopt);
        check_error(
            roundtrip(p, request("POST", path, chat("x").dump(), "Connection: Upgrade\r\nUpgrade: websocket\r\n")),
            426,
            "invalid_request_error",
            "websocket_not_supported",
            std::nullopt);
    }

    TEST_CASE("errors before headers: 401, 429, 503 queue.timeout_s, process end without final") {
        {
            InProcess a({"auth.keys=[\"k1\"]"}, {});
            check_error(
                post_chat(a.port(), chat("x"), "Authorization: Bearer nope\r\n"),
                401,
                "authentication_error",
                "invalid_api_key",
                std::nullopt);
        }
        {
            InProcess q({"queue.max=0"}, {});
            wait_healthy(q.port());
            for (const json& st : {json::object(), streaming}) {
                check_error(
                    post_chat(q.port(), chat("x", st)), 429, "requests", "rate_limit_exceeded", std::nullopt, true);
            }
        }
        {
            InProcess t({"queue.timeout_s=0.3"}, {script({{"startup", {{"ready_ms", nullptr}}}})});
            for (const json& st : {json::object(), streaming}) {
                check_error(
                    post_chat(t.port(), chat("x", st)),
                    503,
                    "server_error",
                    "server_is_overloaded",
                    std::nullopt,
                    true);
            }
        }
        {
            InProcess c(
                {}, {script({{"rules", {{{"actions", {{{"at", 0}, {"exit", {{"code", 4}, {"finals", false}}}}}}}}}})});
            wait_healthy(c.port());
            check_error(post_chat(c.port(), chat("x")), 503, "server_error", "engine_restarting", std::nullopt, true);
        }
    }

    TEST_CASE("errors after headers: prompt too long, engine_restarting, server_error; streaming and not") {
        const auto late_error = [](const char* code) {
            return json{
                {"tokens", {"a", "b", "c"}},
                {"token_ms", 100},
                {"final", {{"finish_reason", "error"}, {"error", {{"code", code}, {"message", "scripted"}}}}}};
        };
        json backend = late_error("backend_error");
        backend["when"] = {{"contains", "backend"}};
        json badreq = late_error("bad_request");
        badreq["when"] = {{"contains", "badreq"}};
        InProcess s(
            {"stream.keepalive_s=0.05", "nonstream.keepalive_s=0.05"},
            {"context_length=4096",
             script(
                 {{"rules",
                   {{{"type", "count"}, {"when", {{"contains", "biggen"}}}, {"delay_ms", 200}},
                    {{"when", {{"contains", "biggen"}}}, {"prompt_tokens", 5000}},
                    backend,
                    badreq}}})});
        wait_healthy(s.port());
        const auto p = s.port();
        const json e = check_stream_error(post_chat_failing(p, chat("biggen", with_usage)), "context_length_exceeded");
        CHECK(e["param"] == "messages");
        CHECK(std::string(e["message"])
                  .starts_with("This model's maximum context length is 4096 tokens. However, your messages resulted in "
                               "5000 tokens."));
        check_abort(post_chat(p, chat("biggen")));
        check_stream_error(post_chat_failing(p, chat("backend", streaming)), "engine_restarting");
        check_abort(post_chat(p, chat("backend")));
        check_stream_error(post_chat_failing(p, chat("badreq", with_usage)), "internal_error");
        check_abort(post_chat(p, chat("badreq")));
        CHECK(s.logs("access").size() >= 6);
    }

    TEST_CASE("a client that disconnects while parked before any header is logged 499 aborted, no error") {
        InProcess s({}, {script({{"startup", {{"ready_ms", nullptr}}}})});  // never ready: the request parks
        send_and_close(s.port(), request("POST", "/v1/chat/completions", chat("hi").dump()), 150ms);
        s.wait_log("access");
        const json a = s.logs("access").at(0);
        CHECK(a["path"] == "/v1/chat/completions");
        CHECK(a["status"] == 499);
        CHECK(a.value("aborted", false));
        CHECK_FALSE(a.contains("error_code"));
        CHECK(s.logs("error").empty());
    }

    TEST_CASE("errors after headers: queue.timeout_s; streaming and not") {
        InProcess t(
            {"queue.timeout_s=0.3", "stream.keepalive_s=0.05", "nonstream.keepalive_s=0.05"},
            {script({{"startup", {{"ready_ms", nullptr}}}})});
        const json e = check_stream_error(post_chat_failing(t.port(), chat("x", with_usage)), "server_is_overloaded");
        CHECK(e["type"] == "server_error");
        check_abort(post_chat(t.port(), chat("x")));
    }

    TEST_CASE("errors after headers: process end without final, streaming and not") {
        InProcess c(
            {"stream.keepalive_s=0.05", "nonstream.keepalive_s=0.05"},
            {script(
                {{"rules",
                  {{{"tokens", {"a", "b", "c", "d"}},
                    {"token_ms", 100},
                    {"actions", {{{"at", 2}, {"exit", {{"code", 4}, {"finals", false}}}}}}}}}})});
        wait_healthy(c.port());
        check_stream_error(post_chat_failing(c.port(), chat("x", streaming)), "engine_restarting");
        wait_healthy(c.port());
        check_abort(post_chat(c.port(), chat("x")));
    }

    // ---- build/ttiom --fake-backend ----

    TEST_CASE("build/ttiom --fake-backend: streaming chat mode, non-streaming thinking, context_length_exceeded") {
        InProcess s(
            {"engine.command=" + json::array({TTIOM_BIN, "--fake-backend"}).dump(), "log.traffic=all"},
            {"context_length=256"},
            false);
        wait_healthy(s.port());
        {
            json body = chat("Hello", chat_mode);
            body.merge_patch(with_usage);
            const Stream st = check_stream(post_chat(s.port(), body), true);
            CHECK(!st.content.empty());
            CHECK(st.reasoning.empty());
            REQUIRE(st.usage);
            std::optional<json> final;
            for (const json& l : s.logs("engine_traffic")) {
                const json q = json::parse(l["line"].get<std::string>(), nullptr, false);
                if (l["dir"] == "out" && q.is_object() && q.value("type", "") == "final") {
                    final = q;
                }
            }
            REQUIRE(final);
            CHECK((*st.usage)["prompt_tokens"] == (*final)["prompt_tokens"]);          // NOLINT
            CHECK((*st.usage)["completion_tokens"] == (*final)["completion_tokens"]);  // NOLINT
        }
        {
            const auto r = post_chat(s.port(), chat("Hello", {{"reasoning_effort", "high"}}));
            REQUIRE(r.status == 200);
            const json m = json::parse(r.body)["choices"][0]["message"];
            CHECK(!m["reasoning_content"].get<std::string>().empty());
            CHECK(m["content"] == "");
        }
        {
            const auto r = post_chat(s.port(), chat(std::string(400, 'w')));
            check_error(r, 400, "invalid_request_error", "context_length_exceeded", "messages");
            const std::string message = json::parse(r.body)["error"]["message"];
            const std::string head =
                "This model's maximum context length is 256 tokens. However, your messages resulted in ";
            CHECK(message.starts_with(head));
            const int n = std::stoi(message.substr(head.size()));
            CHECK(n > 400);
            CHECK(message.substr(head.size() + std::to_string(n).size()).starts_with(" tokens."));
        }
    }
}
