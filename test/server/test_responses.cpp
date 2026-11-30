// SPDX-License-Identifier: Apache-2.0

// 003-SERVER/RESPONSES: suite responses holds the unit cases (the encrypted_content codec, the request builder row
// by row, the Responder's events and objects); suite responses_e2e runs the real run() on the fake engine over a
// loopback socket (happy paths in both dialects, the held response.created, incomplete, reasoning sent back,
// input_tokens, the stateless routes and the error table).

#include <doctest/doctest.h>
#include <zlib.h>

#include <algorithm>
#include <fstream>
#include <map>
#include <nlohmann/json.hpp>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <variant>
#include <vector>

#include "e2e_helpers.hpp"
#include "fake_scripts.hpp"
#include "responses_keys.hpp"
#include "run_fixture.hpp"
#include "server/responses_codec.hpp"
#include "server/responses_render.hpp"
#include "server/responses_request.hpp"
#include "sse.hpp"

using namespace std::chrono_literals;
using nlohmann::json;
using nlohmann::ordered_json;
using ttiom::test::server::call;
using ttiom::test::server::cat;
using ttiom::test::server::check_abort;
using ttiom::test::server::check_error;
using ttiom::test::server::ClientResponse;
using ttiom::test::server::close_calls;
using ttiom::test::server::DSML;
using ttiom::test::server::EOS;
using ttiom::test::server::InProcess;
using ttiom::test::server::Keys;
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
namespace gen = ttiom::server::generation;
namespace rs = ttiom::server::responses;
namespace keys = ttiom::test::server;

namespace {

// ---- key sets (AC: every key of OR's schemas) ----

void check_has(const json& o, const Keys& want, const std::string& what) {
    CAPTURE(what);
    CAPTURE(o.dump());
    REQUIRE(o.is_object());
    for (const std::string& k : want) {
        CHECK_MESSAGE(o.contains(k), what << " lacks " << k);
    }
}

void check_item(const json& item) {
    const std::string type = item.at("type");
    CHECK(item.contains("status"));
    if (type == "reasoning") {
        check_has(item, keys::reasoning_item_keys, "reasoning item");
        for (const json& p : item["content"]) {
            check_has(p, keys::reasoning_text_keys, "reasoning_text");
        }
    } else if (type == "message") {
        check_has(item, keys::message_item_keys, "message item");
        for (const json& p : item["content"]) {
            check_has(p, keys::output_text_keys, "output_text");
        }
    } else if (type == "function_call") {
        check_has(item, keys::function_call_keys, "function_call item");
    } else if (type == "custom_tool_call") {
        check_has(item, keys::custom_tool_call_keys, "custom_tool_call item");
    } else {
        FAIL("unexpected item type " << type);
    }
}

// The response object: OR's 31 keys exactly, its items, tools and usage.
void check_response(const json& r) {
    check_has(r, keys::response_keys, "response");
    CHECK(r.size() == keys::response_keys.size());
    CHECK(r["object"] == "response");
    for (const json& item : r["output"]) {
        check_item(item);
    }
    for (const json& t : r["tools"]) {
        check_has(t, t["type"] == "custom" ? keys::custom_tool_keys : keys::function_tool_keys, "tool");
    }
    if (!r["usage"].is_null()) {
        check_has(r["usage"], keys::usage_keys, "usage");
    }
}

// ---- builder helpers ----

json body(const json& extra = json::object()) {
    json b{{"model", "m"}, {"input", "Hi"}};
    b.merge_patch(extra);
    return b;
}
ordered_json ojson(const json& j) { return ordered_json::parse(j.dump()); }

rs::WireRequest ok(const json& b, const json& history = json::array()) {
    auto x = rs::build_request(ojson(b), ojson(history));
    if (const auto* e = std::get_if<gen::ApiError>(&x)) {
        FAIL("build failed: " << e->code << " " << e->param.value_or("") << ": " << e->message);
    }
    return std::get<rs::WireRequest>(std::move(x));
}
gen::ApiError bad(const json& b) {
    auto x = rs::build_request(ojson(b));
    REQUIRE(std::holds_alternative<gen::ApiError>(x));
    return std::get<gen::ApiError>(x);
}
void check_400(const gen::ApiError& e, const std::string& code, const std::optional<std::string>& param) {
    CHECK(e.status == 400);
    CHECK(e.type == "invalid_request_error");
    CHECK(e.code == code);
    CHECK(e.param == param);
    CHECK(!e.message.empty());
}
json with_input(const json& input, const json& extra = json::object()) {
    json b = body(extra);
    b["input"] = input;
    return b;
}

// A message list as (role, content, reasoning, calls "name(args)", tool_call_id) rows, for compact comparisons.
std::string role_name(gen::Role r) {
    switch (r) {
        case gen::Role::system: return "system";
        case gen::Role::developer: return "developer";
        case gen::Role::user: return "user";
        case gen::Role::assistant: return "assistant";
        case gen::Role::tool: return "tool";
    }
    return "?";
}
json rows(const std::vector<gen::Message>& ms) {
    json out = json::array();
    for (const gen::Message& m : ms) {
        json calls = json::array();
        for (const gen::ToolCall& c : m.tool_calls) {
            calls.push_back((c.custom ? "custom " : "") + c.id + " " + c.name + "(" + c.arguments + ")");
        }
        out.push_back({role_name(m.role), m.content, m.reasoning, calls, m.tool_call_id});
    }
    return out;
}

// ---- renderer helpers ----

rs::NewId counter() {
    auto n = std::make_shared<int>(0);
    return [n](std::string_view prefix) { return std::string(prefix) + std::to_string((*n)++); };
}
std::vector<std::string> types(const std::vector<rs::Event>& events) {
    std::vector<std::string> out;
    out.reserve(events.size());
    for (const auto& e : events) {
        out.push_back(e.type);
    }
    return out;
}
void append(std::vector<rs::Event>& all, std::vector<rs::Event> more) {
    for (auto& e : more) {
        all.push_back(std::move(e));
    }
}

std::string read_file(const std::string& path) {
    std::ifstream in(path);
    REQUIRE(in);
    std::ostringstream s;
    s << in.rdbuf();
    return s.str();
}
std::string tag1_fixture() {
    std::string s = read_file(std::string(TTIOM_SOURCE_DIR) + "/test/data/server/reasoning_tag1.b64");
    while (!s.empty() && s.back() == '\n') {
        s.pop_back();
    }
    return s;
}
// The fixture's command and text: python3 -c 'import base64,zlib;print(base64.b64encode(b"\x01"+zlib.compress(
// "Tag one: ünïcode reasoning".encode())).decode())' > test/data/server/reasoning_tag1.b64
const std::string tag1_text = "Tag one: ünïcode reasoning";

std::string compressed(const std::string& raw) {
    uLongf n = compressBound(static_cast<uLong>(raw.size()));
    std::string out(n, '\0');
    REQUIRE(
        compress2(
            reinterpret_cast<Bytef*>(out.data()),
            &n,
            reinterpret_cast<const Bytef*>(raw.data()),
            static_cast<uLong>(raw.size()),
            9) == Z_OK);
    out.resize(n);
    return out;
}

}  // namespace

TEST_SUITE("responses") {
    // ---- codec ----

    TEST_CASE("codec: tag 0 round trip, base64 strictness") {
        for (const std::string text : {"plain ASCII", "ünïcode → 推理", ""}) {
            CAPTURE(text);
            const std::string e = rs::encode_reasoning(text);
            const auto raw = rs::base64_decode(e);
            REQUIRE(raw);
            CHECK(raw->front() == '\0');    // NOLINT(bugprone-unchecked-optional-access)
            CHECK(raw->substr(1) == text);  // NOLINT(bugprone-unchecked-optional-access)
            CHECK(rs::decode_reasoning(e) == text);
            CHECK(rs::decode_compaction(rs::encode_compaction(text)) == text);
        }
        CHECK(rs::base64_encode("Man") == "TWFu");
        CHECK(rs::base64_encode("Ma") == "TWE=");
        CHECK(rs::base64_encode("M") == "TQ==");
        CHECK(rs::base64_decode("TWE") == "Ma");  // unpadded accepted
        CHECK(rs::base64_decode("TQ") == "M");
        CHECK(!rs::base64_decode("TWFu\n"));
        CHECK(!rs::base64_decode("TW u"));
        CHECK(!rs::base64_decode("TWFuT"));  // 1 mod 4
        CHECK(!rs::base64_decode("T==="));
        CHECK(!rs::base64_decode("TW=u"));
    }

    TEST_CASE("codec: tag 1 round trip") {
        std::string big;
        while (big.size() < (std::size_t{1} << 20)) {
            big += "The model weighs each option before it answers the question. ";
        }
        big.resize(std::size_t{1} << 20);
        for (const std::string& text : std::vector<std::string>{"plain ASCII", "ünïcode → 推理", "", big}) {
            CAPTURE(text.size());
            const std::string e = rs::encode_reasoning(text, true);
            const auto raw = rs::base64_decode(e);
            REQUIRE(raw);
            REQUIRE(raw->size() >= 2);                             // NOLINT(bugprone-unchecked-optional-access)
            CHECK(raw->front() == '\x01');                         // NOLINT(bugprone-unchecked-optional-access)
            CHECK(static_cast<unsigned char>((*raw)[1]) == 0x78);  // NOLINT(bugprone-unchecked-optional-access)
            CHECK(rs::decode_reasoning(e) == text);
            CHECK(rs::encode_reasoning(text, false) == rs::encode_reasoning(text));
        }
        CHECK(rs::encode_reasoning(big, true).size() < rs::encode_reasoning(big).size() / 2);
    }

    TEST_CASE("codec: the committed tag-1 fixture") { CHECK(rs::decode_reasoning(tag1_fixture()) == tag1_text); }

    TEST_CASE("codec: undecodable reasoning and compaction are none") {
        const std::string z = compressed("some reasoning");
        CHECK(!rs::decode_reasoning(""));                                                     // empty: no tag
        CHECK(!rs::decode_reasoning("AH*a"));                                                 // bad character
        CHECK(!rs::decode_reasoning("AGhpQ"));                                                // bad length
        CHECK(!rs::decode_reasoning(rs::base64_encode(std::string("\x02") + "text")));        // unknown tag
        CHECK(!rs::decode_reasoning(rs::base64_encode("\x01" + z.substr(0, z.size() - 3))));  // truncated zlib
        CHECK(!rs::decode_reasoning(rs::base64_encode("\x01" + z + "junk")));                 // trailing bytes
        CHECK(!rs::decode_reasoning(rs::base64_encode("\x01garbage")));                       // not zlib
        CHECK(!rs::decode_reasoning(rs::base64_encode(std::string(1, '\0') + "\xff\xfe")));   // not UTF-8
        CHECK(!rs::decode_compaction("%%%"));
        CHECK(!rs::decode_compaction(rs::base64_encode("\xc3")));
        CHECK(rs::decode_reasoning(rs::base64_encode("\x01" + z)) == "some reasoning");
    }

    TEST_CASE("codec: a zlib bomb over 32 MiB is none") {
        const std::string bomb = compressed(std::string(rs::max_reasoning_bytes + (1 << 20), '\0'));
        CHECK(bomb.size() < 100'000);
        CHECK(!rs::decode_reasoning(rs::base64_encode("\x01" + bomb)));
    }

    // ---- builder: body fields ----

    TEST_CASE("request: parse_body, model, instructions, string input, unknown and ignored fields") {
        CHECK(std::holds_alternative<gen::ApiError>(rs::parse_body("{\"model\": ")));
        CHECK(std::holds_alternative<gen::ApiError>(rs::parse_body("[1]")));
        const auto e = std::get<gen::ApiError>(rs::parse_body("nope"));
        CHECK(e.code == "invalid_value");
        CHECK(!e.param);
        // The unknown field's deepest array opens at depth 255 (accepted), then at 256 (refused).
        const std::string head = R"({"model":"m","input":"Hi","x":)";
        CHECK(std::holds_alternative<ordered_json>(rs::parse_body(head + nest(255) + "}")));
        const auto deep = std::get<gen::ApiError>(rs::parse_body(head + nest(256) + "}"));
        check_400(deep, "invalid_value", std::nullopt);
        CHECK(deep.message == "The body is nested deeper than 256 levels.");

        const auto w = ok(body(
            {{"instructions", "Be brief."},
             {"store", true},
             {"user", "u"},
             {"service_tier", "flex"},
             {"stream_options", {{"include_obfuscation", false}}},
             {"text", {{"verbosity", "low"}}},
             {"reasoning", {{"summary", "auto"}}},
             {"whatever", 1}}));
        CHECK(w.model == "m");
        CHECK(w.request.model == "m");
        CHECK(w.instructions == "Be brief.");
        CHECK(
            rows(w.request.messages) ==
            json{{"system", "Be brief.", "", json::array(), ""}, {"user", "Hi", "", json::array(), ""}});
        CHECK(!w.request.stream);
        CHECK(w.notes.empty());

        json no_model = body();
        no_model.erase("model");
        CHECK(!ok(no_model).request.model);
        check_400(bad(body({{"model", 3}})), "invalid_value", "model");
        check_400(bad(body({{"instructions", 3}})), "invalid_value", "instructions");
        check_400(bad(body({{"input", 3}})), "invalid_value", "input");
        CHECK(ok(body({{"stream", true}})).request.stream);
    }

    TEST_CASE("request: the rejections") {
        check_400(
            bad(body({{"previous_response_id", "resp_x"}})), "previous_response_not_found", "previous_response_id");
        CHECK(ok(body({{"previous_response_id", nullptr}})).request.messages.size() == 1);
        check_400(bad(body({{"background", true}})), "unsupported_value", "background");
        CHECK(ok(body({{"background", false}})).request.messages.size() == 1);
        check_400(bad(body({{"conversation", "conv_1"}})), "unsupported_parameter", "conversation");
        check_400(bad(body({{"top_logprobs", 2}})), "unsupported_value", "top_logprobs");
        CHECK(ok(body({{"top_logprobs", 0}})).request.messages.size() == 1);
    }

    TEST_CASE("request: tools, hosted tools dropped, echoes") {
        const auto w = ok(body(
            {{"tools",
              {{{"type", "function"},
                {"name", "f"},
                {"description", "F"},
                {"parameters", {{"type", "object"}}},
                {"strict", true}},
               {{"type", "web_search"}},
               {{"type", "custom"}, {"name", "patch"}, {"format", {{"type", "grammar"}}}},
               {{"type", "function"}, {"name", "g"}},
               {{"type", "mcp"}, {"server_label", "x"}}}}}));
        REQUIRE(w.request.tools.size() == 3);
        CHECK(w.request.tools[0].name == "f");
        CHECK(w.request.tools[0].description == "F");
        CHECK(w.request.tools[0].parameters == ordered_json{{"type", "object"}});
        CHECK(w.request.tools[1].custom);
        CHECK(w.request.tools[1].name == "patch");
        CHECK(w.request.tools[2].parameters.is_null());
        REQUIRE(w.notes.size() == 2);
        CHECK(w.notes[0].what == "tool_dropped");
        CHECK(w.notes[0].detail == "web_search");
        CHECK(
            json::parse(w.tools.dump()) ==
            json::parse(
                R"([{"type":"function","name":"f","description":"F","parameters":{"type":"object"},"strict":true},
                  {"type":"custom","name":"patch","description":null,"format":{"type":"grammar"}},
                  {"type":"function","name":"g","description":null,"parameters":null,"strict":null}])"));
        check_400(bad(body({{"tools", {{{"type", "function"}}}}})), "invalid_value", "tools[0].name");
        check_400(bad(body({{"tools", {{{"name", "f"}}}}})), "invalid_value", "tools[0].type");
        check_400(bad(body({{"tools", "f"}})), "invalid_value", "tools");
    }

    TEST_CASE("request: tool_choice and parallel_tool_calls") {
        using Kind = gen::ToolChoice::Kind;
        CHECK(ok(body()).request.tool_choice.kind == Kind::auto_);
        CHECK(ok(body()).tool_choice == "auto");
        CHECK(ok(body({{"tool_choice", "none"}})).request.tool_choice.kind == Kind::none);
        CHECK(ok(body({{"tool_choice", "required"}})).request.tool_choice.kind == Kind::required);
        const auto named = ok(body({{"tool_choice", {{"type", "function"}, {"name", "f"}}}}));
        CHECK(named.request.tool_choice.kind == Kind::named);
        CHECK(named.request.tool_choice.name == "f");
        CHECK(json::parse(named.tool_choice.dump()) == json{{"type", "function"}, {"name", "f"}});
        CHECK(ok(body({{"tool_choice", {{"type", "custom"}, {"name", "p"}}}})).request.tool_choice.name == "p");
        const auto allowed = ok(body(
            {{"tool_choice",
              {{"type", "allowed_tools"},
               {"mode", "required"},
               {"tools",
                {{{"type", "function"}, {"name", "f"}},
                 {{"type", "web_search"}},
                 {{"type", "custom"}, {"name", "p"}}}}}}}));
        CHECK(allowed.request.tool_choice.kind == Kind::allowed);
        CHECK(allowed.request.tool_choice.allowed_required);
        CHECK(allowed.request.tool_choice.allowed == std::vector<std::string>{"f", "p"});
        for (const char* hosted : {"web_search", "web_search_preview", "file_search", "code_interpreter", "mcp"}) {
            CAPTURE(hosted);
            check_400(bad(body({{"tool_choice", {{"type", hosted}}}})), "unsupported_tool", "tool_choice");
        }
        check_400(bad(body({{"tool_choice", "sometimes"}})), "invalid_value", "tool_choice");
        check_400(bad(body({{"tool_choice", {{"type", "function"}}}})), "invalid_value", "tool_choice.name");
        check_400(
            bad(body({{"tool_choice", {{"type", "allowed_tools"}, {"mode", "x"}, {"tools", json::array()}}}})),
            "invalid_value",
            "tool_choice.mode");
        CHECK(ok(body({{"parallel_tool_calls", false}})).request.parallel_tool_calls == false);
        CHECK(!ok(body({{"parallel_tool_calls", false}})).parallel_tool_calls);
        CHECK(ok(body()).parallel_tool_calls);
        check_400(bad(body({{"parallel_tool_calls", 1}})), "invalid_value", "parallel_tool_calls");
    }

    TEST_CASE("request: reasoning, sampling, max_output_tokens, text.format, include, echoes") {
        CHECK(ok(body({{"reasoning", {{"effort", "none"}}}})).request.effort == gen::Effort::none);
        const auto high = ok(body({{"reasoning", {{"effort", "high"}}}}));
        CHECK(high.request.effort == gen::Effort::high);
        CHECK(high.effort == "high");
        CHECK(!ok(body()).effort);
        check_400(bad(body({{"reasoning", {{"effort", "huge"}}}})), "invalid_value", "reasoning.effort");
        check_400(bad(body({{"reasoning", "high"}})), "invalid_value", "reasoning");

        const auto s = ok(body(
            {{"temperature", 0.5},
             {"top_p", 0.9},
             {"presence_penalty", 0.5},
             {"max_output_tokens", 64},
             {"max_tool_calls", 3},
             {"truncation", "auto"},
             {"metadata", {{"k", "v"}}},
             {"safety_identifier", "s"},
             {"prompt_cache_key", "c"}}));
        CHECK(s.request.temperature == 0.5);
        CHECK(s.request.top_p == 0.9);
        CHECK(s.request.penalties);
        CHECK(s.request.max_tokens == 64);
        CHECK(s.max_output_tokens == 64);
        CHECK(s.max_tool_calls == 3);
        CHECK(s.truncation == "auto");
        CHECK(json::parse(s.metadata.dump()) == json{{"k", "v"}});
        CHECK(s.safety_identifier == "s");
        CHECK(s.prompt_cache_key == "c");
        CHECK(!ok(body({{"frequency_penalty", 0}})).request.penalties);
        check_400(bad(body({{"temperature", "hot"}})), "invalid_value", "temperature");
        check_400(bad(body({{"max_output_tokens", 1.5}})), "invalid_value", "max_output_tokens");

        using F = gen::ResponseFormat::Kind;
        CHECK(ok(body()).request.response_format.kind == F::text);
        CHECK(json::parse(ok(body()).text_format.dump()) == json{{"type", "text"}});
        CHECK(
            ok(body({{"text", {{"format", {{"type", "json_object"}}}}}})).request.response_format.kind ==
            F::json_object);
        const auto js = ok(body(
            {{"text",
              {{"format",
                {{"type", "json_schema"}, {"name", "n"}, {"schema", {{"type", "object"}}}, {"strict", true}}}}}}));
        CHECK(js.request.response_format.kind == F::json_schema);
        CHECK(js.request.response_format.name == "n");
        CHECK(js.request.response_format.strict);
        CHECK(js.text_format["name"] == "n");
        check_400(bad(body({{"text", {{"format", {{"type", "json_schema"}}}}}})), "invalid_value", "text.format.name");
        check_400(bad(body({{"text", {{"format", {{"type", "xml"}}}}}})), "invalid_value", "text.format.type");

        CHECK(!ok(body()).include_encrypted);
        CHECK(
            ok(body({{"include", {"message.output_text.logprobs", "reasoning.encrypted_content"}}})).include_encrypted);
        CHECK(!ok(body({{"include", {"message.output_text.logprobs"}}})).include_encrypted);
        check_400(bad(body({{"include", {1}}})), "invalid_value", "include[0]");
    }

    TEST_CASE("request: schemas keep the client's key order") {
        const std::string b = R"({"input":"x","tools":[{"type":"function","name":"f","parameters":{"z":1,"a":2}}],)"
                              R"("text":{"format":{"type":"json_schema","name":"n","schema":{"y":1,"b":2}}}})";
        const auto x = rs::build_request(std::get<ordered_json>(rs::parse_body(b)));
        const auto& wr = std::get<rs::WireRequest>(x);
        CHECK(wr.request.tools[0].parameters.dump() == R"({"z":1,"a":2})");
        CHECK(wr.request.response_format.schema.dump() == R"({"y":1,"b":2})");
    }

    TEST_CASE("wire_error renames neutral params") {
        const auto renamed = [](const char* p) { return rs::wire_error(gen::invalid_value(p, "x")).param; };
        CHECK(renamed("messages") == "input");
        CHECK(renamed("messages[2].content") == "input");
        CHECK(renamed("max_tokens") == "max_output_tokens");
        CHECK(renamed("response_format") == "text.format");
        CHECK(renamed("reasoning_effort") == "reasoning.effort");
        CHECK(renamed("temperature") == "temperature");
        CHECK(renamed("tool_choice") == "tool_choice");
        CHECK(rs::wire_error(gen::model_not_found("x")).param == "model");
    }

    // ---- builder: input items ----

    TEST_CASE("request: message items, roles, content parts") {
        const auto w = ok(with_input(
            {{{"type", "message"}, {"role", "developer"}, {"content", "dev"}},
             {{"role", "system"}, {"content", {{{"type", "input_text"}, {"text", "sys"}}}}},
             {{"role", "user"},
              {"content", {{{"type", "input_text"}, {"text", "a"}}, {{"type", "input_text"}, {"text", "b"}}}}},
             {{"type", "message"},
              {"role", "assistant"},
              {"phase", "final_answer"},
              {"content", {{{"type", "output_text"}, {"text", "c"}}, {{"type", "refusal"}, {"refusal", "d"}}}}}}));
        CHECK(
            rows(w.request.messages) == json{
                                            {"developer", "dev", "", json::array(), ""},
                                            {"system", "sys", "", json::array(), ""},
                                            {"user", "ab", "", json::array(), ""},
                                            {"assistant", "cd", "", json::array(), ""}});
        for (const char* part : {"input_image", "input_file", "input_audio"}) {
            CAPTURE(part);
            check_400(
                bad(with_input(
                    {{{"role", "user"}, {"content", "x"}},
                     {{"role", "user"},
                      {"content",
                       {{{"type", "input_text"}, {"text", "a"}}, {{"type", part}, {"image_url", "data:,"}}}}}})),
                "unsupported_value",
                "input[1].content[1]");
        }
        check_400(
            bad(with_input({{{"role", "user"}, {"content", {{{"type", "video"}}}}}})),
            "invalid_value",
            "input[0].content[0].type");
        check_400(bad(with_input({{{"role", "robot"}, {"content", "x"}}})), "invalid_value", "input[0].role");
        check_400(bad(with_input({{{"role", "user"}}})), "invalid_value", "input[0].content");
        check_400(bad(with_input({{{"content", "x"}}})), "invalid_value", "input[0].type");
        check_400(bad(with_input({{{"type", "message"}, {"content", "x"}}})), "invalid_value", "input[0].role");
        check_400(bad(with_input({"x"})), "invalid_value", "input[0]");
    }

    TEST_CASE("request: tool calls and outputs, turn folding") {
        const auto w = ok(with_input(
            {{{"role", "user"}, {"content", "go"}},
             {{"type", "reasoning"},
              {"summary", json::array()},
              {"content", {{{"type", "reasoning_text"}, {"text", "think "}}}}},
             {{"type", "message"}, {"role", "assistant"}, {"content", {{{"type", "output_text"}, {"text", "ok"}}}}},
             {{"type", "reasoning"},
              {"summary", json::array()},
              {"content", {{{"type", "reasoning_text"}, {"text", "more"}}}}},
             {{"type", "function_call"}, {"call_id", "c1"}, {"name", "f"}, {"arguments", "{\"k\":1}"}},
             {{"type", "custom_tool_call"}, {"call_id", "c2"}, {"name", "patch"}, {"input", "raw"}},
             {{"type", "function_call_output"}, {"call_id", "c1"}, {"output", "one"}},
             {{"type", "custom_tool_call_output"},
              {"call_id", "c2"},
              {"output", {{{"type", "input_text"}, {"text", "tw"}}, {{"type", "input_text"}, {"text", "o"}}}}},
             {{"type", "function_call"}, {"call_id", "c3"}, {"name", "g"}, {"arguments", "{}"}},
             {{"type", "function_call_output"}, {"call_id", "c3"}, {"output", "three"}},
             {{"role", "user"}, {"content", "next"}}}));
        CHECK(
            rows(w.request.messages) ==
            json{
                {"user", "go", "", json::array(), ""},
                {"assistant", "ok", "think more", {"c1 f({\"k\":1})", "custom c2 patch(raw)"}, ""},
                {"tool", "one", "", json::array(), "c1"},
                {"tool", "two", "", json::array(), "c2"},
                {"assistant", "", "", {"c3 g({})"}, ""},
                {"tool", "three", "", json::array(), "c3"},
                {"user", "next", "", json::array(), ""}});
        check_400(
            bad(with_input({{{"type", "function_call"}, {"name", "f"}, {"arguments", "{}"}}})),
            "invalid_value",
            "input[0].call_id");
        check_400(
            bad(with_input({{{"type", "function_call"}, {"call_id", "c"}, {"name", "f"}}})),
            "invalid_value",
            "input[0].arguments");
        check_400(
            bad(with_input({{{"type", "function_call_output"}, {"call_id", "c"}}})),
            "invalid_value",
            "input[0].output");
        check_400(
            bad(with_input(
                {{{"type", "function_call_output"}, {"call_id", "c"}, {"output", {{{"type", "input_image"}}}}}})),
            "unsupported_value",
            "input[0].output[0]");
    }

    TEST_CASE("request: reasoning from encrypted_content, undecodable, compaction, item_reference, unknown items") {
        const auto w = ok(with_input(
            {{{"role", "user"}, {"content", "q"}},
             {{"type", "reasoning"}, {"summary", json::array()}, {"encrypted_content", rs::encode_reasoning("zero")}},
             {{"type", "message"}, {"role", "assistant"}, {"content", "a1"}},
             {{"role", "user"}, {"content", "q2"}},
             {{"type", "reasoning"},
              {"summary", json::array()},
              {"content", json::array()},
              {"encrypted_content", tag1_fixture()}},
             {{"type", "message"}, {"role", "assistant"}, {"content", "a2"}},
             {{"type", "reasoning"},
              {"summary", {{{"type", "summary_text"}, {"text", "ignored"}}}},
              {"content", {{{"type", "reasoning_text"}, {"text", "text wins"}}}},
              {"encrypted_content", rs::encode_reasoning("not used")}},
             {{"type", "reasoning"}, {"summary", json::array()}, {"encrypted_content", "gAAAAABfOpenAIciphertext=="}},
             {{"type", "compaction"}, {"encrypted_content", rs::encode_compaction("the summary")}},
             {{"type", "compaction"}, {"encrypted_content", "%%"}},
             {{"type", "web_search_call"}, {"id", "ws_1"}},
             {{"type", "local_shell_call"}, {"id", "ls_1"}}}));
        CHECK(
            rows(w.request.messages) == json{
                                            {"user", "q", "", json::array(), ""},
                                            {"assistant", "a1", "zero", json::array(), ""},
                                            {"user", "q2", "", json::array(), ""},
                                            {"assistant", "a2", tag1_text + "text wins", json::array(), ""},
                                            {"user", "the summary", "", json::array(), ""}});
        std::vector<std::string> notes;
        notes.reserve(w.notes.size());
        for (const auto& n : w.notes) {
            notes.push_back(n.what + " " + n.detail);
        }
        CHECK(
            notes == std::vector<std::string>{
                         "reasoning_undecodable input[7]",
                         "compaction_undecodable input[9]",
                         "item_ignored input[10]: web_search_call",
                         "item_ignored input[11]: local_shell_call"});
        check_400(bad(with_input({{{"type", "item_reference"}, {"id", "msg_1"}}})), "unsupported_value", "input[0]");
    }

    TEST_CASE("request: reasoning with no text opens no turn; compaction with no encrypted_content is dropped") {
        const auto w = ok(with_input(
            {{{"role", "user"}, {"content", "q"}},
             {{"type", "reasoning"}, {"summary", json::array()}, {"encrypted_content", "gAAAAABfOpenAIciphertext=="}},
             {{"role", "user"}, {"content", "q2"}},
             {{"type", "reasoning"}, {"summary", json::array()}},
             {{"type", "reasoning"},
              {"summary", json::array()},
              {"content", {{{"type", "reasoning_text"}, {"text", ""}}}}},
             {{"role", "user"}, {"content", "q3"}},
             {{"type", "compaction"}},
             {{"type", "compaction"}, {"encrypted_content", nullptr}},
             {{"type", "compaction"}, {"encrypted_content", ""}}}));
        CHECK(
            rows(w.request.messages) == json{
                                            {"user", "q", "", json::array(), ""},
                                            {"user", "q2", "", json::array(), ""},
                                            {"user", "q3", "", json::array(), ""}});
        std::vector<std::string> notes;
        notes.reserve(w.notes.size());
        for (const auto& n : w.notes) {
            notes.push_back(n.what + " " + n.detail);
        }
        CHECK(
            notes == std::vector<std::string>{
                         "reasoning_undecodable input[1]",
                         "compaction_undecodable input[6]",
                         "compaction_undecodable input[7]",
                         "compaction_undecodable input[8]"});
    }

    TEST_CASE("request: history is prepended to input, with history paths") {
        const json history = {
            {{"role", "user"}, {"content", "earlier"}},
            {{"type", "message"}, {"role", "assistant"}, {"content", "reply"}}};
        const auto w =
            ok(with_input(
                   {{{"type", "function_call"}, {"call_id", "c"}, {"name", "f"}, {"arguments", "{}"}},
                    {{"role", "user"}, {"content", "now"}}},
                   {{"instructions", "sys"}}),
               history);
        CHECK(
            rows(w.request.messages) == json{
                                            {"system", "sys", "", json::array(), ""},
                                            {"user", "earlier", "", json::array(), ""},
                                            {"assistant", "reply", "", {"c f({})"}, ""},
                                            {"user", "now", "", json::array(), ""}});
        const auto e = rs::build_request(ojson(body()), ojson(json{{{"role", "robot"}, {"content", "x"}}}));
        REQUIRE(std::holds_alternative<gen::ApiError>(e));
        CHECK(std::get<gen::ApiError>(e).param == "history[0].role");
    }

    // ---- renderer ----

    TEST_CASE("render: reasoning, message, function call, custom call: event order, ids, numbering, keys") {
        rs::WireRequest w = ok(body(
            {{"tools", {{{"type", "function"}, {"name", "f"}}, {{"type", "custom"}, {"name", "patch"}}}},
             {"include", {"reasoning.encrypted_content"}}}));
        for (const rs::Dialect d : {rs::Dialect::openai, rs::Dialect::openresponses}) {
            const bool oa = d == rs::Dialect::openai;
            rs::Responder r(w, "m", 100, d, counter());
            CHECK(r.id() == "resp_0");
            std::vector<rs::Event> all;
            append(all, r.reasoning("Hm"));
            append(all, r.reasoning(""));
            append(all, r.reasoning(" so"));
            append(all, r.content("Yes"));
            append(all, r.content(""));
            append(all, r.tool_call_start({0, "call_a", "f", false}));
            append(all, r.tool_call_arguments(0, "{\"k\":"));
            append(all, r.tool_call_arguments(0, ""));
            append(all, r.tool_call_arguments(0, "1}"));
            append(all, r.tool_call_done(0, ""));
            append(all, r.tool_call_start({1, "call_b", "patch", true}));
            append(all, r.tool_call_done(1, "*** raw ***"));
            append(all, r.finish(gen::Finish::tool_calls, {10, 7, 2, 0}, 123));
            const std::string rd = oa ? "response.reasoning_text.delta" : "response.reasoning.delta";
            const std::string rdone = oa ? "response.reasoning_text.done" : "response.reasoning.done";
            CHECK(
                types(all) == std::vector<std::string>{
                                  "response.created",
                                  "response.in_progress",
                                  "response.output_item.added",
                                  "response.content_part.added",
                                  rd,
                                  rd,
                                  rdone,
                                  "response.content_part.done",
                                  "response.output_item.done",
                                  "response.output_item.added",
                                  "response.content_part.added",
                                  "response.output_text.delta",
                                  "response.output_text.done",
                                  "response.content_part.done",
                                  "response.output_item.done",
                                  "response.output_item.added",
                                  "response.function_call_arguments.delta",
                                  "response.function_call_arguments.delta",
                                  "response.function_call_arguments.done",
                                  "response.output_item.done",
                                  "response.output_item.added",
                                  "response.custom_tool_call_input.delta",
                                  "response.custom_tool_call_input.done",
                                  "response.output_item.done",
                                  "response.completed"});
            for (std::size_t i = 0; i < all.size(); ++i) {
                CHECK(all[i].data["sequence_number"] == i);
                CHECK(all[i].data["type"] == all[i].type);
            }
            const json created = json::parse(all[0].data.dump());
            check_response(created["response"]);
            CHECK(created["response"]["status"] == "in_progress");
            CHECK(created["response"]["output"] == json::array());
            CHECK(created["response"]["usage"].is_null());
            const json added = json::parse(all[2].data.dump());
            CHECK(
                added["item"] == json{
                                     {"id", "rs_1"},
                                     {"type", "reasoning"},
                                     {"status", "in_progress"},
                                     {"summary", json::array()},
                                     {"content", json::array()}});
            CHECK(
                json::parse(all[4].data.dump()) == json{
                                                       {"type", rd},
                                                       {"sequence_number", 4},
                                                       {"item_id", "rs_1"},
                                                       {"output_index", 0},
                                                       {"content_index", 0},
                                                       {"delta", "Hm"}});
            CHECK(all[6].data["text"] == "Hm so");
            const json rs_done = json::parse(all[8].data.dump())["item"];
            CHECK(rs_done["status"] == "completed");
            CHECK(rs_done["content"] == json{{{"type", "reasoning_text"}, {"text", "Hm so"}}});
            CHECK(rs_done["encrypted_content"] == rs::encode_reasoning("Hm so"));
            CHECK(!added["item"].contains("encrypted_content"));
            CHECK(
                json::parse(all[11].data.dump()) == json{
                                                        {"type", "response.output_text.delta"},
                                                        {"sequence_number", 11},
                                                        {"item_id", "msg_2"},
                                                        {"output_index", 1},
                                                        {"content_index", 0},
                                                        {"delta", "Yes"},
                                                        {"logprobs", json::array()}});
            CHECK(
                json::parse(all[14].data.dump())["item"] ==
                json::parse(rs::message_item("msg_2", "Yes", "completed").dump()));
            CHECK(
                json::parse(all[18].data.dump()) == json{
                                                        {"type", "response.function_call_arguments.done"},
                                                        {"sequence_number", 18},
                                                        {"item_id", "fc_3"},
                                                        {"output_index", 2},
                                                        {"name", "f"},
                                                        {"arguments", "{\"k\":1}"}});
            CHECK(all[21].data["delta"] == "*** raw ***");
            CHECK(
                json::parse(all[23].data.dump())["item"] == json{
                                                                {"id", "ctc_4"},
                                                                {"type", "custom_tool_call"},
                                                                {"status", "completed"},
                                                                {"call_id", "call_b"},
                                                                {"name", "patch"},
                                                                {"input", "*** raw ***"}});
            const json done = json::parse(all.back().data.dump())["response"];
            check_response(done);
            CHECK(done == json::parse(r.response_json().dump()));
            CHECK(done["status"] == "completed");
            CHECK(done["completed_at"] == 123);
            CHECK(done["created_at"] == 100);
            CHECK(done["output"].size() == 4);
            CHECK(done["usage"] == json::parse(R"({"input_tokens":10,"output_tokens":7,"total_tokens":17,
                "input_tokens_details":{"cached_tokens":0},"output_tokens_details":{"reasoning_tokens":2}})"));
            for (const json& e : {created, json::parse(all[1].data.dump())}) {
                check_response(e["response"]);
            }
        }
    }

    TEST_CASE("render: defaults and echoes of the response object") {
        const json minimal = json::parse(
            rs::Responder(ok(body()), "deepseek", 5, rs::Dialect::openai, counter()).response_json().dump());
        check_response(minimal);
        CHECK(minimal == json::parse(R"({"id":"resp_0","object":"response","created_at":5,"completed_at":null,
            "status":"in_progress","incomplete_details":null,"model":"deepseek","previous_response_id":null,
            "instructions":null,"output":[],"error":null,"tools":[],"tool_choice":"auto","truncation":"disabled",
            "parallel_tool_calls":true,"text":{"format":{"type":"text"}},"top_p":1.0,"presence_penalty":0.0,
            "frequency_penalty":0.0,"top_logprobs":0,"temperature":1.0,"reasoning":{"effort":null,"summary":null},
            "usage":null,"max_output_tokens":null,"max_tool_calls":null,"store":false,"background":false,
            "service_tier":"default","metadata":{},"safety_identifier":null,"prompt_cache_key":null})"));
        const rs::WireRequest w = ok(body(
            {{"instructions", "I"},
             {"tool_choice", "required"},
             {"temperature", 0.2},
             {"top_p", 0.5},
             {"reasoning", {{"effort", "low"}}},
             {"max_output_tokens", 9},
             {"metadata", {{"a", "b"}}},
             {"parallel_tool_calls", false}}));
        const json e = json::parse(rs::Responder(w, "m", 5, rs::Dialect::openai, counter()).response_json().dump());
        check_response(e);
        CHECK(e["instructions"] == "I");
        CHECK(e["tool_choice"] == "required");
        CHECK(e["temperature"] == 0.2);
        CHECK(e["top_p"] == 0.5);
        CHECK(e["reasoning"] == json{{"effort", "low"}, {"summary", nullptr}});
        CHECK(e["max_output_tokens"] == 9);
        CHECK(e["metadata"] == json{{"a", "b"}});
        CHECK(e["parallel_tool_calls"] == false);
    }

    TEST_CASE("render: no encrypted_content without the include; a terminal with no output") {
        const rs::WireRequest w = ok(body());
        rs::Responder r(w, "m", 1, rs::Dialect::openai, counter());
        std::vector<rs::Event> all = r.reasoning("x");
        append(all, r.finish(gen::Finish::stop, {}, 2));
        const json item = json::parse(r.response_json().dump())["output"][0];
        CHECK(!item.contains("encrypted_content"));

        rs::Responder empty(w, "m", 1, rs::Dialect::openai, counter());
        const auto ev = empty.finish(gen::Finish::stop, {3, 0, 0, 0}, 2);
        CHECK(types(ev) == std::vector<std::string>{"response.created", "response.in_progress", "response.completed"});
        CHECK(ev[0].data["response"]["status"] == "in_progress");
        CHECK(ev[2].data["response"]["output"].empty());
    }

    TEST_CASE("render: compress_reasoning writes the reasoning item's encrypted_content as tag 1") {
        const rs::WireRequest w = ok(body({{"include", {"reasoning.encrypted_content"}}}));
        rs::Responder r(w, "m", 1, rs::Dialect::openai, counter(), true);
        std::vector<rs::Event> all = r.reasoning("Hm so");
        append(all, r.finish(gen::Finish::stop, {}, 2));
        const std::string enc = json::parse(r.response_json().dump())["output"][0]["encrypted_content"];
        const auto raw = rs::base64_decode(enc);
        REQUIRE(raw);
        CHECK(raw->front() == '\x01');  // NOLINT(bugprone-unchecked-optional-access)
        CHECK(rs::decode_reasoning(enc) == "Hm so");
    }

    TEST_CASE("render: an empty reasoning is an item with empty content before the first output") {
        const rs::WireRequest w = ok(
            body({{"tools", {{{"type", "function"}, {"name", "f"}}}}, {"include", {"reasoning.encrypted_content"}}}));
        const json added_item{
            {"id", "rs_1"},
            {"type", "reasoning"},
            {"status", "in_progress"},
            {"summary", json::array()},
            {"content", json::array()}};
        json done_item = added_item;
        done_item["status"] = "completed";
        done_item["encrypted_content"] = rs::encode_reasoning("");
        const std::vector<std::string> head{
            "response.created", "response.in_progress", "response.output_item.added", "response.output_item.done"};
        const auto check_head = [&](const std::vector<rs::Event>& all, const rs::Responder& r) {
            const std::vector<std::string> t = types(all);
            REQUIRE(t.size() >= 4);
            CHECK(std::vector<std::string>(t.begin(), t.begin() + 4) == head);
            CHECK(json::parse(all[2].data.dump())["item"] == added_item);
            CHECK(json::parse(all[3].data.dump())["item"] == done_item);
            CHECK(json::parse(r.response_json().dump())["output"][0] == done_item);
        };

        SUBCASE("then content") {
            rs::Responder r(w, "m", 1, rs::Dialect::openai, counter());
            std::vector<rs::Event> all = r.reasoning_end();
            append(all, r.content("Yes"));
            append(all, r.finish(gen::Finish::stop, {}, 2));
            check_head(all, r);
            const std::vector<std::string> t = types(all);
            CHECK(
                std::vector<std::string>(t.begin() + 4, t.end()) == std::vector<std::string>{
                                                                        "response.output_item.added",
                                                                        "response.content_part.added",
                                                                        "response.output_text.delta",
                                                                        "response.output_text.done",
                                                                        "response.content_part.done",
                                                                        "response.output_item.done",
                                                                        "response.completed"});
            const json out = json::parse(r.response_json().dump())["output"];
            REQUIRE(out.size() == 2);
            CHECK(out[1] == json::parse(rs::message_item("msg_2", "Yes", "completed").dump()));
        }
        SUBCASE("then a call") {
            rs::Responder r(w, "m", 1, rs::Dialect::openai, counter());
            std::vector<rs::Event> all = r.reasoning_end();
            append(all, r.tool_call_start({0, "call_a", "f", false}));
            append(all, r.tool_call_done(0, ""));
            append(all, r.finish(gen::Finish::tool_calls, {}, 2));
            check_head(all, r);
            CHECK(all[4].type == "response.output_item.added");
            CHECK(all[4].data["item"]["type"] == "function_call");
            CHECK(all[4].data["output_index"] == 1);
        }
        SUBCASE("then finish") {
            rs::Responder r(w, "m", 1, rs::Dialect::openai, counter());
            std::vector<rs::Event> all = r.reasoning_end();
            append(all, r.finish(gen::Finish::stop, {}, 2));
            check_head(all, r);
            CHECK(types(all).size() == 5);
            CHECK(all.back().type == "response.completed");
        }
        SUBCASE("compress_reasoning: tag 1 of the empty text") {
            rs::Responder r(w, "m", 1, rs::Dialect::openai, counter(), true);
            std::vector<rs::Event> all = r.reasoning_end();
            append(all, r.finish(gen::Finish::stop, {}, 2));
            const std::string enc = json::parse(r.response_json().dump())["output"][0]["encrypted_content"];
            const auto raw = rs::base64_decode(enc);
            REQUIRE(raw);
            CHECK(raw->front() == '\x01');  // NOLINT(bugprone-unchecked-optional-access)
            CHECK(rs::decode_reasoning(enc) == "");
        }
        SUBCASE("without the include: no encrypted_content") {
            const rs::WireRequest plain = ok(body());
            rs::Responder r(plain, "m", 1, rs::Dialect::openai, counter());
            std::vector<rs::Event> all = r.reasoning_end();
            append(all, r.finish(gen::Finish::stop, {}, 2));
            REQUIRE(all.size() == 5);
            CHECK(!all[3].data["item"].contains("encrypted_content"));
            CHECK(!json::parse(r.response_json().dump())["output"][0].contains("encrypted_content"));
            CHECK(all[3].data["item"]["content"] == ordered_json::array());
        }
        SUBCASE("after non-empty reasoning: nothing, and the item stays open") {
            const auto run = [&](bool end, gen::Finish f) {
                rs::Responder r(w, "m", 1, rs::Dialect::openai, counter());
                std::vector<rs::Event> all = r.reasoning("Hm");
                if (end) {
                    const std::vector<rs::Event> none = r.reasoning_end();
                    CHECK(none.empty());
                }
                if (f != gen::Finish::length) {
                    append(all, r.content("Yes"));
                }
                append(all, r.finish(f, {}, 2));
                json j = json::array();
                for (const rs::Event& e : all) {
                    j.push_back(json::parse(e.data.dump()));
                }
                return std::pair{j, json::parse(r.response_json().dump())};
            };
            CHECK(run(true, gen::Finish::stop) == run(false, gen::Finish::stop));
            const auto [events, response] = run(true, gen::Finish::length);
            CHECK(events == run(false, gen::Finish::length).first);
            CHECK(response["output"][0]["status"] == "incomplete");
        }
    }

    TEST_CASE("render: length → the open item incomplete, then response.incomplete") {
        const rs::WireRequest w = ok(body());
        rs::Responder r(w, "m", 1, rs::Dialect::openai, counter());
        std::vector<rs::Event> all = r.reasoning("x");
        append(all, r.content("partial"));
        append(all, r.finish(gen::Finish::length, {5, 2, 1, 0}, 9));
        CHECK(
            types(all) == std::vector<std::string>{
                              "response.created",
                              "response.in_progress",
                              "response.output_item.added",
                              "response.content_part.added",
                              "response.reasoning_text.delta",
                              "response.reasoning_text.done",
                              "response.content_part.done",
                              "response.output_item.done",
                              "response.output_item.added",
                              "response.content_part.added",
                              "response.output_text.delta",
                              "response.output_text.done",
                              "response.content_part.done",
                              "response.output_item.done",
                              "response.incomplete"});
        CHECK(all[13].data["item"]["status"] == "incomplete");
        const json resp = json::parse(all.back().data.dump())["response"];
        check_response(resp);
        CHECK(resp["status"] == "incomplete");
        CHECK(resp["incomplete_details"] == json{{"reason", "max_output_tokens"}});
        CHECK(resp["completed_at"].is_null());
        CHECK(resp["output"][0]["status"] == "completed");
        CHECK(resp["output"][1]["status"] == "incomplete");
        CHECK(resp["output"][1]["content"][0]["text"] == "partial");

        rs::Responder call(w, "m", 1, rs::Dialect::openai, counter());
        call.tool_call_start({0, "c", "f", false});
        call.tool_call_arguments(0, "{\"k\":\"v");
        const auto end = call.finish(gen::Finish::length, {}, 2);
        CHECK(
            types(end) ==
            std::vector<std::string>{
                "response.function_call_arguments.done", "response.output_item.done", "response.incomplete"});
        CHECK(end[1].data["item"]["status"] == "incomplete");
        CHECK(end[1].data["item"]["arguments"] == "{\"k\":\"v");

        rs::Responder none(w, "m", 1, rs::Dialect::openai, counter());
        none.content("done");
        none.content("");
        CHECK(types(none.tool_call_done(7, "")).empty());
    }

    TEST_CASE("render: an incomplete call → its item incomplete, then the next item") {
        const rs::WireRequest w = ok(body());
        rs::Responder r(w, "m", 1, rs::Dialect::openai, counter());
        std::vector<rs::Event> all = r.tool_call_start({0, "c", "f", false});
        append(all, r.tool_call_arguments(0, "{\"tags\": [\""));
        append(all, r.tool_call_arguments(0, "\"\n"));
        append(all, r.tool_call_incomplete(0, ""));
        append(all, r.content("raw"));
        append(all, r.finish(gen::Finish::stop, {}, 2));
        CHECK(
            types(all) == std::vector<std::string>{
                              "response.created",
                              "response.in_progress",
                              "response.output_item.added",
                              "response.function_call_arguments.delta",
                              "response.function_call_arguments.delta",
                              "response.function_call_arguments.done",
                              "response.output_item.done",
                              "response.output_item.added",
                              "response.content_part.added",
                              "response.output_text.delta",
                              "response.output_text.done",
                              "response.content_part.done",
                              "response.output_item.done",
                              "response.completed"});
        const std::string fragment = "{\"tags\": [\"\"\n";
        CHECK(all[5].data["arguments"] == fragment);
        CHECK(all[6].data["item"]["status"] == "incomplete");
        CHECK(all[6].data["item"]["arguments"] == fragment);
        const json resp = json::parse(all.back().data.dump())["response"];
        check_response(resp);
        CHECK(resp["status"] == "completed");
        CHECK(resp["output"][0]["status"] == "incomplete");
        CHECK(resp["output"][0]["arguments"] == fragment);
        CHECK(resp["output"][1]["type"] == "message");
        CHECK(resp["output"][1]["status"] == "completed");
        CHECK(resp["output"][1]["content"][0]["text"] == "raw");

        rs::Responder custom(w, "m", 1, rs::Dialect::openai, counter());
        custom.tool_call_start({0, "c", "patch", true});
        CHECK(types(custom.tool_call_incomplete(1, "x")).empty());  // not the open call
        const auto done = custom.tool_call_incomplete(0, "*** par");
        CHECK(
            types(done) == std::vector<std::string>{
                               "response.custom_tool_call_input.delta",
                               "response.custom_tool_call_input.done",
                               "response.output_item.done"});
        CHECK(done[0].data["delta"] == "*** par");
        CHECK(done[1].data["input"] == "*** par");
        CHECK(done[2].data["item"]["status"] == "incomplete");
        CHECK(done[2].data["item"]["input"] == "*** par");

        rs::Responder cut(w, "m", 1, rs::Dialect::openai, counter());
        cut.tool_call_start({0, "c", "f", false});
        cut.tool_call_arguments(0, "{\"k\":\"v");
        cut.tool_call_incomplete(0, "");
        const auto end = cut.finish(gen::Finish::length, {}, 2);
        CHECK(types(end) == std::vector<std::string>{"response.incomplete"});
        const json cut_resp = json::parse(end.back().data.dump())["response"];
        CHECK(cut_resp["status"] == "incomplete");
        CHECK(cut_resp["output"][0]["status"] == "incomplete");
        CHECK(cut_resp["output"][0]["arguments"] == "{\"k\":\"v");
    }

    TEST_CASE("render: the error form, with and without output before it") {
        const rs::WireRequest w = ok(body());
        const gen::ApiError e{503, "server_error", "engine_restarting", std::nullopt, "retry", 10};
        rs::Responder r(w, "m", 1, rs::Dialect::openai, counter());
        std::vector<rs::Event> all = r.content("par");
        append(all, r.error(e));
        CHECK(
            types(all) == std::vector<std::string>{
                              "response.created",
                              "response.in_progress",
                              "response.output_item.added",
                              "response.content_part.added",
                              "response.output_text.delta",
                              "error",
                              "response.failed"});
        CHECK(
            json::parse(all[5].data.dump()) ==
            json::parse(R"({"type":"error","sequence_number":5,"code":"engine_restarting","message":"retry",
                  "param":null,"error":{"type":"server_error","code":"engine_restarting","message":"retry","param":null}})"));
        const json failed = json::parse(all[6].data.dump())["response"];
        check_response(failed);
        CHECK(failed["status"] == "failed");
        CHECK(failed["error"] == json{{"code", "engine_restarting"}, {"message", "retry"}});
        CHECK(failed["output"][0]["status"] == "incomplete");
        CHECK(failed["output"][0]["content"][0]["text"] == "par");

        rs::Responder first(w, "m", 1, rs::Dialect::openai, counter());
        const auto ev = first.error(gen::invalid_value("input", "too long"));
        CHECK(
            types(ev) ==
            std::vector<std::string>{"response.created", "response.in_progress", "error", "response.failed"});
        CHECK(ev[0].data["response"]["status"] == "in_progress");
        CHECK(ev[2].data["param"] == "input");
        CHECK(ev[2].data["error"]["param"] == "input");
    }
}

namespace {

// ---- e2e helpers ----

const std::string model_id = "deepseek-v4.1-flash";

json resp(const json& input, const json& extra = json::object()) {
    json b{{"model", model_id}, {"input", input}};
    b.merge_patch(extra);
    return b;
}
ClientResponse post(
    std::uint16_t port, const json& b, const std::string& path = "/v1/responses", const std::string& extra = "") {
    return roundtrip(port, request("POST", path, b.dump(), extra));
}
// A streaming Request that fails after the headers: the response, and whether the connection then closed.
ClientResponse post_failing(std::uint16_t port, const json& b) {
    return roundtrip(port, request("POST", "/v1/responses", b.dump()), 5s, true);
}

const json chat_mode = {{"reasoning", {{"effort", "none"}}}};
const json streaming = {{"stream", true}};
const json tools_fg = json::parse(
    R"([{"type":"function","name":"f","parameters":{"type":"object","properties":{"k":{"type":"string"}}}},
        {"type":"function","name":"g","parameters":{"type":"object","properties":{"k":{"type":"string"}}}},
        {"type":"custom","name":"patch","description":"Apply a patch"},
        {"type":"web_search"}])");

struct RStream {
    std::vector<std::string> types;
    std::vector<json> events;  // data payloads, parsed
    std::vector<std::string> comments;
    std::vector<std::string> order;  // "comment" or the event type, in wire order
    json final;                      // the terminal event's response
};

// A complete stream: event: names equal to data.type, sequence_number 0, 1, … with no gap, no [DONE], created
// and in_progress first, one terminal event last, every response object with OR's keys.
RStream check_rstream(const ClientResponse& r, const std::string& terminal = "response.completed") {
    RStream s;
    CAPTURE(r.raw);
    REQUIRE(r.status == 200);
    CHECK(r.header("Content-Type") == "text/event-stream");
    CHECK(r.complete);
    const auto sse = parse_sse(r.body, true);
    CHECK_MESSAGE(sse.problem.empty(), sse.problem);
    for (const auto& item : sse.items) {
        if (item.comment) {
            s.comments.push_back(item.text);
            s.order.emplace_back("comment");
            continue;
        }
        REQUIRE(item.text != "[DONE]");
        const json d = json::parse(item.text);
        CHECK(d["type"] == item.event);
        CHECK(d["sequence_number"] == s.events.size());
        s.types.push_back(item.event);
        s.order.push_back(item.event);
        s.events.push_back(d);
        if (d.contains("response")) {
            check_response(d["response"]);
        }
        if (d.contains("item") && d["item"].is_object()) {
            check_item(d["item"]);
        }
    }
    REQUIRE(s.types.size() >= 3);
    CHECK(s.types[0] == "response.created");
    CHECK(s.types[1] == "response.in_progress");
    CHECK(s.events[0]["response"]["status"] == "in_progress");
    CHECK(s.events[0]["response"]["output"] == json::array());
    CHECK(s.types.back() == terminal);
    s.final = s.events.back()["response"];
    const std::string id = s.final["id"];
    CHECK(id.starts_with("resp_"));
    CHECK(id.size() == 5 + 24);
    for (const json& e : s.events) {
        if (e.contains("response")) {
            CHECK(e["response"]["id"] == id);
        }
    }
    return s;
}

// The event types with the per-item events folded: "added <type>", the deltas once, "done <type>".
std::vector<std::string> outline(const RStream& s) {
    std::vector<std::string> out;
    for (std::size_t i = 0; i < s.events.size(); ++i) {
        const json& e = s.events[i];
        std::string t = s.types[i];
        if (t == "response.output_item.added") {
            t = "added " + e["item"]["type"].get<std::string>();
        } else if (t == "response.output_item.done") {
            t = "done " + e["item"]["type"].get<std::string>();
        }
        if (!out.empty() && out.back() == t && t.ends_with(".delta")) {
            continue;
        }
        out.push_back(t);
    }
    return out;
}

// Random ids and times replaced, for comparing two runs.
json normalized(json j) {
    if (j.is_object()) {
        for (auto it = j.begin(); it != j.end(); ++it) {
            const std::string& k = it.key();
            if (k == "id" || k == "item_id" || k == "call_id" || k == "created_at" ||
                (k == "completed_at" && !it->is_null())) {
                *it = "*";
            } else {
                *it = normalized(*it);
            }
        }
    } else if (j.is_array()) {
        for (auto& x : j) {
            x = normalized(x);
        }
    }
    return j;
}

// After the headers, streaming: … then the error event (nested and flat), then response.failed last; the
// connection closed.
json check_rstream_error(const ClientResponse& r, const std::string& code) {
    CAPTURE(r.raw);
    REQUIRE(r.status == 200);
    CHECK(r.closed);
    const auto sse = parse_sse(r.body, true);
    CHECK_MESSAGE(sse.problem.empty(), sse.problem);
    std::vector<json> events;
    for (const auto& item : sse.items) {
        if (!item.comment) {
            REQUIRE(item.text != "[DONE]");
            events.push_back(json::parse(item.text));
            CHECK(events.back()["type"] == item.event);
            CHECK(events.back()["sequence_number"] == events.size() - 1);
        }
    }
    REQUIRE(events.size() >= 4);
    CHECK(events[0]["type"] == "response.created");
    const json& e = events[events.size() - 2];
    const json& failed = events.back();
    REQUIRE(e["type"] == "error");
    CHECK(e["code"] == code);
    CHECK(e["error"]["code"] == code);
    CHECK(e["message"] == e["error"]["message"]);
    CHECK(e["param"] == e["error"]["param"]);
    CHECK(e["error"]["type"].is_string());
    REQUIRE(failed["type"] == "response.failed");
    check_response(failed["response"]);
    CHECK(failed["response"]["status"] == "failed");
    CHECK(failed["response"]["error"] == json{{"code", code}, {"message", e["message"]}});
    for (std::size_t i = 0; i + 2 < events.size(); ++i) {
        CHECK(events[i]["type"] != "error");
    }
    return e;
}

json body_of(const ClientResponse& r) {
    CAPTURE(r.raw);
    REQUIRE(r.status == 200);
    CHECK(r.header("Content-Type") == "application/json");
    const json b = json::parse(r.body);
    check_response(b);
    return b;
}

const json ponder_tokens = {"Hm", " so", {{"special", "</think>"}}, "Yes", " indeed", EOS};
json scripted_rules() {
    const json tool = cat(
        {json{"Look", {{"special", "</think>"}}, "Calling f."},
         open_calls(),
         call("f", "k", "v1"),
         close_calls(),
         json{EOS}});
    const json custom = cat({open_calls(), call("patch", "input", "*** raw\nedit ***"), close_calls(), json{EOS}});
    return {
        {"rules",
         {{{"when", {{"contains", "ponder"}}}, {"tokens", ponder_tokens}},
          {{"when", {{"contains", "tooly"}}}, {"tokens", tool}},
          {{"when", {{"contains", "custom"}}}, {"tokens", custom}},
          {{"when", {{"contains", "repeat"}}},
           {"tokens", cat({open_calls(), call("f", {{"k", "v1"}, {"k", "v2"}}), close_calls(), json{EOS}})}}}}};
}

// The prompts of the generate lines the engine got (needs log.traffic=all).
std::vector<std::string> generate_prompts(InProcess& s) {
    std::vector<std::string> out;
    for (const json& l : s.logs("engine_traffic")) {
        const json q = json::parse(l["line"].get<std::string>(), nullptr, false);
        if (q.is_object() && q.value("type", "") == "generate") {
            out.push_back(q.at("parts").dump());
        }
    }
    return out;
}

}  // namespace

TEST_SUITE("responses_e2e") {
    TEST_CASE("happy paths: text, reasoning + text, tool call, custom call; streaming and not; key sets") {
        InProcess s({}, {script(scripted_rules())});
        wait_healthy(s.port());
        const auto p = s.port();

        SUBCASE("reasoning and text") {
            const RStream st = check_rstream(post(p, resp("ponder", streaming)));
            CHECK(
                outline(st) == std::vector<std::string>{
                                   "response.created",
                                   "response.in_progress",
                                   "added reasoning",
                                   "response.content_part.added",
                                   "response.reasoning_text.delta",
                                   "response.reasoning_text.done",
                                   "response.content_part.done",
                                   "done reasoning",
                                   "added message",
                                   "response.content_part.added",
                                   "response.output_text.delta",
                                   "response.output_text.done",
                                   "response.content_part.done",
                                   "done message",
                                   "response.completed"});
            const json& f = st.final;
            CHECK(f["status"] == "completed");
            CHECK(f["model"] == model_id);
            REQUIRE(f["output"].size() == 2);
            CHECK(f["output"][0]["content"][0]["text"] == "Hm so");
            CHECK(!f["output"][0].contains("encrypted_content"));
            CHECK(f["output"][1]["content"][0]["text"] == "Yes indeed");
            CHECK(f["usage"]["output_tokens_details"]["reasoning_tokens"] == 2);
            CHECK(f["usage"]["output_tokens"] == 6);
            CHECK(f["usage"]["total_tokens"] == f["usage"]["input_tokens"].get<int>() + 6);

            const json b = body_of(post(p, resp("ponder")));
            CHECK(normalized(b) == normalized(f));
            json no_model = resp("ponder");
            no_model.erase("model");
            CHECK(body_of(post(p, no_model))["model"] == model_id);
        }
        SUBCASE("text in chat mode: no reasoning item") {
            const RStream st =
                check_rstream(post(p, resp("ponder", {{"stream", true}, {"reasoning", {{"effort", "none"}}}})));
            REQUIRE(st.final["output"].size() == 1);
            CHECK(st.final["output"][0]["type"] == "message");
            CHECK(st.final["reasoning"]["effort"] == "none");
            const json b = body_of(post(p, resp("ponder", chat_mode)));
            CHECK(normalized(b) == normalized(st.final));
        }
        SUBCASE("a tool call after reasoning and a message (AC 4)") {
            json b = resp("tooly", streaming);
            b["tools"] = tools_fg;
            const RStream st = check_rstream(post(p, b));
            CHECK(
                outline(st) == std::vector<std::string>{
                                   "response.created",
                                   "response.in_progress",
                                   "added reasoning",
                                   "response.content_part.added",
                                   "response.reasoning_text.delta",
                                   "response.reasoning_text.done",
                                   "response.content_part.done",
                                   "done reasoning",
                                   "added message",
                                   "response.content_part.added",
                                   "response.output_text.delta",
                                   "response.output_text.done",
                                   "response.content_part.done",
                                   "done message",
                                   "added function_call",
                                   "response.function_call_arguments.delta",
                                   "response.function_call_arguments.done",
                                   "done function_call",
                                   "response.completed"});
            const json& call = st.final["output"][2];
            CHECK(call["name"] == "f");
            CHECK(std::string(call["call_id"]).starts_with("call_"));
            CHECK(std::string(call["id"]).starts_with("fc_"));
            CHECK(json::parse(call["arguments"].get<std::string>()) == json{{"k", "v1"}});
            CHECK(st.final["tools"].size() == 3);  // web_search dropped, no 400
            b.erase("stream");
            CHECK(normalized(body_of(post(p, b))) == normalized(st.final));
        }
        SUBCASE("a custom call") {
            json b = resp("custom please", {{"stream", true}, {"reasoning", {{"effort", "none"}}}});
            b["tools"] = tools_fg;
            const RStream st = check_rstream(post(p, b));
            CHECK(
                outline(st) == std::vector<std::string>{
                                   "response.created",
                                   "response.in_progress",
                                   "added custom_tool_call",
                                   "response.custom_tool_call_input.delta",
                                   "response.custom_tool_call_input.done",
                                   "done custom_tool_call",
                                   "response.completed"});
            const json& c = st.final["output"][0];
            CHECK(c["name"] == "patch");
            CHECK(c["input"] == "*** raw\nedit ***");
            CHECK(std::string(c["id"]).starts_with("ctc_"));
            b.erase("stream");
            CHECK(normalized(body_of(post(p, b))) == normalized(st.final));
        }
        SUBCASE("a repeated parameter: both pairs in order, JSON readers keep the last") {
            const std::string text = R"({"k": "v1", "k": "v2"})";
            json b = resp("call repeat", {{"reasoning", {{"effort", "none"}}}});
            b["tools"] = tools_fg;
            const json f = body_of(post(p, b));
            CHECK(f["status"] == "completed");
            REQUIRE(f["output"].size() == 1);
            const json& call = f["output"][0];
            CHECK(call["type"] == "function_call");
            CHECK(call["name"] == "f");
            CHECK(call["arguments"] == text);
            CHECK(json::parse(call["arguments"].get<std::string>()) == json{{"k", "v2"}});
        }
    }

    TEST_CASE("dialects: only the reasoning delta names differ") {
        std::vector<json> streams;
        for (const char* dialect : {"openai", "openresponses"}) {
            InProcess s({std::string("responses.dialect=") + dialect}, {script(scripted_rules())});
            wait_healthy(s.port());
            json b = resp("tooly please", streaming);
            b["tools"] = tools_fg;
            const RStream st = check_rstream(post(s.port(), b));
            json events = json::array();
            for (const json& e : st.events) {
                events.push_back(normalized(e));
            }
            streams.push_back(events);
        }
        REQUIRE(streams[0].size() == streams[1].size());
        int renamed = 0;
        for (std::size_t i = 0; i < streams[0].size(); ++i) {
            json a = streams[0][i], b = streams[1][i];
            const std::string ta = a["type"], tb = b["type"];
            if (ta != tb) {
                CHECK(
                    ((ta == "response.reasoning_text.delta" && tb == "response.reasoning.delta") ||
                     (ta == "response.reasoning_text.done" && tb == "response.reasoning.done")));
                ++renamed;
                a.erase("type");
                b.erase("type");
            }
            CHECK(a == b);
        }
        CHECK(renamed == 2);
    }

    TEST_CASE("held response.created: keep-alive comments first, created right before the first output") {
        InProcess s(
            {"stream.keepalive_s=1"}, {script({{"rules", {{{"prefill_ms", 2500}, {"tokens", ponder_tokens}}}}})});
        wait_healthy(s.port());
        const RStream st = check_rstream(post(s.port(), resp("x", streaming), "/v1/responses"));
        CHECK(st.comments.size() >= 2);
        REQUIRE(st.order.size() > st.comments.size() + 2);
        for (std::size_t i = 0; i < st.comments.size(); ++i) {
            CHECK(st.order[i] == "comment");
        }
        CHECK(st.order[st.comments.size()] == "response.created");
        CHECK(st.order[st.comments.size() + 1] == "response.in_progress");
        CHECK(st.order[st.comments.size() + 2] == "response.output_item.added");
    }

    TEST_CASE("max_output_tokens reached: incomplete, 200, no error event") {
        InProcess s({}, {script({{"rules", {{{"tokens", {"a", "b", "c", "d", "e", "f", EOS}}}}}})});
        wait_healthy(s.port());
        const json b = resp("x", {{"stream", true}, {"max_output_tokens", 3}, {"reasoning", {{"effort", "none"}}}});
        const RStream st = check_rstream(post(s.port(), b), "response.incomplete");
        for (const auto& t : st.types) {
            CHECK(t != "error");
        }
        const json& f = st.final;
        CHECK(f["status"] == "incomplete");
        CHECK(f["incomplete_details"] == json{{"reason", "max_output_tokens"}});
        CHECK(f["output"].back()["status"] == "incomplete");
        CHECK(f["max_output_tokens"] == 3);
        json plain = b;
        plain.erase("stream");
        const json nb = body_of(post(s.port(), plain));
        CHECK(normalized(nb) == normalized(f));
    }

    TEST_CASE("an incomplete call (malformed DSML, length): its item incomplete, streaming and not") {
        // An invoke closed by </calls> without </invoke>: a close that does not match.
        const auto broken = [](const std::string& name, const std::string& param, const std::string& value) {
            return cat(
                {open_calls(),
                 json::array({"<", DSML, " invoke name=\"" + name + "\">\n"}),
                 json::array({"<", DSML, " parameter name=\"" + param + "\" string=\"true\">", value}),
                 json::array({"</", DSML, " parameter>\n"}),
                 close_calls(),
                 json{EOS}});
        };
        const json rules{
            {"rules",
             {{{"when", {{"contains", "broken function"}}}, {"tokens", broken("f", "k", "v1")}},
              {{"when", {{"contains", "broken custom"}}}, {"tokens", broken("patch", "input", "*** raw\nedit ***")}},
              {{"when", {{"contains", "cut"}}},
               {"tokens", cat({open_calls(), call("f", "k", "a long value"), close_calls(), json{EOS}})}}}}};
        InProcess s({}, {script(rules)});
        wait_healthy(s.port());
        const auto p = s.port();

        // The call's item done (incomplete), the raw-text message after it, the response completed; the same body
        // without streaming.
        const auto malformed = [&](const std::string& input,
                                   const std::string& type,
                                   const std::string& field,
                                   const std::string& so_far) {
            CAPTURE(input);
            json b = resp(input, chat_mode);
            b["tools"] = tools_fg;
            json sb = b;
            sb["stream"] = true;
            const RStream st = check_rstream(post(p, sb));
            const auto o = outline(st);
            const auto done = std::find(o.begin(), o.end(), "done " + type);
            REQUIRE(done != o.end());
            CHECK(std::find(done, o.end(), "added message") != o.end());
            json item;
            for (std::size_t i = 0; i < st.events.size(); ++i) {
                if (st.types[i] == "response.output_item.done" && st.events[i]["item"]["type"] == type) {
                    item = st.events[i]["item"];
                }
            }
            CHECK(item["status"] == "incomplete");
            CHECK(item[field] == so_far);
            const json& f = st.final;
            CHECK(f["status"] == "completed");
            std::size_t at = 0;
            while (at < f["output"].size() && f["output"][at]["type"] != type) {
                ++at;
            }
            REQUIRE(at + 1 < f["output"].size());
            CHECK(f["output"][at] == item);
            const json& msg = f["output"][at + 1];
            CHECK(msg["type"] == "message");
            CHECK(msg["status"] == "completed");
            CHECK(msg["content"][0]["text"].get<std::string>().find("invoke name=") != std::string::npos);
            CHECK(normalized(body_of(post(p, b))) == normalized(f));
        };
        malformed("broken function", "function_call", "arguments", "{\"k\": \"v1\"");
        malformed("broken custom", "custom_tool_call", "input", "*** raw\nedit ***");

        // Length inside the value: the call's item incomplete with its fragment, the response incomplete.
        json b = resp("cut", {{"max_output_tokens", 10}, {"reasoning", {{"effort", "none"}}}});  // the value: token 10
        b["tools"] = tools_fg;
        json sb = b;
        sb["stream"] = true;
        const RStream st = check_rstream(post(p, sb), "response.incomplete");
        const json& f = st.final;
        CHECK(f["status"] == "incomplete");
        CHECK(f["incomplete_details"] == json{{"reason", "max_output_tokens"}});
        json call_item;
        for (const json& it : f["output"]) {
            if (it["type"] == "function_call") {
                call_item = it;
            }
        }
        CHECK(call_item["status"] == "incomplete");
        const std::string args = call_item["arguments"];
        CHECK(args.starts_with("{\"k\": \""));
        CHECK(normalized(body_of(post(p, b))) == normalized(f));
    }

    TEST_CASE("encrypted_content: only with the include; tag 0 and tag 1 sent back reach the prompt; garbage is 200") {
        InProcess s({"log.traffic=all"}, {script(scripted_rules())});
        wait_healthy(s.port());
        const auto p = s.port();
        CHECK(!body_of(post(p, resp("ponder")))["output"][0].contains("encrypted_content"));
        const json b = body_of(post(p, resp("ponder", {{"include", {"reasoning.encrypted_content"}}})));
        const std::string enc = b["output"][0]["encrypted_content"];
        CHECK(rs::base64_decode(enc) == std::string(1, '\0') + "Hm so");
        const RStream st =
            check_rstream(post(p, resp("ponder", {{"stream", true}, {"include", {"reasoning.encrypted_content"}}})));
        CHECK(st.final["output"][0]["encrypted_content"] == enc);

        const auto prompts = [&] { return generate_prompts(s); };
        for (const std::string& e : {enc, tag1_fixture()}) {
            json back = resp(
                {{{"role", "user"}, {"content", "first question"}},
                 {{"type", "reasoning"}, {"id", "rs_1"}, {"summary", json::array()}, {"encrypted_content", e}},
                 {{"type", "message"},
                  {"role", "assistant"},
                  {"content", {{{"type", "output_text"}, {"text", "answer"}}}}},
                 {{"role", "user"}, {"content", "second"}}});
            back["tools"] = tools_fg;
            const std::size_t before = prompts().size();
            body_of(post(p, back));
            const auto after = prompts();
            REQUIRE(after.size() == before + 1);
            CAPTURE(after.back());
            CHECK(after.back().find(e == enc ? "Hm so" : tag1_text) != std::string::npos);
        }
        const json garbage = resp(
            {{{"role", "user"}, {"content", "q"}},
             {{"type", "reasoning"}, {"summary", json::array()}, {"encrypted_content", "not base64 at all!"}},
             {{"type", "message"}, {"role", "assistant"}, {"content", "a"}},
             {{"role", "user"}, {"content", "q2"}}});
        body_of(post(p, garbage));
    }

    TEST_CASE("an empty reasoning: its item first, with empty content; sent back, the turn renders as generated") {
        const json think = {{"special", "</think>"}};
        const json text_tokens = {think, "Hi", EOS};
        const json call_tokens =
            cat({json::array({think}), open_calls(), call("f", "k", "v1"), close_calls(), json{EOS}});
        json rules = scripted_rules()["rules"];
        rules.push_back({{"when", {{"contains", "blank call"}}}, {"tokens", call_tokens}});
        rules.push_back({{"when", {{"contains", "blank"}}}, {"tokens", text_tokens}});
        // The render check's startup: ready.prompt_cache, and a match answer for every check.
        rules.push_back(
            {{"type", "cache.check_render"},
             {"final",
              {{"finish_reason", "done"},
               {"error", nullptr},
               {"result",
                {{"entry", "e"},
                 {"result", "match"},
                 {"start", 0},
                 {"old", {{"tokens", 1}}},
                 {"new", {{"tokens", 1}}}}}}}});
        InProcess s({}, {script({{"startup", {{"ready", {{"prompt_cache", json::object()}}}}}, {"rules", rules}})});
        wait_healthy(s.port());
        const auto p = s.port();
        const json include = {{"include", {"reasoning.encrypted_content"}}};
        // Parts or script tokens as one token per byte of text and one per special, by name.
        const auto flat = [](const json& parts) {
            std::vector<std::string> out;
            for (const json& x : parts) {
                if (x.is_string()) {
                    for (const char c : x.get<std::string>()) {
                        out.emplace_back(1, c);
                    }
                } else {
                    out.push_back(x.at("special"));
                }
            }
            return out;
        };
        const auto starts_with = [](const std::vector<std::string>& a, const std::vector<std::string>& b) {
            return a.size() >= b.size() && std::equal(b.begin(), b.end(), a.begin());
        };

        for (const bool with_call : {false, true}) {
            CAPTURE(with_call);
            const std::string question = with_call ? "blank call please" : "blank question";
            const std::string second_type = with_call ? "function_call" : "message";

            // AC 1: the reasoning item first, streamed and held.
            json b = resp(question, include);
            b["tools"] = tools_fg;
            json sb = b;
            sb["stream"] = true;
            const RStream st = check_rstream(post(p, sb));
            const std::vector<std::string> o = outline(st);
            REQUIRE(o.size() >= 5);
            CHECK(
                std::vector<std::string>(o.begin(), o.begin() + 5) == std::vector<std::string>{
                                                                          "response.created",
                                                                          "response.in_progress",
                                                                          "added reasoning",
                                                                          "done reasoning",
                                                                          "added " + second_type});
            const json& item = st.final["output"][0];
            CHECK(item["type"] == "reasoning");
            CHECK(item["status"] == "completed");
            CHECK(item["content"] == json::array());
            CHECK(item["summary"] == json::array());
            REQUIRE(item["encrypted_content"].is_string());
            CHECK(rs::decode_reasoning(item["encrypted_content"].get<std::string>()) == "");
            CHECK(st.final["output"][1]["type"] == second_type);
            CHECK(st.final["usage"]["output_tokens_details"]["reasoning_tokens"] == 0);
            CHECK(normalized(body_of(post(p, b))) == normalized(st.final));

            // AC 2: Request 1 bound, then its output sent back with a user item.
            const json input = {{{"role", "user"}, {"content", question}}};
            json r1 = resp(input, include);
            r1["tools"] = tools_fg;
            r1["ttiom:cache"] = {{"entry", "e"}};
            const std::size_t checks_before = s.sent("cache.check_render").size();
            const ClientResponse bound = post(p, r1);
            REQUIRE(bound.status == 200);
            const json out1 = json::parse(bound.body)["output"];  // with ttiom:cache: not OR's key set
            CHECK(normalized(out1) == normalized(st.final["output"]));
            const json gen1 = s.sent("generate").back();
            const auto deadline = ttiom::test::server::Clock::now() + slack(5s);
            while (s.sent("cache.check_render").size() == checks_before) {
                REQUIRE(ttiom::test::server::Clock::now() < deadline);
                std::this_thread::sleep_for(2ms);
            }
            const json check = s.sent("cache.check_render").back();
            CHECK(check["id"] == gen1["id"]);

            const auto second = [&](const json& reasoning_item) {
                json in = input;
                in.push_back(reasoning_item);
                for (std::size_t i = 1; i < out1.size(); ++i) {
                    in.push_back(out1[i]);
                }
                in.push_back({{"role", "user"}, {"content", "next"}});
                if (with_call) {
                    in.insert(
                        in.end() - 1,
                        json{{"type", "function_call_output"}, {"call_id", out1[1]["call_id"]}, {"output", "ok"}});
                }
                json r2 = resp(in, include);
                r2["tools"] = tools_fg;
                body_of(post(p, r2));
                return flat(s.sent("generate").back()["parts"]);
            };
            const std::vector<std::string> p1 = flat(gen1["parts"]);
            std::vector<std::string> want = p1;
            for (const std::string& t : flat(with_call ? call_tokens : text_tokens)) {
                want.push_back(t);
            }
            const std::vector<std::string> p2 = second(out1[0]);
            CHECK(starts_with(p2, want));  // no break in the generated span
            // The render check's parts are Request 2's prompt over the same span.
            const auto history_end = gen1["cache"]["history_end"].get<std::ptrdiff_t>();
            const std::size_t from =
                flat(json::array_t(gen1["parts"].begin(), gen1["parts"].begin() + history_end)).size();
            const std::vector<std::string> checked = flat(check["parts"]);
            REQUIRE(p2.size() >= from + checked.size());
            CHECK(std::vector<std::string>(p2.begin() + from, p2.begin() + from + checked.size()) == checked);
            // Control: omp's placeholder in place of the returned item breaks the generated span.
            const json placeholder = {
                {"type", "reasoning"},
                {"summary", json::array()},
                {"content", {{{"type", "reasoning_text"}, {"text", "reasoning unavailable"}}}}};
            CHECK(!starts_with(second(placeholder), want));
        }
    }

    TEST_CASE("a trailing assistant message item is always a closed turn, prefix or not") {
        InProcess s({"log.traffic=all"}, {script(scripted_rules())});
        wait_healthy(s.port());
        for (const bool prefix : {false, true}) {
            CAPTURE(prefix);
            json item = {{"type", "message"}, {"role", "assistant"}, {"content", "ponder"}};
            if (prefix) {
                item["prefix"] = true;
            }
            body_of(post(s.port(), resp({{{"role", "user"}, {"content", "q"}}, item})));
            const auto prompts = generate_prompts(s);
            REQUIRE(!prompts.empty());
            CAPTURE(prompts.back());
            CHECK(prompts.back().ends_with(
                R"(ponder",{"special":"<｜end▁of▁sentence｜>"},{"special":"<｜Assistant｜>"},{"special":"<think>"}])"));
        }
    }

    TEST_CASE(
        "encrypted_content: responses.compress_reasoning=true writes tag 1, and it sent back reaches the prompt") {
        InProcess s({"log.traffic=all", "responses.compress_reasoning=true"}, {script(scripted_rules())});
        wait_healthy(s.port());
        const auto p = s.port();
        const json b = body_of(post(p, resp("ponder", {{"include", {"reasoning.encrypted_content"}}})));
        const std::string enc = b["output"][0]["encrypted_content"];
        const auto raw = rs::base64_decode(enc);
        REQUIRE(raw);
        CHECK(raw->front() == '\x01');  // NOLINT(bugprone-unchecked-optional-access)
        CHECK(rs::decode_reasoning(enc) == "Hm so");
        const RStream st =
            check_rstream(post(p, resp("ponder", {{"stream", true}, {"include", {"reasoning.encrypted_content"}}})));
        CHECK(st.final["output"][0]["encrypted_content"] == enc);

        json back = resp(
            {{{"role", "user"}, {"content", "first question"}},
             {{"type", "reasoning"}, {"id", "rs_1"}, {"summary", json::array()}, {"encrypted_content", enc}},
             {{"type", "message"}, {"role", "assistant"}, {"content", {{{"type", "output_text"}, {"text", "answer"}}}}},
             {{"role", "user"}, {"content", "second"}}});
        back["tools"] = tools_fg;
        const std::size_t before = generate_prompts(s).size();
        body_of(post(p, back));
        const auto after = generate_prompts(s);
        REQUIRE(after.size() == before + 1);
        CAPTURE(after.back());
        CHECK(after.back().find("Hm so") != std::string::npos);
    }

    TEST_CASE("input_tokens: the count, also over the context; the stateless routes") {
        InProcess s(
            {},
            {"context_length=4096",
             "input.max_line_bytes=4096",
             script(
                 {{"rules",
                   {{{"type", "count"}, {"when", {{"contains", "bigcount"}}}, {"prompt_tokens", 9000}},
                    {{"type", "count"}, {"prompt_tokens", 123}}}}})});
        wait_healthy(s.port());
        const auto p = s.port();
        const auto count = [&](const json& b) {
            const auto r = post(p, b, "/v1/responses/input_tokens");
            CAPTURE(r.raw);
            REQUIRE(r.status == 200);
            return json::parse(r.body);
        };
        CHECK(
            count(resp("x")) == json{
                                    {"object", "response.input_tokens"},
                                    {"input_tokens", 123},
                                    {"input_tokens_details", {{"cached_tokens", 0}}}});
        CHECK(count(resp("x", streaming))["input_tokens"] == 123);
        CHECK(count(resp("bigcount"))["input_tokens"] == 9000);
        check_error(
            post(p, resp(std::string(5000, 'y')), "/v1/responses/input_tokens"),
            400,
            "invalid_request_error",
            "context_length_exceeded",
            "input");
        check_error(
            post(p, resp("x", {{"previous_response_id", "resp_1"}}), "/v1/responses/input_tokens"),
            400,
            "invalid_request_error",
            "previous_response_not_found",
            "previous_response_id");

        for (const auto& [method, path] : std::vector<std::pair<std::string, std::string>>{
                 {"GET", "/v1/responses/resp_x"},
                 {"DELETE", "/v1/responses/resp_x"},
                 {"POST", "/v1/responses/resp_x/cancel"},
                 {"GET", "/v1/responses/resp_x/input_items"}}) {
            CAPTURE(method);
            CAPTURE(path);
            check_error(
                roundtrip(p, request(method, path, "")), 404, "invalid_request_error", "not_found", std::nullopt);
        }
    }

    TEST_CASE("input_tokens: a client that disconnects while the count is parked is logged 499 aborted, no error") {
        InProcess s({}, {script({{"startup", {{"ready_ms", nullptr}}}})});  // never ready: the count parks
        send_and_close(s.port(), request("POST", "/v1/responses/input_tokens", resp("hi").dump()), 150ms);
        s.wait_log("access");
        const json a = s.logs("access").at(0);
        CHECK(a["path"] == "/v1/responses/input_tokens");
        CHECK(a["status"] == 499);
        CHECK(a.value("aborted", false));
        CHECK_FALSE(a.contains("error_code"));
        CHECK(s.logs("error").empty());
    }

    TEST_CASE("errors before headers: JSON nested 300,000 levels, then a valid request") {
        // Default limits.body_bytes (32 MiB), so the 600 KB bodies reach the parser; the bodies stay text.
        InProcess s(
            {},
            {script(
                {{"rules",
                  {{{"type", "count"}, {"prompt_tokens", 12}},
                   {{"tokens", {{{"special", "</think>"}}, "Hi", EOS}}}}}})},
            false);
        wait_healthy(s.port());
        const auto p = s.port();
        const std::string deep = nest(300000);
        const std::string head = R"({"model":")" + model_id + R"(","input":"x",)";
        const std::vector<std::string> bodies{
            head + R"("tools":[{"type":"function","name":"f","parameters":)" + deep + "}]}",
            head + R"("text":{"format":{"type":"json_schema","name":"s","schema":)" + deep + "}}}",
            head + R"("tool_choice":)" + deep + "}",
            head + R"("metadata":)" + deep + "}"};
        for (const char* path : {"/v1/responses", "/v1/responses/input_tokens"}) {
            CAPTURE(path);
            for (const std::string& body : bodies) {
                const auto r = roundtrip(p, request("POST", path, body));
                check_error(r, 400, "invalid_request_error", "invalid_value", std::nullopt);
                CHECK(json::parse(r.body)["error"]["message"] == "The body is nested deeper than 256 levels.");
            }
        }
        // History: the depth hides in a function_call item's arguments string.
        const std::string history = R"({"model":")" + model_id +
                                    R"(","input":[{"role":"user","content":"go"},{"type":"function_call",)"
                                    R"("call_id":"c1","name":"f","arguments":")" +
                                    deep + R"("},{"type":"function_call_output","call_id":"c1","output":"r"}]})";
        check_error(
            roundtrip(p, request("POST", "/v1/responses", history)),
            400,
            "invalid_request_error",
            "invalid_value",
            "input");
        const auto r = post(p, resp("x"));
        CAPTURE(r.raw);
        REQUIRE(r.status == 200);
        CHECK(json::parse(r.body)["status"] == "completed");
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
        const std::string path = "/v1/responses";
        const std::string ire = "invalid_request_error";

        for (const bool stream : {false, true}) {
            CAPTURE(stream);
            const json st = {{"stream", stream}};
            const auto with = [&](json extra) {
                extra.merge_patch(st);
                return resp("x", extra);
            };
            check_error(roundtrip(p, request("POST", path, "{\"model\": ")), 400, ire, "invalid_value", std::nullopt);
            check_error(roundtrip(p, request("POST", path, "[]")), 400, ire, "invalid_value", std::nullopt);
            check_error(post(p, with({{"temperature", "hot"}})), 400, ire, "invalid_value", "temperature");
            check_error(post(p, with({{"temperature", 5}})), 400, ire, "invalid_value", "temperature");
            check_error(post(p, with({{"max_output_tokens", 0}})), 400, ire, "invalid_value", "max_output_tokens");
            check_error(
                post(p, with({{"reasoning", {{"effort", "huge"}}}})), 400, ire, "invalid_value", "reasoning.effort");
            check_error(
                post(p, with({{"previous_response_id", "resp_1"}})),
                400,
                ire,
                "previous_response_not_found",
                "previous_response_id");
            check_error(post(p, with({{"background", true}})), 400, ire, "unsupported_value", "background");
            check_error(post(p, with({{"conversation", "conv_1"}})), 400, ire, "unsupported_parameter", "conversation");
            check_error(post(p, with({{"top_logprobs", 3}})), 400, ire, "unsupported_value", "top_logprobs");
            json image = resp(
                {{{"role", "user"},
                  {"content",
                   {{{"type", "input_text"}, {"text", "see"}}, {{"type", "input_image"}, {"image_url", "data:,"}}}}}},
                st);
            check_error(post(p, image), 400, ire, "unsupported_value", "input[0].content[1]");
            check_error(
                post(p, with({{"input", {{{"type", "item_reference"}, {"id", "msg_1"}}}}})),
                400,
                ire,
                "unsupported_value",
                "input[0]");
            check_error(
                post(p, with({{"tool_choice", {{"type", "web_search"}}}})),
                400,
                ire,
                "unsupported_tool",
                "tool_choice");
            check_error(post(p, with({{"tool_choice", "required"}})), 400, ire, "invalid_value", "tool_choice");
            check_error(post(p, with({{"input", json::array()}})), 400, ire, "invalid_value", "input");
            check_error(post(p, with({{"model", "gpt-4o"}})), 404, ire, "model_not_found", "model");
            check_error(post(p, resp("bigcount", st)), 400, ire, "context_length_exceeded", "input");
            check_error(post(p, resp(std::string(5000, 'y'), st)), 400, ire, "context_length_exceeded", "input");
        }
        check_error(post(p, resp("biggen")), 400, ire, "context_length_exceeded", "input");
        for (const char* kw : {"backend", "steptime", "startfail", "cancelme"}) {
            CAPTURE(kw);
            check_error(post(p, resp(kw)), 503, "server_error", "engine_restarting", std::nullopt, true);
        }
        check_error(post(p, resp("badreq")), 500, "server_error", "internal_error", std::nullopt);

        check_error(
            roundtrip(p, request("POST", path + "/x/y", resp("x").dump())), 404, ire, "not_found", std::nullopt);
        check_error(
            roundtrip(p, request("POST", path, resp(std::string(70000, 'z')).dump())),
            413,
            ire,
            "request_too_large",
            std::nullopt);
        check_error(
            roundtrip(p, request("POST", path, resp("x").dump(), "Connection: Upgrade\r\nUpgrade: websocket\r\n")),
            426,
            ire,
            "websocket_not_supported",
            std::nullopt);
    }

    TEST_CASE("errors before headers: 401, 429, 503 queue.timeout_s, process end without final") {
        {
            InProcess a({"auth.keys=[\"k1\"]"}, {});
            check_error(
                post(a.port(), resp("x"), "/v1/responses", "Authorization: Bearer nope\r\n"),
                401,
                "authentication_error",
                "invalid_api_key",
                std::nullopt);
        }
        {
            InProcess q({"queue.max=0"}, {});
            wait_healthy(q.port());
            for (const json& st : {json::object(), streaming}) {
                check_error(post(q.port(), resp("x", st)), 429, "requests", "rate_limit_exceeded", std::nullopt, true);
            }
        }
        {
            InProcess t({"queue.timeout_s=0.3"}, {script({{"startup", {{"ready_ms", nullptr}}}})});
            for (const json& st : {json::object(), streaming}) {
                check_error(
                    post(t.port(), resp("x", st)), 503, "server_error", "server_is_overloaded", std::nullopt, true);
            }
        }
        {
            InProcess c(
                {}, {script({{"rules", {{{"actions", {{{"at", 0}, {"exit", {{"code", 4}, {"finals", false}}}}}}}}}})});
            wait_healthy(c.port());
            check_error(post(c.port(), resp("x")), 503, "server_error", "engine_restarting", std::nullopt, true);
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
        const json e = check_rstream_error(post_failing(p, resp("biggen", streaming)), "context_length_exceeded");
        CHECK(e["param"] == "input");
        CHECK(e["error"]["type"] == "invalid_request_error");
        CHECK(std::string(e["message"])
                  .starts_with("This model's maximum context length is 4096 tokens. However, your messages resulted in "
                               "5000 tokens."));
        check_abort(post(p, resp("biggen")));
        // Output before the error: the open item is incomplete in response.failed.
        const auto r = post_failing(p, resp("backend", {{"stream", true}, {"reasoning", {{"effort", "none"}}}}));
        const json be = check_rstream_error(r, "engine_restarting");
        CHECK(be["error"]["type"] == "server_error");
        const auto sse = parse_sse(r.body, true);
        const json failed = json::parse(sse.data().back());
        REQUIRE(failed["response"]["output"].size() == 1);
        CHECK(failed["response"]["output"][0]["status"] == "incomplete");
        CHECK(failed["response"]["output"][0]["content"][0]["text"] == "abc");
        check_abort(post(p, resp("backend")));
        check_rstream_error(post_failing(p, resp("badreq", streaming)), "internal_error");
        check_abort(post(p, resp("badreq")));
    }

    TEST_CASE("errors after headers: queue.timeout_s, process end without final; streaming and not") {
        {
            InProcess t(
                {"queue.timeout_s=0.3", "stream.keepalive_s=0.05", "nonstream.keepalive_s=0.05"},
                {script({{"startup", {{"ready_ms", nullptr}}}})});
            check_rstream_error(post_failing(t.port(), resp("x", streaming)), "server_is_overloaded");
            check_abort(post(t.port(), resp("x")));
        }
        {
            InProcess c(
                {"stream.keepalive_s=0.05", "nonstream.keepalive_s=0.05"},
                {script(
                    {{"rules",
                      {{{"tokens", {"a", "b", "c", "d"}},
                        {"token_ms", 100},
                        {"actions", {{{"at", 2}, {"exit", {{"code", 4}, {"finals", false}}}}}}}}}})});
            wait_healthy(c.port());
            check_rstream_error(post_failing(c.port(), resp("x", streaming)), "engine_restarting");
            wait_healthy(c.port());
            check_abort(post(c.port(), resp("x")));
        }
    }
}
