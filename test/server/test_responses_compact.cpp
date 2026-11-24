// SPDX-License-Identifier: Apache-2.0

// 003-SERVER/COMPACT: POST /v1/responses/compact end to end on the fake engine (the body and its compaction item, the
// summarization prompt in the engine prompt, the item sent back to /v1/responses, the rejections and errors).

#include <doctest/doctest.h>

#include <nlohmann/json.hpp>
#include <string>
#include <vector>

#include "e2e_helpers.hpp"
#include "fake_scripts.hpp"
#include "responses_keys.hpp"
#include "run_fixture.hpp"
#include "server/responses_codec.hpp"
#include "server/responses_compact.hpp"

using namespace std::chrono_literals;
using nlohmann::json;
using ttiom::test::server::call;
using ttiom::test::server::cat;
using ttiom::test::server::check_abort;
using ttiom::test::server::check_error;
using ttiom::test::server::ClientResponse;
using ttiom::test::server::close_calls;
using ttiom::test::server::EOS;
using ttiom::test::server::InProcess;
using ttiom::test::server::Keys;
using ttiom::test::server::nest;
using ttiom::test::server::open_calls;
using ttiom::test::server::request;
using ttiom::test::server::roundtrip;
using ttiom::test::server::script;
using ttiom::test::server::wait_healthy;
namespace rs = ttiom::server::responses;
namespace keys = ttiom::test::server;

namespace {

const std::string model_id = "deepseek-v4.1-flash";
const std::string ire = "invalid_request_error";

json body(const json& input, const json& extra = json::object()) {
    json b{{"model", model_id}, {"input", input}};
    b.merge_patch(extra);
    return b;
}
ClientResponse post(std::uint16_t port, const json& b, const std::string& path = "/v1/responses/compact") {
    return roundtrip(port, request("POST", path, b.dump()));
}

Keys key_set(const json& o) {
    Keys k;
    for (const auto& item : o.items()) {
        k.insert(item.key());
    }
    return k;
}

const json conversation = {
    {{"role", "user"}, {"content", "summarize me: plan the launch"}},
    {{"type", "message"}, {"role", "assistant"}, {"content", {{{"type", "output_text"}, {"text", "On Tuesday."}}}}},
    {{"role", "user"}, {"content", "and notify support first"}}};

// The scripted reply's content, with the whitespace the summary loses.
const std::string summary = "The user plans a Tuesday launch; support is notified first.";

json rules() {
    const json with_call =
        cat({json{"Look", {{"special", "</think>"}}, "Called."}, open_calls(), call("f", "k", "v"), close_calls()});
    return {
        {"rules",
         {{{"when", {{"contains", "summarize me"}}},
           {"tokens",
            {"Hm, the",
             " launch.",
             {{"special", "</think>"}},
             "  The user plans a Tuesday launch;",
             " support is notified first.\n",
             EOS}}},
          {{"when", {{"contains", "onlythink"}}}, {"tokens", {"Hm", {{"special", "</think>"}}, " \n", EOS}}},
          {{"when", {{"contains", "tooly"}}}, {"tokens", cat({with_call, json{EOS}})}},
          {{"when", {{"contains", "cutoff"}}},
           {"tokens", {"Hm", {{"special", "</think>"}}, "Cut", " off"}},
           {"final", {{"finish_reason", "length"}}}},
          {{"when", {{"contains", "biggen"}}}, {"prompt_tokens", 5000}}}}};
}

// The decoded summary of a 200 compact body, checking its shape on the way.
std::string compacted(const ClientResponse& r) {
    CAPTURE(r.raw);
    REQUIRE(r.status == 200);
    CHECK(r.header("Content-Type") == "application/json");
    const json b = json::parse(r.body);
    CHECK(key_set(b) == Keys{"id", "object", "created_at", "output", "usage"});
    CHECK(b["object"] == "response.compaction");
    const std::string id = b["id"];
    CHECK(id.starts_with("resp_"));
    CHECK(id.size() == 5 + 24);
    CHECK(b["created_at"].is_number_integer());
    CHECK(key_set(b["usage"]) == keys::usage_keys);
    CHECK(b["usage"]["input_tokens_details"].contains("cached_tokens"));
    CHECK(b["usage"]["output_tokens_details"].contains("reasoning_tokens"));
    REQUIRE(b["output"].size() == 1);
    const json& item = b["output"][0];
    CHECK(key_set(item) == Keys{"id", "type", "encrypted_content"});
    CHECK(item["type"] == "compaction");
    const std::string item_id = item["id"];
    CHECK(item_id.starts_with("cmp_"));
    const auto text = rs::base64_decode(item["encrypted_content"].get<std::string>());
    REQUIRE(text);
    return *text;  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
}

std::string expected(const std::string& s) { return std::string(rs::summary_prefix) + "\n\n" + s; }

// The parts of the generate lines the engine got, in order.
std::vector<json> prompts(InProcess& s) {
    std::vector<json> out;
    for (const json& l : s.logs("engine_traffic")) {
        const json q = json::parse(l["line"].get<std::string>(), nullptr, false);
        if (q.is_object() && q.value("type", "") == "generate") {
            out.push_back(q.at("parts"));
        }
    }
    return out;
}

// The text of the last user turn: the strings after the last <｜User｜> up to the next special.
std::string last_user_turn(const json& parts) {
    std::size_t start = parts.size();
    for (std::size_t i = 0; i < parts.size(); ++i) {
        if (parts[i].is_object() && parts[i].value("special", "") == "<｜User｜>") {
            start = i + 1;
        }
    }
    std::string text;
    for (std::size_t i = start; i < parts.size() && parts[i].is_string(); ++i) {
        text += parts[i].get<std::string>();
    }
    return text;
}

std::size_t warnings(InProcess& s, const std::string& code) {
    std::size_t n = 0;
    for (const json& l : s.logs("warning")) {
        n += l["code"] == code ? 1 : 0;
    }
    return n;
}

}  // namespace

TEST_SUITE("responses_compact") {
    TEST_CASE("compact: body, summarization prompt, round trip, ignored fields, rejections and errors") {
        InProcess s({"log.traffic=all"}, {"context_length=4096", script(rules())});
        wait_healthy(s.port());
        const auto p = s.port();

        // A three-item conversation: the compaction item holds the prefix and the content, not the reasoning.
        const std::string text = compacted(post(p, body(conversation)));
        CHECK(text == expected(summary));
        CHECK(text.find("Hm, the") == std::string::npos);

        // The engine prompt ends with a user turn holding the summarization prompt and declares no tools.
        const auto sent = prompts(s);
        REQUIRE(sent.size() == 1);
        CAPTURE(sent.back().dump());
        CHECK(last_user_turn(sent.back()).ends_with(std::string(rs::summarization_prompt)));
        CHECK(sent.back().dump().find("## Tools") == std::string::npos);

        // The compaction item as input[0] of /v1/responses: its summary is a user message of the prompt.
        const json item = json::parse(post(p, body(conversation)).body)["output"][0];
        const auto back = post(p, body({item, {{"role", "user"}, {"content", "go on"}}}), "/v1/responses");
        CAPTURE(back.raw);
        CHECK(back.status == 200);
        const auto after = prompts(s);
        REQUIRE(after.size() == 3);
        const json& parts = after.back();
        bool seen = false;
        for (std::size_t i = 0; i + 1 < parts.size(); ++i) {
            if (parts[i].is_object() && parts[i].value("special", "") == "<｜User｜>" && parts[i + 1].is_string()) {
                seen = seen || parts[i + 1].get<std::string>().starts_with(expected(summary));
            }
        }
        CHECK_MESSAGE(seen, parts.dump());

        // Every other field is ignored: still one JSON body (not SSE), no tools declared.
        const json ignored = {
            {"prompt_cache_key", "k"},
            {"prompt_cache_options", {{"x", 1}}},
            {"prompt_cache_retention", "24h"},
            {"service_tier", "flex"},
            {"stream", true},
            {"reasoning", {{"effort", "huge"}}},
            {"max_output_tokens", 0},
            {"tools", {{{"type", "function"}, {"name", "f"}, {"parameters", {{"type", "object"}}}}}},
            {"unknown_key", 1}};
        CHECK(compacted(post(p, body(conversation, ignored))) == expected(summary));
        CHECK(prompts(s).back().dump().find("## Tools") == std::string::npos);

        // Rejections before the engine.
        json no_model = body(conversation);
        no_model.erase("model");
        check_error(post(p, no_model), 400, ire, "missing_required_parameter", "model");
        check_error(post(p, body(conversation, {{"model", nullptr}})), 400, ire, "missing_required_parameter", "model");
        check_error(post(p, body(conversation, {{"model", "gpt-4o"}})), 404, ire, "model_not_found", "model");
        check_error(
            post(p, body(conversation, {{"previous_response_id", "resp_1"}})),
            400,
            ire,
            "previous_response_not_found",
            "previous_response_id");
        check_error(post(p, body("biggen")), 400, ire, "context_length_exceeded", "input");
        check_error(
            roundtrip(p, request("POST", "/v1/responses/compact", "[]")), 400, ire, "invalid_value", std::nullopt);

        // The summary: empty → 500; tool calls dropped; a summary cut by length kept; each logged.
        check_error(post(p, body("onlythink")), 500, "server_error", "empty_summary", std::nullopt);
        CHECK(warnings(s, "empty_summary") == 1);
        CHECK(compacted(post(p, body("tooly"))) == expected("Called."));
        CHECK(warnings(s, "compact_tool_calls_dropped") == 1);
        CHECK(s.logs("warning").back().value("count", 0) == 1);
        CHECK(compacted(post(p, body("cutoff"))) == expected("Cut off"));
        CHECK(warnings(s, "compact_summary_truncated") == 1);
    }

    TEST_CASE("compact: a body nested 300,000 levels is a 400, then a valid compact succeeds") {
        InProcess s({}, {"context_length=4096", script(rules())}, false);  // default limits.body_bytes
        wait_healthy(s.port());
        const std::string deep = R"({"model":")" + model_id + R"(","input":"x","metadata":)" + nest(300000) + "}";
        const auto r = roundtrip(s.port(), request("POST", "/v1/responses/compact", deep));
        check_error(r, 400, ire, "invalid_value", std::nullopt);
        CHECK(json::parse(r.body)["error"]["message"] == "The body is nested deeper than 256 levels.");
        CHECK(post(s.port(), body(conversation)).status == 200);
    }

    TEST_CASE("compact: an engine crash after the first keep-alive aborts the connection") {
        // The crash is 2 s in (two tokens at 1 s), after the 1 s keep-alive sent the headers.
        InProcess c(
            {"nonstream.keepalive_s=1"},
            {script(
                {{"rules",
                  {{{"tokens", {"a", "b", "c", "d"}},
                    {"token_ms", 1000},
                    {"actions", {{{"at", 2}, {"exit", {{"code", 4}, {"finals", false}}}}}}}}}})});
        wait_healthy(c.port());
        check_abort(roundtrip(c.port(), request("POST", "/v1/responses/compact", body("x").dump()), 5s, true));
    }
}
