// SPDX-License-Identifier: Apache-2.0

// The cache_break scenarios through the real chain (006-CACHE/BREAK-LOG/BREAK-RECORD, Epic AC Logs): ttiom-server's
// run() on build/ttiom --fake-backend, Chat Completions, one X-Session-Id per scenario, so the second Request's
// reference is its own Entry (kind break). The render, its segments, the engine's detection, the classifier and the
// line are the real ones.
//
// Expected values come from the scenario's own texts: both Requests are rendered as the server renders them
// (server_render), ByteCodec gives one token per byte of a text part and one per special, the old side is Request
// 1's prompt plus the completion the engine fed (its token events), and B is the first token where the two differ.

#include <doctest/doctest.h>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

#include "e2e_helpers.hpp"
#include "run_fixture.hpp"
#include "server_render.hpp"
#include "temp_dir.hpp"
#include "ttiom/chat/template.hpp"

namespace {

namespace chat = ttiom::chat;
namespace p = ttiom::protocol;
using namespace std::chrono_literals;
using nlohmann::json;
using ttiom::test::TempDir;
using ttiom::test::server::InProcess;
using ttiom::test::server::request;
using ttiom::test::server::roundtrip;
using ttiom::test::server::server_render;
using ttiom::test::server::wait_healthy;

const std::string chat_path = "/v1/chat/completions";

std::int64_t code_points(const std::string& s) {
    std::int64_t n = 0;
    for (const char c : s) {
        n += (static_cast<unsigned char>(c) & 0xC0) != 0x80 ? 1 : 0;
    }
    return n;
}

// A prompt as ByteCodec's tokens (each a byte of a text part, or a special's whole text), with each segment's
// first token.
struct Tokens {
    std::vector<std::string> tokens;
    std::vector<std::int64_t> segment_starts;
};
Tokens tokens_of(const chat::Rendered& r) {
    Tokens t;
    const auto& parts = std::get<p::Parts>(r.prompt).parts;
    std::vector<std::int64_t> part_starts;
    for (const p::Part& part : parts) {
        part_starts.push_back(static_cast<std::int64_t>(t.tokens.size()));
        if (const auto* s = std::get_if<std::string>(&part)) {
            for (const char c : *s) {
                t.tokens.emplace_back(1, c);
            }
        } else {
            t.tokens.push_back(std::get<p::Special>(part).name);
        }
    }
    part_starts.push_back(static_cast<std::int64_t>(t.tokens.size()));
    std::int64_t start = 0;
    for (const chat::Segment& s : r.segments) {
        t.segment_starts.push_back(part_starts.at(start));
        start = s.end;
    }
    return t;
}

// The new side of a break as the test expects it.
struct Expected {
    std::int64_t offset = 0;  // B
    std::string kind;
    std::optional<std::int64_t> message;
    std::int64_t token_offset = 0, char_offset = 0;
};
Expected expected(const std::vector<std::string>& old_tokens, const chat::Rendered& new_render) {
    const Tokens n = tokens_of(new_render);
    std::size_t b = 0;
    while (b < old_tokens.size() && b < n.tokens.size() && old_tokens[b] == n.tokens[b]) {
        ++b;
    }
    std::size_t seg = 0;
    while (seg + 1 < n.segment_starts.size() && n.segment_starts[seg + 1] <= static_cast<std::int64_t>(b)) {
        ++seg;
    }
    Expected e;
    e.offset = static_cast<std::int64_t>(b);
    const chat::Segment& s = new_render.segments[seg];
    e.kind = std::string(chat::name(s.kind));
    if (s.message >= 0) {
        e.message = s.message;
    }
    e.token_offset = e.offset - n.segment_starts[seg];
    std::string text;
    for (auto i = static_cast<std::size_t>(n.segment_starts[seg]); i < b; ++i) {
        text += n.tokens[i];
    }
    e.char_offset = code_points(text);
    return e;
}

// One ttiom-server on build/ttiom --fake-backend with the Prompt Cache small enough for short prompts, every break
// logged and dumped.
class Chain {
public:
    Chain() :
        s_({"engine.command=" + json::array({TTIOM_BIN, "--fake-backend"}).dump(), "log.cache=all", "log.traffic=all"},
           {"prompt_cache.min_tokens=64",
            "prompt_cache.host.mib=64",
            "prompt_cache.log.break_tokens=0",
            "prompt_cache.log.dir=" + dir_.path("dumps"),
            "fake.eos_after=8"},
           false) {
        wait_healthy(s_.port());
    }

    // The Request's response body, and the completion the engine fed for it (its token events' texts).
    std::pair<json, std::vector<std::string>> post(const json& body, const std::string& session) {
        const auto r =
            roundtrip(s_.port(), request("POST", chat_path, body.dump(), "X-Session-Id: " + session + "\r\n"), 30s);
        REQUIRE(r.status == 200);
        std::vector<std::string> fed;
        std::string id;
        for (const json& line : s_.logs("engine_traffic")) {
            const json q = json::parse(line["line"].get<std::string>(), nullptr, false);
            if (!q.is_object()) {
                continue;
            }
            if (line["dir"] == "in" && q.value("type", "") == "generate") {
                id = q["id"];
                fed.clear();
            } else if (line["dir"] == "out" && q.value("type", "") == "token" && q["id"] == id) {
                fed.push_back(q["text"]);
            }
        }
        return {json::parse(r.body), fed};
    }
    std::vector<json> breaks() { return s_.logs("cache_break"); }
    std::string log_text() { return s_.log_text(); }

private:
    TempDir dir_;
    InProcess s_;
};

json body_of(json messages, const json& extra = json::object()) {
    // A fixed seed: the fake model's reply (Request 1's completion, which the old side holds) is the same each run.
    json b{{"model", "deepseek-v4.1-flash"}, {"messages", std::move(messages)}, {"max_tokens", 8}, {"seed", 7}};
    b.merge_patch(extra);
    return b;
}
json message(const std::string& role, const std::string& content) { return {{"role", role}, {"content", content}}; }

// The line's files name three files that exist (the dump writer is asynchronous).
void check_files(const json& b) {
    REQUIRE(b.contains("files"));
    for (const char* side : {"old", "new", "diff"}) {
        const std::string path = b["files"][side];
        const auto deadline = std::chrono::steady_clock::now() + 5s;
        while (!std::filesystem::exists(path) && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(5ms);
        }
        CHECK_MESSAGE(std::filesystem::exists(path), path);
    }
}

// Request 1, its reply, Request 2: the one cache_break line of Request 2 against the expectation from the texts.
json run_scenario(const json& first, const json& second, const std::string& session) {
    Chain c;
    const auto [reply, fed] = c.post(first, session);
    std::vector<std::string> old_tokens = tokens_of(*server_render(first)).tokens;
    old_tokens.insert(old_tokens.end(), fed.begin(), fed.end());
    c.post(second, session);
    const auto breaks = c.breaks();
    INFO(c.log_text());
    REQUIRE(breaks.size() == 1);
    const json b = breaks[0];
    const Expected e = expected(old_tokens, *server_render(second));
    CAPTURE(b);
    CHECK(b["kind"] == "break");
    CHECK(b["matched_tokens"] == e.offset);
    CHECK(b["new"]["kind"] == e.kind);
    if (e.message) {
        CHECK(b["new"]["message"] == *e.message);
    }
    CHECK(b["new"]["token_offset"] == e.token_offset);
    CHECK(b["new"]["char_offset"] == e.char_offset);
    check_files(b);
    return b;
}

const std::string LONG =
    "You are a careful assistant for a small engineering team. Answer briefly and cite the file you read. ";

json tool(const std::string& name, const std::string& description) {
    return {
        {"type", "function"},
        {"function",
         {{"name", name},
          {"description", description},
          {"parameters", {{"type", "object"}, {"properties", {{"path", {{"type", "string"}}}}}}}}}};
}
std::vector<json> five_tools() {
    return {
        tool("read_file", "Read a file"),
        tool("grep", "Search files for a pattern"),
        tool("write_file", "Write a file"),
        tool("run", "Run a shell command"),
        tool("web_fetch", "Fetch a web page")};
}
json with_tools(const std::vector<json>& tools) {
    return body_of({message("system", LONG), message("user", "Hi there")}, {{"tools", tools}});
}
json calling(const std::string& name, const std::string& arguments) {
    return {
        {"role", "assistant"},
        {"content", ""},
        {"tool_calls",
         {{{"id", "c1"}, {"type", "function"}, {"function", {{"name", name}, {"arguments", arguments}}}}}}};
}

TEST_SUITE("cache_break_e2e") {
    TEST_CASE("the system prompt's HH:MM:SS timestamp changes: system_edited/timestamp") {
        const auto chat = [](const std::string& time) {
            return body_of({message("system", LONG + "The time is " + time + " now."), message("user", "Hi there")});
        };
        const json b = run_scenario(chat("12:00:00"), chat("12:00:07"), "ts");
        CHECK(b["cause"] == "system_edited");
        CHECK(b["detail"] == "timestamp");
        CHECK(b["new"]["kind"] == "system");
        CHECK(b["new"]["message"] == 0);
    }

    TEST_CASE("two of 5 tools swapped: tools_reordered") {
        std::vector<json> tools = five_tools();
        const json first = with_tools(tools);
        std::swap(tools[1], tools[3]);
        const json b = run_scenario(first, with_tools(tools), "swap");
        CHECK(b["cause"] == "tools_reordered");
        CHECK(b["new"]["kind"] == "tool_schema");
    }

    TEST_CASE("a tool inserted among 5: tools_added") {
        std::vector<json> tools = five_tools();
        const json first = with_tools(tools);
        tools.insert(tools.begin() + 2, tool("list_dir", "List the entries of a directory"));
        const json b = run_scenario(first, with_tools(tools), "insert");
        CHECK(b["cause"] == "tools_added");
        CHECK(b["new"]["kind"] == "tool_schema");
    }

    TEST_CASE("one tool's description edited: tools_edited") {
        std::vector<json> tools = five_tools();
        const json first = with_tools(tools);
        tools[2]["function"]["description"] = "Write a whole file, replacing what it held";
        const json b = run_scenario(first, with_tools(tools), "edit");
        CHECK(b["cause"] == "tools_edited");
        CHECK(b["new"]["kind"] == "tool_schema");
    }

    TEST_CASE("a sentence of the system prompt edited: system_edited") {
        const auto chat = [](const std::string& sentence) {
            return body_of({message("system", LONG + sentence + " Keep answers short."), message("user", "Hi there")});
        };
        const json b = run_scenario(chat("Prefer tables for lists."), chat("Never use tables at all."), "sys");
        CHECK(b["cause"] == "system_edited");
        CHECK_FALSE(b.contains("detail"));
        CHECK(b["new"]["kind"] == "system");
        CHECK(b["new"]["message"] == 0);
    }

    TEST_CASE("history replaced by a summary user message plus the last turn: history_compacted") {
        json history = json::array({message("system", LONG)});
        for (int i = 0; i < 4; ++i) {
            history.push_back(message("user", "Question number " + std::to_string(i) + ": " + LONG));
            history.push_back(message("assistant", "Answer number " + std::to_string(i) + ": " + LONG));
        }
        history.push_back(message("user", "And the last question?"));
        const json compacted = json::array(
            {message("system", LONG),
             message("user", "Summary: four questions were answered."),
             message("user", "And the last question?")});
        const json b = run_scenario(body_of(history), body_of(compacted), "compact");
        CHECK(b["cause"] == "history_compacted");
        CHECK(b["new"]["kind"] == "user");
    }

    TEST_CASE("a 2 KB tool result replaced by a one-line note: tool_result_edited/pruned") {
        const auto chat = [](const std::string& result) {
            return body_of(
                {message("system", LONG),
                 message("user", "Read the config file."),
                 calling("read_file", R"({"path": "config.toml"})"),
                 {{"role", "tool"}, {"tool_call_id", "c1"}, {"content", result}}},
                {{"tools", json::array({tool("read_file", "Read a file")})}});
        };
        std::string big;
        while (big.size() < 2048) {
            big += "key_" + std::to_string(big.size()) + " = \"value\"\n";
        }
        const json b = run_scenario(chat(big), chat("[output pruned]"), "prune");
        CHECK(b["cause"] == "tool_result_edited");
        CHECK(b["detail"] == "pruned");
        CHECK(b["new"]["kind"] == "tool_result");
    }

    TEST_CASE("the replayed assistant message without its reasoning, thinking mode: reasoning_dropped") {
        // With tools the template keeps earlier turns' reasoning (no drop_thinking), so the replay without it breaks
        // inside the generated span, where Request 1's reasoning was fed.
        const json thinking = {
            {"thinking", {{"type", "enabled"}}}, {"tools", json::array({tool("read_file", "Read a file")})}};
        const json first = body_of({message("system", LONG), message("user", "Think, then say hi.")}, thinking);
        Chain c;
        const auto [reply, fed] = c.post(first, "think");
        const json& m = reply["choices"][0]["message"];
        const json second = body_of(
            {message("system", LONG),
             message("user", "Think, then say hi."),
             message("assistant", m.value("content", json("")).is_string() ? m.value("content", "") : ""),
             message("user", "Again.")},
            thinking);
        std::vector<std::string> old_tokens = tokens_of(*server_render(first)).tokens;
        old_tokens.insert(old_tokens.end(), fed.begin(), fed.end());
        c.post(second, "think");
        const auto breaks = c.breaks();
        REQUIRE(breaks.size() == 1);
        const json& b = breaks[0];
        const Expected e = expected(old_tokens, *server_render(second));
        CHECK(b["kind"] == "break");
        CHECK(b["matched_tokens"] == e.offset);
        CHECK(b["cause"] == "reasoning_dropped");
        CHECK(b.contains("generated_span"));
        check_files(b);
        CHECK(b["new"]["message"] == 2);
        CHECK(b["new"]["kind"] == e.kind);
        CHECK(b["new"]["token_offset"] == e.token_offset);
        CHECK(b["new"]["char_offset"] == e.char_offset);
    }

    TEST_CASE("an earlier tool call's arguments re-sent with their keys in another order: tool_args_reserialized") {
        const auto chat = [](const std::string& args) {
            return body_of(
                {message("system", LONG),
                 message("user", "Search the logs."),
                 calling("grep", args),
                 {{"role", "tool"}, {"tool_call_id", "c1"}, {"content", "3 matches"}},
                 message("user", "Thanks, go on.")},
                {{"tools", json::array({tool("grep", "Search files for a pattern")})}});
        };
        const json b = run_scenario(
            chat(R"({"pattern": "error", "path": "/var/log"})"),
            chat(R"({"path": "/var/log", "pattern": "error"})"),
            "args");
        CHECK(b["cause"] == "tool_args_reserialized");
        CHECK(b["new"]["kind"] == "tool_call");
    }
}

}  // namespace
