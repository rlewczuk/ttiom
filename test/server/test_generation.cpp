// SPDX-License-Identifier: Apache-2.0

// ttiom::server::generation (003-SERVER/GENERATION): unit cases on prepare(), the error mappers and JsonFence, then
// generate() and count() through a real Supervisor and Scheduler on the fake engine with a recording Sink. What the
// engine got comes from the fake's transcript; warnings from the captured Log.

#include "server/generation.hpp"

#include <doctest/doctest.h>
#include <openssl/evp.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <variant>
#include <vector>

#include "fake_scripts.hpp"
#include "http_fixture.hpp"
#include "server/json_fence.hpp"
#include "server/log.hpp"
#include "server/supervisor.hpp"
#include "temp_dir.hpp"
#include "ttiom/chat/template.hpp"
#include "ttiom/protocol/event.hpp"
#include "ttiom/protocol/request.hpp"

using namespace std::chrono_literals;
using nlohmann::json;
using nlohmann::ordered_json;
using ttiom::test::TempDir;
using ttiom::test::server::call;
using ttiom::test::server::cat;
using ttiom::test::server::close_calls;
using ttiom::test::server::DSML;
using ttiom::test::server::EOS;
using ttiom::test::server::LockedBuf;
using ttiom::test::server::open_calls;
using ttiom::test::server::script;
using ttiom::test::server::slack;
namespace p = ttiom::protocol;
namespace srv = ttiom::server;
namespace gen = ttiom::server::generation;

namespace {

srv::Config config(const std::vector<std::string>& sets = {}) {
    srv::ConfigOptions o;
    o.server_dir = "/opt/ttiom-test/bin";
    srv::Config c(o);
    for (const auto& s : sets) {
        c.apply_set(s);
    }
    c.finish();
    return c;
}

gen::Message msg(gen::Role role, std::string content) {
    gen::Message m;
    m.role = role;
    m.content = std::move(content);
    return m;
}
gen::Request req(const std::string& text = "Hi") {
    gen::Request r;
    r.messages = {msg(gen::Role::user, text)};
    r.log_id = "req-1";
    return r;
}
gen::Tool tool(const std::string& name, bool custom = false) {
    gen::Tool t;
    t.name = name;
    t.description = "Tool " + name;
    t.custom = custom;
    if (!custom) {
        t.parameters = ordered_json::parse(R"({"type": "object", "properties": {"k": {"type": "string"}}})");
    }
    return t;
}

// prepare() without an engine: a Scheduler on a Supervisor that is never started.
struct Unit {
    explicit Unit(const std::vector<std::string>& sets = {}) :
        cfg(config(sets)),
        os(&buf),
        log(os, srv::Level::debug),
        sup(srv::SupervisorOptions{}, log, {}),
        sched(srv::SchedulerOptions{}, sup, log),
        g(cfg, sched, log) {}
    srv::Config cfg;
    LockedBuf buf;
    std::ostream os;
    srv::Log log;
    srv::Supervisor sup;
    srv::Scheduler sched;
    gen::Generation g;

    gen::Prepared ok(const gen::Request& r) const {
        auto x = g.prepare(r);
        if (const auto* e = std::get_if<gen::ApiError>(&x)) {
            FAIL("prepare failed: " << e->code << " " << e->param.value_or("") << ": " << e->message);
        }
        return std::get<gen::Prepared>(std::move(x));
    }
    gen::ApiError error(const gen::Request& r) const {
        auto x = g.prepare(r);
        REQUIRE(std::holds_alternative<gen::ApiError>(x));
        return std::get<gen::ApiError>(x);
    }
};

std::string sha256_hex(const std::string& s) {
    std::array<unsigned char, 32> md{};
    unsigned int n = 0;
    REQUIRE(EVP_Digest(s.data(), s.size(), md.data(), &n, EVP_sha256(), nullptr) == 1);
    std::string hex;
    for (unsigned int i = 0; i < n; ++i) {
        std::array<char, 3> b{};
        std::snprintf(b.data(), b.size(), "%02x", md[i]);
        hex += b.data();
    }
    return hex;
}

std::string prompt_text(const gen::Prepared& pr) { return p::joined(std::get<p::Parts>(pr.generate.prompt)); }
std::optional<int> effort_line(const gen::Prepared& pr) {
    const std::string t = prompt_text(pr);
    const std::string marker = "Reasoning Effort: ";
    const auto at = t.find(marker);
    if (at == std::string::npos) {
        return std::nullopt;
    }
    return std::stoi(t.substr(at + marker.size()));
}

void check_body(
    const gen::ApiError& e,
    int status,
    const std::string& type,
    const std::string& code,
    const std::optional<std::string>& param,
    const std::string& message,
    std::optional<int> retry_after) {
    CHECK(e.status == status);
    CHECK(e.type == type);
    CHECK(e.code == code);
    CHECK(e.param == param);
    CHECK(e.message == message);
    CHECK(e.retry_after_s == retry_after);
}

void check_invalid(const gen::ApiError& e, const std::string& param) {
    CHECK(e.status == 400);
    CHECK(e.type == "invalid_request_error");
    CHECK(e.code == "invalid_value");
    CHECK(e.param == param);
    CHECK(!e.message.empty());
}

p::FinalEvent final_error(p::ErrorCode code, std::string message, std::int64_t prompt_tokens = 10) {
    p::FinalEvent f;
    f.finish_reason = p::FinishReason::error;
    f.prompt_tokens = prompt_tokens;
    f.error = p::FinalError{code, std::move(message)};
    return f;
}

std::string read_file(const std::string& path) {
    std::ifstream in(path);
    std::stringstream s;
    s << in.rdbuf();
    return s.str();
}

// ---- the bench: Supervisor + Scheduler + Generation on the fake ----

srv::SchedulerOptions fast(std::int64_t queue_max = 64) {
    srv::SchedulerOptions o;
    o.queue_max = queue_max;
    o.stream_keepalive = 300ms;
    o.nonstream_keepalive = 300ms;
    o.shutdown_grace = 1000ms;
    return o;
}

class Bench {
public:
    explicit Bench(
        const std::vector<std::string>& sets,
        srv::SchedulerOptions so = fast(),
        bool wait_ready = true,
        const std::vector<std::string>& server_sets = {}) :
        cfg_(config(server_sets)),
        os_(&buf_),
        log_(os_, srv::Level::info),
        sup_(supervisor_options(sets), log_, [this](srv::EngineState s, const srv::EngineInfo* i) {
            scheduler_->on_engine_state(s, i);
        }) {
        scheduler_ = std::make_unique<srv::Scheduler>(so, sup_, log_);
        generation_ = std::make_unique<gen::Generation>(cfg_, *scheduler_, log_);
        sup_.start();
        if (wait_ready) {
            const auto deadline = std::chrono::steady_clock::now() + slack(5s);
            while (sup_.state() != srv::EngineState::ready) {
                REQUIRE_MESSAGE(std::chrono::steady_clock::now() < deadline, "the fake did not get ready");
                std::this_thread::sleep_for(2ms);
            }
        }
    }
    ~Bench() { sup_.stop(); }
    Bench(const Bench&) = delete;
    Bench& operator=(const Bench&) = delete;

    gen::Generation& g() { return *generation_; }
    std::string text() { return buf_.text(); }

    std::vector<json> logs(const std::string& type) {
        std::vector<json> r;
        std::istringstream in(buf_.text());
        for (std::string line; std::getline(in, line);) {
            json j = json::parse(line);
            if (j["type"] == type) {
                r.push_back(std::move(j));
            }
        }
        return r;
    }
    std::vector<json> warnings(const std::string& code) {
        std::vector<json> r;
        for (json& j : logs("warning")) {
            if (j.value("code", "") == code) {
                r.push_back(std::move(j));
            }
        }
        return r;
    }
    // The fake's transcript request lines of a type, parsed.
    std::vector<json> sent(const std::string& type) {
        std::vector<json> r;
        std::istringstream in(read_file(dir_.path("t.jsonl")));
        for (std::string line; std::getline(in, line);) {
            const json j = json::parse(line, nullptr, false);
            if (j.is_discarded() || !j.contains("line")) {
                continue;
            }
            json q = json::parse(j["line"].get<std::string>(), nullptr, false);
            if (q.is_object() && q.value("type", "") == type) {
                r.push_back(std::move(q));
            }
        }
        return r;
    }

private:
    srv::SupervisorOptions supervisor_options(const std::vector<std::string>& sets) {
        srv::SupervisorOptions o;
        o.argv = {TTIOM_FAKE_ENGINE_BIN, "--fake-backend", "--set", "fake.transcript=" + dir_.path("t.jsonl")};
        for (const auto& s : sets) {
            o.argv.insert(o.argv.end(), {"--set", s});
        }
        o.startup_timeout = 5000ms;
        o.stop_timeout = 200ms;
        o.backoff_base = 20ms;
        o.backoff_cap = 200ms;
        o.drain = 200ms;
        o.reset_timeout = 5000ms;
        return o;
    }

    TempDir dir_;
    srv::Config cfg_;
    LockedBuf buf_;
    std::ostream os_;
    srv::Log log_;
    std::unique_ptr<srv::Scheduler> scheduler_;
    std::unique_ptr<gen::Generation> generation_;
    srv::Supervisor sup_;  // after the Scheduler: stopped by ~Bench, destroyed first
};

// Records every sink call as a line; false from the n-th output call when fail_at is set.
class RecordingSink : public gen::Sink {
public:
    std::vector<std::string> calls;
    std::vector<gen::ToolCallStart> starts;
    std::optional<gen::ApiError> err;
    bool err_headers_sent = false;
    std::optional<gen::Finish> finished;
    gen::Usage usage;
    std::optional<int> fail_at;  // the n-th reasoning/content/tool call (from 1) returns false

    bool headers() override { return add("H"); }
    bool keepalive(std::int64_t n) override { return add("K" + std::to_string(n)); }
    bool reasoning(std::string_view t) override { return output("R:" + std::string(t)); }
    bool content(std::string_view t) override { return output("C:" + std::string(t)); }
    bool tool_call_start(const gen::ToolCallStart& s) override {
        starts.push_back(s);
        return output("S" + std::to_string(s.index) + ":" + s.name + (s.custom ? ":custom" : ""));
    }
    bool tool_call_arguments(int i, std::string_view d) override {
        return output("A" + std::to_string(i) + ":" + std::string(d));
    }
    bool tool_call_done(int i, std::string_view input) override {
        return output("D" + std::to_string(i) + ":" + std::string(input));
    }
    bool tool_call_incomplete(int i, std::string_view input) override {
        return output("I" + std::to_string(i) + ":" + std::string(input));
    }
    void finish(gen::Finish f, const gen::Usage& u) override {
        finished = f;
        usage = u;
        add("F:" + std::string(gen::name(f)));
    }
    void error(const gen::ApiError& e, bool headers_sent) override {
        err = e;
        err_headers_sent = headers_sent;
        add("E:" + e.code);
    }

    std::vector<std::string> outputs() const {  // without headers and keep-alives
        std::vector<std::string> r;
        for (const auto& c : calls) {
            if (c != "H" && c[0] != 'K') {
                r.push_back(c);
            }
        }
        return r;
    }
    std::string joined(char kind) const {  // the concatenated text of R or C lines
        std::string r;
        for (const auto& c : calls) {
            if (c.size() >= 2 && c[0] == kind && c[1] == ':') {
                r += c.substr(2);
            }
        }
        return r;
    }
    int ends() const {
        int n = 0;
        for (const auto& c : calls) {
            n += (c[0] == 'F' || c[0] == 'E') ? 1 : 0;
        }
        return n;
    }

private:
    int outputs_ = 0;
    bool add(std::string s) {
        calls.push_back(std::move(s));
        return true;
    }
    bool output(std::string s) {
        calls.push_back(std::move(s));
        return !(fail_at && ++outputs_ >= *fail_at);
    }
};

// A RecordingSink that also records reasoning_end(): calls.size() at each, so outputs() stays as it was.
class ReasoningEndSink : public RecordingSink {
public:
    std::vector<std::size_t> reasoning_ends;
    bool reasoning_end() override {
        reasoning_ends.push_back(calls.size());
        return true;
    }
};

gen::Request chat_req(const std::string& text) {
    gen::Request r = req(text);
    r.thinking = false;
    r.stream = true;
    return r;
}

// Adjacent strings merged and empty ones dropped, as test/chat's coalesced(): render() starts a string item at each
// segment, the fixture holds one per run.
p::Prompt coalesced(const p::Prompt& prompt) {
    p::Parts out;
    for (const p::Part& part : std::get<p::Parts>(prompt).parts) {
        const auto* s = std::get_if<std::string>(&part);
        if (s && s->empty()) {
            continue;
        }
        auto* last = out.parts.empty() ? nullptr : std::get_if<std::string>(&out.parts.back());
        if (s && last) {
            *last += *s;
        } else {
            out.parts.push_back(part);
        }
    }
    return out;
}

}  // namespace

TEST_SUITE("generation") {
    // ---- prepare: model and validation ----

    TEST_CASE("model: absent, model.id and an alias pass; another name is 404") {
        const Unit u({"model.aliases=[\"ds\"]"});
        gen::Request r = req();
        u.ok(r);
        r.model = "deepseek-v4.1-flash";
        u.ok(r);
        r.model = "ds";
        u.ok(r);
        r.model = "gpt-4o";
        check_body(
            u.error(r),
            404,
            "invalid_request_error",
            "model_not_found",
            "model",
            "The model `gpt-4o` does not exist or you do not have access to it.",
            std::nullopt);
    }

    TEST_CASE("validation") {
        const Unit u;
        SUBCASE("no messages") {
            gen::Request r = req();
            r.messages.clear();
            check_invalid(u.error(r), "messages");
        }
        SUBCASE("two tools with one name") {
            gen::Request r = req();
            r.tools = {tool("f"), tool("f")};
            check_invalid(u.error(r), "tools");
        }
        SUBCASE("allowed_tools naming an undeclared tool") {
            gen::Request r = req();
            r.tools = {tool("f")};
            r.tool_choice.kind = gen::ToolChoice::Kind::allowed;
            r.tool_choice.allowed = {"f", "g"};
            check_invalid(u.error(r), "tool_choice");
        }
        SUBCASE("named undeclared, required without tools: the template's RenderError") {
            gen::Request r = req();
            r.tools = {tool("f")};
            r.tool_choice.kind = gen::ToolChoice::Kind::named;
            r.tool_choice.name = "g";
            check_invalid(u.error(r), "tool_choice");
            r.tools.clear();
            r.tool_choice.kind = gen::ToolChoice::Kind::required;
            check_invalid(u.error(r), "tool_choice");
        }
        SUBCASE("stop: 16 pass, 17 fail, empties dropped") {
            gen::Request r = req();
            for (int i = 0; i < 16; ++i) {
                r.stop.push_back("s" + std::to_string(i));
            }
            r.stop.emplace_back("");
            CHECK(u.ok(r).generate.stop.size() == 16);
            r.stop.emplace_back("s16");
            check_invalid(u.error(r), "stop");
        }
        SUBCASE("max_tokens < 1") {
            gen::Request r = req();
            r.max_tokens = 0;
            check_invalid(u.error(r), "max_tokens");
            r.max_tokens = 1;
            CHECK(u.ok(r).generate.max_tokens == 1);
        }
        SUBCASE("temperature in [0, 2], top_p in [0, 1]") {
            gen::Request r = req();
            r.temperature = 2.5;
            check_invalid(u.error(r), "temperature");
            r.temperature = -0.1;
            check_invalid(u.error(r), "temperature");
            r.temperature = 2;
            u.ok(r);
            r.top_p = 1.1;
            check_invalid(u.error(r), "top_p");
            r.top_p = -0.1;
            check_invalid(u.error(r), "top_p");
        }
    }

    // ---- prepare: mode, effort, sampling, max_tokens, stop, seed ----

    TEST_CASE("each effort name: mode, effort line and the max_tokens default") {
        const Unit u;
        struct Row {
            const char* name;
            bool thinking;
            std::optional<int> effort;
            std::int64_t max_tokens;
        };
        for (const Row& row : {
                 Row{"none", false, std::nullopt, 8192},
                 Row{"minimal", true, 50, 65536},
                 Row{"low", true, 50, 65536},
                 Row{"medium", true, 75, 65536},
                 Row{"high", true, 75, 65536},
                 Row{"xhigh", true, 75, 65536},
                 Row{"max", true, 100, 131072},
                 Row{"ultra", true, 100, 131072},
             }) {
            CAPTURE(row.name);
            gen::Request r = req();
            r.effort = gen::parse_effort(row.name);
            REQUIRE(r.effort);
            const gen::Prepared pr = u.ok(r);
            CHECK(pr.thinking == row.thinking);
            CHECK(effort_line(pr) == row.effort);
            CHECK(pr.generate.max_tokens == row.max_tokens);
            CHECK(
                pr.start.kind ==
                (row.thinking ? ttiom::chat::Start::Kind::reasoning : ttiom::chat::Start::Kind::content));
        }
        CHECK(!gen::parse_effort("huge"));
    }

    TEST_CASE("thinking given wins; neither takes defaults.thinking at defaults.effort") {
        const Unit u;
        gen::Request r = req();
        r.thinking = true;
        CHECK(effort_line(u.ok(r)) == 75);  // defaults.effort high
        r.effort = gen::Effort::none;
        CHECK(effort_line(u.ok(r)) == 75);
        r.effort = gen::Effort::max;
        CHECK(effort_line(u.ok(r)) == 100);
        CHECK(u.ok(r).generate.max_tokens == 131072);
        r.thinking = false;
        CHECK(!u.ok(r).thinking);
        CHECK(!effort_line(u.ok(r)));
        CHECK(u.ok(r).generate.max_tokens == 8192);
        r.effort = gen::Effort::low;
        CHECK(!effort_line(u.ok(r)));

        const gen::Request plain = req();
        CHECK(u.ok(plain).thinking);
        CHECK(effort_line(u.ok(plain)) == 75);
        CHECK(u.ok(plain).generate.max_tokens == 65536);
        const Unit chat({"defaults.thinking=false"});
        CHECK(!chat.ok(plain).thinking);
        CHECK(!effort_line(chat.ok(plain)));
        CHECK(chat.ok(plain).generate.max_tokens == 8192);
        const Unit low({"defaults.effort=low"});
        CHECK(effort_line(low.ok(plain)) == 50);
    }

    TEST_CASE("sampling") {
        SUBCASE("chat mode honours the client") {
            const Unit u;
            gen::Request r = req();
            r.thinking = false;
            r.temperature = 0.3;
            r.top_p = 0.5;
            const auto g = u.ok(r).generate;
            CHECK(g.temperature == 0.3);
            CHECK(g.top_p == 0.5);
            CHECK(!g.top_k);
            r.temperature.reset();
            r.top_p.reset();
            CHECK(u.ok(r).generate.temperature == 1.0);
            CHECK(u.ok(r).generate.top_p == 1.0);
        }
        SUBCASE("thinking mode with sampling.thinking_overrides: the defaults") {
            const Unit u({"defaults.temperature=0.6"});
            gen::Request r = req();
            r.thinking = true;
            r.temperature = 0.3;
            r.top_p = 0.5;
            CHECK(u.ok(r).generate.temperature == 1.0);
            CHECK(u.ok(r).generate.top_p == 0.95);
            r.top_p = 0.97;
            CHECK(u.ok(r).generate.top_p == 0.97);
        }
        SUBCASE("thinking mode with sampling.thinking.temperature and min_top_p") {
            const Unit u(
                {"sampling.thinking.temperature=0.6", "sampling.thinking.min_top_p=0.9", "defaults.temperature=0.3"});
            gen::Request r = req();
            r.thinking = true;
            r.temperature = 1.5;
            r.top_p = 0.5;
            CHECK(u.ok(r).generate.temperature == 0.6);
            CHECK(u.ok(r).generate.top_p == 0.9);
            r.top_p = 0.97;
            CHECK(u.ok(r).generate.top_p == 0.97);
            r.temperature.reset();
            CHECK(u.ok(r).generate.temperature == 0.6);
        }
        SUBCASE("thinking mode without the override") {
            const Unit u({"sampling.thinking_overrides=false"});
            gen::Request r = req();
            r.thinking = true;
            r.temperature = 0.3;
            r.top_p = 0.5;
            CHECK(u.ok(r).generate.temperature == 0.3);
            CHECK(u.ok(r).generate.top_p == 0.5);
        }
        SUBCASE("top_p 0: temperature 0, top_p 1") {
            const Unit u;
            gen::Request r = req();
            r.thinking = false;
            r.temperature = 0.7;
            r.top_p = 0;
            CHECK(u.ok(r).generate.temperature == 0);
            CHECK(u.ok(r).generate.top_p == 1);
        }
        SUBCASE("penalties: one debug line") {
            Unit u;
            gen::Request r = req();
            r.penalties = true;
            u.ok(r);
            CHECK(u.buf.text().find("penalties_ignored") != std::string::npos);
        }
    }

    TEST_CASE("stop and seed are passed") {
        const Unit u;
        gen::Request r = req();
        r.stop = {"END", "", "STOP"};
        r.seed = 7;
        const auto g = u.ok(r).generate;
        CHECK(g.stop == std::vector<std::string>{"END", "STOP"});
        CHECK(g.seed == 7u);
        CHECK(!u.ok(req()).generate.seed);
        CHECK(g.id.empty());
    }

    // ---- prepare: the chat ----

    TEST_CASE("tool_choice kinds: mode, prefix and allowed set") {
        Unit u;
        gen::Request r = req();
        r.tools = {tool("f"), tool("g")};
        SUBCASE("auto") {
            const auto pr = u.ok(r);
            CHECK(pr.thinking);
            CHECK(!pr.allowed);
            CHECK(pr.start.kind == ttiom::chat::Start::Kind::reasoning);
        }
        SUBCASE("none") {
            r.tool_choice.kind = gen::ToolChoice::Kind::none;
            auto pr = u.ok(r);
            CHECK(pr.allowed == std::set<std::string>{});
            CHECK(prompt_text(pr).find("Do not call any tools") == std::string::npos);
            pr = Unit({"constraints.tool_calls=false"}).ok(r);
            CHECK(prompt_text(pr).find("Do not call any tools") != std::string::npos);
        }
        SUBCASE("required: thinking kept under the constraint, chat mode with the opener without it") {
            r.tool_choice.kind = gen::ToolChoice::Kind::required;
            r.thinking = true;
            auto pr = u.ok(r);
            CHECK(pr.thinking);
            CHECK(pr.effort == 75);
            CHECK(effort_line(pr) == 75);
            CHECK(pr.generate.max_tokens == 65536);
            CHECK(!pr.allowed);
            CHECK(pr.start.kind == ttiom::chat::Start::Kind::reasoning);
            CHECK(prompt_text(pr).ends_with("<｜Assistant｜><think>"));
            CHECK(u.buf.text().find("forced_chat_mode") == std::string::npos);

            Unit off({"constraints.tool_calls=false"});
            pr = off.ok(r);
            CHECK(!pr.thinking);
            CHECK(!effort_line(pr));
            CHECK(pr.generate.max_tokens == 8192);
            CHECK(pr.start.kind == ttiom::chat::Start::Kind::calls);
            CHECK(prompt_text(pr).ends_with("</think>\n\n<｜DSML｜ calls>\n"));
            CHECK(off.buf.text().find("forced_chat_mode") != std::string::npos);
        }
        SUBCASE("named") {
            r.tool_choice.kind = gen::ToolChoice::Kind::named;
            r.tool_choice.name = "g";
            auto pr = u.ok(r);
            CHECK(pr.thinking);
            CHECK(pr.allowed == std::set<std::string>{"g"});
            CHECK(pr.start.kind == ttiom::chat::Start::Kind::reasoning);
            pr = Unit({"constraints.tool_calls=false"}).ok(r);
            CHECK(!pr.thinking);
            CHECK(pr.start.kind == ttiom::chat::Start::Kind::invoke);
            CHECK(pr.start.tool == "g");
            CHECK(prompt_text(pr).ends_with("<｜DSML｜ invoke name=\"g\">\n"));
        }
        SUBCASE("allowed_tools, auto and required") {
            r.tool_choice.kind = gen::ToolChoice::Kind::allowed;
            r.tool_choice.allowed = {"g"};
            auto pr = u.ok(r);
            CHECK(pr.thinking);
            CHECK(pr.allowed == std::set<std::string>{"g"});
            CHECK(pr.start.kind == ttiom::chat::Start::Kind::reasoning);
            r.tool_choice.allowed_required = true;
            pr = u.ok(r);
            CHECK(pr.thinking);
            CHECK(pr.start.kind == ttiom::chat::Start::Kind::reasoning);
            pr = Unit({"constraints.tool_calls=false"}).ok(r);
            CHECK(!pr.thinking);
            CHECK(pr.start.kind == ttiom::chat::Start::Kind::calls);
        }
        SUBCASE("allowed_tools renders only the allowed tools") {
            r.tool_choice.kind = gen::ToolChoice::Kind::allowed;
            r.tool_choice.allowed = {"g"};
            const std::string text = prompt_text(u.ok(r));
            CHECK(text.find(R"({"name": "g", "description": "Tool g")") != std::string::npos);
            CHECK(text.find(R"("name": "f")") == std::string::npos);
            CHECK(text.find("Tool f") == std::string::npos);

            r.tool_choice.allowed = {};
            CHECK(prompt_text(u.ok(r)).find("## Tools") == std::string::npos);
            r.tool_choice.allowed_required = true;
            check_invalid(u.error(r), "tool_choice");  // required with nothing to call
        }
    }

    TEST_CASE("a trailing assistant message: open with prefix, else closed with a new assistant turn") {
        const Unit u;
        gen::Request r = req("Q");
        r.messages.push_back(msg(gen::Role::assistant, "The answer is"));
        SUBCASE("thinking") {
            const auto closed = u.ok(r);
            CHECK(prompt_text(closed).ends_with("The answer is<｜end▁of▁sentence｜><｜Assistant｜><think>"));
            CHECK(closed.start.kind == ttiom::chat::Start::Kind::reasoning);
            r.messages.back().prefix = true;
            const auto open = u.ok(r);
            CHECK(prompt_text(open).ends_with("</think>The answer is"));
            CHECK(open.start.kind == ttiom::chat::Start::Kind::content);
        }
        SUBCASE("chat") {
            r.thinking = false;
            CHECK(prompt_text(u.ok(r)).ends_with("The answer is<｜end▁of▁sentence｜><｜Assistant｜></think>"));
            r.messages.back().prefix = true;
            CHECK(prompt_text(u.ok(r)).ends_with("<｜Assistant｜></think>The answer is"));
        }
    }

    TEST_CASE("parallel_tool_calls false, response_format") {
        const Unit u;
        gen::Request r = req();
        r.tools = {tool("f")};
        CHECK(!u.ok(r).single_call);
        r.parallel_tool_calls = false;
        CHECK(u.ok(r).single_call);
        CHECK(prompt_text(u.ok(r)).find("Call at most one tool") == std::string::npos);
        CHECK(!u.ok(r).json_output);
        r.response_format.kind = gen::ResponseFormat::Kind::json_schema;
        r.response_format.schema = ordered_json::parse(R"({"type": "object", "required": ["z", "a"]})");
        const auto pr = u.ok(r);
        CHECK(pr.json_output);
        CHECK(prompt_text(pr).find(R"({"type": "object", "required": ["z", "a"]})") != std::string::npos);
    }

    TEST_CASE("constraint selection") {
        using K = ttiom::chat::OutputConstraint;
        using Calls = K::Calls;
        const Unit u;
        const ordered_json params =
            ordered_json::parse(R"({"type": "object", "properties": {"k": {"type": "string"}}})");
        const ttiom::chat::ConstraintTool f{"f", params}, g{"g", params};
        const ordered_json schema =
            ordered_json::parse(R"({"type": "object", "properties": {"a": {"type": "integer"}}})");
        const auto with_tools = [](gen::ToolChoice::Kind kind) {
            gen::Request r = req();
            r.tools = {tool("f"), tool("g")};
            r.tool_choice.kind = kind;
            return r;
        };
        const auto none = [&](const Unit& unit, const gen::Request& r) {
            const auto pr = unit.ok(r);
            CHECK(!pr.constraint);
            CHECK(!pr.generate.grammar);
            CHECK(json::parse(p::serialize(p::Request{pr.generate})).count("grammar") == 0);
        };
        const auto expect = [&](const Unit& unit, const gen::Request& r, const K& want) {
            const auto pr = unit.ok(r);
            REQUIRE(pr.constraint);
            const K& got = *pr.constraint;
            CHECK(got.reasoning == want.reasoning);
            CHECK(got.json == want.json);
            CHECK(got.calls == want.calls);
            REQUIRE(got.tools.size() == want.tools.size());
            for (std::size_t i = 0; i < want.tools.size(); ++i) {
                CHECK(got.tools[i].name == want.tools[i].name);
                CHECK(got.tools[i].parameters == want.tools[i].parameters);
            }
            CHECK(got.first_tool == want.first_tool);
            CHECK(got.single_invoke == want.single_invoke);
            CHECK(pr.generate.grammar == ttiom::chat::output_grammar(want));
        };

        SUBCASE("no tools, no format: no grammar, thinking and chat") {
            none(u, req());
            none(u, chat_req("Hi"));
        }
        SUBCASE("tools: auto in thinking and chat mode") {
            gen::Request r = with_tools(gen::ToolChoice::Kind::auto_);
            expect(u, r, K{.reasoning = true, .calls = Calls::optional, .tools = {f, g}});
            r.thinking = false;
            expect(u, r, K{.calls = Calls::optional, .tools = {f, g}});
        }
        SUBCASE("tools: none is content only") {
            expect(u, with_tools(gen::ToolChoice::Kind::none), K{.reasoning = true});
        }
        SUBCASE("tools: required and named") {
            expect(
                u,
                with_tools(gen::ToolChoice::Kind::required),
                K{.reasoning = true, .calls = Calls::required, .tools = {f, g}});
            gen::Request r = with_tools(gen::ToolChoice::Kind::named);
            r.tool_choice.name = "g";
            expect(u, r, K{.reasoning = true, .calls = Calls::required, .tools = {g}, .first_tool = "g"});
        }
        SUBCASE("tools: allowed, auto and required") {
            gen::Request r = with_tools(gen::ToolChoice::Kind::allowed);
            r.tool_choice.allowed = {"g"};
            expect(u, r, K{.reasoning = true, .calls = Calls::optional, .tools = {g}});
            r.tool_choice.allowed_required = true;
            expect(u, r, K{.reasoning = true, .calls = Calls::required, .tools = {g}});
            r.tool_choice.allowed = {};
            r.tool_choice.allowed_required = false;
            none(u, r);  // nothing declared after the filter
        }
        SUBCASE("parallel_tool_calls false: a single invoke") {
            gen::Request r = with_tools(gen::ToolChoice::Kind::auto_);
            r.parallel_tool_calls = false;
            expect(u, r, K{.reasoning = true, .calls = Calls::optional, .tools = {f, g}, .single_invoke = true});
        }
        SUBCASE("json_object and json_schema without tools") {
            gen::Request r = req();
            r.response_format.kind = gen::ResponseFormat::Kind::json_object;
            expect(u, r, K{.reasoning = true, .json = ordered_json{{"type", "object"}}});
            r.thinking = false;
            r.response_format = {gen::ResponseFormat::Kind::json_schema, "s", "", schema, false};
            expect(u, r, K{.json = schema});
        }
        SUBCASE("json_schema with tools: auto, none, and with the calls constraint off") {
            gen::Request r = with_tools(gen::ToolChoice::Kind::auto_);
            r.response_format = {gen::ResponseFormat::Kind::json_schema, "s", "", schema, false};
            expect(u, r, K{.reasoning = true, .json = schema, .calls = Calls::optional, .tools = {f, g}});
            const Unit calls_off({"constraints.tool_calls=false"});
            none(calls_off, r);  // an unconstrained call could occur
            r.tool_choice.kind = gen::ToolChoice::Kind::none;
            expect(calls_off, r, K{.reasoning = true, .json = schema});
            const Unit json_off({"constraints.response_format=false"});
            expect(json_off, r, K{.reasoning = true});
        }
        SUBCASE("a trailing assistant message: none when open, normal selection when closed") {
            gen::Request r = with_tools(gen::ToolChoice::Kind::required);
            r.messages.push_back(msg(gen::Role::assistant, "The answer is"));
            expect(u, r, K{.reasoning = true, .calls = Calls::required, .tools = {f, g}});
            r.messages.back().prefix = true;
            r.tool_choice.kind = gen::ToolChoice::Kind::auto_;
            r.response_format.kind = gen::ResponseFormat::Kind::json_object;
            none(u, r);
        }
    }

    TEST_CASE("switches off: generate lines equal the fixture") {
        const Unit u({"constraints.tool_calls=false", "constraints.response_format=false"});
        const auto with_tools = [](gen::ToolChoice::Kind kind) {
            gen::Request r = req();
            r.tools = {tool("f"), tool("g")};
            r.tool_choice.kind = kind;
            return r;
        };
        std::vector<gen::Request> cases;
        cases.push_back(req());  // no tools, no format, thinking
        cases.push_back(chat_req("Hi"));
        cases.push_back(with_tools(gen::ToolChoice::Kind::auto_));
        cases.push_back(with_tools(gen::ToolChoice::Kind::none));
        cases.push_back(with_tools(gen::ToolChoice::Kind::required));
        cases.back().thinking = true;
        cases.push_back(with_tools(gen::ToolChoice::Kind::named));
        cases.back().tool_choice.name = "g";
        cases.push_back(with_tools(gen::ToolChoice::Kind::allowed));
        cases.back().tool_choice.allowed = {"g"};
        cases.push_back(cases.back());
        cases.back().tool_choice.allowed_required = true;
        cases.push_back(with_tools(gen::ToolChoice::Kind::auto_));
        cases.back().parallel_tool_calls = false;
        cases.push_back(req());
        cases.back().response_format.kind = gen::ResponseFormat::Kind::json_object;
        const ordered_json schema =
            ordered_json::parse(R"({"type": "object", "properties": {"a": {"type": "integer"}}})");
        cases.push_back(req());
        cases.back().response_format = {gen::ResponseFormat::Kind::json_schema, "s", "", schema, false};
        cases.push_back(with_tools(gen::ToolChoice::Kind::auto_));
        cases.back().response_format = {gen::ResponseFormat::Kind::json_schema, "s", "", schema, false};
        cases.push_back(with_tools(gen::ToolChoice::Kind::none));
        cases.back().response_format.kind = gen::ResponseFormat::Kind::json_object;
        cases.push_back(req("Q"));
        cases.back().messages.push_back(msg(gen::Role::assistant, "The answer is"));
        cases.back().messages.back().prefix = true;

        std::string lines;
        for (std::size_t i = 0; i < cases.size(); ++i) {
            p::Generate g = u.ok(cases[i]).generate;
            g.id = "fx-" + std::to_string(i + 1);
            g.prompt = coalesced(g.prompt);
            g.cache.reset();  // its segment ends count the uncoalesced parts (the cache_identity suite checks them)
            lines += p::serialize(p::Request{g});  // one line, with its newline
        }
        // TTIOM_WRITE_FIXTURE=<path> writes the lines there instead of comparing (regenerating the fixture).
        if (const char* out = std::getenv("TTIOM_WRITE_FIXTURE")) {  // NOLINT(concurrency-mt-unsafe): read only
            std::ofstream(out) << lines;
            return;
        }
        CHECK(lines == read_file(std::string(TTIOM_SOURCE_DIR) + "/test/data/server/constraints_off.jsonl"));
    }

    TEST_CASE("custom tools, history calls and roles") {
        const Unit u;
        gen::Request r = req();
        r.tools = {tool("patch", true)};
        r.messages = {
            msg(gen::Role::developer, "Be brief."),
            msg(gen::Role::user, "Fix it"),
        };
        gen::Message a = msg(gen::Role::assistant, "");
        a.tool_calls = {gen::ToolCall{"call_1", "patch", "*** raw ***", true}};
        r.messages.push_back(a);
        gen::Message t = msg(gen::Role::tool, "done");
        t.tool_call_id = "call_1";
        r.messages.push_back(t);
        const auto pr = u.ok(r);
        CHECK(pr.custom_tools == std::set<std::string>{"patch"});

        // Independently: the same chat built by hand for the template.
        namespace c = ttiom::chat;
        c::Chat chat;
        chat.mode = c::Mode::thinking;
        chat.effort = 75;
        chat.tools = ordered_json::array(
            {{{"type", "function"},
              {"function",
               {{"name", "patch"},
                {"description", "Tool patch"},
                {"parameters",
                 {{"type", "object"}, {"properties", {{"input", {{"type", "string"}}}}}, {"required", {"input"}}}}}}}});
        chat.messages = {
            c::Message{c::Role::system, {c::Block{c::Block::Kind::text, "Be brief."}}},
            c::Message{c::Role::user, {c::Block{c::Block::Kind::text, "Fix it"}}},
        };
        c::Message ca{c::Role::assistant, {c::Block{c::Block::Kind::text, ""}}};
        ca.reasoning = "";
        ca.tool_calls = {c::ToolCall{"call_1", "patch", "", R"({"input":"*** raw ***"})"}};
        chat.messages.push_back(ca);
        c::Message ct{c::Role::tool, {c::Block{c::Block::Kind::text, "done"}}};
        ct.tool_call_id = "call_1";
        chat.messages.push_back(ct);
        CHECK(pr.generate.prompt == c::render(chat).prompt);
        CHECK(prompt_text(pr).find("<｜System｜>") != std::string::npos);
        // The description once, on the function; the input parameter has none.
        const std::string text = prompt_text(pr);
        const auto first = text.find("Tool patch");
        REQUIRE(first != std::string::npos);
        CHECK(text.find("Tool patch", first + 1) == std::string::npos);
        CHECK(text.find(R"("properties": {"input": {"type": "string"}})") != std::string::npos);
    }

    TEST_CASE("Codex's apply_patch custom tool renders DeepSeek's fixed definition") {
        const Unit u;
        gen::Request r = req();
        r.tools = {tool("apply_patch", true), tool("other", true)};
        r.tools[0].description = "The client's own description.";
        for (const bool thinking : {true, false}) {
            CAPTURE(thinking);
            r.thinking = thinking;
            const auto pr = u.ok(r);
            CHECK(pr.custom_tools == std::set<std::string>{"apply_patch", "other"});
            const std::string text = prompt_text(pr);
            CHECK(text.find("The client's own description.") == std::string::npos);
            const auto at = text.find(R"({"name": "apply_patch")");
            REQUIRE(at != std::string::npos);
            const ordered_json f = ordered_json::parse(text.substr(at, text.find('\n', at) - at));
            const std::string d = f.at("description");
            CHECK(d.starts_with("Use the `apply_patch` tool to edit files.\n"));
            CHECK(d.ends_with("NEVER ABSOLUTE.\n"));
            CHECK(d.size() == 2904);
            // deepseek-recipe 935817c's text, decoded from its Rust source (research/recipe-rendering.md).
            CHECK(sha256_hex(d) == "61ba80c17ce57a268eb51183c72d8edd5b71cfacacaf10e2bc6196e0cf1a842c");
            CHECK(
                f.at("parameters").dump() ==
                R"({"type":"object","additionalProperties":false,"properties":{"input":{"type":"string",)"
                R"("description":"The entire contents of the apply_patch command (the *** Begin Patch ... *** End )"
                R"(Patch envelope)."}},"required":["input"]})");
            // Another custom tool keeps the generic form.
            CHECK(
                text.find(R"({"name": "other", "description": "Tool other", "parameters": {"type": "object", )"
                          R"("properties": {"input": {"type": "string"}}, "required": ["input"]}})") !=
                std::string::npos);
        }
    }

    // ---- error rows ----

    TEST_CASE("error rows: exact bodies") {
        srv::Failure ctx{srv::Failure::Kind::context_length_exceeded};
        ctx.context_length = 4096;
        ctx.prompt_tokens = 5000;
        const std::string ctx_message =
            "This model's maximum context length is 4096 tokens. However, your messages resulted in 5000 tokens. "
            "Please reduce the length of the messages.";
        check_body(
            gen::api_error(ctx),
            400,
            "invalid_request_error",
            "context_length_exceeded",
            "messages",
            ctx_message,
            std::nullopt);
        check_body(
            gen::api_error(final_error(
                p::ErrorCode::context_length_exceeded, "prompt: 5000 tokens reach the context of 4096", 5000)),
            400,
            "invalid_request_error",
            "context_length_exceeded",
            "messages",
            ctx_message,
            std::nullopt);

        srv::Failure line{srv::Failure::Kind::context_length_exceeded};
        line.context_length = 4096;
        line.line_bytes = 5100;
        line.max_line_bytes = 4096;
        check_body(
            gen::api_error(line),
            400,
            "invalid_request_error",
            "context_length_exceeded",
            "messages",
            "This model's maximum context length is 4096 tokens. However, your messages resulted in a prompt line of "
            "5100 bytes, over the engine's limit of 4096 bytes. Please reduce the length of the messages.",
            std::nullopt);

        srv::Failure full{srv::Failure::Kind::queue_full};
        full.queue_max = 2;
        check_body(
            gen::api_error(full),
            429,
            "requests",
            "rate_limit_exceeded",
            std::nullopt,
            "The server's queue is full (queue.max 2); retry later.",
            10);
        srv::Failure timeout{srv::Failure::Kind::queue_timeout};
        timeout.queue_timeout_s = 0.5;
        check_body(
            gen::api_error(timeout),
            503,
            "server_error",
            "server_is_overloaded",
            std::nullopt,
            "Waited longer than queue.timeout_s (0.5 s) in the server's queue; retry later.",
            10);
        check_body(
            gen::api_error(srv::Failure{srv::Failure::Kind::engine_restarting}),
            503,
            "server_error",
            "engine_restarting",
            std::nullopt,
            "The engine is restarting; retry later.",
            10);
        for (const auto code :
             {p::ErrorCode::backend_error, p::ErrorCode::step_timeout, p::ErrorCode::startup_failed}) {
            CAPTURE(p::name(code));
            check_body(
                gen::api_error(final_error(code, "boom")),
                503,
                "server_error",
                "engine_restarting",
                std::nullopt,
                "The engine failed (" + std::string(p::name(code)) + ": boom); retry later.",
                10);
        }
        check_body(
            gen::api_error(final_error(p::ErrorCode::bad_request, "stop[0]: empty")),
            500,
            "server_error",
            "internal_error",
            std::nullopt,
            "The engine rejected the request (bad_request: stop[0]: empty).",
            std::nullopt);
        check_body(  // the server's fallback keeps it from clients; were one to reach here, the internal row
            gen::api_error(final_error(p::ErrorCode::unsupported_grammar, "no")),
            500,
            "server_error",
            "internal_error",
            std::nullopt,
            "The engine rejected the request (unsupported_grammar: no).",
            std::nullopt);
        check_body(
            gen::api_error(final_error(p::ErrorCode::unknown, "what")),
            500,
            "server_error",
            "internal_error",
            std::nullopt,
            "The engine rejected the request (unknown: what).",
            std::nullopt);
    }

    // ---- JsonFence ----

    TEST_CASE("JsonFence: every split of a fenced value") {
        const std::string fenced = "  ```json\n{\"a\": [1, 2]}\n```  \n";
        for (std::size_t i = 0; i <= fenced.size(); ++i) {
            for (std::size_t j = i; j <= fenced.size(); ++j) {
                CAPTURE(i);
                CAPTURE(j);
                gen::JsonFence f;
                std::string out = f.push(fenced.substr(0, i));
                out += f.push(fenced.substr(i, j - i));
                out += f.push(fenced.substr(j));
                const auto end = f.finish();
                out += end.rest;
                CHECK(out == "{\"a\": [1, 2]}\n");
                CHECK(end.valid);
                CHECK(end.content == out);
            }
        }
    }

    TEST_CASE("JsonFence: no fence, unclosed, inner backticks, invalid") {
        const auto run = [](const std::vector<std::string>& pieces) {
            gen::JsonFence f;
            std::string out;
            for (const auto& x : pieces) {
                out += f.push(x);
            }
            const auto end = f.finish();
            return std::pair{out + end.rest, end.valid};
        };
        CHECK(run({" {\"a\"", ": 1}"}) == std::pair<std::string, bool>{" {\"a\": 1}", true});
        CHECK(run({"{\"a\": 1}```"}) == std::pair<std::string, bool>{"{\"a\": 1}```", false});  // no leading fence
        CHECK(run({"```\n{\"a\": 1}"}) == std::pair<std::string, bool>{"{\"a\": 1}", true});    // unclosed
        CHECK(run({"```\n\"x``y\"\n``", "`"}) == std::pair<std::string, bool>{"\"x``y\"\n", true});
        CHECK(run({"```\n[1]\n```x"}) == std::pair<std::string, bool>{"[1]\n```x", false});
        CHECK(run({"```json"}) == std::pair<std::string, bool>{"```json", false});  // never a whole fence
        CHECK(run({"not json"}) == std::pair<std::string, bool>{"not json", false});
        CHECK(run({}) == std::pair<std::string, bool>{"", false});
        // Only what could still be a fence is held.
        gen::JsonFence f;
        CHECK(f.push("```\n{\"a\"") == "{\"a\"");
        CHECK(f.push(": 1}\n`").empty() == false);
        CHECK(f.push("`").empty());
    }

    // ---- generate through SCHEDULER ----

    TEST_CASE("generate: thinking script, finish stop, usage") {
        Bench b({script(
            {{"rules",
              {{{"when", {{"contains", "ponder"}}},
                {"tokens", {"Hm", " so", {{"special", "</think>"}}, "Yes", EOS}}}}}})});
        gen::Request r = req("ponder this");
        r.stream = true;
        srv::AccessRecord access;
        RecordingSink s;
        const gen::Outcome o = b.g().generate(r, s, nullptr, &access);
        CHECK(s.outputs() == std::vector<std::string>{"R:Hm", "R: so", "C:Yes", "F:stop"});
        CHECK(s.calls.front() == "H");
        REQUIRE(s.finished);
        const auto gens = b.sent("generate");
        REQUIRE(gens.size() == 1);
        CHECK(gens[0]["max_tokens"] == 65536);
        CHECK(s.usage.completion == 5);
        CHECK(s.usage.prompt > 0);
        CHECK(s.usage.reasoning == 2);
        CHECK(s.usage.cached == 0);
        CHECK(o.finish == gen::Finish::stop);
        CHECK(o.usage.thinking);
        CHECK(o.usage.prompt == s.usage.prompt);
        CHECK(access.prompt_tokens == s.usage.prompt);
        CHECK(access.completion_tokens == 5);
        CHECK(access.reasoning_tokens == 2);
        CHECK(access.finish_reason == "stop");
        CHECK(!access.id.empty());
    }

    TEST_CASE("generate: reasoning_end once where the reasoning ends, thinking mode only") {
        const json think = {{"special", "</think>"}};
        const json error{{"finish_reason", "error"}, {"error", {{"code", "bad_request"}, {"message", "scripted"}}}};
        Bench b({script(
            {{"rules",
              {{{"when", {{"contains", "blank"}}}, {"tokens", {think, "Yes", EOS}}},
               {{"when", {{"contains", "ponder"}}}, {"tokens", {"Hm", think, "Yes", EOS}}},
               {{"when", {{"contains", "callme"}}},
                {"tokens", cat({json::array({think}), open_calls(), call("f", "k", "v1"), close_calls(), json{EOS}})}},
               {{"when", {{"contains", "nothing"}}}, {"tokens", {think, EOS}}},
               {{"when", {{"contains", "broken"}}}, {"tokens", {think}}, {"final", error}},
               {{"tokens", {"Yes", EOS}}}}}})});
        // The outputs, with "END" where reasoning_end() came.
        const auto run = [&](gen::Request r) {
            r.tools = {tool("f")};
            ReasoningEndSink s;
            b.g().generate(r, s, nullptr, nullptr);
            std::vector<std::string> out = s.outputs();
            for (auto it = s.reasoning_ends.rbegin(); it != s.reasoning_ends.rend(); ++it) {
                std::size_t at = 0;  // the outputs before it: calls before it, less headers and keep-alives
                for (std::size_t i = 0; i < *it; ++i) {
                    at += (s.calls[i] != "H" && s.calls[i][0] != 'K') ? 1 : 0;
                }
                out.insert(out.begin() + static_cast<std::ptrdiff_t>(at), "END");
            }
            return out;
        };
        using V = std::vector<std::string>;
        CHECK(run(req("blank")) == V{"END", "C:Yes", "F:stop"});
        CHECK(run(req("ponder")) == V{"R:Hm", "END", "C:Yes", "F:stop"});
        const V called = run(req("callme"));
        REQUIRE(called.size() > 2);
        CHECK(called[0] == "END");
        CHECK(called[1] == "S0:f");
        CHECK(std::count(called.begin(), called.end(), "END") == 1);
        CHECK(run(req("nothing")) == V{"END", "F:stop"});
        CHECK(run(req("broken")) == V{"E:internal_error"});
        CHECK(run(chat_req("plain")) == V{"C:Yes", "F:stop"});  // chat mode: no reasoning to end
    }

    // Usage::cache.final is written by hand (plan Decision 8): it must equal the protocol writer's final.cache.
    TEST_CASE("generate: usage.cache.final equals the protocol's final.cache") {
        p::FinalEvent f;
        f.finish_reason = p::FinishReason::stop;
        f.cache = p::FinalCache{"sid:x", 3, 9, 1700000000};
        const json want = json::parse(p::serialize(p::Event{f})).at("cache");
        REQUIRE(want.size() == 4);  // every member set
        Bench b({script({{"rules", {{{"when", {{"contains", "store"}}}, {"final", {{"cache", want}}}}}}})});
        RecordingSink s;
        b.g().generate(req("store this"), s, nullptr, nullptr);
        REQUIRE(s.finished);
        CHECK(json(s.usage.cache.final) == want);
    }

    TEST_CASE("generate: two calls, then parallel_tool_calls false") {
        const json tokens = cat({open_calls(), call("f", "k", "v1"), call("g", "k", "v2"), close_calls(), json{EOS}});
        Bench b({script({{"rules", {{{"when", {{"contains", "twice"}}}, {"tokens", tokens}}}}})});
        gen::Request r = chat_req("call twice");
        r.tools = {tool("f"), tool("g")};
        RecordingSink s;
        b.g().generate(r, s, nullptr, nullptr);
        REQUIRE(s.starts.size() == 2);
        CHECK(s.starts[0].index == 0);
        CHECK(s.starts[1].index == 1);
        CHECK(s.starts[0].name == "f");
        CHECK(s.starts[1].name == "g");
        for (const auto& st : s.starts) {
            CHECK(st.call_id.size() == 5 + 24);
            CHECK(st.call_id.starts_with("call_"));
            CHECK(
                st.call_id.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789", 5) ==
                std::string::npos);
        }
        CHECK(s.starts[0].call_id != s.starts[1].call_id);
        std::string args0, args1;
        for (const auto& c : s.calls) {
            if (c.starts_with("A0:")) {
                args0 += c.substr(3);
            } else if (c.starts_with("A1:")) {
                args1 += c.substr(3);
            }
        }
        CHECK(json::parse(args0) == json{{"k", "v1"}});
        CHECK(json::parse(args1) == json{{"k", "v2"}});
        const auto outs = s.outputs();
        CHECK(std::count(outs.begin(), outs.end(), "D0:") == 1);
        CHECK(std::count(outs.begin(), outs.end(), "D1:") == 1);
        CHECK(s.finished == gen::Finish::tool_calls);
        CHECK(b.warnings("extra_tool_call_dropped").empty());

        r.parallel_tool_calls = false;
        RecordingSink one;
        b.g().generate(r, one, nullptr, nullptr);
        REQUIRE(one.starts.size() == 1);
        CHECK(one.starts[0].index == 0);
        CHECK(one.finished == gen::Finish::tool_calls);
        CHECK(b.warnings("extra_tool_call_dropped").size() == 1);
        CHECK(b.warnings("extra_tool_call_dropped")[0]["id"] == "req-1");
    }

    TEST_CASE("generate: a call outside allowed_tools becomes text and is logged") {
        const json tokens = cat({open_calls(), call("f", "k", "v1"), close_calls(), json{EOS}});
        Bench b({script({{"rules", {{{"when", {{"contains", "outside"}}}, {"tokens", tokens}}}}})});
        gen::Request r = chat_req("call outside");
        r.tools = {tool("f"), tool("g")};
        r.tool_choice.kind = gen::ToolChoice::Kind::allowed;
        r.tool_choice.allowed = {"g"};
        RecordingSink s;
        b.g().generate(r, s, nullptr, nullptr);
        CHECK(s.starts.empty());
        CHECK(s.joined('C').find("invoke name=\"f\"") != std::string::npos);
        CHECK(s.finished == gen::Finish::stop);
        CHECK(b.warnings("tool_not_allowed").size() == 1);
        const auto prompt = b.sent("generate").at(0)["parts"].dump();
        CHECK(prompt.find(R"(\"name\": \"f\")") == std::string::npos);
    }

    TEST_CASE("generate: a custom call has no argument deltas and its raw input") {
        const json tokens = cat({open_calls(), call("patch", "input", "*** raw\nedit ***"), close_calls(), json{EOS}});
        Bench b({script({{"rules", {{{"when", {{"contains", "custom"}}}, {"tokens", tokens}}}}})});
        gen::Request r = chat_req("custom please");
        r.tools = {tool("patch", true)};
        RecordingSink s;
        b.g().generate(r, s, nullptr, nullptr);
        CHECK(s.outputs() == std::vector<std::string>{"S0:patch:custom", "D0:*** raw\nedit ***", "F:tool_calls"});
        REQUIRE(s.starts.size() == 1);
        CHECK(s.starts[0].custom);
    }

    TEST_CASE("generate: malformed DSML after a started call → an incomplete call, then its raw text") {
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
        Bench b({script(
            {{"rules",
              {{{"when", {{"contains", "broken function"}}}, {"tokens", broken("f", "k", "v1")}},
               {{"when", {{"contains", "broken custom"}}},
                {"tokens", broken("patch", "input", "*** raw\nedit ***")}}}}})});
        gen::Request r = chat_req("broken function");
        r.tools = {tool("f")};
        RecordingSink s;
        b.g().generate(r, s, nullptr, nullptr);
        const auto outs = s.outputs();
        REQUIRE(outs.size() >= 4);
        CHECK(outs.front() == "S0:f");
        std::string args;
        std::size_t i = 1;
        for (; i < outs.size() && outs[i].starts_with("A0:"); ++i) {
            args += outs[i].substr(3);
        }
        CHECK(args == "{\"k\": \"v1\"");
        REQUIRE(i + 1 < outs.size());
        CHECK(outs[i] == "I0:");
        CHECK(outs[i + 1].starts_with("C:"));
        CHECK(s.joined('C').find("invoke name=\"f\"") != std::string::npos);
        CHECK(outs.back() == "F:stop");
        for (const auto& c : outs) {
            CHECK(!c.starts_with("D"));
        }

        r = chat_req("broken custom");
        r.tools = {tool("patch", true)};
        RecordingSink custom;
        b.g().generate(r, custom, nullptr, nullptr);
        const auto couts = custom.outputs();
        REQUIRE(couts.size() >= 3);
        CHECK(couts[0] == "S0:patch:custom");
        CHECK(couts[1] == "I0:*** raw\nedit ***");
        CHECK(couts[2].starts_with("C:"));
        CHECK(couts.back() == "F:stop");
    }

    TEST_CASE("generate: length in the middle of a call") {
        const json tokens = cat({open_calls(), call("f", "k", "a long value"), close_calls(), json{EOS}});
        Bench b({script({{"rules", {{{"when", {{"contains", "cut"}}}, {"tokens", tokens}}}}})});
        gen::Request r = chat_req("cut short");
        r.tools = {tool("f")};
        r.max_tokens = 8;  // inside the parameter's value
        RecordingSink s;
        b.g().generate(r, s, nullptr, nullptr);
        REQUIRE(s.starts.size() == 1);
        CHECK(s.finished == gen::Finish::length);
        for (const auto& c : s.calls) {
            CHECK(!c.starts_with("D"));
        }
        CHECK(std::count(s.calls.begin(), s.calls.end(), "I0:") == 1);
        CHECK(s.usage.completion == 8);
    }

    TEST_CASE("generate: response_format json_object") {
        const json rules = script(
            {{"rules",
              {{{"when", {{"contains", "fenced"}}}, {"tokens", {"``", "`json\n{\"a\"", ": 1}\n`", "``", EOS}}},
               {{"when", {{"contains", "prose"}}}, {"tokens", {"not ", "json", EOS}}}}}});
        Bench b({rules});
        gen::Request r = chat_req("fenced");
        r.response_format.kind = gen::ResponseFormat::Kind::json_object;
        RecordingSink s;
        b.g().generate(r, s, nullptr, nullptr);
        CHECK(s.joined('C') == "{\"a\": 1}\n");
        CHECK(s.finished == gen::Finish::stop);
        CHECK(b.warnings("response_format_invalid").empty());

        r = chat_req("prose");
        r.response_format.kind = gen::ResponseFormat::Kind::json_object;
        RecordingSink bad;
        b.g().generate(r, bad, nullptr, nullptr);
        CHECK(bad.joined('C') == "not json");
        CHECK(bad.finished == gen::Finish::stop);
        const auto w = b.warnings("response_format_invalid");
        REQUIRE(w.size() == 1);
        // log.traffic off (the default): the warning names the request, the output text is in no log line.
        CHECK(w[0]["id"] == r.log_id);
        CHECK(w[0].contains("message"));
        CHECK_FALSE(w[0].contains("output"));
        CHECK(b.text().find("not json") == std::string::npos);

        // log.traffic http: text may be logged, and the warning carries the stripped output.
        Bench t({rules}, fast(), true, {"log.traffic=http"});
        RecordingSink bad2;
        t.g().generate(r, bad2, nullptr, nullptr);
        const auto w2 = t.warnings("response_format_invalid");
        REQUIRE(w2.size() == 1);
        CHECK(w2[0]["output"] == "not json");
    }

    TEST_CASE("generate: engine finals with an error, before any output and after content") {
        struct Row {
            const char* code;
            int status;
            const char* api_code;
            const char* shown = nullptr;  // the code's name in the message, when not `code`
        };
        for (const Row& row : {
                 Row{"bad_request", 500, "internal_error"},
                 Row{"gpu_melted", 500, "internal_error", "unknown"},  // a code the protocol does not know
                 Row{"backend_error", 503, "engine_restarting"},
                 Row{"step_timeout", 503, "engine_restarting"},
                 Row{"startup_failed", 503, "engine_restarting"},
             }) {
            for (const bool after : {false, true}) {
                const std::string code = row.code;
                CAPTURE(code);
                CAPTURE(after);
                const json final{{"finish_reason", "error"}, {"error", {{"code", row.code}, {"message", "scripted"}}}};
                Bench b({script(
                    {{"rules",
                      {{{"tokens", after ? json::array({"Hello", " there"}) : json::array()}, {"final", final}}}}})});
                RecordingSink s;
                const gen::Outcome o = b.g().generate(chat_req("x"), s, nullptr, nullptr);
                CHECK(s.ends() == 1);
                REQUIRE(s.err);
                CHECK(s.err->status == row.status);
                CHECK(s.err->code == row.api_code);
                CHECK(
                    s.err->message.find(std::string(row.shown ? row.shown : row.code) + ": scripted") !=
                    std::string::npos);
                CHECK(s.err->retry_after_s == (row.status == 503 ? std::optional<int>(10) : std::nullopt));
                CHECK(s.joined('C') == (after ? "Hello there" : ""));
                CHECK(o.error_code == row.api_code);
                CHECK(!o.finish);
                CHECK(b.warnings(row.api_code).size() == 1);  // 5xx: logged once at warning
            }
        }
    }

    TEST_CASE("generate: process end without final and an unrequested cancel, before and after content") {
        const json tokens = json::array({"Hello", " there", " more", EOS});
        SUBCASE("process end") {
            for (const bool after : {false, true}) {
                CAPTURE(after);
                Bench b({script(
                    {{"rules",
                      {{{"tokens", tokens},
                        {"actions", {{{"at", after ? 2 : 0}, {"exit", {{"code", 4}, {"finals", false}}}}}}}}}})});
                RecordingSink s;
                b.g().generate(chat_req("x"), s, nullptr, nullptr);
                CHECK(s.ends() == 1);
                REQUIRE(s.err);
                const auto& err = *s.err;  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
                check_body(
                    err,
                    503,
                    "server_error",
                    "engine_restarting",
                    std::nullopt,
                    "The engine is restarting; retry later.",
                    10);
                CHECK(s.joined('C') == (after ? "Hello there" : ""));
            }
        }
        SUBCASE("unrequested cancel") {
            for (const bool after : {false, true}) {
                CAPTURE(after);
                Bench b({script(
                    {{"rules",
                      {{{"tokens", after ? json::array({"Hello", " there"}) : json::array()},
                        {"final", {{"finish_reason", "cancel"}}}}}}})});
                RecordingSink s;
                b.g().generate(chat_req("x"), s, nullptr, nullptr);
                CHECK(s.ends() == 1);
                REQUIRE(s.err);
                const auto& err = *s.err;  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
                CHECK(err.code == "engine_restarting");
                CHECK(err.status == 503);
                CHECK(s.joined('C') == (after ? "Hello there" : ""));
            }
        }
    }

    TEST_CASE("generate: context_length_exceeded from count, from generate, and the line pre-check") {
        Bench b(
            {"context_length=4096",
             "input.max_line_bytes=4096",
             script(
                 {{"rules",
                   {{{"type", "count"}, {"when", {{"contains", "bigcount"}}}, {"prompt_tokens", 9000}},
                    {{"when", {{"contains", "biggen"}}}, {"prompt_tokens", 5000}}}}})});
        const std::string head =
            "This model's maximum context length is 4096 tokens. However, your messages resulted in ";
        {
            RecordingSink s;
            b.g().generate(chat_req("bigcount"), s, nullptr, nullptr);
            REQUIRE(s.err);
            const auto& err = *s.err;  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
            check_body(
                err,
                400,
                "invalid_request_error",
                "context_length_exceeded",
                "messages",
                head + "9000 tokens. Please reduce the length of the messages.",
                std::nullopt);
            CHECK(s.ends() == 1);
        }
        {
            RecordingSink s;
            b.g().generate(chat_req("biggen"), s, nullptr, nullptr);
            REQUIRE(s.err);
            const auto& err = *s.err;  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
            check_body(
                err,
                400,
                "invalid_request_error",
                "context_length_exceeded",
                "messages",
                head + "5000 tokens. Please reduce the length of the messages.",
                std::nullopt);
            CHECK(b.sent("generate").size() == 1);
        }
        {
            RecordingSink s;
            b.g().generate(chat_req(std::string(5000, 'y')), s, nullptr, nullptr);
            REQUIRE(s.err);
            const auto& err = *s.err;  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
            CHECK(err.status == 400);
            CHECK(err.code == "context_length_exceeded");
            CHECK(err.param == "messages");
            CHECK(err.message.starts_with(head + "a prompt line of "));
            CHECK(err.message.ends_with(
                " bytes, over the engine's limit of 4096 bytes. Please reduce the length of the messages."));
            CHECK(!s.err_headers_sent);
        }
        CHECK(b.logs("request_error").size() == 3);  // 4xx: info, once each
    }

    TEST_CASE("generate: a grammar over the line limit is dropped; a prompt too long without it still fails") {
        // The limit from the lines themselves: between this Request's generate line without and with its grammar.
        const auto tools_req = [](const std::string& text) {
            gen::Request r = chat_req(text);
            r.tools = {tool("f"), tool("g")};
            return r;
        };
        const auto bytes = [](p::Generate g, bool grammar) {
            g.id = "0123456789-1";  // longer than any id of the Bench's Supervisor
            if (!grammar) {
                g.grammar.reset();
            }
            return static_cast<std::int64_t>(p::serialize(p::Request{g}).size());
        };
        const Unit u;
        const p::Generate fits = u.ok(tools_req("calls")).generate;
        REQUIRE(fits.grammar);
        const std::int64_t limit = bytes(fits, false) + 64;
        REQUIRE(bytes(fits, true) > limit + 64);
        const p::Generate over = u.ok(tools_req("calls " + std::string(200, 'y'))).generate;

        Bench b({"input.max_line_bytes=" + std::to_string(limit)});
        {
            RecordingSink s;
            b.g().generate(tools_req("calls"), s, nullptr, nullptr);
            CHECK(!s.err);
            CHECK(s.finished);
            const auto gens = b.sent("generate");
            REQUIRE(gens.size() == 1);
            CHECK(!gens[0].contains("grammar"));
            const auto w = b.warnings("grammar_fallback");
            REQUIRE(w.size() == 1);
            CHECK(w[0]["reason"] == "line_too_long");
            CHECK(w[0]["max_line_bytes"] == limit);
            CHECK(w[0]["line_bytes"].get<std::int64_t>() > limit);
            CHECK(!w[0].contains("id"));
        }
        {
            RecordingSink s;
            b.g().generate(tools_req("calls " + std::string(200, 'y')), s, nullptr, nullptr);
            REQUIRE(s.err);
            const auto& err = *s.err;  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
            CHECK(err.code == "context_length_exceeded");
            // The bytes of the line without its grammar.
            const std::string marker = "a prompt line of ";
            const auto at = err.message.find(marker);
            REQUIRE(at != std::string::npos);
            const std::int64_t shown = std::stoll(err.message.substr(at + marker.size()));
            CHECK(shown > limit);
            CHECK(shown <= bytes(over, false));
            CHECK(b.sent("generate").size() == 1);
            CHECK(b.warnings("grammar_fallback").size() == 1);
        }
    }

    TEST_CASE("generate: an unsupported_grammar refusal is re-sent without grammar") {
        Bench b({script(
            {{"rules",
              {{{"when", {{"contains", "fb"}}}, {"refuse_grammar", {{"message", "m"}}}},
               {{"when", {{"contains", "fb"}, {"grammar", false}}}, {"tokens", {"Hello", " there", EOS}}}}}})});
        gen::Request r = chat_req("fb");
        r.tools = {tool("f")};  // a grammar: the calls constraint
        srv::AccessRecord access;
        RecordingSink s;
        const gen::Outcome o = b.g().generate(r, s, nullptr, &access);
        CHECK(s.outputs() == std::vector<std::string>{"C:Hello", "C: there", "F:stop"});
        CHECK(o.finish == gen::Finish::stop);
        const auto gens = b.sent("generate");
        REQUIRE(gens.size() == 2);
        CHECK(gens[0].contains("grammar"));
        CHECK(!gens[1].contains("grammar"));
        CHECK(gens[0]["parts"] == gens[1]["parts"]);
        CHECK(b.sent("count").size() == 1);
        const auto w = b.warnings("grammar_fallback");
        REQUIRE(w.size() == 1);
        CHECK(w[0]["reason"] == "unsupported_grammar");
        CHECK(w[0]["id"] == gens[0]["id"]);
        CHECK(w[0]["new_id"] == gens[1]["id"]);
        CHECK(access.queue_ms.has_value());
        CHECK(access.id == gens[1]["id"].get<std::string>());
        CHECK(access.finish_reason == "stop");
    }

    TEST_CASE("generate: queue full and queue.timeout_s") {
        {
            Bench b({}, fast(0));
            RecordingSink s;
            b.g().generate(chat_req("x"), s, nullptr, nullptr);
            REQUIRE(s.err);
            const auto& err = *s.err;  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
            check_body(
                err,
                429,
                "requests",
                "rate_limit_exceeded",
                std::nullopt,
                "The server's queue is full (queue.max 0); retry later.",
                10);
            CHECK(!s.err_headers_sent);
        }
        {
            srv::SchedulerOptions o = fast();
            o.queue_timeout = 100ms;
            Bench b({script({{"startup", {{"ready_ms", 2000}}}})}, o, false);
            RecordingSink s;
            b.g().generate(chat_req("x"), s, nullptr, nullptr);
            REQUIRE(s.err);
            const auto& err = *s.err;  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
            check_body(
                err,
                503,
                "server_error",
                "server_is_overloaded",
                std::nullopt,
                "Waited longer than queue.timeout_s (0.1 s) in the server's queue; retry later.",
                10);
            CHECK(s.ends() == 1);
        }
    }

    TEST_CASE("generate: a request error ends before SCHEDULER") {
        Bench b({});
        gen::Request r = chat_req("x");
        r.model = "nope";
        RecordingSink s;
        const auto o = b.g().generate(r, s, nullptr, nullptr);
        CHECK(s.calls == std::vector<std::string>{"E:model_not_found"});
        CHECK(o.error_code == "model_not_found");
        CHECK(b.sent("count").empty());
    }

    TEST_CASE("generate: a sink returning false makes one cancel and no later sink call") {
        Bench b({script({{"rules", {{{"token_ms", 30}, {"tokens", {"a", "b", "c", "d", "e", "f", EOS}}}}}})});
        RecordingSink s;
        s.fail_at = 2;
        const gen::Outcome o = b.g().generate(chat_req("x"), s, nullptr, nullptr);
        CHECK(o.client_gone);
        CHECK(s.outputs() == std::vector<std::string>{"C:a", "C:b"});
        std::this_thread::sleep_for(200ms);  // a late token or final must not reach the sink
        CHECK(s.outputs().size() == 2);
        CHECK(b.sent("cancel").size() == 1);
    }

    TEST_CASE("count: a passing and a too-long prompt") {
        Bench b(
            {"context_length=4096",
             script(
                 {{"rules", {{{"type", "count"}, {"when", {{"contains", "bigcount"}}}, {"prompt_tokens", 9000}}}}})});
        const auto ok = b.g().count(chat_req("short"), nullptr);
        REQUIRE(std::holds_alternative<srv::Counted>(ok));
        CHECK(std::get<srv::Counted>(ok).prompt_tokens > 0);
        const auto big = b.g().count(chat_req("bigcount"), nullptr);
        REQUIRE(std::holds_alternative<srv::Counted>(big));
        CHECK(std::get<srv::Counted>(big).prompt_tokens == 9000);
        gen::Request r = chat_req("x");
        r.messages.clear();
        const auto bad = b.g().count(r, nullptr);
        REQUIRE(std::holds_alternative<gen::ApiError>(bad));
        CHECK(std::get<gen::ApiError>(bad).code == "invalid_value");
    }
}
