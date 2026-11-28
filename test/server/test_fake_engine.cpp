// SPDX-License-Identifier: Apache-2.0

// build/test/server/ttiom-fake-engine through a subprocess, one case per feature of 003-SERVER/FAKE-ENGINE's spec.
// Every line it writes, but the scripted emit, raw and before_config ones, passes the strict parse_event.
// Expected values come from the spec's tables and docs/ENGINE-JSONL.md. Timing: lower bounds strictly, upper bounds
// with >= 3x slack times TTIOM_TEST_TIMEOUT_FACTOR.

#include <doctest/doctest.h>
#include <pthread.h>
#include <sched.h>
#include <sys/wait.h>

#include <algorithm>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <nlohmann/json.hpp>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <variant>
#include <vector>

#include "subprocess.hpp"
#include "temp_dir.hpp"
#include "test_client.hpp"
#include "ttiom/protocol/event.hpp"

using namespace std::chrono_literals;
using nlohmann::json;
using ttiom::test::Subprocess;
using ttiom::test::TempDir;
using ttiom::test::server::slack;
using Clock = Subprocess::Clock;
using Stream = Subprocess::Stream;
namespace p = ttiom::protocol;

namespace {

double seconds(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }

std::string read_file(const std::string& path) {
    std::ifstream in(path);
    std::stringstream s;
    s << in.rdbuf();
    return s.str();
}

bool is_type(const std::string& text, const std::string& type, const std::string& id = "") {
    const json j = json::parse(text, nullptr, false);
    return j.is_object() && j.value("type", "") == type && (id.empty() || j.value("id", "") == id);
}

// The lines of a finished run, parsed; every line not in `scripted` passed the strict parse_event.
struct Run {
    Subprocess::Finished f;
    std::vector<json> out, err;  // null for a line that is not JSON

    std::vector<json> of(Stream s, const std::string& type, const std::string& id = "") const {
        std::vector<json> r;
        for (const json& j : s == Stream::out ? out : err) {
            if (j.is_object() && j.value("type", "") == type && (id.empty() || j.value("id", "") == id)) {
                r.push_back(j);
            }
        }
        return r;
    }
    json final_of(const std::string& id) const {
        const auto f = of(Stream::out, "final", id);
        REQUIRE_MESSAGE(f.size() == 1, "finals of " << id << ": " << f.size());
        return f[0];
    }
    std::string text_of(const std::string& id) const {
        std::string t;
        for (const json& j : of(Stream::out, "token", id)) {
            t += j["text"].get<std::string>();
        }
        return t;
    }
};

// `exempt` names the lines that need not pass the strict parse (the set form: by exact text).
Run strict(Subprocess::Finished f, const std::function<bool(const std::string&)>& exempt) {
    Run r;
    for (const auto stream : {Stream::out, Stream::err}) {
        for (const auto& line : stream == Stream::out ? f.out : f.err) {
            const json j = json::parse(line.text, nullptr, false);
            (stream == Stream::out ? r.out : r.err).push_back(j.is_discarded() ? json() : j);
            if (exempt(line.text)) {
                continue;
            }
            const auto parsed =
                p::parse_event(line.text, p::Mode::strict, stream == Stream::out ? p::Stream::out : p::Stream::err);
            const auto* bad = std::get_if<p::BadLine>(&parsed);
            CHECK_MESSAGE(bad == nullptr, "not strict: " << line.text << " (" << (bad ? bad->message : "") << ")");
        }
    }
    r.f = std::move(f);
    return r;
}
Run strict(Subprocess::Finished f, const std::set<std::string>& scripted = {}) {
    return strict(std::move(f), [&](const std::string& t) { return scripted.contains(t); });
}

std::vector<std::string> args_of(const std::vector<std::string>& sets, std::vector<std::string> extra = {}) {
    std::vector<std::string> a{TTIOM_FAKE_ENGINE_BIN, "--fake-backend"};
    for (const auto& s : sets) {
        a.insert(a.end(), {"--set", s});
    }
    a.insert(a.end(), extra.begin(), extra.end());
    return a;
}

std::string set_script(const json& script) { return "fake.script=" + script.dump(); }

class Fake {
public:
    explicit Fake(const std::vector<std::string>& sets, std::vector<std::string> extra = {}) :
        p_(args_of(sets, std::move(extra))), deadline_(Clock::now() + Subprocess::default_timeout()) {}
    Subprocess& process() { return p_; }
    void send(const json& line) { p_.write(line.dump() + "\n"); }
    void send_raw(const std::string& text) { p_.write(text); }
    void close() { p_.close_stdin(); }
    // The first line of the type (and id) on the stream; REQUIREd within the deadline.
    Clock::time_point wait(Stream s, const std::string& type, const std::string& id = "") {
        const auto line = p_.wait_line(s, [&](const std::string& t) { return is_type(t, type, id); }, deadline_);
        REQUIRE_MESSAGE(line.has_value(), "no " << type << " " << id);
        return line->at;  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
    }
    Run finish(const std::set<std::string>& scripted = {}, std::optional<Clock::time_point> deadline = {}) {
        return strict(p_.finish(deadline.value_or(deadline_)), scripted);
    }
    Run finish(const std::function<bool(const std::string&)>& exempt) { return strict(p_.finish(deadline_), exempt); }

private:
    Subprocess p_;
    Clock::time_point deadline_;
};

json generate(const std::string& id, const std::string& text, const json& extra = json::object()) {
    json g{{"type", "generate"}, {"id", id}, {"text", text}};
    g.update(extra);
    return g;
}
json count(const std::string& id, const json& prompt) {
    json c{{"type", "count"}, {"id", id}};
    c.update(prompt);
    return c;
}
json cancel(const std::string& id) { return {{"type", "cancel"}, {"id", id}}; }

// Runs the requests after ready, closes stdin and waits for the exit.
Run serve(const std::vector<std::string>& sets, const std::vector<json>& lines, std::vector<std::string> extra = {}) {
    Fake f(sets, std::move(extra));
    f.wait(Stream::err, "ready");
    for (const json& l : lines) {
        f.send(l);
    }
    f.close();
    return f.finish();
}

// The index of the first line of the type (and id) on the stream; -1 when none.
long index_of(const std::vector<json>& lines, const std::string& type, const std::string& id = "") {
    for (std::size_t i = 0; i < lines.size(); ++i) {
        if (lines[i].is_object() && lines[i].value("type", "") == type &&
            (id.empty() || lines[i].value("id", "") == id)) {
            return static_cast<long>(i);
        }
    }
    return -1;
}

// Pins the calling thread to the last CPU of its affinity while alive, so a process spawned meanwhile inherits it.
class PinnedToOneCpu {
public:
    PinnedToOneCpu() {
        REQUIRE(pthread_getaffinity_np(pthread_self(), sizeof saved_, &saved_) == 0);
        int last = -1;
        for (int c = 0; c < CPU_SETSIZE; ++c) {
            if (CPU_ISSET(c, &saved_)) {
                last = c;
            }
        }
        REQUIRE(last >= 0);
        cpu_set_t one;
        CPU_ZERO(&one);
        CPU_SET(last, &one);
        REQUIRE(pthread_setaffinity_np(pthread_self(), sizeof one, &one) == 0);
    }
    ~PinnedToOneCpu() { pthread_setaffinity_np(pthread_self(), sizeof saved_, &saved_); }
    PinnedToOneCpu(const PinnedToOneCpu&) = delete;
    PinnedToOneCpu& operator=(const PinnedToOneCpu&) = delete;

private:
    cpu_set_t saved_{};
};

void check_failure_finals(const Run& r, int code, const std::string& error) {
    CHECK(r.f.exit_code == code);
    const auto finals = r.of(Stream::out, "final");
    REQUIRE(finals.size() == 2);
    CHECK(finals[0]["id"] == "a");  // running first
    CHECK(finals[1]["id"] == "b");
    for (const json& f : finals) {
        CHECK(f["finish_reason"] == "error");
        CHECK(f["error"]["code"] == error);
    }
    CHECK(finals[0]["completion_tokens"] == r.of(Stream::out, "token", "a").size());
    CHECK(finals[1]["completion_tokens"] == 0);
    REQUIRE(!r.err.empty());
    CHECK(r.err.back()["type"] == "fatal");
    CHECK(r.err.back()["code"] == error);
}

}  // namespace

TEST_SUITE("fake_engine") {
    TEST_CASE("default startup: config, then ready with the --set values, then one cache_loaded") {
        Fake f({"sessions=3", "context_length=4096", "some.other_key=x"});
        f.close();
        const Run r = f.finish();
        CHECK(r.f.exit_code == 0);
        REQUIRE(r.err.size() == 3);
        CHECK(r.err[0]["type"] == "config");
        CHECK(r.err[0]["protocol"] == p::version);
        CHECK(r.err[0]["config"]["sessions"] == 3);
        CHECK(r.err[0]["source"]["sessions"] == "set");
        CHECK(r.err[0]["config"]["some.other_key"] == "x");
        CHECK(r.err[0]["source"]["step_timeout_ms"] == "default");
        CHECK(r.err[1]["type"] == "ready");
        CHECK(r.err[1]["protocol"] == p::version);
        CHECK(r.err[1]["sessions"] == 3);
        CHECK(r.err[1]["context_length"] == 4096);
        CHECK(r.err[1]["vocab"] == 259);
        CHECK(r.err[2]["type"] == "cache_loaded");
        CHECK(r.out.empty());
    }

    TEST_CASE("a command-line syntax error is fatal bad_config, exit 2, before any config") {
        for (const auto& extra : std::vector<std::vector<std::string>>{{"--set", "novalue"}, {"--bogus"}, {"--set"}}) {
            Fake f({}, extra);
            const Run r = f.finish();
            CHECK(r.f.exit_code == 2);
            REQUIRE(r.err.size() == 1);
            CHECK(r.err[0]["type"] == "fatal");
            CHECK(r.err[0]["code"] == "bad_config");
        }
    }

    TEST_CASE("default generate of hello: progress 0 first, 16 plain tokens and the EOS, final stop 5 + 17") {
        const Run r = serve({}, {generate("r1", "hello")});
        CHECK(r.f.exit_code == 0);
        const auto progress = r.of(Stream::out, "progress", "r1");
        REQUIRE(!progress.empty());
        CHECK(progress.front()["prefilled"] == 0);
        CHECK(progress.back()["prefilled"] == 5);
        CHECK(index_of(r.out, "progress", "r1") < index_of(r.out, "token", "r1"));
        const auto tokens = r.of(Stream::out, "token", "r1");
        REQUIRE(tokens.size() == 17);
        for (std::size_t i = 0; i < 16; ++i) {
            CHECK(!tokens[i].contains("special"));
            CHECK(tokens[i]["token"].get<int>() >= 3);
        }
        CHECK(tokens[16]["special"] == true);
        CHECK(tokens[16]["token"] == 1);
        CHECK(tokens[16]["text"] == "<｜end▁of▁sentence｜>");
        const json fin = r.final_of("r1");
        CHECK(fin["finish_reason"] == "stop");
        CHECK(fin["prompt_tokens"] == 5);
        CHECK(fin["completion_tokens"] == 17);
        CHECK(r.of(Stream::err, "diag", "r1").size() == 1);
    }

    TEST_CASE("count: text, parts, the context limit, an unknown special") {
        const Run r = serve(
            {"context_length=8"},
            {count("c1", {{"text", "hello"}}),
             count("c2", {{"parts", json::array({"a", {{"special", "<｜User｜>"}}})}}),
             count("c3", {{"text", "hello world"}}),
             count("c4", {{"parts", json::array({"a", {{"special", "<nope>"}}})}})});
        CHECK(r.final_of("c1")["finish_reason"] == "done");
        CHECK(r.final_of("c1")["prompt_tokens"] == 5);
        CHECK(r.final_of("c2")["prompt_tokens"] == 2);
        CHECK(r.final_of("c3")["error"]["code"] == "context_length_exceeded");
        CHECK(r.final_of("c3")["prompt_tokens"] == 11);
        CHECK(r.final_of("c4")["error"]["code"] == "bad_request");
        CHECK(r.of(Stream::err, "error", "c4").size() == 1);
        CHECK(r.of(Stream::err, "error", "c3").empty());
        CHECK(r.of(Stream::err, "diag").empty());
    }

    TEST_CASE("count before ready is bad_request with prompt_tokens 0") {
        Fake f({set_script({{"startup", {{"ready_ms", 500}}}})});
        f.wait(Stream::err, "config");
        f.send(count("c1", {{"text", "hello"}}));
        f.wait(Stream::out, "final", "c1");
        f.close();
        const Run r = f.finish();
        CHECK(r.final_of("c1")["error"]["code"] == "bad_request");
        CHECK(r.final_of("c1")["prompt_tokens"] == 0);
        CHECK(index_of(r.err, "error", "c1") < index_of(r.err, "ready"));
    }

    TEST_CASE("rejections: an unknown field, bad JSON, a duplicate live id, a line over input.max_line_bytes") {
        Fake f({"fake.step_ms=20", "input.max_line_bytes=4096"});
        f.wait(Stream::err, "ready");
        f.send(generate("r1", "hi", {{"max_tokens", 1000}, {"ignore_eos", true}}));  // live until its cancel
        f.wait(Stream::out, "progress", "r1");
        f.send(generate("x1", "hi", {{"bogus", 1}}));
        f.send({{"type", "score"}, {"id", "s1"}, {"tokens", {3, 4}}});
        f.send_raw("{not json\n");
        f.send(generate("r1", "again"));
        f.send_raw(std::string(4097, 'a') + "\n");
        f.send(cancel("r1"));
        f.close();
        const Run r = f.finish();
        const auto errors = r.of(Stream::err, "error");
        REQUIRE(errors.size() == 5);
        CHECK(errors[0]["code"] == "bad_request");
        CHECK(errors[0]["id"] == "x1");
        CHECK(errors[1]["id"] == "s1");  // score is not modelled
        CHECK(errors[2]["code"] == "bad_json");
        CHECK(!errors[2].contains("id"));
        CHECK(errors[3]["code"] == "bad_request");
        CHECK(errors[3]["id"] == "r1");
        CHECK(errors[3]["message"] == "id: a queued or running request has it");
        CHECK(errors[4]["code"] == "line_too_long");
        CHECK(!errors[4].contains("id"));
        CHECK(r.final_of("s1")["error"]["code"] == "bad_request");
        CHECK(r.final_of("x1")["error"]["code"] == "bad_request");
        CHECK(r.final_of("r1")["finish_reason"] == "cancel");  // one final only: the duplicate got none
        CHECK(r.of(Stream::out, "final").size() == 3);
    }

    TEST_CASE("cancel of a queued, a running and an unknown id, and a repeated cancel") {
        Fake f({"fake.step_ms=20"});
        f.wait(Stream::err, "ready");
        f.send(generate("a", "hi", {{"max_tokens", 1000}, {"ignore_eos", true}}));
        f.send(generate("b", "hi"));
        f.wait(Stream::out, "token", "a");
        f.send(cancel("b"));
        f.wait(Stream::out, "final", "b");
        f.send_raw(cancel("a").dump() + "\n" + cancel("a").dump() + "\n");
        f.send(cancel("zz"));
        f.wait(Stream::err, "warning");
        f.close();
        const Run r = f.finish();
        CHECK(r.final_of("b")["finish_reason"] == "cancel");
        CHECK(r.final_of("b")["completion_tokens"] == 0);
        CHECK(r.final_of("a")["finish_reason"] == "cancel");
        CHECK(r.final_of("a")["completion_tokens"] == r.of(Stream::out, "token", "a").size());
        CHECK(r.final_of("a")["completion_tokens"].get<int>() < 1000);
        CHECK(index_of(r.out, "final", "b") < index_of(r.out, "final", "a"));
        CHECK(r.of(Stream::err, "diag", "b").empty());
        CHECK(r.of(Stream::err, "diag", "a").size() == 1);
        const auto warnings = r.of(Stream::err, "warning");
        REQUIRE(warnings.size() == 1);  // the repeated cancel is silent
        CHECK(warnings[0]["code"] == "unknown_cancel");
        CHECK(warnings[0]["message"] == "cancel of zz: no queued or running request has it");
    }

    TEST_CASE("fake.throw_at_step: exit 4, finals of the running then the queued, the fatal last") {
        // b is queued within the ~3 steps of 30 ms before the throw: one write, read after a is handed over.
        Fake f({"fake.throw_at_step=3", "fake.warn_at_step=1", "fake.step_ms=30"});
        f.wait(Stream::err, "ready");
        f.send_raw(generate("a", "hi").dump() + "\n" + generate("b", "hi").dump() + "\n");
        const Run r = f.finish();
        check_failure_finals(r, 4, "backend_error");
        const auto warnings = r.of(Stream::err, "warning");
        REQUIRE(warnings.size() == 1);
        CHECK(warnings[0]["code"] == "promotion_failed");
        CHECK(warnings[0]["message"] == "fake.warn_at_step 1");
        CHECK(r.of(Stream::out, "token", "a").size() == 3);  // step 0: the chunk (token 1 with it), token j: step j - 1
    }

    TEST_CASE("the lines of one write are handed over together: throw_at_step 2, step_ms 0, finals of a and b") {
        // At step_ms 0 the step loop runs steps 0-2 and the throw without releasing the lock; were b handed over
        // under a lock of its own, the loop could take the lock between a and b and write a's final only. Pinned to
        // one CPU that happened in ~40 % of runs, so 20 runs miss it with p < 1e-4.
        for (int i = 0; i < 20; ++i) {
            CAPTURE(i);
            std::optional<Fake> f;
            {
                const PinnedToOneCpu pin;
                f.emplace(std::vector<std::string>{"fake.throw_at_step=2"});
            }
            f->wait(Stream::err, "ready");
            json a = generate("a", "hi");
            json b = generate("b", "hi");
            for (json* g : {&a, &b}) {
                g->update({{"ignore_eos", true}, {"max_tokens", 1000}});  // as the conformance driver's endless()
            }
            f->send_raw(a.dump() + "\n" + b.dump() + "\n");
            check_failure_finals(f->finish(), 4, "backend_error");
        }
    }

    TEST_CASE("fake.hang_at_step with step_timeout_ms 300: exit 5 after the timeout") {
        Fake f({"fake.hang_at_step=2", "step_timeout_ms=300"});
        const auto t0 = f.wait(Stream::err, "ready");
        f.send_raw(generate("a", "hi").dump() + "\n" + generate("b", "hi").dump() + "\n");
        const Run r = f.finish();
        check_failure_finals(r, 5, "step_timeout");
        CHECK(r.of(Stream::out, "token", "a").size() == 2);
        CHECK(seconds(t0, r.f.exited) >= 0.3);
        CHECK(r.f.exited - t0 < 300ms + slack(3s));
    }

    TEST_CASE("exit 5 with stdout unread: 400 queued requests, the process ends within step_timeout_ms + 6 s") {
        Fake f({"fake.hang_at_step=0", "step_timeout_ms=300"});
        std::string lines;
        for (int i = 0; i < 400; ++i) {
            lines += generate("r" + std::to_string(i), "hi").dump() + "\n";
        }
        const auto t0 = Clock::now();
        f.send_raw(lines);
        const auto deadline = t0 + 300ms + slack(6s);
        siginfo_t info{};
        for (;;) {
            info.si_pid = 0;
            const int rc = ::waitid(P_PID, f.process().pid(), &info, WEXITED | WNOHANG | WNOWAIT);
            REQUIRE(rc == 0);
            if (info.si_pid != 0 || Clock::now() >= deadline) {
                break;
            }
            std::this_thread::sleep_for(20ms);
        }
        CHECK_MESSAGE(info.si_pid != 0, "still running " << seconds(t0, Clock::now()) << " s after the requests");
        const Run r = f.finish();
        CHECK(r.f.exit_code == 5);
        CHECK(!r.f.killed);
    }

    TEST_CASE("EOF drains the queue, then exit 0") {
        const Run r = serve({"fake.step_ms=1"}, {generate("a", "hi"), generate("b", "hi")});
        CHECK(r.f.exit_code == 0);
        CHECK(r.final_of("a")["finish_reason"] == "stop");
        CHECK(r.final_of("b")["finish_reason"] == "stop");
    }

    TEST_CASE("SIGTERM or SIGINT with one running and one queued request: two cancel finals, then exit 0 within 2 s") {
        for (const int sig : {SIGTERM, SIGINT}) {
            CAPTURE(sig);
            Fake f({"fake.step_ms=20"});
            f.wait(Stream::err, "ready");
            f.send(generate("a", "hi", {{"max_tokens", 1000}, {"ignore_eos", true}}));
            f.send(generate("b", "hi"));
            f.send(count("c", {{"text", "x"}}));
            f.wait(Stream::out, "token", "a");
            f.wait(Stream::out, "final", "c");  // the reader answers c after queueing b
            const auto t0 = Clock::now();
            f.process().signal(sig);
            const Run r = f.finish();
            CHECK(r.f.exit_code == 0);
            CHECK(r.f.exited - t0 < slack(2s));
            CHECK(r.final_of("a")["finish_reason"] == "cancel");
            CHECK(r.final_of("b")["finish_reason"] == "cancel");
            CHECK(index_of(r.out, "final", "b") < index_of(r.out, "final", "a"));
        }
    }

    TEST_CASE("a stop string completed over two tokens: held text, the text before the match, stop_text") {
        // The reply starts "The quick": "h" may begin "he" and is held; "e" completes it.
        const Run r = serve({}, {generate("r1", "hi", {{"stop", json::array({"xyz", "he"})}})});
        const auto tokens = r.of(Stream::out, "token", "r1");
        REQUIRE(tokens.size() == 3);
        CHECK(tokens[0]["text"] == "T");
        CHECK(tokens[1]["text"] == "");
        CHECK(tokens[2]["text"] == "");
        CHECK(r.text_of("r1") == "T");
        CHECK(r.final_of("r1")["finish_reason"] == "stop");
        CHECK(r.final_of("r1")["stop_text"] == "he");
        CHECK(r.final_of("r1")["completion_tokens"] == 3);
    }

    TEST_CASE("startup: before_config, protocol 1, ready overrides") {
        const json script = {
            {"startup",
             {{"before_config", json::array({"device-run: lock", {{"stream", "stdout"}, {"text", "raw out"}}})},
              {"protocol", 1},
              {"ready", {{"sessions", 3}}}}}};
        Fake f({set_script(script)});
        f.close();
        const Run r = f.finish({"device-run: lock", "raw out"});
        REQUIRE(r.err.size() == 4);
        CHECK(r.f.err[0].text == "device-run: lock");
        CHECK(r.f.out[0].text == "raw out");
        CHECK(r.err[1]["type"] == "config");
        CHECK(r.err[1]["protocol"] == 1);
        CHECK(r.err[2]["protocol"] == 1);
        CHECK(r.err[2]["sessions"] == 3);
    }

    TEST_CASE("startup: ready_ms null never sends ready; SIGTERM still ends it") {
        Fake f({set_script({{"startup", {{"ready_ms", nullptr}}}})});
        f.wait(Stream::err, "config");
        f.send(generate("a", "hi"));
        f.send(count("c", {{"text", "x"}}));
        f.wait(Stream::out, "final", "c");  // bad_request before ready, answered after queueing a
        f.process().signal(SIGTERM);
        const Run r = f.finish();
        CHECK(r.f.exit_code == 0);
        CHECK(r.of(Stream::err, "ready").empty());
        CHECK(r.final_of("a")["finish_reason"] == "cancel");
    }

    TEST_CASE("startup: ignore_sigterm and ignore_eof keep it up; raw repeat writes one 1.1 MiB line") {
        const std::int64_t repeat = std::int64_t{110} * 1024;  // "0123456789" x repeat: 1.1 MiB
        const json rule = {
            {"actions", json::array({{{"at", 1}, {"raw", {{"text", "0123456789"}, {"repeat", repeat}}}}})}};
        const json script = {
            {"startup", {{"ignore_sigterm", true}, {"ignore_eof", true}}}, {"rules", json::array({rule})}};
        Fake f({set_script(script)});
        f.wait(Stream::err, "ready");
        f.send(generate("a", "hi"));
        f.wait(Stream::out, "final", "a");
        f.close();
        f.process().signal(SIGTERM);
        f.process().signal(SIGINT);
        std::string long_line;
        for (std::int64_t i = 0; i < repeat; ++i) {
            long_line += "0123456789";
        }
        const Run r = f.finish({long_line}, Clock::now() + 400ms);  // the SIGKILL at the deadline ends it
        CHECK(r.f.killed);
        CHECK(r.f.exit_code == -SIGKILL);
        CHECK(std::count_if(r.f.out.begin(), r.f.out.end(), [&](const auto& l) { return l.text == long_line; }) == 1);
    }

    TEST_CASE("startup: exit 2 and exit 3 (the queued requests failed first)") {
        {
            Fake f({set_script({{"startup", {{"exit", {{"code", 2}, {"message", "bad key"}}}}}})});
            const Run r = f.finish();
            CHECK(r.f.exit_code == 2);
            REQUIRE(r.err.size() == 2);
            CHECK(r.err[0]["type"] == "config");
            CHECK(r.err[1]["code"] == "bad_config");
            CHECK(r.err[1]["message"] == "bad key");
        }
        {
            Fake f({set_script({{"startup", {{"exit", {{"code", 2}, {"after_config", false}}}}}})});
            const Run r = f.finish();
            CHECK(r.f.exit_code == 2);
            REQUIRE(r.err.size() == 1);
            CHECK(r.err[0]["type"] == "fatal");
        }
        {
            Fake f({set_script({{"startup", {{"ready_ms", 200}, {"exit", {{"code", 3}}}}}})});
            f.wait(Stream::err, "config");
            f.send(generate("a", "hi"));
            const Run r = f.finish();
            CHECK(r.f.exit_code == 3);
            CHECK(r.final_of("a")["error"]["code"] == "startup_failed");
            CHECK(r.err.back()["type"] == "fatal");
            CHECK(r.err.back()["code"] == "startup_failed");
            CHECK(r.of(Stream::err, "ready").empty());
        }
    }

    TEST_CASE("a bad script is fatal bad_config, exit 2, naming the field") {
        Fake f(
            {set_script({{"rules", json::array({{{"actions", json::array({{{"at", "never"}, {"sleep_ms", 1}}})}}})}})});
        const Run r = f.finish();
        CHECK(r.f.exit_code == 2);
        REQUIRE(r.err.size() == 1);
        CHECK(r.err[0]["code"] == "bad_config");
        CHECK(r.err[0]["message"].get<std::string>().starts_with("fake.script: rules[0].actions[0].at: "));
    }

    TEST_CASE("a rule with a flagged </think>, token_ms, and progress 4 over prefill_ms 200") {
        const json rule = {
            {"tokens", json::array({"Hm", {{"special", "</think>"}}, {{"text", "ok"}, {"token", 77}}})},
            {"token_ms", 20},
            {"progress", 4},
            {"prefill_ms", 200}};
        Fake f({set_script({{"rules", json::array({rule})}})});
        f.wait(Stream::err, "ready");
        f.send(generate("r1", "hello"));
        f.close();
        const Run r = f.finish();
        const auto progress = r.of(Stream::out, "progress", "r1");
        REQUIRE(progress.size() == 5);
        CHECK(progress[0]["prefilled"] == 0);
        CHECK(progress[4]["prefilled"] == 5);
        for (std::size_t i = 1; i < progress.size(); ++i) {
            CHECK(progress[i]["prefilled"].get<int>() >= progress[i - 1]["prefilled"].get<int>());
        }
        const auto tokens = r.of(Stream::out, "token", "r1");
        REQUIRE(tokens.size() == 3);
        CHECK(!tokens[0].contains("special"));
        CHECK(tokens[0]["token"] == 1000);
        CHECK(tokens[1]["special"] == true);
        CHECK(tokens[1]["text"] == "</think>");
        CHECK(tokens[1]["token"] == 8);  // its index in the fake's special list
        CHECK(!tokens[2].contains("special"));
        CHECK(tokens[2]["token"] == 77);
        CHECK(tokens[0]["ms"].get<double>() >= 200 + 20 - 1);  // since the prefill started
        CHECK(tokens[1]["ms"].get<double>() >= 19);
        const json fin = r.final_of("r1");
        CHECK(fin["finish_reason"] == "stop");
        CHECK(fin["completion_tokens"] == 3);
        CHECK(fin["timings"]["prefill_ms"].get<double>() >= 199);
    }

    TEST_CASE("rules matched by when.contains and when.index; a spent times falls back to the default") {
        const json rules = json::array(
            {{{"when", {{"contains", "alpha"}}}, {"tokens", json::array({"A"})}},
             {{"when", {{"index", 2}}}, {"tokens", json::array({"I"})}},
             {{"when", {{"contains", "beta"}}}, {"times", 1}, {"tokens", json::array({"B"})}}});
        const Run r = serve(
            {set_script({{"rules", rules}})},
            {generate("g0", "alpha"), generate("g1", "beta"), generate("g2", "zzz"), generate("g3", "beta")});
        CHECK(r.text_of("g0") == "A");
        CHECK(r.text_of("g1") == "B");
        CHECK(r.text_of("g2") == "I");
        CHECK(r.final_of("g3")["completion_tokens"] == 17);
    }

    TEST_CASE("rule error and final overrides") {
        const json rules = json::array(
            {{{"when", {{"contains", "err"}}}, {"error", {{"code", "backend_error"}, {"message", "scripted"}}}},
             {{"when", {{"contains", "fin"}}},
              {"tokens", json::array({"x"})},
              {"final", {{"stats", {{"routed_picks", 7}}}}}},
             {{"type", "count"},
              {"when", {{"contains", "cerr"}}},
              {"error", {{"code", "backend_error"}, {"message", "scripted"}}}},
             {{"type", "count"}, {"prompt_tokens", 4242}}});
        const Run r = serve(
            {set_script({{"rules", rules}})},
            {generate("e", "err"),
             generate("f", "fin"),
             count("c", {{"text", "x"}}),
             count("ce", {{"text", "cerr"}}),
             count("cb", {{"parts", json::array({"cerr", {{"special", "<nope>"}}})}})});
        CHECK(r.final_of("e")["finish_reason"] == "error");
        CHECK(r.final_of("e")["error"]["code"] == "backend_error");
        CHECK(r.final_of("e")["error"]["message"] == "scripted");
        CHECK(r.of(Stream::out, "progress", "e").empty());
        CHECK(r.final_of("f")["stats"]["routed_picks"] == 7);
        CHECK(r.final_of("f")["finish_reason"] == "stop");
        CHECK(r.final_of("c")["prompt_tokens"] == 4242);
        CHECK(r.final_of("ce")["error"]["code"] == "backend_error");
        CHECK(r.final_of("cb")["error"]["code"] == "bad_request");  // the count's own checks come first
    }

    TEST_CASE("rule final with an error code the protocol does not know is written as merged, with the id") {
        const json rule = {
            {"when", {{"contains", "unk"}}},
            {"final", {{"finish_reason", "error"}, {"error", {{"code", "gpu_melted"}, {"message", "scripted"}}}}}};
        Fake f({set_script({{"rules", json::array({rule})}})});
        f.wait(Stream::err, "ready");
        f.send(generate("u", "unk"));
        f.send(generate("a", "hi"));
        f.close();
        const Run r = f.finish([](const std::string& t) { return is_type(t, "final", "u"); });
        CHECK(r.f.exit_code == 0);
        const json fin = r.final_of("u");
        CHECK(fin["finish_reason"] == "error");
        CHECK(fin["error"]["code"] == "gpu_melted");
        CHECK(fin["error"]["message"] == "scripted");
        CHECK(r.final_of("a")["finish_reason"] == "stop");
    }

    TEST_CASE("a count rule's delay_ms delays the answer, and EOF waits for it before exit 0") {
        const json rule = {{"type", "count"}, {"delay_ms", 200}};
        Fake f({set_script({{"rules", json::array({rule})}})});
        f.wait(Stream::err, "ready");
        const auto t0 = Clock::now();
        f.send(count("c", {{"text", "hi"}}));
        f.close();
        const Run r = f.finish();
        CHECK(r.f.exit_code == 0);
        CHECK(r.final_of("c")["finish_reason"] == "done");
        CHECK(r.final_of("c")["prompt_tokens"] == 2);
        CHECK(seconds(t0, r.f.out.at(0).at) >= 0.2);
    }

    TEST_CASE("sessions 2: a and b run together, c is admitted only after one of them ends") {
        Fake f({"sessions=2", "fake.step_ms=20"});
        f.wait(Stream::err, "ready");
        std::string lines;
        for (const char* id : {"a", "b", "c"}) {
            lines += generate(id, "hi", {{"max_tokens", 1000}, {"ignore_eos", true}}).dump() + "\n";
        }
        f.send_raw(lines);
        f.wait(Stream::out, "token", "b");  // a and b cannot end by themselves
        f.send(cancel("a"));
        f.wait(Stream::out, "token", "c");
        f.send_raw(cancel("b").dump() + "\n" + cancel("c").dump() + "\n");
        f.close();
        const Run r = f.finish();
        CHECK(r.f.exit_code == 0);
        const long a_final = index_of(r.out, "final", "a");
        CHECK(index_of(r.out, "token", "a") < index_of(r.out, "token", "b"));  // FIFO
        CHECK(index_of(r.out, "token", "b") < a_final);                        // concurrent
        CHECK(index_of(r.out, "progress", "c") > a_final);                     // at most sessions in flight
        for (const char* id : {"a", "b", "c"}) {
            CHECK(r.final_of(id)["finish_reason"] == "cancel");
        }
    }

    TEST_CASE("the context limit ends a reply with length: P + n >= L, with a rule's prompt_tokens and ready's L") {
        // L comes from startup.ready (context_length stays at its default); Decision 13: ignore_eos with an EOS item.
        const json rules = json::array(
            {{{"when", {{"contains", "p8"}}}, {"prompt_tokens", 8}},
             {{"when", {{"contains", "eos"}}},
              {"tokens", json::array({"x", {{"special", "<｜end▁of▁sentence｜>"}}, "y"})}}});
        const json script = {{"startup", {{"ready", {{"context_length", 10}}}}}, {"rules", rules}};
        const Run r = serve(
            {set_script(script)},
            {generate("p", "p8"),
             generate("h", "hello"),
             {{"type", "generate"}, {"id", "t"}, {"tokens", json::array({3, 4, 5})}},
             generate("e", "eos", {{"ignore_eos", true}})});
        CHECK(r.f.exit_code == 0);
        CHECK(r.of(Stream::out, "progress", "p").front()["prompt_tokens"] == 8);
        CHECK(r.of(Stream::out, "progress", "p").back()["prefilled"] == 8);
        CHECK(r.final_of("p")["prompt_tokens"] == 8);
        CHECK(r.final_of("p")["completion_tokens"] == 2);
        CHECK(r.final_of("p")["finish_reason"] == "length");
        CHECK(r.final_of("h")["completion_tokens"] == 5);
        CHECK(r.final_of("h")["finish_reason"] == "length");
        CHECK(r.final_of("t")["prompt_tokens"] == 3);
        CHECK(r.final_of("t")["completion_tokens"] == 7);
        const auto eos = r.of(Stream::out, "token", "e");
        REQUIRE(eos.size() == 3);
        CHECK(eos[1]["special"] == true);
        CHECK(r.final_of("e")["finish_reason"] == "stop");
    }

    TEST_CASE("actions: exit 4 with and without finals, exit 0") {
        // b must be queued before a's first token fires the exit: one write, and a's 100 ms prefill for the reader
        // to parse b's line after handing a over.
        const auto run = [](const json& exit) {
            const json rule = {{"prefill_ms", 100}, {"actions", json::array({{{"at", 1}, {"exit", exit}}})}};
            Fake f({set_script({{"rules", json::array({rule})}})});
            f.wait(Stream::err, "ready");
            f.send_raw(generate("a", "hi").dump() + "\n" + generate("b", "hi").dump() + "\n");
            return f.finish();
        };
        {
            const Run r = run({{"code", 4}});
            check_failure_finals(r, 4, "backend_error");
            CHECK(r.of(Stream::out, "token", "a").size() == 1);
        }
        {
            const Run r = run({{"code", 4}, {"finals", false}});
            CHECK(r.f.exit_code == 4);
            CHECK(r.of(Stream::out, "final").empty());
            CHECK(r.err.back()["type"] == "fatal");
        }
        {
            const Run r = run({{"code", 0}});
            CHECK(r.f.exit_code == 0);
            CHECK(r.of(Stream::out, "final").empty());
            CHECK(r.of(Stream::err, "fatal").empty());
        }
    }

    TEST_CASE("actions: at final replaces the final; sleep_ms and a token's ms delay the next token") {
        const json note = {{"type", "note"}};
        const json rules = json::array(
            {{{"when", {{"contains", "nofinal"}}},
              {"tokens", json::array({"x"})},
              {"actions", json::array({{{"at", "final"}, {"emit", {{"line", note}}}}})}},
             {{"when", {{"contains", "slow"}}},
              {"tokens", json::array({"x", "y", {{"text", "z"}, {"ms", 80}}})},
              {"actions", json::array({{{"at", 1}, {"sleep_ms", 150}}})}}});
        Fake f({set_script({{"rules", rules}})});
        f.wait(Stream::err, "ready");
        f.send(generate("n", "nofinal"));
        f.send(generate("s", "slow"));
        f.close();
        const Run r = f.finish({note.dump()});
        CHECK(r.f.exit_code == 0);
        CHECK(r.of(Stream::out, "final", "n").empty());
        CHECK(index_of(r.out, "note") > index_of(r.out, "token", "n"));
        const auto tokens = r.of(Stream::out, "token", "s");
        REQUIRE(tokens.size() == 3);
        CHECK(tokens[1]["ms"].get<double>() >= 150 - 1);
        CHECK(tokens[2]["ms"].get<double>() >= 80 - 1);
        CHECK(r.final_of("s")["finish_reason"] == "stop");
    }

    TEST_CASE("actions: hang with watchdog true: exit 5 after step_timeout_ms, finals and the fatal last") {
        const json rule = {{"actions", json::array({{{"at", 1}, {"hang", {{"scope", "step"}, {"watchdog", true}}}}})}};
        Fake f({set_script({{"rules", json::array({rule})}}), "step_timeout_ms=200"});
        f.wait(Stream::err, "ready");
        f.send_raw(generate("a", "hi").dump() + "\n" + generate("b", "hi").dump() + "\n");
        const auto t0 = f.wait(Stream::out, "token", "a");
        const Run r = f.finish();
        check_failure_finals(r, 5, "step_timeout");
        CHECK(r.of(Stream::out, "token", "a").size() == 1);
        CHECK(seconds(t0, r.f.exited) >= 0.2);
    }

    TEST_CASE("actions: signal SIGKILL and SIGSEGV end the process by that signal") {
        for (const auto& [name, sig] :
             std::vector<std::pair<std::string, int>>{{"SIGKILL", SIGKILL}, {"SIGSEGV", SIGSEGV}}) {
            const json rule = {{"actions", json::array({{{"at", "admission"}, {"signal", name}}})}};
            const Run r = serve({set_script({{"rules", json::array({rule})}})}, {generate("a", "hi")});
            CHECK(r.f.exit_code == -sig);
            CHECK(r.of(Stream::out, "final").empty());
        }
    }

    TEST_CASE("actions: hang step still answers count; hang all writes nothing for 1 s") {
        {
            const json rule = {
                {"when", {{"contains", "hang"}}},
                {"actions", json::array({{{"at", 1}, {"hang", {{"scope", "step"}}}}})}};
            Fake f({set_script({{"rules", json::array({rule})}})});
            f.wait(Stream::err, "ready");
            f.send(generate("a", "hang"));
            f.wait(Stream::out, "token", "a");
            f.send(count("c", {{"text", "hello"}}));
            f.wait(Stream::out, "final", "c");
            f.close();
            const Run r = f.finish({}, Clock::now() + 300ms);
            CHECK(r.f.killed);
            CHECK(r.final_of("c")["prompt_tokens"] == 5);
            CHECK(r.of(Stream::out, "token", "a").size() == 1);
            CHECK(r.of(Stream::out, "final", "a").empty());
        }
        {
            const json rule = {{"actions", json::array({{{"at", "admission"}, {"hang", {{"scope", "all"}}}}})}};
            TempDir dir;
            const std::string transcript = dir.path("t.jsonl");
            Fake f({set_script({{"rules", json::array({rule})}}), "fake.transcript=" + transcript});
            f.wait(Stream::err, "ready");
            f.send(generate("a", "hi"));
            f.wait(Stream::out, "progress", "a");
            f.send(count("c", {{"text", "hello"}}));
            const Run r = f.finish({}, Clock::now() + 1s);
            CHECK(r.f.killed);
            CHECK(r.f.out.size() == 1);  // the admission progress, before the hang
            CHECK(r.err.size() == 3);    // config, ready, cache_loaded
            CHECK(read_file(transcript).find("\\\"c\\\"") != std::string::npos);  // stdin still read
        }
    }

    TEST_CASE("actions: at admission run before the next admission") {
        // a and b in one read, so one admit() takes both: a's hang must stop b's admission.
        const json rule = {
            {"when", {{"contains", "hold"}}},
            {"actions", json::array({{{"at", "admission"}, {"hang", {{"scope", "step"}}}}})}};
        Fake f({set_script({{"rules", json::array({rule})}}), "sessions=2"});
        f.wait(Stream::err, "ready");
        f.send_raw(generate("a", "hold").dump() + "\n" + generate("b", "hi").dump() + "\n");
        f.wait(Stream::out, "progress", "a");
        const Run r = f.finish({}, Clock::now() + 300ms);
        CHECK(r.f.killed);
        CHECK(r.of(Stream::out, "progress", "a").size() == 1);
        CHECK(r.of(Stream::out, "progress", "b").empty());
    }

    TEST_CASE("actions: emit an error without id, raw on stdout") {
        const json error_line = {{"type", "error"}, {"t", 1.5}, {"code", "bad_json"}, {"message", "desync"}};
        const json rule = {
            {"actions",
             json::array(
                 {{{"at", 1}, {"emit", {{"stream", "stderr"}, {"line", error_line}}}},
                  {{"at", 1}, {"raw", {{"text", "not json"}}}}})}};
        Fake f({set_script({{"rules", json::array({rule})}})});
        f.wait(Stream::err, "ready");
        f.send(generate("a", "hi"));
        f.close();
        const Run r = f.finish({error_line.dump(), "not json"});
        CHECK(r.f.exit_code == 0);
        const auto errors = r.of(Stream::err, "error");
        REQUIRE(errors.size() == 1);
        CHECK(!errors[0].contains("id"));
        CHECK(errors[0]["message"] == "desync");
        const long raw =
            std::find_if(r.f.out.begin(), r.f.out.end(), [](const auto& l) { return l.text == "not json"; }) -
            r.f.out.begin();
        CHECK(raw < static_cast<long>(r.f.out.size()));
        CHECK(raw > index_of(r.out, "token", "a"));
        CHECK(r.final_of("a")["finish_reason"] == "stop");
    }

    TEST_CASE("boots with fake.boot_file: boot 0 crashes, boot 1 serves") {
        TempDir dir;
        const json script = {
            {"boots",
             json::array(
                 {{{"rules",
                    json::array({{{"actions", json::array({{{"at", "admission"}, {"signal", "SIGKILL"}}})}}})}},
                  json::object()})}};
        const std::vector<std::string> sets{set_script(script), "fake.boot_file=" + dir.path("boot")};
        const Run first = serve(sets, {generate("a", "hi")});
        CHECK(first.f.exit_code == -SIGKILL);
        const Run second = serve(sets, {generate("a", "hi")});
        CHECK(second.f.exit_code == 0);
        CHECK(second.final_of("a")["finish_reason"] == "stop");
        CHECK(read_file(dir.path("boot")) == "2\n");
    }

    TEST_CASE("fake.transcript: the argv line, then one line per stdin line in order") {
        TempDir dir;
        const std::string path = dir.path("t.jsonl");
        const Run r =
            serve({"fake.transcript=" + path}, {count("c1", {{"text", "x"}}), generate("g", "hi"), cancel("g")});
        CHECK(r.f.exit_code == 0);
        std::istringstream in(read_file(path));
        std::vector<json> lines;
        for (std::string l; std::getline(in, l);) {
            lines.push_back(json::parse(l));
        }
        REQUIRE(lines.size() == 4);
        CHECK(lines[0]["t"] == 0);
        CHECK(lines[0]["boot"] == 0);
        CHECK(lines[0]["argv"][0] == TTIOM_FAKE_ENGINE_BIN);
        CHECK(lines[0]["pid"] == lines[1]["pid"]);
        CHECK(json::parse(lines[1]["line"].get<std::string>())["id"] == "c1");
        CHECK(json::parse(lines[2]["line"].get<std::string>())["id"] == "g");
        CHECK(json::parse(lines[3]["line"].get<std::string>())["type"] == "cancel");
        CHECK(lines[3]["t"].get<double>() >= lines[1]["t"].get<double>());
    }

    TEST_CASE("fake.script from a --config file, inline --set and a path, all used alike") {
        TempDir dir;
        const json script = {{"rules", json::array({{{"tokens", json::array({"Z"})}}})}};
        const std::string config = dir.write("c.json", json{{"fake", {{"script", script}}}}.dump());
        const std::string path = dir.write("s.json", script.dump());
        const std::vector<std::pair<std::vector<std::string>, std::vector<std::string>>> forms = {
            {{}, {"--config", config}}, {{set_script(script)}, {}}, {{"fake.script=" + path}, {}}};
        for (const auto& [sets, extra] : forms) {
            const Run r = serve(sets, {generate("a", "hi")}, extra);
            CHECK(r.text_of("a") == "Z");
            CHECK(r.final_of("a")["completion_tokens"] == 1);
        }
    }

    TEST_CASE("the script.hpp example parses and runs") {
        std::istringstream header(read_file(std::string(TTIOM_SOURCE_DIR) + "/test/server/fake_engine/script.hpp"));
        std::string example;
        bool in = false;
        for (std::string l; std::getline(header, l);) {
            if (l == "// example end") {
                break;
            }
            if (in) {
                example += l.substr(std::min<std::size_t>(3, l.size())) + "\n";
            }
            in = in || l == "// example begin";
        }
        TempDir dir;
        const std::string path = dir.write("example.json", example);
        const std::vector<std::string> sets{"fake.script=" + path, "fake.boot_file=" + dir.path("boot")};
        {
            Fake f(sets);
            const Run r = f.finish();
            CHECK(r.f.exit_code == 3);
            CHECK(r.err.back()["code"] == "startup_failed");
        }
        Fake f(sets);
        f.wait(Stream::err, "ready");
        f.send(count("c", {{"text", "big"}}));
        f.send(generate("t", "think"));
        f.close();
        const Run r = f.finish({"device-run: lock taken"});
        CHECK(r.f.exit_code == 0);
        CHECK(r.f.err[0].text == "device-run: lock taken");
        CHECK(r.of(Stream::err, "ready")[0]["sessions"] == 2);
        CHECK(r.final_of("c")["prompt_tokens"] == 9000);
        CHECK(r.text_of("t") == "<think>Hm</think>Yes<｜end▁of▁sentence｜>");
        CHECK(r.final_of("t")["stats"]["routed_picks"] == 7);
    }

    TEST_CASE("grammar: no root line is refused at arrival after the prompt checks; a root grammar is served as none") {
        const Run r = serve(
            {"context_length=64"},
            {generate("n", "hello", {{"grammar", "not a grammar"}, {"seed", 5}}),
             generate("n", "hello"),  // the same id at once: the refusal left it free
             generate("r", "hello", {{"grammar", "  root ::= \"a\"\n"}}),
             generate("w", "hello"),
             generate("cr", "hello", {{"grammar", "# a comment\r\n\troot\t::= x\r\n"}}),
             generate("long", std::string(64, 'a'), {{"grammar", "not a grammar"}})});
        const auto n = r.of(Stream::out, "final", "n");
        REQUIRE(n.size() == 2);
        CHECK(n[0]["finish_reason"] == "error");
        CHECK(n[0]["error"]["code"] == "unsupported_grammar");
        CHECK(n[0]["error"]["message"] == "grammar: no root rule");
        CHECK(n[0]["prompt_tokens"] == 5);
        CHECK(n[0]["completion_tokens"] == 0);
        CHECK(n[0]["seed"] == 5);
        for (const char* k : {"queue_ms", "prefill_ms", "decode_ms", "grammar_ms", "mask_ms"}) {
            CAPTURE(k);
            CHECK(n[0]["timings"][k] == 0.0);
        }
        CHECK(n[1]["finish_reason"] == "stop");
        CHECK(r.of(Stream::out, "progress", "n").size() == r.of(Stream::out, "progress", "w").size());  // the served
        CHECK(index_of(r.out, "final", "n") < index_of(r.out, "progress", "n"));
        CHECK(r.of(Stream::err, "error", "n").empty());
        CHECK(r.text_of("r") == r.text_of("w"));
        CHECK(r.final_of("r")["completion_tokens"] == r.final_of("w")["completion_tokens"]);
        CHECK(r.final_of("cr")["finish_reason"] == "stop");
        CHECK(r.final_of("long")["error"]["code"] == "context_length_exceeded");  // the prompt checks win
        for (const json& f : r.of(Stream::out, "final")) {
            CHECK(f["timings"]["grammar_ms"] == 0.0);
            CHECK(f["timings"]["mask_ms"] == 0.0);
        }
    }

    TEST_CASE("grammar read before ready: refused at admission, no progress") {
        Fake f({set_script({{"startup", {{"ready_ms", 100}}}})});
        f.wait(Stream::err, "config");
        f.send(generate("n", "hello", {{"grammar", "x ::= \"a\""}}));
        f.close();
        const Run r = f.finish();
        CHECK(index_of(r.err, "ready") >= 0);
        CHECK(r.final_of("n")["error"]["code"] == "unsupported_grammar");
        CHECK(r.final_of("n")["prompt_tokens"] == 5);
        CHECK(r.final_of("n")["timings"]["queue_ms"] == 0.0);
        CHECK(r.of(Stream::out, "progress", "n").empty());
    }

    TEST_CASE("rules: when.grammar true and false") {
        const json rules = json::array(
            {{{"when", {{"grammar", true}}}, {"tokens", json::array({"G"})}},
             {{"when", {{"grammar", false}}}, {"tokens", json::array({"N"})}}});
        const Run r = serve(
            {set_script({{"rules", rules}})},
            {generate("g", "hi", {{"grammar", "root ::= .*"}}), generate("p", "hi"), count("c", {{"text", "hi"}})});
        CHECK(r.text_of("g") == "G");
        CHECK(r.text_of("p") == "N");
        CHECK(r.final_of("c")["finish_reason"] == "done");  // generate rules do not match a count
    }

    TEST_CASE("rules: refuse_grammar while another request runs, before its final, never live, no progress") {
        const json rules = json::array(
            {{{"refuse_grammar", {{"message", "grammar: scripted"}}}, {"final", {{"stats", {{"routed_picks", 3}}}}}}});
        Fake f({"sessions=2", "fake.step_ms=20", set_script({{"rules", rules}})});
        f.wait(Stream::err, "ready");
        f.send(generate("a", "hi", {{"max_tokens", 1000}, {"ignore_eos", true}}));
        f.wait(Stream::out, "token", "a");
        f.send_raw(
            generate("x", "hello", {{"grammar", "root ::= .*"}}).dump() + "\n" + generate("x", "hello").dump() + "\n");
        f.wait(Stream::out, "token", "x");  // the second x is served
        f.send(cancel("a"));
        f.send(cancel("x"));
        f.close();
        const Run r = f.finish();
        const auto x = r.of(Stream::out, "final", "x");
        REQUIRE(x.size() == 2);
        CHECK(x[0]["error"]["code"] == "unsupported_grammar");
        CHECK(x[0]["error"]["message"] == "grammar: scripted");
        CHECK(x[0]["stats"]["routed_picks"] == 3);  // the rule's final patch applies
        CHECK(x[1]["finish_reason"] == "cancel");
        CHECK(index_of(r.out, "final", "x") < index_of(r.out, "final", "a"));
        CHECK(index_of(r.out, "final", "x") < index_of(r.out, "progress", "x"));  // the progress is the second x's
        CHECK(r.of(Stream::out, "progress", "x").size() == r.of(Stream::out, "progress", "a").size());  // the second's
    }

    TEST_CASE("a bad grammar rule is fatal bad_config naming the field") {
        const auto message = [](const json& rule) {
            Fake f({set_script({{"rules", json::array({rule})}})});
            const Run r = f.finish();
            CHECK(r.f.exit_code == 2);
            REQUIRE(r.err.size() == 1);
            return r.err[0]["message"].get<std::string>();
        };
        CHECK(message({{"type", "count"}, {"when", {{"grammar", true}}}})
                  .starts_with("fake.script: rules[0].when.grammar: "));
        CHECK(message({{"when", {{"grammar", 1}}}}).starts_with("fake.script: rules[0].when.grammar: "));
        CHECK(message({{"type", "count"}, {"refuse_grammar", {{"message", "m"}}}})
                  .starts_with("fake.script: rules[0].refuse_grammar: "));
        CHECK(message({{"when", {{"grammar", false}}}, {"refuse_grammar", {{"message", "m"}}}})
                  .starts_with("fake.script: rules[0].refuse_grammar: "));
        CHECK(message({{"refuse_grammar", json::object()}})
                  .starts_with("fake.script: rules[0].refuse_grammar.message: "));
    }
}

namespace {

json command(const std::string& type, const std::string& id, const json& fields = json::object()) {
    json c{{"type", type}, {"id", id}};
    c.update(fields);
    return c;
}

// A final error unknown_entry with `message`, and no stderr error for its id.
void check_unknown_entry(const Run& r, const std::string& id, const std::string& message = "entry: no Cache Entry") {
    const json f = r.final_of(id);
    CHECK(f["finish_reason"] == "error");
    CHECK(f["error"]["code"] == "unknown_entry");
    CHECK(f["error"]["message"] == message);
    CHECK(f["cached_tokens"] == 0);
    CHECK(r.of(Stream::err, "error", id).empty());
}

Run serve_script(const json& rules, const std::vector<json>& lines) {
    return serve({set_script({{"rules", rules}})}, lines);
}

}  // namespace

TEST_SUITE("fake_engine") {
    TEST_CASE("cache.stats: done with the off result") {
        const Run r = serve({}, {command("cache.stats", "k")});
        const json f = r.final_of("k");
        CHECK(f["finish_reason"] == "done");
        CHECK(f["result"]["enabled"] == false);
        CHECK(f["result"]["ns"] == nullptr);
        CHECK(f["result"]["tiers"]["ssd"]["dirs"] == json::array());
        CHECK(f["result"]["counters"]["hits"] == 0);
        CHECK(f["result"]["entries"] == json::array());
        CHECK(f["seed"] == 0);
        CHECK(r.of(Stream::err, "diag").empty());
    }

    TEST_CASE("cache.get: unknown_entry") {
        check_unknown_entry(serve({}, {command("cache.get", "k", {{"entry", "e"}})}), "k");
    }

    TEST_CASE("cache.delete: unknown_entry") {
        check_unknown_entry(serve({}, {command("cache.delete", "k", {{"entry", "e"}})}), "k");
    }

    TEST_CASE("cache.put: unknown_entry, naming from when it has one") {
        const Run r = serve(
            {},
            {command("cache.put", "k1", {{"entry", "e"}, {"ttl_s", 60}}),
             command("cache.put", "k2", {{"entry", "e"}, {"from", "f"}})});
        check_unknown_entry(r, "k1");
        check_unknown_entry(r, "k2", "from: no Cache Entry");
    }

    TEST_CASE("cache.check_render: unknown_entry, also over L") {
        const Run r = serve(
            {"context_length=8"},
            {command("cache.check_render", "k", {{"entry", "e"}, {"text", "a text of more than eight tokens"}})});
        check_unknown_entry(r, "k");
    }

    TEST_CASE("cache commands before ready: bad_request, the engine is not ready") {
        Fake f({set_script({{"startup", {{"ready_ms", 500}}}})});
        f.wait(Stream::err, "config");
        f.send(command("cache.stats", "k"));
        f.wait(Stream::out, "final", "k");
        f.close();
        const Run r = f.finish();
        CHECK(r.final_of("k")["error"]["code"] == "bad_request");
        CHECK(r.final_of("k")["error"]["message"] == "cache.stats: the engine is not ready");
        CHECK(index_of(r.err, "error", "k") < index_of(r.err, "ready"));
    }

    TEST_CASE("a command during a running generate: answered first, never live; generate.cache ignored") {
        Fake f({"fake.step_ms=50"});
        f.wait(Stream::err, "ready");
        f.send(generate("g", "hi", {{"max_tokens", 3}, {"cache", {{"entry", "e"}, {"group", "x"}}}}));
        f.wait(Stream::out, "progress", "g");
        f.send(command("cache.get", "k", {{"entry", "e"}}));
        f.send(command("cache.get", "k", {{"entry", "e"}}));
        f.close();
        const Run r = f.finish();
        CHECK(r.of(Stream::out, "final", "k").size() == 2);
        CHECK(index_of(r.out, "final", "k") < index_of(r.out, "final", "g"));
        CHECK(r.final_of("g")["completion_tokens"] == 3);
        CHECK(r.of(Stream::err, "error").empty());
    }

    TEST_CASE("progress.session: the lowest free slot; cached_tokens 0 in every final") {
        const Run r = serve(
            {"sessions=2", "fake.step_ms=10"},
            {generate("a", "hi", {{"max_tokens", 4}}),
             generate("b", "hi", {{"max_tokens", 1}}),
             generate("c", "hi", {{"max_tokens", 1}})});
        CHECK(r.of(Stream::out, "progress", "a").at(0)["session"] == 0);
        CHECK(r.of(Stream::out, "progress", "b").at(0)["session"] == 1);
        CHECK(r.of(Stream::out, "progress", "c").at(0)["session"] == 1);  // b's slot, freed before a's
        for (const json& fin : r.of(Stream::out, "final")) {
            CHECK(fin["cached_tokens"] == 0);
        }
    }

    TEST_CASE("rule cache: the admission progress's cache and prefilled, the final's default, a final patch wins") {
        const json cache = {{"matched_tokens", 900}, {"cached_tokens", 800}, {"tier", "host"}, {"restore_ms", 12.5}};
        const json rules = json::array(
            {{{"when", {{"contains", "hit"}}}, {"prompt_tokens", 1000}, {"cache", cache}},
             {{"when", {{"contains", "patch"}}},
              {"cache", {{"matched_tokens", 0}, {"cached_tokens", 0}, {"restore_ms", 0.0}}},
              {"final",
               {{"cached_tokens", 5}, {"cache", {{"entry", "e"}, {"dropped_tokens", 0}, {"stored_tokens", 9}}}}}}});
        const Run r = serve(
            {set_script({{"rules", rules}})},
            {generate("h", "hit", {{"max_tokens", 2}}), generate("p", "patch", {{"max_tokens", 2}})});
        const json admission = r.of(Stream::out, "progress", "h").at(0);
        CHECK(admission["cache"] == cache);
        CHECK(admission["prefilled"] == 800);
        CHECK(admission["prompt_tokens"] == 1000);
        CHECK(r.of(Stream::out, "progress", "h").back()["prefilled"] == 1000);
        CHECK(r.final_of("h")["cached_tokens"] == 800);
        CHECK(!r.final_of("h").contains("cache"));
        CHECK(!r.of(Stream::out, "progress", "p").at(0)["cache"].contains("tier"));  // a miss
        CHECK(r.final_of("p")["cached_tokens"] == 5);
        CHECK(r.final_of("p")["cache"] == json{{"entry", "e"}, {"dropped_tokens", 0}, {"stored_tokens", 9}});

        for (const json& bad :
             {json{{"cache", 5}},
              json{{"cache", {{"cached_tokens", -1}}}},
              json{{"cache", {{"cached_tokens", "x"}}}},
              json{{"type", "count"}, {"cache", json::object()}},
              json{{"type", "cache.get"}, {"cache", json::object()}}}) {
            CAPTURE(bad);
            Fake f({set_script({{"rules", json::array({bad})}})});
            const Run x = f.finish();
            CHECK(x.f.exit_code == 2);
            REQUIRE(x.err.size() == 1);
            CHECK(x.err[0]["message"].get<std::string>().starts_with("fake.script: rules[0].cache"));
        }
    }

    TEST_CASE("rule cache_break: written to stderr as given, with the id and t") {
        const json brk = {
            {"kind", "break"},
            {"entry", "e"},
            {"reference", "e"},
            {"offset", 3},
            {"matched_tokens", 3},
            {"cached_tokens", 0},
            {"dropped_tokens", 4},
            {"before", "abc"},
            {"old",
             {{"tokens", 7}, {"segments", json::array()}, {"token_offset", 3}, {"char_offset", 3}, {"after", "d"}}},
            {"new",
             {{"tokens", 5}, {"segments", json::array()}, {"token_offset", 3}, {"char_offset", 3}, {"after", "x"}}}};
        const Run r = serve_script(
            json::array({{{"when", {{"contains", "brk"}}}, {"cache_break", brk}}}),
            {generate("g", "brk", {{"max_tokens", 2}}), generate("h", "plain", {{"max_tokens", 2}})});
        const auto breaks = r.of(Stream::err, "cache_break");
        REQUIRE(breaks.size() == 1);
        json line = breaks[0];
        CHECK(line["id"] == "g");
        CHECK(line["t"].is_number());
        line.erase("id");
        line.erase("t");
        line.erase("type");
        CHECK(line == brk);

        // As an action: at its place on the request's timeline, with the id and t too.
        const Run a = serve_script(
            json::array({{{"actions", json::array({{{"at", 1}, {"cache_break", brk}}})}}}),
            {generate("k", "late", {{"max_tokens", 3}})});
        const auto late = a.of(Stream::err, "cache_break", "k");
        REQUIRE(late.size() == 1);
        CHECK(late[0]["t"].is_number());
        CHECK(late[0]["reference"] == "e");

        for (const json& bad :
             {json{{"cache_break", 5}},
              json{{"cache_break", json{{"kind", "sideways"}}}},
              json{{"type", "count"}, {"cache_break", brk}},
              json{{"actions", json::array({{{"at", 0}, {"cache_break", json{{"kind", "sideways"}}}}})}}}) {
            CAPTURE(bad);
            Fake f({set_script({{"rules", json::array({bad})}})});
            const Run x = f.finish();
            CHECK(x.f.exit_code == 2);
            REQUIRE(x.err.size() == 1);
            const std::string message = x.err[0]["message"];
            CHECK(
                (message.starts_with("fake.script: rules[0].cache_break") ||
                 message.starts_with("fake.script: rules[0].actions[0].cache_break")));
        }
    }

    TEST_CASE("command rules: when.index counts per type, times spends the rule") {
        const json rules = json::array(
            {{{"type", "cache.get"},
              {"when", {{"index", 1}}},
              {"error", {{"code", "backend_error"}, {"message", "second get"}}}},
             {{"type", "cache.delete"}, {"times", 1}, {"error", {{"code", "bad_request"}, {"message", "once"}}}}});
        const Run r = serve_script(
            rules,
            {command("cache.get", "g0", {{"entry", "e"}}),
             command("cache.delete", "d0", {{"entry", "e"}}),
             command("cache.get", "g1", {{"entry", "e"}}),
             command("cache.delete", "d1", {{"entry", "e"}})});
        check_unknown_entry(r, "g0");
        CHECK(r.final_of("g1")["error"]["message"] == "second get");
        CHECK(r.final_of("d0")["error"]["message"] == "once");
        check_unknown_entry(r, "d1");
    }

    TEST_CASE("command rules: error replaces the answer") {
        const Run r = serve_script(
            json::array({{{"type", "cache.stats"}, {"error", {{"code", "backend_error"}, {"message", "scripted"}}}}}),
            {command("cache.stats", "k")});
        CHECK(r.final_of("k")["finish_reason"] == "error");
        CHECK(r.final_of("k")["error"]["code"] == "backend_error");
        CHECK(!r.final_of("k").contains("result"));
    }

    TEST_CASE("command rules: final scripts a result") {
        const json result = {{"entry", "e"}, {"freed_bytes", 4096}};
        const Run r = serve_script(
            json::array(
                {{{"type", "cache.delete"},
                  {"final", {{"finish_reason", "done"}, {"error", nullptr}, {"result", result}}}}}),
            {command("cache.delete", "k", {{"entry", "e"}})});
        CHECK(r.final_of("k")["finish_reason"] == "done");
        CHECK(r.final_of("k")["result"] == result);
        CHECK(!r.final_of("k").contains("error"));
    }

    TEST_CASE("command rules: delay_ms delays the answer, and EOF waits for it") {
        Fake f({set_script({{"rules", json::array({{{"type", "cache.put"}, {"delay_ms", 200}}})}})});
        f.wait(Stream::err, "ready");
        const auto t0 = Clock::now();
        f.send(command("cache.put", "k", {{"entry", "e"}, {"ttl_s", 5}}));
        f.close();
        const Run r = f.finish();
        CHECK(r.f.exit_code == 0);
        check_unknown_entry(r, "k");
        CHECK(seconds(t0, r.f.out.at(0).at) >= 0.2);
    }

    TEST_CASE("command rules: when.contains on cache.check_render matches its prompt") {
        const json rules = json::array(
            {{{"type", "cache.check_render"},
              {"when", {{"contains", "match"}}},
              {"final", {{"finish_reason", "done"}, {"error", nullptr}, {"result", {{"offset", nullptr}}}}}}});
        const Run r = serve_script(
            rules,
            {command("cache.check_render", "k1", {{"entry", "e"}, {"text", "no"}}),
             command("cache.check_render", "k2", {{"entry", "e"}, {"parts", json::array({"a match"})}})});
        check_unknown_entry(r, "k1");
        CHECK(r.final_of("k2")["result"] == json{{"offset", nullptr}});
    }

    TEST_CASE("a bad command rule is fatal bad_config naming the field") {
        const auto message = [](const json& rule) {
            Fake f({set_script({{"rules", json::array({rule})}})});
            const Run r = f.finish();
            CHECK(r.f.exit_code == 2);
            REQUIRE(r.err.size() == 1);
            return r.err[0]["message"].get<std::string>();
        };
        CHECK(message({{"type", "cache.get"}, {"tokens", json::array({"x"})}})
                  .starts_with("fake.script: rules[0].tokens: not on a cache.get rule"));
        CHECK(message({{"type", "cache.get"}, {"when", {{"contains", "x"}}}})
                  .starts_with("fake.script: rules[0].when.contains: not on a cache.get rule"));
        CHECK(message({{"type", "cache.stats"}, {"prompt_tokens", 3}})
                  .starts_with("fake.script: rules[0].prompt_tokens: "));
        CHECK(message({{"type", "cache.flush"}}).starts_with("fake.script: rules[0].type: "));
    }
}
