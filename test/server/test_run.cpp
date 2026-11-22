// SPDX-License-Identifier: Apache-2.0

// ttiom::server::run: the shutdown sequence in process (the inner overload with a test SignalSource and the test
// route), and build/ttiom-server with the fake engine (AC Shutdown (in process), AC Binary of 003-SERVER/SCHEDULER).

#include "server/run.hpp"

#include <doctest/doctest.h>
#include <sys/types.h>

#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <deque>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <nlohmann/json.hpp>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "fake_engine_command.hpp"
#include "http_fixture.hpp"
#include "scheduler_route.hpp"
#include "server/config.hpp"
#include "server/log.hpp"
#include "subprocess.hpp"
#include "temp_dir.hpp"
#include "test_client.hpp"

using namespace std::chrono_literals;
using nlohmann::json;
using ttiom::test::Subprocess;
using ttiom::test::TempDir;
using ttiom::test::server::Clock;
using ttiom::test::server::fake_engine_command;
using ttiom::test::server::LockedBuf;
using ttiom::test::server::slack;
using ttiom::test::server::slack_s;
using ttiom::test::server::TestClient;
namespace srv = ttiom::server;

namespace {

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

class TestSignals : public srv::SignalSource {
public:
    void raise(int s) {
        const std::lock_guard lock(mutex_);
        pending_.push_back(s);
        cv_.notify_all();
    }
    std::optional<int> wait(srv::ms timeout) override {
        std::unique_lock lock(mutex_);
        if (!cv_.wait_for(lock, timeout, [&] { return !pending_.empty(); })) {
            return std::nullopt;
        }
        const int s = pending_.front();
        pending_.pop_front();
        return s;
    }

private:
    std::mutex mutex_;
    std::condition_variable cv_;
    std::deque<int> pending_;
};

std::string script(const json& s) { return "fake.script=" + s.dump(); }

// run() on its own thread with the test route; the port and the engine's pid once started.
class InProcess {
public:
    InProcess(const std::vector<std::string>& sets, const std::vector<std::string>& engine_sets) :
        os_(&buf_), log_(os_, srv::Level::info) {
        config_.apply_set("listen.http=127.0.0.1:0");
        config_.apply_set(fake_engine_command());
        std::vector<std::string> es = engine_sets;
        es.push_back("fake.transcript=" + dir_.path("t.jsonl"));
        config_.apply_set("engine.set=" + json(es).dump());
        config_.apply_set("engine.stop_timeout_s=1");
        for (const auto& s : sets) {
            config_.apply_set(s);
        }
        config_.finish();
        srv::RunHooks hooks;
        hooks.routes = [](srv::Router& r, srv::Scheduler& s) { ttiom::test::server::add_scheduler_test_route(r, s); };
        hooks.started = [this](srv::Server& server, srv::Supervisor&) {
            const std::lock_guard lock(mutex_);
            port_ = server.bound().at(0).second;
            cv_.notify_all();
        };
        thread_ = std::thread([this, hooks] {
            const int code = srv::run(config_, log_, signals_, hooks);
            const std::lock_guard lock(mutex_);
            exit_ = code;
            exited_ = Clock::now();
            cv_.notify_all();
        });
        std::unique_lock lock(mutex_);
        REQUIRE(cv_.wait_for(lock, slack(5s), [&] { return port_ != 0; }));
    }
    ~InProcess() {
        signals_.raise(SIGTERM);
        signals_.raise(SIGTERM);
        thread_.join();
    }
    InProcess(const InProcess&) = delete;
    InProcess& operator=(const InProcess&) = delete;

    std::uint16_t port() const { return port_; }
    TestSignals& signals() { return signals_; }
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
    void wait_log(const std::string& type, std::size_t n = 1) {
        const auto deadline = Clock::now() + slack(5s);
        while (logs(type).size() < n) {
            REQUIRE_MESSAGE(Clock::now() < deadline, "no " << type << " line:\n" << buf_.text());
            std::this_thread::sleep_for(2ms);
        }
    }
    std::vector<json> sent(const std::string& type) {
        std::vector<json> r;
        std::ifstream in(dir_.path("t.jsonl"));
        for (std::string line; std::getline(in, line);) {
            const json j = json::parse(line, nullptr, false);
            if (j.is_object() && j.contains("line")) {
                const json q = json::parse(j["line"].get<std::string>(), nullptr, false);
                if (q.is_object() && q.value("type", "") == type) {
                    r.push_back(q);
                }
            }
        }
        return r;
    }
    void wait_sent(const std::string& type) {
        const auto deadline = Clock::now() + slack(5s);
        while (sent(type).empty()) {
            REQUIRE_MESSAGE(Clock::now() < deadline, "the engine got no " << type);
            std::this_thread::sleep_for(2ms);
        }
    }
    // The exit code once run() returned, and when.
    std::pair<int, Clock::time_point> wait_exit(std::chrono::duration<double> timeout = 5s) {
        std::unique_lock lock(mutex_);
        REQUIRE(cv_.wait_for(lock, slack(timeout), [&] { return exit_.has_value(); }));
        return {*exit_, exited_};  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
    }

private:
    TempDir dir_;
    LockedBuf buf_;
    std::ostream os_;
    srv::Log log_;
    srv::Config config_;
    TestSignals signals_;
    std::mutex mutex_;
    std::condition_variable cv_;
    std::uint16_t port_ = 0;
    std::optional<int> exit_;
    Clock::time_point exited_;
    std::thread thread_;
};

std::string post(const std::string& prompt) {
    const std::string b = json{{"prompt", prompt}}.dump();
    return "POST /test/generate HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: " +
           std::to_string(b.size()) + "\r\n\r\n" + b;
}

// Until GET /health answers 200.
void wait_healthy(std::uint16_t port) {
    const auto deadline = Clock::now() + slack(5s);
    for (;;) {
        TestClient c(port);
        if (c.connected() && c.send("GET /health HTTP/1.1\r\nHost: x\r\n\r\n") && c.read_response().status == 200) {
            return;
        }
        REQUIRE_MESSAGE(Clock::now() < deadline, "/health never 200");
        std::this_thread::sleep_for(10ms);
    }
}

const json rules{
    {"rules",
     {{{"when", {{"contains", "short"}}}, {"prefill_ms", 200}},
      {{"when", {{"contains", "long"}}}, {"tokens", std::vector<std::string>(60, "a")}, {"token_ms", 50}}}}};

// build/ttiom-server on the fake engine; the port from its listening line.
struct Binary {
    Subprocess p;
    std::uint16_t port = 0;
};
std::vector<std::string> binary_argv(const std::vector<std::string>& engine_sets) {
    return {
        TTIOM_SERVER_BIN,
        "--set",
        "listen.http=127.0.0.1:0",
        "--set",
        fake_engine_command(),
        "--set",
        "engine.set=" + json(engine_sets).dump(),
        "--set",
        "engine.stop_timeout_s=1"};
}
std::optional<json> line_of(Subprocess& p, const std::string& type) {
    const auto l = p.wait_line(
        Subprocess::Stream::out,
        [&](const std::string& text) {
            const json j = json::parse(text, nullptr, false);
            return j.is_object() && j.value("type", "") == type;
        },
        Subprocess::Clock::now() + Subprocess::default_timeout());
    if (!l) {
        return std::nullopt;
    }
    return json::parse(l->text);
}

}  // namespace

TEST_SUITE("run") {
    TEST_CASE("Shutdown (in process)") {
        SUBCASE("a Request within the grace completes; stdin EOF, no cancel; exit 0") {
            InProcess s({"server.shutdown_grace_s=1"}, {script(rules)});
            wait_healthy(s.port());
            TestClient c(s.port());
            c.send(post("short"));
            s.wait_sent("generate");
            s.signals().raise(SIGTERM);
            s.wait_log("shutdown");
            TestClient refused(s.port());
            CHECK((!refused.connected() || refused.wait_closed(1s) != ttiom::test::server::Closed::open));
            const auto r = c.read_response();
            CHECK(r.status == 200);
            const auto [code, at] = s.wait_exit();
            CHECK(code == 0);
            CHECK(s.sent("cancel").empty());
            const auto exits = s.logs("engine_exit");
            REQUIRE(exits.size() == 1);
            CHECK(exits[0]["exit"] == 0);
            const auto shutdown = s.logs("shutdown");
            REQUIRE(shutdown.size() == 2);
            CHECK(shutdown[0]["phase"] == "signal");
            CHECK(shutdown[0]["signal"] == "SIGTERM");
            CHECK(shutdown[0]["running"] == 1);
            CHECK(shutdown[0]["queued"] == 0);
            CHECK(shutdown[1]["phase"] == "cancel");
            CHECK(shutdown[1]["cancelled"] == 0);
        }
        SUBCASE("a Request longer than the grace: one cancel and engine_restarting at the grace") {
            InProcess s({"server.shutdown_grace_s=0.5"}, {script(rules)});
            wait_healthy(s.port());
            TestClient c(s.port());
            c.send(post("long"));
            s.wait_sent("generate");
            const auto signalled = Clock::now();
            s.signals().raise(SIGINT);
            const auto r = c.read_response();
            const double at = ms_since(signalled);
            CHECK(r.status == 503);
            CHECK(ttiom::test::server::error_code(r) == "engine_restarting");
            CHECK(at >= 500);
            CHECK(at < 500 + slack_s(0.15) * 1000);
            const auto [code, exited] = s.wait_exit();
            CHECK(code == 0);
            CHECK(s.sent("cancel").size() == 1);
            const auto shutdown = s.logs("shutdown");
            REQUIRE(shutdown.size() == 2);
            CHECK(shutdown[0]["signal"] == "SIGINT");
            CHECK(shutdown[1]["cancelled"] == 1);
        }
        SUBCASE("a second signal ends the grace at once; later ones are logged only") {
            InProcess s({"server.shutdown_grace_s=10"}, {script(rules)});
            wait_healthy(s.port());
            TestClient c(s.port());
            c.send(post("long"));
            s.wait_sent("generate");
            s.signals().raise(SIGTERM);
            s.wait_log("shutdown");
            std::this_thread::sleep_for(100ms);
            const auto second = Clock::now();
            s.signals().raise(SIGTERM);
            s.signals().raise(SIGINT);
            const auto r = c.read_response();
            CHECK(r.status == 503);
            CHECK(ms_since(second) < slack_s(0.15) * 1000);
            const auto [code, exited] = s.wait_exit();
            CHECK(code == 0);
            const auto shutdown = s.logs("shutdown");
            REQUIRE(shutdown.size() == 4);
            CHECK(shutdown[1]["phase"] == "signal");
            CHECK(shutdown[2]["phase"] == "cancel");
            CHECK(shutdown[3]["phase"] == "signal");
            CHECK(shutdown[3]["signal"] == "SIGINT");
        }
    }

    TEST_CASE("Binary") {
        for (const int sig : {SIGTERM, SIGINT}) {
            CAPTURE(sig);
            Subprocess p(binary_argv({}));
            p.close_stdin();
            const auto listening = line_of(p, "listening");
            REQUIRE(listening);
            const std::string address = listening->at("address");  // NOLINT(bugprone-unchecked-optional-access)
            const auto port = static_cast<std::uint16_t>(std::stoi(address.substr(address.rfind(':') + 1)));
            const auto start = line_of(p, "engine_start");
            REQUIRE(start);
            const pid_t engine = start->at("pid").get<pid_t>();  // NOLINT(bugprone-unchecked-optional-access)
            wait_healthy(port);
            const auto signalled = Subprocess::Clock::now();
            p.signal(sig);
            const auto f = p.finish(Subprocess::Clock::now() + Subprocess::default_timeout());
            REQUIRE_FALSE(f.killed);
            CHECK(f.exit_code == 0);
            CHECK(f.exited - signalled <= slack(2s));
            CHECK(::kill(engine, 0) == -1);
            CHECK(errno == ESRCH);
        }
        {
            Subprocess p(binary_argv({script({{"startup", {{"protocol", 1}}}})}));
            p.close_stdin();
            const auto f = p.finish(Subprocess::Clock::now() + Subprocess::default_timeout());
            REQUIRE_FALSE(f.killed);
            CHECK(f.exit_code == 1);
            bool error = false;
            for (const auto& l : f.out) {
                const json j = json::parse(l.text);
                error = error || (j["type"] == "error" && j["code"] == "engine_protocol_mismatch");
            }
            CHECK(error);
        }
    }
}
