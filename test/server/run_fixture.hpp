// SPDX-License-Identifier: Apache-2.0

#pragma once

// ttiom::server::run() in process: a test SignalSource and InProcess, the real run() on its own thread with the
// scheduler test route, its Log captured and the engine's transcript read back.

#include <chrono>
#include <condition_variable>
#include <csignal>
#include <deque>
#include <fstream>
#include <mutex>
#include <nlohmann/json.hpp>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <doctest/doctest.h>

#include "fake_engine_command.hpp"
#include "http_fixture.hpp"
#include "scheduler_route.hpp"
#include "server/config.hpp"
#include "server/log.hpp"
#include "server/run.hpp"
#include "temp_dir.hpp"
#include "test_client.hpp"

namespace ttiom::test::server {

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

// run() on its own thread with the test route; the port and the engine's pid once started. transcript false: no
// fake.transcript engine set (build/ttiom rejects that key), so sent() reads nothing. level: the captured Log's.
class InProcess {
public:
    InProcess(
        const std::vector<std::string>& sets,
        const std::vector<std::string>& engine_sets,
        bool transcript = true,
        srv::Level level = srv::Level::info) :
        os_(&buf_), log_(os_, level) {
        using namespace std::chrono_literals;
        config_.apply_set("listen.http=127.0.0.1:0");
        config_.apply_set(fake_engine_command());
        std::vector<std::string> es = engine_sets;
        if (transcript) {
            es.push_back("fake.transcript=" + dir_.path("t.jsonl"));
        }
        config_.apply_set("engine.set=" + nlohmann::json(es).dump());
        config_.apply_set("engine.stop_timeout_s=1");
        for (const auto& s : sets) {
            config_.apply_set(s);
        }
        config_.finish();
        srv::RunHooks hooks;
        hooks.routes = [](srv::Router& r, srv::Scheduler& s) { add_scheduler_test_route(r, s); };
        hooks.started = [this](srv::Server& server, srv::Supervisor& supervisor) {
            const std::lock_guard lock(mutex_);
            port_ = server.bound().at(0).second;
            supervisor_ = &supervisor;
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
    pid_t engine_pid() const { return supervisor_->pid(); }  // the current engine child, or 0
    TestSignals& signals() { return signals_; }
    std::string log_text() { return buf_.text(); }
    std::vector<nlohmann::json> logs(const std::string& type) {
        std::vector<nlohmann::json> r;
        std::istringstream in(buf_.text());
        for (std::string line; std::getline(in, line);) {
            nlohmann::json j = nlohmann::json::parse(line);
            if (j["type"] == type) {
                r.push_back(std::move(j));
            }
        }
        return r;
    }
    void wait_log(const std::string& type, std::size_t n = 1) {
        using namespace std::chrono_literals;
        const auto deadline = Clock::now() + slack(5s);
        while (logs(type).size() < n) {
            REQUIRE_MESSAGE(Clock::now() < deadline, "no " << type << " line:\n" << buf_.text());
            std::this_thread::sleep_for(2ms);
        }
    }
    std::vector<nlohmann::json> sent(const std::string& type) {
        std::vector<nlohmann::json> r;
        std::ifstream in(dir_.path("t.jsonl"));
        for (std::string line; std::getline(in, line);) {
            const nlohmann::json j = nlohmann::json::parse(line, nullptr, false);
            if (j.is_object() && j.contains("line")) {
                const nlohmann::json q = nlohmann::json::parse(j["line"].get<std::string>(), nullptr, false);
                if (q.is_object() && q.value("type", "") == type) {
                    r.push_back(q);
                }
            }
        }
        return r;
    }
    void wait_sent(const std::string& type) {
        using namespace std::chrono_literals;
        const auto deadline = Clock::now() + slack(5s);
        while (sent(type).empty()) {
            REQUIRE_MESSAGE(Clock::now() < deadline, "the engine got no " << type);
            std::this_thread::sleep_for(2ms);
        }
    }
    // The exit code once run() returned, and when.
    std::pair<int, Clock::time_point> wait_exit(std::chrono::duration<double> timeout = std::chrono::seconds(5)) {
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
    srv::Supervisor* supervisor_ = nullptr;
    std::optional<int> exit_;
    Clock::time_point exited_;
    std::thread thread_;
};

}  // namespace ttiom::test::server
