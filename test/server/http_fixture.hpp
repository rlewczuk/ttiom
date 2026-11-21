// SPDX-License-Identifier: Apache-2.0

#pragma once

// An in-process Server on 127.0.0.1:0 with short deadlines, its Log captured, and the test routes.

#include <chrono>
#include <functional>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "server/http_server.hpp"
#include "test_client.hpp"

namespace ttiom::test::server {

namespace srv = ttiom::server;

// A stringbuf whose writes and reads lock: the Log writes from connection threads while a test reads.
class LockedBuf : public std::stringbuf {
public:
    std::string text() {
        const std::lock_guard<std::recursive_mutex> lock(mutex_);
        return str();
    }

protected:
    std::streamsize xsputn(const char* s, std::streamsize n) override {
        const std::lock_guard<std::recursive_mutex> lock(mutex_);
        return std::stringbuf::xsputn(s, n);
    }
    int_type overflow(int_type c) override {
        const std::lock_guard<std::recursive_mutex> lock(mutex_);
        return std::stringbuf::overflow(c);
    }

private:
    std::recursive_mutex mutex_;  // xsputn calls overflow
};

// Deadlines 0.1-0.3 s (the AC's); the rest at the config defaults.
inline srv::HttpSettings test_settings() {
    srv::HttpSettings s;
    s.header_timeout = std::chrono::duration<double>(0.2);
    s.idle_timeout = std::chrono::duration<double>(0.2);
    s.send_timeout = std::chrono::duration<double>(0.3);
    s.connections = 16;
    s.body_bytes = std::int64_t{1024} * 1024;
    return s;
}

// POST/GET /echo: 200 text/plain with the body. GET/POST /inspect: the Request as JSON.
inline void add_test_routes(srv::Router& router) {
    const auto echo = [](const srv::Request& q, srv::Response& r) { r.send(200, "text/plain", q.body); };
    router.add("POST", "/echo", echo);
    router.add("GET", "/echo", echo);
    const auto inspect = [](const srv::Request& q, srv::Response& r) {
        nlohmann::ordered_json h = nlohmann::ordered_json::array();
        for (const auto& [n, v] : q.headers) {
            h.push_back({n, v});
        }
        nlohmann::ordered_json params = nlohmann::ordered_json::object();
        for (const auto& [n, v] : q.params) {
            params[n] = v;
        }
        const auto x = q.header("x-test");
        const nlohmann::ordered_json j{
            {"method", q.method},
            {"target", q.target},
            {"path", q.path},
            {"query", q.query},
            {"params", params},
            {"headers", h},
            {"x_test", x ? nlohmann::ordered_json(std::string(*x)) : nullptr},
            {"body", q.body},
            {"scheme", q.scheme},
            {"client", q.client}};
        r.send(200, "application/json", j.dump());
    };
    router.add("GET", "/inspect", inspect);
    router.add("POST", "/inspect", inspect);
}

class Fixture {
public:
    explicit Fixture(
        srv::HttpSettings settings = test_settings(), const std::function<void(srv::Router&)>& routes = {}) :
        Fixture(std::move(settings), routes, [](srv::Log&) { return std::vector<srv::ListenerSpec>{}; }) {}

    // listeners: made with the Fixture's Log (which outlives the Server); none: one HTTP listener.
    Fixture(
        srv::HttpSettings settings,
        const std::function<void(srv::Router&)>& routes,
        const std::function<std::vector<srv::ListenerSpec>(srv::Log&)>& listeners) :
        os_(&buf_), log_(os_, srv::Level::debug) {
        srv::Router router;
        add_test_routes(router);
        if (routes) {
            routes(router);
        }
        std::vector<srv::ListenerSpec> specs = listeners(log_);
        if (specs.empty()) {
            specs.push_back({"http", srv::ListenAddress{"127.0.0.1", 0}, [](int fd, srv::Deadline) {
                                 return srv::tcp_transport(fd);
                             }});
        }
        server_ = std::make_unique<srv::Server>(log_, std::move(settings), std::move(router), std::move(specs));
        server_->start();
        port_ = server_->bound().at(0).second;
    }
    ~Fixture() { server_->close_all(); }
    Fixture(const Fixture&) = delete;
    Fixture& operator=(const Fixture&) = delete;

    std::uint16_t port() const { return port_; }  // the first listener's
    std::uint16_t port(const std::string& scheme) const {
        for (const auto& [sch, port] : server_->bound()) {
            if (sch == scheme) {
                return port;
            }
        }
        return 0;
    }
    srv::Server& server() { return *server_; }
    std::string log_text() { return buf_.text(); }

    std::vector<nlohmann::json> log_lines() {
        std::vector<nlohmann::json> lines;
        std::istringstream in(log_text());
        for (std::string line; std::getline(in, line);) {
            lines.push_back(nlohmann::json::parse(line));
        }
        return lines;
    }
    std::vector<nlohmann::json> log_of(const std::string& type) {
        std::vector<nlohmann::json> out;
        for (auto& l : log_lines()) {
            if (l.at("type") == type) {
                out.push_back(std::move(l));
            }
        }
        return out;
    }
    // Waits until at least n lines of `type` are logged (they follow the response on the wire).
    std::vector<nlohmann::json> wait_log(
        const std::string& type, std::size_t n, std::chrono::duration<double> timeout = std::chrono::seconds(2)) {
        const auto until = Clock::now() + slack(timeout);
        for (;;) {
            auto lines = log_of(type);
            if (lines.size() >= n || Clock::now() >= until) {
                return lines;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
    }

private:
    LockedBuf buf_;
    std::ostream os_;
    srv::Log log_;
    std::unique_ptr<srv::Server> server_;
    std::uint16_t port_ = 0;
};

inline nlohmann::json body_json(const ClientResponse& r) { return nlohmann::json::parse(r.body); }

inline std::string error_code(const ClientResponse& r) {
    const auto j = nlohmann::json::parse(r.body, nullptr, false);
    if (j.is_discarded() || !j.contains("error") || !j["error"]["code"].is_string()) {
        return "";
    }
    return j["error"]["code"].get<std::string>();
}

}  // namespace ttiom::test::server
