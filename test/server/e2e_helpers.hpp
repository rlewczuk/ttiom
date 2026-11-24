// SPDX-License-Identifier: Apache-2.0

#pragma once

// The end-to-end helpers of the API tests (CHAT-COMPLETIONS, RESPONSES): one request on a new connection, the
// error checks before and after headers, waiting for /health.

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <thread>

#include <doctest/doctest.h>

#include "http_fixture.hpp"
#include "test_client.hpp"

namespace ttiom::test::server {

using namespace std::chrono_literals;

// JSON text nested n levels: `[` × n then `]` × n. Deep bodies stay text: a deep json value's copy would recurse.
inline std::string nest(std::size_t n) { return std::string(n, '[') + std::string(n, ']'); }

inline std::string request(
    const std::string& method, const std::string& path, const std::string& body, const std::string& extra = "") {
    return method + " " + path + " HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n" + extra +
           "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
}

// One request on a new connection. wait_close: a complete response's `closed` says whether the server closed the
// connection right after it.
inline ClientResponse roundtrip(
    std::uint16_t port, const std::string& bytes, std::chrono::duration<double> timeout = 5s, bool wait_close = false) {
    TestClient c(port);
    REQUIRE(c.connected());
    REQUIRE(c.send(bytes));
    ClientResponse r = c.read_response(slack(timeout));
    if (wait_close && r.complete && !r.closed) {
        r.closed = c.wait_closed(slack(1s)) != Closed::open;
    }
    return r;
}

// One request on a new connection that the client closes after `after`, unanswered.
inline void send_and_close(std::uint16_t port, const std::string& bytes, std::chrono::milliseconds after) {
    TestClient c(port);
    REQUIRE(c.connected());
    REQUIRE(c.send(bytes));
    std::this_thread::sleep_for(after);
}

// An error before any header: status, type, code, param, Retry-After.
inline void check_error(
    const ClientResponse& r,
    int status,
    const std::string& type,
    const std::string& code,
    const std::optional<std::string>& param,
    bool retry_after = false) {
    CAPTURE(r.raw);
    REQUIRE(r.status == status);
    CHECK(r.header("Content-Type") == "application/json");
    const nlohmann::json e = nlohmann::json::parse(r.body).at("error");
    CHECK(e["type"] == type);
    CHECK(e["code"] == code);
    CHECK(e["param"] == (param ? nlohmann::json(*param) : nlohmann::json(nullptr)));
    CHECK(e["message"].is_string());
    if (retry_after) {
        const auto ra = r.header("Retry-After");
        REQUIRE(ra);
        const int seconds = std::stoi(*ra);  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
        CHECK(seconds > 0);
        CHECK(seconds <= 60);
    } else {
        CHECK(!r.header("Retry-After"));
    }
}

// After the headers, non-streaming: 200 chunked, then the connection closed with no complete body.
inline void check_abort(const ClientResponse& r) {
    CAPTURE(r.raw);
    CHECK(r.status == 200);
    CHECK(!r.complete);
    CHECK(r.closed);
}

inline void wait_healthy(std::uint16_t port) {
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

}  // namespace ttiom::test::server
