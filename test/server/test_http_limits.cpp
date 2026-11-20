// SPDX-License-Identifier: Apache-2.0

// Deadlines, the body limit and 100-continue end to end (003-SERVER/HTTP spec § Connections and limits).
// Deadlines are the fixture's 0.2 s; the slacks scale with TTIOM_TEST_TIMEOUT_FACTOR, the deadlines never.

#include <doctest/doctest.h>

#include <chrono>
#include <string>
#include <thread>

#include "http_fixture.hpp"

using namespace ttiom::test::server;  // NOLINT(google-build-using-namespace): the test's own support
using std::chrono::duration;
using std::chrono::milliseconds;

namespace {

constexpr double p_s = 0.2;  // test_settings(): header and idle timeouts

double seconds_since(Clock::time_point t) { return duration<double>(Clock::now() - t).count(); }

double slack_s(double s) { return duration<double>(slack(duration<double>(s))).count(); }

}  // namespace

TEST_SUITE("http") {
    TEST_CASE("http: deadlines: partial headers then silence get 408 within the header deadline, then close") {
        Fixture f;
        const auto t0 = Clock::now();
        TestClient c(f.port());
        REQUIRE(c.send("GET /echo HTTP/1.1\r\nX-Partial: "));
        const auto r = c.read_response(std::chrono::seconds(2));
        const double took = seconds_since(t0);
        CHECK(r.status == 408);
        CHECK(error_code(r) == "request_timeout");
        CHECK(took >= p_s - 0.01);
        CHECK(took <= p_s + slack_s(0.1));
        CHECK(c.wait_closed(slack(std::chrono::seconds(2))) == Closed::eof);
    }

    TEST_CASE("http: deadlines: a silent new connection and an idle keep-alive one close silently") {
        Fixture f;
        {
            const auto t0 = Clock::now();
            TestClient c(f.port());
            CHECK(c.read_raw(std::chrono::seconds(2)).empty());  // EOF, no bytes
            const double took = seconds_since(t0);
            CHECK(took >= p_s - 0.01);
            CHECK(took <= p_s + slack_s(0.1));
        }
        {
            TestClient c(f.port());
            REQUIRE(c.send("GET /echo HTTP/1.1\r\n\r\n"));
            REQUIRE(c.read_response().status == 200);
            const auto t0 = Clock::now();
            CHECK(c.read_raw(std::chrono::seconds(2)).empty());
            const double took = seconds_since(t0);
            CHECK(took >= p_s - 0.02);
            CHECK(took <= p_s + slack_s(0.1));
        }
    }

    TEST_CASE("http: deadlines: a body trickled below 16 KiB/s x P gets 408; 4x that rate over 3 P completes") {
        Fixture f;
        {
            TestClient c(f.port());
            REQUIRE(c.send("POST /echo HTTP/1.1\r\nContent-Length: 100000\r\n\r\n"));
            // 2 KB/s, far below 16 KiB/s: the body deadline (P after the headers) is never moved on.
            const auto t0 = Clock::now();
            for (int i = 0; i < 10 && seconds_since(t0) < 2 * p_s; ++i) {
                c.send(std::string(100, 'a'));
                std::this_thread::sleep_for(milliseconds(50));
            }
            const auto r = c.read_response(std::chrono::seconds(2));
            CHECK(r.status == 408);
            CHECK(error_code(r) == "request_timeout");
        }
        {
            TestClient c(f.port());
            const std::size_t piece = 1311;  // 64 KiB/s in 20 ms steps
            const int pieces = 30;           // 0.6 s = 3 P
            REQUIRE(c.send("POST /echo HTTP/1.1\r\nContent-Length: " + std::to_string(piece * pieces) + "\r\n\r\n"));
            for (int i = 0; i < pieces; ++i) {
                REQUIRE(c.send(std::string(piece, 'b')));
                std::this_thread::sleep_for(milliseconds(20));
            }
            const auto r = c.read_response(std::chrono::seconds(2));
            CHECK(r.status == 200);
            CHECK(r.body.size() == piece * pieces);
        }
    }

    TEST_CASE("http: body limit: 413 by Content-Length unread, 413 while de-chunking, exactly the limit passes") {
        auto s = test_settings();
        s.body_bytes = 1024;
        Fixture f(s);
        {
            TestClient c(f.port());
            const auto t0 = Clock::now();
            REQUIRE(c.send("POST /echo HTTP/1.1\r\nContent-Length: 1025\r\n\r\n"));  // no body sent
            const auto r = c.read_response(std::chrono::seconds(2));
            CHECK(seconds_since(t0) < p_s);  // not waiting for the body
            CHECK(r.status == 413);
            CHECK(r.complete);
            CHECK(error_code(r) == "request_too_large");
            CHECK(c.wait_closed(slack(std::chrono::seconds(2))) == Closed::eof);  // no reset
        }
        {
            TestClient c(f.port());
            REQUIRE(c.send("POST /echo HTTP/1.1\r\nContent-Length: 1025\r\n\r\n" + std::string(1025, 'x')));
            const auto r = c.read_response(std::chrono::seconds(2));
            CHECK(r.status == 413);
            CHECK(c.wait_closed(slack(std::chrono::seconds(2))) == Closed::eof);
        }
        {
            TestClient c(f.port());
            REQUIRE(c.send(
                "POST /echo HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n3e8\r\n" + std::string(1000, 'x') +
                "\r\n19\r\n" + std::string(25, 'y') + "\r\n0\r\n\r\n"));
            const auto r = c.read_response(std::chrono::seconds(2));
            CHECK(r.status == 413);
            CHECK(error_code(r) == "request_too_large");
            CHECK(c.wait_closed(slack(std::chrono::seconds(2))) == Closed::eof);
        }
        {
            TestClient c(f.port());
            const std::string body(1024, 'z');
            REQUIRE(c.send("POST /echo HTTP/1.1\r\nContent-Length: 1024\r\n\r\n" + body));
            auto r = c.read_response();
            CHECK(r.status == 200);
            CHECK(r.body == body);
            REQUIRE(c.send(
                "POST /echo HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n200\r\n" + body.substr(512) + "\r\n200\r\n" +
                body.substr(512) + "\r\n0\r\n\r\n"));
            r = c.read_response();
            CHECK(r.status == 200);
            CHECK(r.body == body);
        }
    }

    TEST_CASE("http: body limit: Expect: 100-continue gets 100 Continue then the response; over the limit 413") {
        auto s = test_settings();
        s.body_bytes = 1024;
        Fixture f(s);
        {
            TestClient c(f.port());
            REQUIRE(c.send("POST /echo HTTP/1.1\r\nContent-Length: 5\r\nExpect: 100-continue\r\n\r\n"));
            const auto cont = c.read_response();
            CHECK(cont.status == 100);
            CHECK(cont.raw == "HTTP/1.1 100 Continue\r\n\r\n");
            REQUIRE(c.send("hello"));
            const auto r = c.read_response();
            CHECK(r.status == 200);
            CHECK(r.body == "hello");
        }
        {
            TestClient c(f.port());
            REQUIRE(c.send("POST /echo HTTP/1.1\r\nContent-Length: 2000\r\nExpect: 100-continue\r\n\r\n"));
            const auto r = c.read_response();
            CHECK(r.status == 413);
            CHECK(c.wait_closed(slack(std::chrono::seconds(2))) == Closed::eof);
        }
    }
}
