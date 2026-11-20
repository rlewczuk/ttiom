// SPDX-License-Identifier: Apache-2.0

// Response writers on the wire, byte for byte against literals from RFC 9112's grammar (status line, chunked
// coding) and the SSE wire form (plan decision 4), and handler failures (003-SERVER/HTTP spec § Interfaces).

#include <doctest/doctest.h>

#include <chrono>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "http_fixture.hpp"

using namespace ttiom::test::server;  // NOLINT(google-build-using-namespace): the test's own support
namespace srv = ttiom::server;

namespace {

ClientResponse get(Fixture& f, const std::string& path, const std::string& version = "HTTP/1.1") {
    TestClient c(f.port());
    REQUIRE(c.send("GET " + path + " " + version + "\r\n\r\n"));
    return c.read_response(std::chrono::seconds(3));
}

}  // namespace

TEST_SUITE("http") {
    TEST_CASE("http: writers: send, chunked, SSE, abort and HTTP/1.0 streams on the wire") {
        std::mutex mutex;
        std::vector<Clock::time_point> second_write;
        Fixture f(test_settings(), [&](srv::Router& r) {
            r.add("GET", "/send", [](const srv::Request&, srv::Response& w) {
                CHECK_FALSE(w.headers_sent());
                CHECK(w.send(201, "application/json", "{}", {{"X-Extra", "1"}, {"Retry-After", "3"}}));
                CHECK(w.headers_sent());
            });
            r.add("GET", "/chunked", [&](const srv::Request&, srv::Response& w) {
                CHECK(w.start_chunked(200, "text/plain"));
                CHECK(w.write("first"));
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                {
                    const std::lock_guard<std::mutex> lock(mutex);
                    second_write.push_back(Clock::now());
                }
                CHECK(w.write(""));  // nothing on the wire: an empty chunk would end the body
                CHECK(w.write("second"));
                CHECK(w.finish());
            });
            r.add("GET", "/sse", [](const srv::Request&, srv::Response& w) {
                CHECK(w.start_sse());
                CHECK(w.sse_event("line1\nline2", "message"));
                CHECK(w.sse_comment("ping"));
                CHECK(w.sse_event("{}"));
                CHECK(w.finish());
            });
            r.add("GET", "/abort", [](const srv::Request&, srv::Response& w) {
                CHECK(w.start_chunked(200, "text/plain"));
                CHECK(w.write("x"));
                w.abort();
                CHECK_FALSE(w.write("y"));
            });
        });

        auto r = get(f, "/send");
        CHECK(
            r.raw ==
            "HTTP/1.1 201 Created\r\nContent-Type: application/json\r\nContent-Length: 2\r\nX-Extra: 1\r\n"
            "Retry-After: 3\r\n\r\n{}");

        r = get(f, "/chunked");
        CHECK(
            r.raw ==
            "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nTransfer-Encoding: chunked\r\n\r\n"
            "5\r\nfirst\r\n6\r\nsecond\r\n0\r\n\r\n");
        REQUIRE(r.chunks.size() == 2);
        REQUIRE(second_write.size() == 1);
        CHECK(r.chunks[0].at < second_write[0]);  // on the wire before the next write

        r = get(f, "/sse");
        CHECK(
            r.raw ==
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n"
            "Cache-Control: no-cache\r\n\r\n"
            "28\r\nevent: message\ndata: line1\ndata: line2\n\n\r\n"
            "8\r\n: ping\n\n\r\n"
            "a\r\ndata: {}\n\n\r\n"
            "0\r\n\r\n");

        {
            TestClient c(f.port());
            REQUIRE(c.send("GET /abort HTTP/1.1\r\n\r\n"));
            CHECK(
                c.read_raw(std::chrono::seconds(3)) ==
                "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nTransfer-Encoding: chunked\r\n\r\n1\r\nx\r\n");
        }
        {
            TestClient c(f.port());  // close-delimited on HTTP/1.0
            REQUIRE(c.send("GET /chunked HTTP/1.0\r\n\r\n"));
            CHECK(
                c.read_raw(std::chrono::seconds(3)) ==
                "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nConnection: close\r\n\r\nfirstsecond");
        }
    }

    TEST_CASE("http: writers: misuse is a logic_error and becomes a 500") {
        Fixture f(test_settings(), [](srv::Router& r) {
            r.add("GET", "/write-first", [](const srv::Request&, srv::Response& w) { w.write("x"); });
            r.add("GET", "/twice", [](const srv::Request&, srv::Response& w) {
                w.send(200, "text/plain", "a");
                CHECK_THROWS_AS(w.send(200, "text/plain", "b"), std::logic_error);
                CHECK_THROWS_AS(w.finish(), std::logic_error);
            });
        });
        CHECK(get(f, "/write-first").status == 500);
        const auto r = get(f, "/twice");
        CHECK(r.status == 200);
        CHECK(r.body == "a");
    }

    TEST_CASE("http: handler failures: nothing sent or a throw before the headers is 500; after them, an abort") {
        Fixture f(test_settings(), [](srv::Router& r) {
            r.add("GET", "/nothing", [](const srv::Request&, srv::Response&) {});
            r.add("GET", "/throw", [](const srv::Request&, srv::Response&) { throw std::runtime_error("boom"); });
            r.add("GET", "/throw-int", [](const srv::Request&, srv::Response&) { throw 7; });
            r.add("GET", "/throw-after", [](const srv::Request&, srv::Response& w) {
                w.start_sse();
                w.sse_event("one");
                throw std::runtime_error("late");
            });
            r.add("GET", "/unfinished", [](const srv::Request&, srv::Response& w) {
                w.start_chunked(200, "text/plain");
                w.write("partial");
            });
        });
        for (const char* path : {"/nothing", "/throw", "/throw-int"}) {
            CAPTURE(path);
            TestClient c(f.port());
            REQUIRE(c.send(std::string("GET ") + path + " HTTP/1.1\r\n\r\n"));
            const auto r = c.read_response();
            CHECK(r.status == 500);
            const auto j = body_json(r);
            CHECK(j["error"]["type"] == "server_error");
            CHECK(j["error"]["code"] == "internal_error");
            // A 500 keeps the connection.
            REQUIRE(c.send("GET /echo HTTP/1.1\r\n\r\n"));
            CHECK(c.read_response().status == 200);
        }
        for (const char* path : {"/throw-after", "/unfinished"}) {
            CAPTURE(path);
            const auto r = get(f, path);
            CHECK(r.status == 200);
            CHECK_FALSE(r.complete);
            CHECK(r.closed);
        }
        const auto errors = f.wait_log("error", 4);
        REQUIRE(errors.size() == 4);
        CHECK(errors[0].at("code") == "handler_failed");
        CHECK(errors[0].at("path") == "/nothing");
        CHECK(errors[1].at("message") == "boom");
        CHECK(errors[1].at("method") == "GET");
        CHECK(errors[1].at("conn").is_number());
        CHECK(errors[3].at("message") == "late");
        const auto access = f.wait_log("access", 8);
        REQUIRE(access.size() == 8);
        // An access line is logged after its response is written, so lines of different
        // connections come in any order: match them by path.
        const auto with_path = [&access](const std::string& path) {
            std::vector<nlohmann::json> out;
            for (const auto& a : access) {
                if (a.at("path") == path) {
                    out.push_back(a);
                }
            }
            return out;
        };
        for (const char* path : {"/throw-after", "/unfinished"}) {
            CAPTURE(path);
            const auto lines = with_path(path);
            REQUIRE(lines.size() == 1);
            CHECK(lines[0].at("status") == 200);
            CHECK(lines[0].value("aborted", false));
        }
        for (const char* path : {"/nothing", "/throw", "/throw-int"}) {
            CAPTURE(path);
            const auto lines = with_path(path);
            REQUIRE(lines.size() == 1);
            CHECK(lines[0].at("status") == 500);
            CHECK(lines[0].at("error_code") == "internal_error");
            CHECK_FALSE(lines[0].contains("aborted"));
        }
        const auto echoes = with_path("/echo");
        CHECK(echoes.size() == 3);
        for (const auto& e : echoes) {
            CHECK_FALSE(e.contains("aborted"));
        }
    }
}
