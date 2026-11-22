// SPDX-License-Identifier: Apache-2.0

// The access and traffic lines (003-SERVER/HTTP spec § Logs).

#include <doctest/doctest.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <future>
#include <nlohmann/json.hpp>
#include <string>
#include <thread>
#include <vector>

#include "http_fixture.hpp"

using namespace ttiom::test::server;  // NOLINT(google-build-using-namespace): the test's own support
namespace srv = ttiom::server;
using nlohmann::ordered_json;

namespace {

std::vector<ordered_json> ordered_lines(Fixture& f, const std::string& type) {
    std::vector<ordered_json> out;
    std::istringstream in(f.log_text());
    for (std::string line; std::getline(in, line);) {
        auto j = ordered_json::parse(line);
        if (j.at("type") == type) {
            out.push_back(std::move(j));
        }
    }
    return out;
}

std::vector<std::string> keys_of(const ordered_json& j) {
    std::vector<std::string> keys;
    for (const auto& item : j.items()) {
        keys.push_back(item.key());
    }
    return keys;
}

std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
    return s;
}

void add_log_routes(srv::Router& r) {
    r.add("POST", "/record", [](const srv::Request&, srv::Response& w) {
        auto& a = w.access();
        a.id = "boot-1";
        a.queue_ms = 1.5;
        a.prefill_ms = 2.5;
        a.decode_ms = 3.5;
        a.prompt_tokens = 10;
        a.completion_tokens = 20;
        a.reasoning_tokens = 5;
        a.finish_reason = "stop";
        w.send(200, "text/plain", "recorded");
    });
    r.add("GET", "/events", [](const srv::Request&, srv::Response& w) {
        w.start_sse({{"X-Out", "1"}});
        w.sse_event("one");
        w.sse_event("two\nlines", "named");
        w.finish();
    });
}

}  // namespace

TEST_SUITE("http") {
    TEST_CASE("http: logs: one access line per response with HTTP's fields, then the AccessRecord's") {
        Fixture f(test_settings(), add_log_routes);
        TestClient c(f.port());
        REQUIRE(c.send("GET /echo HTTP/1.1\r\n\r\n"));
        REQUIRE(c.read_response().status == 200);
        REQUIRE(c.send("POST /record?x=1 HTTP/1.1\r\nContent-Length: 0\r\n\r\n"));
        REQUIRE(c.read_response().status == 200);
        REQUIRE(c.send("GET /nope HTTP/1.1\r\n\r\n"));
        REQUIRE(c.read_response().status == 404);
        REQUIRE(c.send("GET /events HTTP/1.1\r\n\r\n"));
        REQUIRE(c.read_response().status == 200);
        // An access line follows its response: wait for the first connection's lines before
        // starting the second, so the lines below keep their order.
        REQUIRE(f.wait_log("access", 4).size() == 4);
        {
            TestClient bad(f.port());
            REQUIRE(bad.send("BROKEN\r\n\r\n"));
            REQUIRE(bad.read_response().status == 400);
        }
        REQUIRE(f.wait_log("access", 5).size() == 5);
        const auto lines = ordered_lines(f, "access");
        REQUIRE(lines.size() == 5);

        const auto& plain = lines[0];
        CHECK(
            keys_of(plain) ==
            std::vector<std::string>{"t", "type", "conn", "method", "path", "status", "client", "scheme", "ms"});
        CHECK(plain.at("method") == "GET");
        CHECK(plain.at("path") == "/echo");
        CHECK(plain.at("status") == 200);
        CHECK(plain.at("client").get<std::string>().rfind("127.0.0.1:", 0) == 0);
        CHECK(plain.at("scheme") == "http");
        CHECK(plain.at("ms").get<double>() >= 0);

        const auto& recorded = lines[1];
        CHECK(
            keys_of(recorded) == std::vector<std::string>{
                                     "t",
                                     "type",
                                     "conn",
                                     "id",
                                     "method",
                                     "path",
                                     "status",
                                     "client",
                                     "scheme",
                                     "ms",
                                     "queue_ms",
                                     "prefill_ms",
                                     "decode_ms",
                                     "prompt_tokens",
                                     "completion_tokens",
                                     "reasoning_tokens",
                                     "finish_reason"});
        CHECK(recorded.at("id") == "boot-1");
        CHECK(recorded.at("path") == "/record");  // the query is not part of it
        CHECK(recorded.at("queue_ms") == 1.5);
        CHECK(recorded.at("prefill_ms") == 2.5);
        CHECK(recorded.at("decode_ms") == 3.5);
        CHECK(recorded.at("prompt_tokens") == 10);
        CHECK(recorded.at("completion_tokens") == 20);
        CHECK(recorded.at("reasoning_tokens") == 5);
        CHECK(recorded.at("finish_reason") == "stop");
        CHECK(recorded.at("conn") == plain.at("conn"));  // one connection

        CHECK(lines[2].at("status") == 404);
        CHECK(lines[2].at("error_code") == "not_found");
        CHECK(lines[3].at("path") == "/events");
        CHECK_FALSE(lines[3].contains("aborted"));
        CHECK(lines[4].at("status") == 400);
        CHECK(lines[4].at("method") == "");
        CHECK(lines[4].at("path") == "");
        CHECK(lines[4].at("conn") != plain.at("conn"));
    }

    TEST_CASE("http: logs: no access lines with log.access false") {
        auto s = test_settings();
        s.access = false;
        Fixture f(s);
        TestClient c(f.port());
        REQUIRE(c.send("GET /echo HTTP/1.1\r\n\r\nGET /nope HTTP/1.1\r\n\r\n"));
        REQUIRE(c.read_response().status == 200);
        REQUIRE(c.read_response().status == 404);
        f.server().close_all();
        CHECK(f.log_of("access").empty());
    }

    TEST_CASE("http: logs: traffic at http holds the request body and each SSE event as sent; none at off") {
        {
            auto s = test_settings();
            s.traffic = true;
            Fixture f(s, add_log_routes);
            TestClient c(f.port());
            REQUIRE(c.send("POST /echo HTTP/1.1\r\nContent-Length: 5\r\nX-In: v\r\n\r\nhello"));
            REQUIRE(c.read_response().status == 200);
            REQUIRE(c.send("GET /events HTTP/1.1\r\n\r\n"));
            REQUIRE(c.read_response().status == 200);
            f.server().close_all();
            const auto t = ordered_lines(f, "traffic");
            REQUIRE(t.size() == 7);
            CHECK(
                keys_of(t[0]) ==
                std::vector<std::string>{"t", "type", "conn", "dir", "method", "path", "headers", "body"});
            CHECK(t[0].at("dir") == "in");
            CHECK(t[0].at("method") == "POST");
            CHECK(t[0].at("path") == "/echo");
            CHECK(t[0].at("body") == "hello");
            CHECK(t[0].at("headers") == ordered_json::parse(R"([["Content-Length","5"],["X-In","v"]])"));
            CHECK(t[1].at("dir") == "out");
            CHECK(t[1].at("status") == 200);
            CHECK(t[1].at("body") == "hello");
            CHECK(
                t[1].at("headers") == ordered_json::parse(R"([["Content-Type","text/plain"],["Content-Length","5"]])"));
            CHECK(t[2].at("dir") == "in");
            CHECK(t[2].at("body") == "");
            CHECK(t[3].at("status") == 200);
            CHECK_FALSE(t[3].contains("body"));
            CHECK(t[3].at("headers").back() == ordered_json::array({"X-Out", "1"}));
            CHECK(t[4].at("data") == "data: one\n\n");
            CHECK(t[5].at("data") == "event: named\ndata: two\ndata: lines\n\n");
            CHECK(t[6].at("end") == "finished");
        }
        {
            Fixture f(test_settings(), add_log_routes);
            TestClient c(f.port());
            REQUIRE(c.send("POST /echo HTTP/1.1\r\nContent-Length: 5\r\n\r\nhello"));
            REQUIRE(c.read_response().status == 200);
            f.server().close_all();
            CHECK(f.log_of("traffic").empty());
        }
    }

    TEST_CASE("http: logs: finish() after a disconnect logs aborted in the access line and the traffic end") {
        auto s = test_settings();
        s.traffic = true;
        std::promise<bool> finished;
        Fixture f(s, [&finished](srv::Router& r) {
            r.add("GET", "/gone-finish", [&finished](const srv::Request&, srv::Response& w) {
                w.start_chunked(200, "text/plain");
                const srv::Wake why = w.wait(Clock::now() + std::chrono::seconds(10));
                const bool ok = w.finish();
                finished.set_value(why == srv::Wake::gone && !ok);
            });
        });
        {
            TestClient c(f.port());
            REQUIRE(c.send("GET /gone-finish HTTP/1.1\r\n\r\n"));
            std::this_thread::sleep_for(std::chrono::milliseconds(50));  // into wait()
        }
        auto done = finished.get_future();
        REQUIRE(done.wait_for(slack(std::chrono::seconds(5))) == std::future_status::ready);
        CHECK(done.get());
        const auto access = f.wait_log("access", 1);
        REQUIRE(access.size() == 1);
        CHECK(access[0].value("aborted", false));
        const auto t = f.log_of("traffic");
        REQUIRE_FALSE(t.empty());
        CHECK(t.back().at("end") == "aborted");
    }

    TEST_CASE("http: logs: a handler that returns without a response after a disconnect logs 499 aborted, no error") {
        std::promise<bool> returned;
        Fixture f(test_settings(), [&returned](srv::Router& r) {
            r.add("GET", "/gone-return", [&returned](const srv::Request&, srv::Response& w) {
                const srv::Wake why = w.wait(Clock::now() + std::chrono::seconds(10));
                returned.set_value(why == srv::Wake::gone);
            });
        });
        {
            TestClient c(f.port());
            REQUIRE(c.send("GET /gone-return HTTP/1.1\r\n\r\n"));
            std::this_thread::sleep_for(std::chrono::milliseconds(50));  // into wait()
        }
        auto done = returned.get_future();
        REQUIRE(done.wait_for(slack(std::chrono::seconds(5))) == std::future_status::ready);
        CHECK(done.get());
        const auto access = f.wait_log("access", 1);
        REQUIRE(access.size() == 1);
        CHECK(access[0].at("status") == 499);
        CHECK(access[0].value("aborted", false));
        CHECK_FALSE(access[0].contains("error_code"));
        CHECK(f.log_of("error").empty());
    }

    TEST_CASE("http: logs: no line ever contains the API key or an Authorization header") {
        auto s = test_settings();
        s.keys = {"sk-logged-never-1"};
        s.traffic = true;
        Fixture f(s, add_log_routes);
        TestClient c(f.port());
        REQUIRE(
            c.send("POST /echo HTTP/1.1\r\nAuthorization: Bearer sk-logged-never-1\r\n"
                   "Proxy-Authorization: Basic cHJveHktc2VjcmV0\r\nContent-Length: 2\r\n\r\nok"));
        REQUIRE(c.read_response().status == 200);
        REQUIRE(c.send("GET /echo HTTP/1.1\r\nAuthorization: Bearer sk-logged-never-2\r\n\r\n"));
        REQUIRE(c.read_response().status == 401);
        REQUIRE(c.send("GET /events HTTP/1.1\r\nauthorization: bearer sk-logged-never-1\r\n\r\n"));
        REQUIRE(c.read_response().status == 200);
        f.server().close_all();
        const std::string text = lower(f.log_text());
        CHECK(text.find("sk-logged-never") == std::string::npos);
        CHECK(f.log_text().find("cHJveHktc2VjcmV0") == std::string::npos);
        CHECK(text.find("authorization") == std::string::npos);
        CHECK(f.log_of("traffic").size() >= 6);
        CHECK(f.log_of("access").size() == 3);
    }
}
