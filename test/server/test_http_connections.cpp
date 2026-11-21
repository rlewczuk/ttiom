// SPDX-License-Identifier: Apache-2.0

// Disconnect detection, the write deadline, the connection cap, stop_accepting() and close_all()
// (003-SERVER/HTTP spec § Interfaces, § Connections and limits).

#include <doctest/doctest.h>

#include <chrono>
#include <memory>
#include <string>
#include <thread>

#include "handler_probe.hpp"
#include "http_fixture.hpp"

using namespace ttiom::test::server;  // NOLINT(google-build-using-namespace): the test's own support
namespace srv = ttiom::server;
using std::chrono::duration;
using std::chrono::milliseconds;
using std::chrono::seconds;

TEST_SUITE("http") {
    TEST_CASE("http: disconnect: wait() sees a close or reset, a wake and its deadline") {
        Probe probe;
        Fixture f(test_settings(), [&](srv::Router& r) { add_wait_route(r, probe); });
        for (const bool reset : {false, true}) {
            CAPTURE(reset);
            probe.reset();
            TestClient c(f.port());
            REQUIRE(c.send("GET /wait HTTP/1.1\r\n\r\n"));
            REQUIRE(probe.wait_entered());
            std::this_thread::sleep_for(milliseconds(20));  // into wait()
            const auto t0 = Clock::now();
            if (reset) {
                c.reset();
            } else {
                c.close();
            }
            REQUIRE(probe.wait_result());
            CHECK(*probe.result == srv::Wake::gone);
            CHECK(duration<double>(probe.returned - t0).count() <= slack_s(0.2));
        }
        {
            probe.reset();
            TestClient c(f.port());  // a half-close is a disconnect too
            REQUIRE(c.send("GET /wait HTTP/1.1\r\n\r\n"));
            REQUIRE(probe.wait_entered());
            c.shutdown_write();
            REQUIRE(probe.wait_result());
            CHECK(*probe.result == srv::Wake::gone);
        }
        {
            probe.reset();
            TestClient c(f.port());
            REQUIRE(c.send("GET /wait HTTP/1.1\r\n\r\n"));
            REQUIRE(probe.wait_entered());
            std::this_thread::sleep_for(milliseconds(20));
            const auto t0 = Clock::now();
            std::thread([w = probe.waker] { w->wake(); }).join();
            REQUIRE(probe.wait_result());
            CHECK(*probe.result == srv::Wake::woken);
            CHECK(duration<double>(probe.returned - t0).count() <= slack_s(0.05));
            CHECK(c.read_response().body == "woken");
            const auto stale = probe.waker;
            stale->wake();  // after the response ended: a no-op

            probe.reset();  // the same connection: the old Waker must not wake this request
            const auto t1 = Clock::now();
            REQUIRE(c.send("GET /wait?0.15 HTTP/1.1\r\n\r\n"));
            REQUIRE(probe.wait_entered());
            CHECK(probe.waker != stale);
            stale->wake();
            REQUIRE(probe.wait_result());
            CHECK(*probe.result == srv::Wake::deadline);
            const double took = duration<double>(probe.returned - t1).count();
            CHECK(took >= 0.14);
            CHECK(took <= 0.15 + slack_s(0.1));
            CHECK(c.read_response().body == "deadline");
        }
        {
            probe.reset();
            TestClient c(f.port());  // pipelined bytes are not a disconnect
            REQUIRE(c.send("GET /wait?0.1 HTTP/1.1\r\n\r\nGET /echo HTTP/1.1\r\n\r\n"));
            REQUIRE(probe.wait_result());
            CHECK(*probe.result == srv::Wake::deadline);
            CHECK(c.read_response().body == "deadline");
            CHECK(c.read_response().status == 200);
        }
    }

    TEST_CASE("http: disconnect: a write to a client that never reads fails within send_timeout_s") {
        Probe probe;
        Fixture f(test_settings(), [&](srv::Router& r) { add_flood_route(r, probe); });
        TestClient c(f.port(), 4096);
        REQUIRE(c.send("GET /flood HTTP/1.1\r\n\r\n"));
        REQUIRE(probe.wait_result());
        CHECK(probe.wrote_false);
        CHECK(probe.failing_write_s >= 0.29);
        CHECK(probe.failing_write_s <= 0.3 + slack_s(0.2));
    }

    TEST_CASE("http: disconnect: close_all() makes a waiting handler see gone") {
        Probe probe;
        Fixture f(test_settings(), [&](srv::Router& r) { add_wait_route(r, probe); });
        TestClient c(f.port());
        REQUIRE(c.send("GET /wait HTTP/1.1\r\n\r\n"));
        REQUIRE(probe.wait_entered());
        const auto t0 = Clock::now();
        f.server().close_all();
        CHECK(seconds_since(t0) < slack_s(1.0));
        REQUIRE(probe.result.has_value());  // close_all joined the handler's thread
        CHECK(*probe.result == srv::Wake::gone);
    }

    TEST_CASE("http: connection cap: a connection over the cap gets 503 and closes; then one is served again") {
        auto s = test_settings();
        s.connections = 2;
        s.header_timeout = duration<double>(3);
        s.idle_timeout = duration<double>(3);
        Fixture f(s);
        auto c1 = std::make_unique<TestClient>(f.port());
        TestClient c2(f.port());
        for (TestClient* c : {c1.get(), &c2}) {
            REQUIRE(c->send("GET /echo HTTP/1.1\r\n\r\n"));
            REQUIRE(c->read_response().status == 200);
        }
        {
            TestClient c3(f.port());
            const auto r = c3.read_response();  // read before sending: the 503 comes unasked
            CHECK(r.status == 503);
            CHECK(r.header("Retry-After") == "1");
            CHECK(r.header("Connection") == "close");
            const auto j = body_json(r);
            CHECK(j["error"]["type"] == "server_error");
            CHECK(j["error"]["code"] == "server_is_overloaded");
            CHECK(c3.wait_closed(slack(seconds(2))) == Closed::eof);
        }
        c1.reset();  // closes; its thread ends at the EOF
        int status = 0;
        const auto until = Clock::now() + slack(seconds(2));
        while (status != 200 && Clock::now() < until) {
            TestClient c4(f.port());
            c4.send("GET /echo HTTP/1.1\r\n\r\n");
            status = c4.read_response().status;
            if (status != 200) {
                std::this_thread::sleep_for(milliseconds(10));
            }
        }
        CHECK(status == 200);
        const auto access = f.wait_log("access", 3);
        bool logged_503 = false;
        for (const auto& a : access) {
            logged_503 = logged_503 || (a.at("status") == 503 && a.at("error_code") == "server_is_overloaded");
        }
        CHECK(logged_503);
    }

    TEST_CASE("http: stop: stop_accepting() refuses connections, closes idle ones, lets a stream finish") {
        Probe probe;
        auto s = test_settings();
        s.idle_timeout = duration<double>(3);
        s.header_timeout = duration<double>(3);
        Fixture f(s, [&](srv::Router& r) {
            r.add("GET", "/stream-after-wait", [&probe](const srv::Request&, srv::Response& w) {
                probe.enter(w);
                probe.done(w.wait(Clock::now() + seconds(10)));
                w.start_chunked(200, "text/plain");
                w.write("still ");
                w.write("served");
                w.finish();
            });
        });
        TestClient idle(f.port());
        REQUIRE(idle.send("GET /echo HTTP/1.1\r\n\r\n"));
        REQUIRE(idle.read_response().status == 200);
        TestClient running(f.port());
        REQUIRE(running.send("GET /stream-after-wait HTTP/1.1\r\n\r\n"));
        REQUIRE(probe.wait_entered());

        f.server().stop_accepting();
        CHECK_FALSE(TestClient(f.port()).connected());
        CHECK(idle.wait_closed(slack(seconds(1))) == Closed::eof);
        probe.waker->wake();
        const auto r = running.read_response();
        CHECK(r.status == 200);
        CHECK(r.complete);
        CHECK(r.body == "still served");
        CHECK(r.header("Connection") == "close");
        CHECK(running.wait_closed(slack(seconds(2))) == Closed::eof);

        const auto t0 = Clock::now();
        f.server().close_all();
        CHECK(seconds_since(t0) < slack_s(1.0));
    }
}
