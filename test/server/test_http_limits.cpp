// SPDX-License-Identifier: Apache-2.0

// Deadlines, the body limit and 100-continue end to end (003-SERVER/HTTP spec § Connections and limits).
// Deadlines are the fixture's 0.2 s; the slacks scale with TTIOM_TEST_TIMEOUT_FACTOR, the deadlines never.

#include <doctest/doctest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <string>
#include <thread>
#include <vector>

#include "http_fixture.hpp"

using namespace ttiom::test::server;  // NOLINT(google-build-using-namespace): the test's own support
using std::chrono::duration;
using std::chrono::milliseconds;

namespace {

constexpr double p_s = 0.2;  // test_settings(): header and idle timeouts
// Mirrors http_server.cpp's body_rate: the body deadline moves on to now + P once body_rate x P bytes arrived since
// its last move (the leftover is dropped).
constexpr double body_rate_Bps = 16 * 1024;

struct Sent {
    Clock::time_point start, end;  // around one TestClient::send
};

struct Schedule {
    bool held;        // every window kept the rate, as seen by the client
    double worst_ms;  // the longest window
};

// Whether a trickled body's schedule guarantees that the server keeps moving the body deadline. s[0] is the header
// send, s[1..n] the n pieces of `piece` bytes. The read that last moved the deadline happened at R >= start[i], i
// the send holding its last byte; the next body_rate x P bytes all arrive by end[i + k], k = ceil(step / piece),
// however TCP splits or merges the sends (or by end[n], the last byte). So every window end[min(i + k, n)] -
// start[i] must be below P - m; the margin m = P/4 covers clock and send granularity.
Schedule schedule_held(const std::vector<Sent>& s, std::size_t piece, double p) {
    const auto k = static_cast<std::size_t>(std::ceil(body_rate_Bps * p / static_cast<double>(piece)));
    const std::size_t n = s.size() - 1;
    double worst_ms = 0;
    for (std::size_t i = 0; i <= n; ++i) {
        const auto window = s[std::min(i + k, n)].end - s[i].start;
        worst_ms = std::max(worst_ms, duration<double, std::milli>(window).count());
    }
    return {worst_ms < (p - p / 4) * 1000, worst_ms};
}

// Best of 5 for a deadline's upper bound. Under CPU oversubscription the accept thread's wake, the connection
// thread's wake after its poll times out and the test thread's wake all add to `took`, and no client-side anchor
// excludes them; a late deadline is late on every attempt (the pattern of test_tls.cpp). `attempt` runs one fresh
// connection, CHECKs everything else itself and returns its `took`.
template <typename Attempt>
void check_upper_bound(const std::string& what, double bound, Attempt attempt) {
    std::string tooks;
    bool in_bound = false;
    for (int i = 0; i < 5 && !in_bound; ++i) {
        const double took = attempt();
        tooks += std::to_string(took) + " ";
        in_bound = took <= bound;
    }
    CAPTURE(what);
    CAPTURE(tooks);
    CHECK(in_bound);
}

}  // namespace

TEST_SUITE("http") {
    TEST_CASE("http: deadlines: the trickle schedule check") {
        // 1311-byte pieces, P = 0.2 s: step 3277 bytes, k = 3, windows must stay below 150 ms.
        const std::size_t piece = 1311;
        const Clock::time_point t0{};
        // Sends of 1 ms, one every `gap` ms, with `extra` ms more after send `after`.
        const auto sched = [&](int n, int gap, int after = -1, int extra = 0) {
            std::vector<Sent> s;
            auto t = t0;
            for (int i = 0; i <= n; ++i) {
                s.push_back({t, t + milliseconds(1)});
                t += milliseconds(gap + (i == after ? extra : 0));
            }
            return s;
        };
        {
            const auto r = schedule_held(sched(30, 20), piece, p_s);
            CHECK(r.held);
            CHECK(r.worst_ms == doctest::Approx(61));  // start[i] to end[i + 3]
        }
        {
            const auto r = schedule_held(sched(30, 20, 5, 130), piece, p_s);  // 150 ms after piece 4 (send 5)
            CHECK_FALSE(r.held);
            CHECK(r.worst_ms == doctest::Approx(191));
        }
        {
            const auto r = schedule_held(sched(30, 20, 0, 100), piece, p_s);  // the header, then 120 ms
            CHECK_FALSE(r.held);
            CHECK(r.worst_ms == doctest::Approx(161));  // only the header's window: start[0] to end[3]
        }
        {
            // The tail: send 29 has fewer than k sends after it; its window ends at end[30].
            const auto r = schedule_held(sched(30, 20, 29, 140), piece, p_s);
            CHECK_FALSE(r.held);
            CHECK(r.worst_ms == doctest::Approx(201));  // start[27] to end[30]
        }
        {
            // A schedule of fewer than k pieces: every window ends at the last byte.
            const auto r = schedule_held(sched(2, 60), piece, p_s);
            CHECK(r.held);
            CHECK(r.worst_ms == doctest::Approx(121));
        }
    }

    TEST_CASE("http: deadlines: partial headers then silence get 408 within the header deadline, then close") {
        Fixture f;
        check_upper_bound("partial headers", p_s + slack_s(0.1), [&] {
            const auto t0 = Clock::now();
            TestClient c(f.port());
            REQUIRE(c.send("GET /echo HTTP/1.1\r\nX-Partial: "));
            const auto r = c.read_response(std::chrono::seconds(2));
            const double took = seconds_since(t0);
            CHECK(r.status == 408);
            CHECK(error_code(r) == "request_timeout");
            CHECK(took >= p_s - 0.01);
            CHECK(c.wait_closed(slack(std::chrono::seconds(2))) == Closed::eof);
            return took;
        });
    }

    TEST_CASE("http: deadlines: a silent new connection and an idle keep-alive one close silently") {
        Fixture f;
        check_upper_bound("silent new connection", p_s + slack_s(0.1), [&] {
            const auto t0 = Clock::now();
            TestClient c(f.port());
            CHECK(c.read_raw(std::chrono::seconds(2)).empty());  // EOF, no bytes
            const double took = seconds_since(t0);
            CHECK(took >= p_s - 0.01);
            return took;
        });
        // The idle deadline starts after the server wrote the 200, so before the client read it: the lower bound runs
        // from before the request's send, the upper bound from after the response's read.
        check_upper_bound("idle keep-alive", p_s + slack_s(0.1), [&] {
            TestClient c(f.port());
            const auto t_sent = Clock::now();
            REQUIRE(c.send("GET /echo HTTP/1.1\r\n\r\n"));
            REQUIRE(c.read_response().status == 200);
            const auto t0 = Clock::now();
            CHECK(c.read_raw(std::chrono::seconds(2)).empty());
            const auto closed = Clock::now();
            CHECK(duration<double>(closed - t_sent).count() >= p_s - 0.01);
            return duration<double>(closed - t0).count();
        });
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
        // 64 KiB/s over 3 P. A client stall (a descheduled test thread) can break the rate the server sees; only an
        // attempt whose schedule held, as the client timed it, must complete. A broken one is retried.
        bool held = false;
        for (int attempt = 0; attempt < 5 && !held; ++attempt) {
            TestClient c(f.port());
            const std::size_t piece = 1311;  // 64 KiB/s in 20 ms steps
            const int pieces = 30;           // 0.6 s = 3 P
            std::vector<Sent> sent;
            const auto timed_send = [&](const std::string& bytes) {
                const auto start = Clock::now();
                const bool ok = c.send(bytes);
                sent.push_back({start, Clock::now()});
                return ok;
            };
            REQUIRE(
                timed_send("POST /echo HTTP/1.1\r\nContent-Length: " + std::to_string(piece * pieces) + "\r\n\r\n"));
            for (int i = 0; i < pieces; ++i) {
                REQUIRE(timed_send(std::string(piece, 'b')));
                std::this_thread::sleep_for(milliseconds(20));
            }
            const auto r = c.read_response(std::chrono::seconds(2));
            const Schedule sch = schedule_held(sent, piece, p_s);
            held = sch.held;
            if (held) {
                CHECK(r.status == 200);
                CHECK(r.body.size() == piece * pieces);
            } else {
                CHECK((r.status == 200 || r.status == 408));
                MESSAGE(
                    "attempt ",
                    attempt,
                    ": the client broke the schedule (worst window ",
                    sch.worst_ms,
                    " ms), got ",
                    r.status,
                    "; retrying");
            }
        }
        CHECK(held);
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
