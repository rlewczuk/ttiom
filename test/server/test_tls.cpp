// SPDX-License-Identifier: Apache-2.0

// HTTPS (003-SERVER/TLS spec): TlsContext::load's config errors, the TLS transport under the in-process Server
// over real sockets with a test certificate, and build/ttiom-server with both listeners.

#include <arpa/inet.h>
#include <doctest/doctest.h>
#include <netinet/in.h>
#include <openssl/bio.h>
#include <openssl/pem.h>
#include <openssl/tls1.h>
#include <openssl/x509.h>
#include <openssl/x509v3.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "fake_engine_command.hpp"
#include "handler_probe.hpp"
#include "http_fixture.hpp"
#include "server/config.hpp"
#include "server/tls.hpp"
#include "subprocess.hpp"
#include "temp_dir.hpp"
#include "tls_cert.hpp"

using namespace ttiom::test::server;  // NOLINT(google-build-using-namespace): the test's own support
namespace srv = ttiom::server;
using nlohmann::json;
using std::chrono::duration;
using std::chrono::milliseconds;
using std::chrono::seconds;
using ttiom::test::Subprocess;
using ttiom::test::TempDir;

namespace {

struct X509Free {
    void operator()(X509* x) const { X509_free(x); }
};

// The ConfigError of TlsContext::load as "<key>|<what>", or "" when it loads.
std::string load_error(const std::string& cert, const std::string& key) {
    try {
        (void)srv::TlsContext::load(cert, key);
    } catch (const srv::ConfigError& e) {
        return e.key() + "|" + e.what();
    }
    return "";
}

// A test certificate and the TlsContext loaded from it; the files live as long as this.
struct Tls {
    TempDir dir;
    TestCert cert = make_test_cert(dir);
    srv::TlsContext ctx = srv::TlsContext::load(cert.cert_path, cert.key_path);

    TlsClient client() const { return TlsClient{cert.cert_path}; }
};

// An HTTPS listener (the Fixture's port()), and an HTTP one after it when `http`.
std::function<std::vector<srv::ListenerSpec>(srv::Log&)> tls_listeners(const Tls& tls, bool http = false) {
    return [&tls, http](srv::Log& log) {
        std::vector<srv::ListenerSpec> specs;
        specs.push_back({"https", srv::ListenAddress{"127.0.0.1", 0}, tls.ctx.transport_factory(log)});
        if (http) {
            specs.push_back({"http", srv::ListenAddress{"127.0.0.1", 0}, [](int fd, srv::Deadline) {
                                 return srv::tcp_transport(fd);
                             }});
        }
        return specs;
    };
}

// test_settings() with 5 s header and idle deadlines, for the cases that test neither deadline: the server's
// handshake deadline is accept + header_timeout, and under CPU load a TLS handshake plus the first request's headers
// do not fit 0.2 s (003-SERVER/TLS-FIRST-REQUEST-EPIPE-UNDER-LOAD). Teardown interrupts, so this costs no time.
srv::HttpSettings tls_settings() {
    auto s = test_settings();
    s.header_timeout = duration<double>(5);
    s.idle_timeout = duration<double>(5);
    return s;
}

// A verified client gets GET /echo answered within 2 s (retrying while a closing connection holds the slot).
bool served_soon(const Fixture& f, const Tls& tls) {
    const auto until = Clock::now() + slack(seconds(2));
    for (;;) {
        TestClient c(f.port(), tls.client());
        if (c.connected() && c.send("GET /echo HTTP/1.1\r\n\r\n") && c.read_response().status == 200) {
            return true;
        }
        if (Clock::now() >= until) {
            return false;
        }
        std::this_thread::sleep_for(milliseconds(10));
    }
}

}  // namespace

TEST_SUITE("tls") {
    TEST_CASE("tls: test cert: OpenSSL reads it back with the SAN and the validity window") {
        const TempDir dir;
        const TestCert c = make_test_cert(dir);
        BIO* bio = BIO_new_mem_buf(c.cert_pem.data(), static_cast<int>(c.cert_pem.size()));
        const std::unique_ptr<X509, X509Free> x(PEM_read_bio_X509(bio, nullptr, nullptr, nullptr));
        BIO_free(bio);
        REQUIRE(x != nullptr);
        CHECK(X509_get_version(x.get()) == 2);
        CHECK(X509_check_host(x.get(), "localhost", 0, 0, nullptr) == 1);
        CHECK(X509_check_ip_asc(x.get(), "127.0.0.1", 0) == 1);
        CHECK(X509_check_ip_asc(x.get(), "127.0.0.2", 0) == 0);
        CHECK(X509_cmp_current_time(X509_get0_notBefore(x.get())) < 0);
        CHECK(X509_cmp_current_time(X509_get0_notAfter(x.get())) > 0);
        time_t soon = time(nullptr) - time_t{2} * 3600;
        CHECK(X509_cmp_time(X509_get0_notBefore(x.get()), &soon) > 0);  // not before an hour ago
        time_t later = time(nullptr) + time_t{2} * 24 * 3600;
        CHECK(X509_cmp_time(X509_get0_notAfter(x.get()), &later) < 0);  // about a day
        CHECK(c.key_pem.find("-----BEGIN PRIVATE KEY-----") == 0);
    }

    TEST_CASE("tls: bad config: missing, non-PEM, mismatching and encrypted files are ConfigErrors") {
        const TempDir dir;
        const TestCert c = make_test_cert(dir);
        const TestCert other = make_test_cert(dir, "other");
        CHECK(load_error(c.cert_path, c.key_path).empty());
        const std::string missing = dir.path("missing.crt");
        const std::string not_pem = dir.write("not-pem.crt", "hello, not a certificate\n").string();
        const auto has = [](const std::string& e, const std::string& part) {
            return e.find(part) != std::string::npos;
        };

        std::string e = load_error(missing, c.key_path);
        CHECK(e.rfind("tls.cert|", 0) == 0);
        CHECK(has(e, "cannot read " + missing));
        e = load_error(not_pem, c.key_path);
        CHECK(e.rfind("tls.cert|", 0) == 0);
        CHECK(has(e, "not a PEM certificate"));
        e = load_error(c.cert_path, dir.path("missing.key"));
        CHECK(e.rfind("tls.key|", 0) == 0);
        CHECK(has(e, "cannot read"));
        e = load_error(c.cert_path, not_pem);
        CHECK(e.rfind("tls.key|", 0) == 0);
        CHECK(has(e, "not a PEM private key"));
        e = load_error(c.cert_path, other.key_path);
        CHECK(e.rfind("tls.key|", 0) == 0);
        CHECK(has(e, "does not match tls.cert"));
        e = load_error(c.cert_path, write_encrypted_key(dir, c));
        CHECK(e.rfind("tls.key|", 0) == 0);
        CHECK(has(e, "encrypted keys are not supported"));
    }

    TEST_CASE("tls: https: GET /nope is HTTP's 404 over a verified connection, keep-alive and ALPN http/1.1") {
        const Tls tls;
        Fixture f(tls_settings(), {}, tls_listeners(tls, true));
        TestClient plain(f.port("http"));
        REQUIRE(plain.send("GET /nope HTTP/1.1\r\nHost: x\r\n\r\n"));
        const auto expected = plain.read_response();
        REQUIRE(expected.status == 404);

        TestClient c(f.port("https"), tls.client());
        REQUIRE_MESSAGE(c.connected(), c.tls_error());
        CHECK(c.alpn() == "http/1.1");
        REQUIRE(c.send("GET /nope HTTP/1.1\r\nHost: x\r\n\r\n"));
        const auto r = c.read_response();
        CHECK(r.status == 404);
        CHECK(r.header("Content-Type") == "application/json");
        CHECK(r.body == expected.body);
        CHECK(
            r.body ==
            R"js({"error":{"message":"Invalid URL (GET /nope)","type":"invalid_request_error","param":null,"code":"not_found"}})js");
        REQUIRE(c.send("POST /echo HTTP/1.1\r\nContent-Length: 5\r\n\r\nhello"));
        const auto again = c.read_response();
        CHECK(again.status == 200);
        CHECK(again.body == "hello");
        {
            TestClient strict(f.port("https"), TlsClient{.ca_path = tls.cert.cert_path, .strict_eof = true});
            REQUIRE_MESSAGE(strict.connected(), strict.tls_error());
            REQUIRE(strict.send("GET /echo HTTP/1.1\r\nConnection: close\r\n\r\n"));
            CHECK(strict.read_response().status == 200);
            CHECK(strict.wait_closed(slack(seconds(2))) == Closed::eof);  // a bare FIN would be a reset
            CHECK(strict.close_notify());                                 // close_write() sent it before the FIN
        }

        TestClient old_tls(f.port("https"), TlsClient{.ca_path = tls.cert.cert_path, .max_version = TLS1_1_VERSION});
        CHECK_FALSE(old_tls.connected());  // TLS 1.2 minimum
        CHECK(old_tls.tls_error().rfind("handshake", 0) == 0);

        TestClient h2(f.port("https"), TlsClient{tls.cert.cert_path, "h2"});
        REQUIRE_MESSAGE(h2.connected(), h2.tls_error());
        CHECK(h2.alpn().empty());  // no http/1.1 offered: no ALPN answer
        TestClient none(f.port("https"), TlsClient{tls.cert.cert_path, ""});
        REQUIRE_MESSAGE(none.connected(), none.tls_error());
        CHECK(none.alpn().empty());
    }

    TEST_CASE("tls: both listeners: one request on each, listening and access lines with their schemes") {
        const Tls tls;
        Fixture f(tls_settings(), {}, tls_listeners(tls, true));
        const auto bound = f.server().bound();
        REQUIRE(bound.size() == 2);
        CHECK(bound[0].first == "https");
        CHECK(bound[1].first == "http");
        CHECK(bound[0].second != bound[1].second);
        {
            TestClient c(f.port("https"), tls.client());
            REQUIRE_MESSAGE(c.connected(), c.tls_error());
            REQUIRE(c.send("GET /inspect HTTP/1.1\r\n\r\n"));
            const auto r = c.read_response();
            REQUIRE(r.status == 200);
            CHECK(body_json(r)["scheme"] == "https");
        }
        {
            TestClient c(f.port("http"));
            REQUIRE(c.send("GET /inspect HTTP/1.1\r\n\r\n"));
            const auto r = c.read_response();
            REQUIRE(r.status == 200);
            CHECK(body_json(r)["scheme"] == "http");
        }
        const auto listening = f.log_of("listening");
        REQUIRE(listening.size() == 2);
        CHECK(listening[0].at("scheme") == "https");
        CHECK(listening[0].at("address") == "127.0.0.1:" + std::to_string(bound[0].second));
        CHECK(listening[1].at("scheme") == "http");
        CHECK(listening[1].at("address") == "127.0.0.1:" + std::to_string(bound[1].second));
        const auto access = f.wait_log("access", 2);
        REQUIRE(access.size() == 2);
        // Lines of different connections come in any order.
        std::vector<std::string> schemes{
            access[0].at("scheme").get<std::string>(), access[1].at("scheme").get<std::string>()};
        std::sort(schemes.begin(), schemes.end());
        CHECK(schemes == std::vector<std::string>{"http", "https"});
    }

    TEST_CASE("tls: streaming: 100 SSE events in order then the last-chunk; abort() ends with no last-chunk") {
        const Tls tls;
        Fixture f(
            tls_settings(),
            [](srv::Router& r) {
                r.add("GET", "/sse100", [](const srv::Request&, srv::Response& w) {
                    CHECK(w.start_sse());
                    for (int i = 0; i < 100; ++i) {
                        CHECK(w.sse_event(std::to_string(i)));
                    }
                    CHECK(w.finish());
                });
                r.add("GET", "/abort", [](const srv::Request&, srv::Response& w) {
                    CHECK(w.start_chunked(200, "text/plain"));
                    CHECK(w.write("x"));
                    w.abort();
                });
            },
            tls_listeners(tls));
        {
            TestClient c(f.port(), tls.client());
            REQUIRE_MESSAGE(c.connected(), c.tls_error());
            REQUIRE(c.send("GET /sse100 HTTP/1.1\r\n\r\n"));
            const auto r = c.read_response();
            CHECK(r.status == 200);
            CHECK(r.header("Content-Type") == "text/event-stream");
            CHECK(r.complete);  // the last-chunk came
            std::string expected;
            for (int i = 0; i < 100; ++i) {
                expected += "data: " + std::to_string(i) + "\n\n";
            }
            CHECK(r.body == expected);
            CHECK(r.chunks.size() == 100);
        }
        {
            TestClient c(f.port(), tls.client());
            REQUIRE_MESSAGE(c.connected(), c.tls_error());
            REQUIRE(c.send("GET /abort HTTP/1.1\r\n\r\n"));
            CHECK(
                c.read_raw(seconds(3)) ==
                "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nTransfer-Encoding: chunked\r\n\r\n1\r\nx\r\n");
        }
    }

    TEST_CASE("tls: disconnect: wait() sees a TLS client's close; a client that never reads fails a write") {
        const Tls tls;
        Probe waiting, flood;
        Fixture f(
            tls_settings(),
            [&](srv::Router& r) {
                add_wait_route(r, waiting);
                add_flood_route(r, flood);
            },
            tls_listeners(tls));
        // Best of 3 for each upper bound: under CPU oversubscription the handler thread can wait on a run queue
        // after its poll returns, while it spends <= 1 ms on the CPU
        // (003-SERVER/TLS-DISCONNECT-BOUNDS-FLAKY-UNDER-LOAD).
        {
            std::string wait_tooks;
            bool in_bound = false;
            for (int attempt = 0; attempt < 3 && !in_bound; ++attempt) {
                waiting.reset();
                TestClient c(f.port(), tls.client());
                REQUIRE_MESSAGE(c.connected(), c.tls_error());
                REQUIRE(c.send("GET /wait HTTP/1.1\r\n\r\n"));
                REQUIRE(waiting.wait_entered());
                std::this_thread::sleep_for(milliseconds(20));  // into wait()
                const auto t0 = Clock::now();
                c.close();
                REQUIRE(waiting.wait_result());
                CHECK(waiting.result == srv::Wake::gone);
                const double took = duration<double>(waiting.returned - t0).count();
                wait_tooks += std::to_string(took) + " ";
                in_bound = took <= slack_s(0.2);
            }
            CAPTURE(wait_tooks);
            CHECK(in_bound);
        }
        {
            std::string flood_tooks;
            bool in_bound = false;
            for (int attempt = 0; attempt < 3 && !in_bound; ++attempt) {
                flood.reset();
                TestClient c(f.port(), tls.client(), 4096);
                REQUIRE_MESSAGE(c.connected(), c.tls_error());
                REQUIRE(c.send("GET /flood HTTP/1.1\r\n\r\n"));
                REQUIRE(flood.wait_result());
                CHECK(flood.wrote_false);
                CHECK(flood.failing_write_s >= 0.29);
                flood_tooks += std::to_string(flood.failing_write_s) + " ";
                in_bound = flood.failing_write_s <= 0.3 + slack_s(0.2);
            }
            CAPTURE(flood_tooks);
            CHECK(in_bound);
        }
    }

    TEST_CASE("tls: client: a TestClient write to a peer that closed and reset fails, the process lives") {
        // SIGPIPE at its default, whatever an earlier Subprocess set: a write() to the reset peer would end us.
        struct SigpipeDefault {
            void (*old)(int) = std::signal(SIGPIPE, SIG_DFL);
            ~SigpipeDefault() { std::signal(SIGPIPE, old); }
        } const sigpipe;
        const Tls tls;
        // A one-shot TLS peer, not the Fixture: the Server's close drains for a while and would absorb the writes.
        const int lfd = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
        REQUIRE(lfd >= 0);
        sockaddr_in a{};
        a.sin_family = AF_INET;
        a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        socklen_t len = sizeof a;
        // NOLINTBEGIN(cppcoreguidelines-pro-type-reinterpret-cast)
        REQUIRE(::bind(lfd, reinterpret_cast<const sockaddr*>(&a), sizeof a) == 0);
        REQUIRE(::listen(lfd, 1) == 0);
        REQUIRE(::getsockname(lfd, reinterpret_cast<sockaddr*>(&a), &len) == 0);
        // NOLINTEND(cppcoreguidelines-pro-type-reinterpret-cast)
        std::ostringstream log_text;
        srv::Log log(log_text, srv::Level::debug);
        srv::Io peer_read = srv::Io::failed;
        std::thread peer([&] {
            const int fd = ::accept4(lfd, nullptr, nullptr, SOCK_NONBLOCK | SOCK_CLOEXEC);
            if (fd < 0) {
                return;
            }
            auto t = tls.ctx.transport_factory(log)(fd, Clock::now() + slack(seconds(2)));
            if (t == nullptr) {
                return;
            }
            char buf[64];
            std::size_t got = 0;
            peer_read = t->read(buf, got, Clock::now() + slack(seconds(2)));  // the handshake and the client's "x"
            t.reset();  // a FIN without close_notify; the fd is gone, so the client's next bytes draw an RST
        });
        TestClient c(ntohs(a.sin_port), tls.client());
        const bool sent = c.connected() && c.send("x");
        peer.join();
        ::close(lfd);
        REQUIRE_MESSAGE(c.connected(), c.tls_error());
        REQUIRE(sent);
        REQUIRE(peer_read == srv::Io::ok);
        CHECK(c.wait_closed(slack(seconds(2))) == Closed::eof);
        // The first write after the close draws the RST; the next one fails with EPIPE, a SIGPIPE under write().
        const auto until = Clock::now() + slack(seconds(2));
        bool failed = false;
        while (!failed && Clock::now() < until) {
            failed = !c.send("y");
            std::this_thread::sleep_for(milliseconds(10));
        }
        CHECK(failed);
        CHECK_FALSE(c.send("z"));
    }

    TEST_CASE(
        "tls: connection cap: a client over the cap on HTTPS is closed before the handshake, with no plain-text "
        "bytes") {
        const Tls tls;
        auto s = tls_settings();
        s.connections = 1;
        Fixture f(s, {}, tls_listeners(tls));
        auto holder = std::make_unique<TestClient>(f.port(), tls.client());  // keep-alive, idle: holds the slot
        REQUIRE_MESSAGE(holder->connected(), holder->tls_error());
        REQUIRE(holder->send("GET /echo HTTP/1.1\r\n\r\n"));
        REQUIRE(holder->read_response().status == 200);
        {
            const TestClient verified(f.port(), tls.client());
            CHECK_FALSE(verified.connected());
            CAPTURE(verified.tls_error());
            CHECK(verified.tls_error().find("wrong version number") == std::string::npos);  // not HTTP bytes
        }
        // Silent raw clients, back to back: each is closed with nothing sent, well before the 5 s handshake
        // deadline, so the accept thread never waits on one.
        for (int i = 0; i < 2; ++i) {
            CAPTURE(i);
            const auto t0 = Clock::now();
            TestClient silent(f.port());
            REQUIRE(silent.connected());
            CHECK(silent.read_raw(slack(seconds(1))).empty());
            CHECK(silent.wait_closed(slack(seconds(1))) != Closed::open);
            CHECK(seconds_since(t0) < slack_s(1.0));
        }
        const auto access = f.wait_log("access", 4);  // the holder's 200, then the three 503s
        int overloaded = 0;
        for (const auto& a : access) {
            if (a.at("status") == 503) {
                ++overloaded;
                CHECK(a.at("error_code") == "server_is_overloaded");
                CHECK(a.at("scheme") == "https");
            }
        }
        CHECK(overloaded >= 2);
        holder.reset();
        CHECK(served_soon(f, tls));
    }

    TEST_CASE("tls: handshake failures: silence, plain HTTP and an untrusted cert drop the connection, not the slot") {
        const Tls tls;
        const TempDir other_dir;
        const TestCert other = make_test_cert(other_dir, "other");
        auto s = test_settings();
        s.connections = 1;  // a leaked slot would refuse the next client
        Fixture f(s, {}, tls_listeners(tls));
        // Each probe retries while the slot is still held by the connection before it: then the server closes it
        // with nothing sent, before any TLS. The server's log tells which: a new 503 access line (over the cap) or a
        // new tls_handshake_failed line (the probe reached the handshake).
        const auto until = Clock::now() + slack(seconds(6));  // the silent probes' 4 s, then 2 s for the rest
        struct Seen {
            std::size_t overloaded = 0, failed = 0;
        };
        const auto seen = [&f] {
            Seen n;
            for (const auto& l : f.log_lines()) {
                n.overloaded += l.at("type") == "access" && l.at("status") == 503 ? 1 : 0;
                n.failed += l.at("type") == "tls_handshake_failed" ? 1 : 0;
            }
            return n;
        };
        const auto busy = [&until, &seen](const Seen& before) {
            const auto wait_until = Clock::now() + slack(seconds(2));
            for (;;) {
                const Seen now = seen();
                if (now.overloaded > before.overloaded) {
                    return Clock::now() < until;
                }
                if (now.failed > before.failed || Clock::now() >= wait_until) {
                    return false;
                }
                std::this_thread::sleep_for(milliseconds(2));
            }
        };
        // Best of up to 8 for the upper bound: under CPU oversubscription a thread's wake-up can be ~1 s late, in
        // several probes in a row (003-SERVER/TLS-SILENT-HANDSHAKE-BOUND-STILL-FLAKY); a regression is late in all.
        const auto probe_until = Clock::now() + slack(seconds(4));
        std::string tooks;
        bool in_bound = false;
        for (int attempt = 0; attempt < 8 && !in_bound && Clock::now() < probe_until;) {
            const Seen before = seen();
            TestClient silent(f.port());
            REQUIRE(silent.connected());
            const auto t0 = Clock::now();
            const std::string got = silent.read_raw(slack(seconds(2)));  // until the server closes
            const double took = seconds_since(t0);
            if (busy(before)) {
                continue;
            }
            ++attempt;
            tooks += std::to_string(took) + " ";
            CAPTURE(took);
            CHECK(got.empty());
            CHECK(took >= 0.19);
            in_bound = took <= 0.2 + slack_s(0.1);
        }
        CAPTURE(tooks);
        CHECK(in_bound);
        CHECK(served_soon(f, tls));
        for (;;) {
            const Seen before = seen();
            TestClient plain(f.port());
            REQUIRE(plain.send("GET /echo HTTP/1.1\r\nHost: x\r\n\r\n"));
            const std::string got = plain.read_raw(slack(seconds(2)));  // a TLS alert at most, then the close
            if (busy(before)) {
                continue;
            }
            CHECK(got.find("HTTP/") == std::string::npos);
            CHECK(plain.wait_closed(slack(seconds(1))) != Closed::open);
            break;
        }
        CHECK(served_soon(f, tls));
        for (;;) {
            const Seen before = seen();
            TestClient wrong(f.port(), TlsClient{other.cert_path});
            CHECK_FALSE(wrong.connected());
            if (busy(before)) {
                continue;
            }
            CAPTURE(wrong.tls_error());
            CHECK(wrong.tls_error().find("certificate verify failed") != std::string::npos);
            break;
        }
        CHECK(served_soon(f, tls));

        const auto failed = f.wait_log("tls_handshake_failed", 3);
        REQUIRE(failed.size() >= 3);
        CHECK(failed[0].at("reason") == "timeout");
        for (const auto& l : failed) {
            CHECK(l.at("client").get<std::string>().rfind("127.0.0.1:", 0) == 0);
            CHECK_FALSE(l.at("reason").get<std::string>().empty());
        }
        for (const auto& a : f.log_of("access")) {  // only the served clients' (and a busy slot's 503s)
            if (a.at("status") == 503) {
                CHECK(a.at("error_code") == "server_is_overloaded");
            } else {
                CHECK(a.at("path") == "/echo");
                CHECK(a.at("status") == 200);
            }
        }
    }

    TEST_CASE("tls: stop: close_all() during a TLS stream and during a pending handshake returns within 1 s") {
        const Tls tls;
        {
            // Best of up to 8 for the bound: under CPU oversubscription one thread's wake-up (the accept thread's
            // after stop_fd, or the handler's from its 10 ms tick) can be ~1 s late, while the close path itself
            // takes <= 0.2 ms (003-SERVER/TLS-STOP-CLOSE-ALL-BOUND-UNDER-LOAD); a regression is late in all.
            const auto until = Clock::now() + slack(seconds(4));
            std::ostringstream tooks;  // per attempt: close_all's time (the handler's return), in s
            bool in_bound = false;
            for (int attempt = 0; attempt < 8 && !in_bound && Clock::now() < until; ++attempt) {
                Probe probe;  // close_all() is final for a Server: each attempt has its own Fixture
                Fixture f(
                    tls_settings(),
                    [&probe](srv::Router& r) {
                        r.add("GET", "/forever", [&probe](const srv::Request&, srv::Response& w) {
                            w.start_sse();
                            probe.enter(w);
                            for (int i = 0; i < 2000 && w.sse_event("tick"); ++i) {  // bounded at 20 s
                                std::this_thread::sleep_for(milliseconds(10));
                            }
                            probe.done(srv::Wake::gone);
                        });
                    },
                    tls_listeners(tls));
                TestClient c(f.port(), tls.client());
                REQUIRE_MESSAGE(c.connected(), c.tls_error());
                REQUIRE(c.send("GET /forever HTTP/1.1\r\n\r\n"));
                REQUIRE(probe.wait_entered());
                CHECK(c.read_response(milliseconds(300)).status == 200);
                const auto t0 = Clock::now();
                f.server().close_all();
                const double took = seconds_since(t0);
                REQUIRE(probe.result.has_value());  // close_all joined the handler's thread
                tooks << ' ' << took << " (" << std::chrono::duration<double>(probe.returned - t0).count() << ')';
                in_bound = took < slack_s(1.0);
            }
            CAPTURE(tooks.str());
            CHECK(in_bound);
        }
        {
            auto s = test_settings();
            s.header_timeout = duration<double>(5);  // only the interrupt can end the handshake in time
            Fixture f(s, {}, tls_listeners(tls));
            TestClient silent(f.port());
            REQUIRE(silent.connected());
            std::this_thread::sleep_for(milliseconds(50));  // into SSL_accept
            const auto t0 = Clock::now();
            f.server().close_all();
            CHECK(seconds_since(t0) < slack_s(1.0));
            CHECK(silent.wait_closed(slack(seconds(1))) != Closed::open);
            CHECK(f.log_of("tls_handshake_failed").empty());  // an interrupt is not a failure
        }
    }

    TEST_CASE("tls: binary: ttiom-server with listen.http and listen.https answers on both, exits 0 on SIGTERM") {
        const TempDir dir;
        const TestCert cert = make_test_cert(dir);
        Subprocess p(
            {TTIOM_SERVER_BIN,
             "--set",
             ttiom::test::server::fake_engine_command(),
             "--set",
             "listen.http=127.0.0.1:0",
             "--set",
             "listen.https=127.0.0.1:0",
             "--set",
             "tls.cert=" + cert.cert_path,
             "--set",
             "tls.key=" + cert.key_path});
        p.close_stdin();
        std::vector<json> listening;
        for (const std::string scheme : {"\"http\"", "\"https\""}) {
            const auto line_opt = p.wait_line(
                Subprocess::Stream::out,
                [&scheme](const std::string& l) {
                    return l.find("\"listening\"") != std::string::npos && l.find(scheme) != std::string::npos;
                },
                Subprocess::Clock::now() + Subprocess::default_timeout());
            REQUIRE(line_opt.has_value());
            const auto& line = *line_opt;  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
            listening.push_back(json::parse(line.text));
        }
        std::map<std::string, std::uint16_t> ports;
        for (const auto& l : listening) {
            const std::string address = l.at("address");
            REQUIRE(address.rfind("127.0.0.1:", 0) == 0);
            ports[l.at("scheme")] = static_cast<std::uint16_t>(std::stoi(address.substr(10)));
        }
        REQUIRE(ports.size() == 2);
        {
            TestClient c(ports.at("https"), TlsClient{cert.cert_path});
            REQUIRE_MESSAGE(c.connected(), c.tls_error());
            REQUIRE(c.send("GET /x HTTP/1.1\r\nHost: localhost\r\n\r\n"));
            const auto r = c.read_response();
            CHECK(r.status == 404);
            CHECK(json::parse(r.body)["error"]["code"] == "not_found");
        }
        {
            TestClient c(ports.at("http"));
            REQUIRE(c.send("GET /x HTTP/1.1\r\nHost: localhost\r\n\r\n"));
            CHECK(c.read_response().status == 404);
        }
        const auto signalled = Subprocess::Clock::now();
        p.signal(SIGTERM);
        const auto f = p.finish(Subprocess::Clock::now() + Subprocess::default_timeout());
        REQUIRE_FALSE(f.killed);
        CHECK(f.exit_code == 0);
        CHECK(f.exited - signalled <= slack(seconds(1)));
        std::vector<std::string> schemes;
        for (const auto& l : f.out) {
            const json j = json::parse(l.text);
            if (j.at("type") == "access") {
                schemes.push_back(j.at("scheme"));
            }
        }
        std::sort(schemes.begin(), schemes.end());
        CHECK(schemes == std::vector<std::string>{"http", "https"});
    }

    TEST_CASE("tls: binary: a tls.key not matching tls.cert is bad_config, exit 2") {
        const TempDir dir;
        const TestCert cert = make_test_cert(dir);
        const TestCert other = make_test_cert(dir, "other");
        Subprocess p(
            {TTIOM_SERVER_BIN,
             "--set",
             "listen.https=127.0.0.1:0",
             "--set",
             "tls.cert=" + cert.cert_path,
             "--set",
             "tls.key=" + other.key_path});
        p.close_stdin();
        const auto f = p.finish(Subprocess::Clock::now() + Subprocess::default_timeout());
        REQUIRE_FALSE(f.killed);
        CHECK(f.exit_code == 2);
        REQUIRE(f.out.size() == 2);
        const json e = json::parse(f.out[1].text);
        CHECK(e.at("type") == "error");
        CHECK(e.at("code") == "bad_config");
        CHECK(e.at("key") == "tls.key");
    }
}
