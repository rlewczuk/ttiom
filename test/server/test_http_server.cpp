// SPDX-License-Identifier: Apache-2.0

// The Server end to end over loopback (003-SERVER/HTTP spec): routing, the 404, keep-alive, the listening line.

#include <doctest/doctest.h>

#include <unistd.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "http_fixture.hpp"
#include "server/config.hpp"

using namespace ttiom::test::server;  // NOLINT(google-build-using-namespace): the test's own support

TEST_SUITE("http") {
    TEST_CASE("http: 404 and 426: GET /nope gets the exact error object and the connection stays usable") {
        Fixture f;
        TestClient c(f.port());
        REQUIRE(c.send("GET /nope HTTP/1.1\r\nHost: x\r\n\r\n"));
        const auto r = c.read_response();
        CHECK(r.status == 404);
        CHECK(r.header("Content-Type") == "application/json");
        CHECK(
            r.body ==
            R"js({"error":{"message":"Invalid URL (GET /nope)","type":"invalid_request_error","param":null,"code":"not_found"}})js");
        REQUIRE(c.send("GET /echo HTTP/1.1\r\n\r\n"));
        const auto again = c.read_response();
        CHECK(again.status == 200);
        CHECK(again.body.empty());
    }

    TEST_CASE("http: 404 and 426: Upgrade: websocket gets 426 and close") {
        Fixture f;
        TestClient c(f.port());
        REQUIRE(c.send("GET /echo HTTP/1.1\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\r\n"));
        const auto r = c.read_response();
        CHECK(r.status == 426);
        CHECK(error_code(r) == "websocket_not_supported");
        CHECK(r.header("Connection") == "close");
        CHECK(c.wait_closed(std::chrono::seconds(2)) == Closed::eof);
    }

    TEST_CASE("http: framing: two pipelined requests in one write get two responses in order on one connection") {
        Fixture f;
        TestClient c(f.port());
        REQUIRE(
            c.send("POST /echo HTTP/1.1\r\nContent-Length: 3\r\n\r\none"
                   "POST /echo HTTP/1.1\r\nContent-Length: 3\r\n\r\ntwo"));
        const auto a = c.read_response();
        const auto b = c.read_response();
        CHECK(a.status == 200);
        CHECK(a.body == "one");
        CHECK(b.status == 200);
        CHECK(b.body == "two");
        CHECK(a.raw == "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: 3\r\n\r\none");
    }

    TEST_CASE("http: logs: listening carries the real port") {
        Fixture f;
        const auto lines = f.log_of("listening");
        REQUIRE(lines.size() == 1);
        CHECK(lines[0].at("scheme") == "http");
        CHECK(lines[0].at("address") == "127.0.0.1:" + std::to_string(f.port()));
        CHECK(f.port() != 0);
    }
}

namespace {

namespace srv = ttiom::server;

// A file under TMPDIR, removed with the object.
class TempFile {
public:
    explicit TempFile(const std::string& text) {
        const char* tmp = std::getenv("TMPDIR");  // NOLINT(concurrency-mt-unsafe): nothing sets it meanwhile
        std::string templ = std::string(tmp != nullptr && *tmp != '\0' ? tmp : "/tmp") + "/ttiom-http-XXXXXX";
        const int fd = mkstemp(templ.data());
        REQUIRE(fd >= 0);
        ::close(fd);
        path_ = templ;
        std::ofstream(path_) << text;
    }
    ~TempFile() { std::filesystem::remove(path_); }
    TempFile(const TempFile&) = delete;
    TempFile& operator=(const TempFile&) = delete;
    const std::string& path() const { return path_; }

private:
    std::string path_;
};

srv::Config config_with(const std::vector<std::string>& sets) {
    srv::Config c;
    for (const auto& s : sets) {
        c.apply_set(s);
    }
    c.finish();
    return c;
}

int status_of(Fixture& f, const std::string& bytes) {
    TestClient c(f.port());
    REQUIRE(c.send(bytes));
    return c.read_response().status;
}

}  // namespace

TEST_SUITE("http") {
    TEST_CASE("http: auth: no keys passes; keys from auth.keys and auth.keys_file are checked") {
        {
            Fixture f;
            CHECK(status_of(f, "GET /echo HTTP/1.1\r\n\r\n") == 200);
        }
        const TempFile keys("# a comment\n\n   sk-file-one  \n\t\n#sk-not-a-key\nsk-file-two\r\n");
        const auto settings = srv::http_settings(
            config_with({"auth.keys=[\"sk-inline\"]", "auth.keys_file=" + keys.path(), "limits.connections=7"}));
        CHECK(settings.keys == std::vector<std::string>{"sk-inline", "sk-file-one", "sk-file-two"});
        CHECK(settings.connections == 7);
        CHECK(settings.header_timeout.count() == 10);
        CHECK(settings.access);
        CHECK_FALSE(settings.traffic);
        CHECK(srv::http_settings(config_with({"log.traffic=http"})).traffic);
        CHECK(srv::http_settings(config_with({"log.traffic=all"})).traffic);

        auto s = test_settings();
        s.keys = settings.keys;
        Fixture f(s);
        for (const char* key : {"sk-inline", "sk-file-one", "sk-file-two"}) {
            CAPTURE(key);
            CHECK(status_of(f, std::string("GET /echo HTTP/1.1\r\nAuthorization: Bearer ") + key + "\r\n\r\n") == 200);
        }
        CHECK(status_of(f, "GET /echo HTTP/1.1\r\nAuthorization: bearer sk-inline\r\n\r\n") == 200);
        CHECK(status_of(f, "GET /health HTTP/1.1\r\n\r\n") == 404);  // exempt from auth: no route here

        for (const std::string& auth :
             {std::string(),
              std::string("Authorization: Bearer sk-wrong\r\n"),
              std::string("Authorization: Bearer sk-inlin\r\n"),
              std::string("Authorization: Basic sk-inline\r\n"),
              std::string("Authorization: sk-inline\r\n"),
              std::string("Authorization: Bearer #sk-not-a-key\r\n")}) {
            CAPTURE(auth);
            for (const char* path : {"/echo", "/unknown"}) {
                TestClient c(f.port());
                REQUIRE(c.send(std::string("GET ") + path + " HTTP/1.1\r\n" + auth + "\r\n"));
                const auto r = c.read_response();
                CHECK(r.status == 401);
                const auto j = body_json(r);
                CHECK(j["error"]["type"] == "authentication_error");
                CHECK(j["error"]["code"] == "invalid_api_key");
                // The body is discarded and the connection stays usable.
                REQUIRE(
                    c.send("POST /echo HTTP/1.1\r\nAuthorization: Bearer sk-inline\r\nContent-Length: 2\r\n\r\nok"));
                const auto again = c.read_response();
                CHECK(again.status == 200);
                CHECK(again.body == "ok");
            }
        }
        {
            TestClient c(f.port());  // a 401 with a body to discard, then the next request on the same connection
            REQUIRE(
                c.send("POST /echo HTTP/1.1\r\nContent-Length: 4\r\n\r\nbody"
                       "GET /echo HTTP/1.1\r\nAuthorization: Bearer sk-inline\r\n\r\n"));
            CHECK(c.read_response().status == 401);
            CHECK(c.read_response().status == 200);
        }
    }

    TEST_CASE("http: auth: /health needs no key") {
        auto s = test_settings();
        s.keys = {"sk-1"};
        Fixture f(s, [](srv::Router& r) {
            r.add("GET", "/health", [](const srv::Request&, srv::Response& w) { w.send(200, "text/plain", "ok"); });
        });
        CHECK(status_of(f, "GET /health HTTP/1.1\r\n\r\n") == 200);
        CHECK(status_of(f, "GET /echo HTTP/1.1\r\n\r\n") == 401);
    }

    TEST_CASE("http: auth: an unreadable auth.keys_file is a ConfigError with its key") {
        const auto config = config_with({"auth.keys_file=/nonexistent/ttiom-keys"});
        try {
            (void)srv::http_settings(config);
            FAIL("no ConfigError");
        } catch (const srv::ConfigError& e) {
            CHECK(e.key() == "auth.keys_file");
        }
    }

    TEST_CASE("http: utf-8: invalid bodies get 400 invalid_value with param null; a 4-byte character passes") {
        Fixture f;
        TestClient c(f.port());
        for (const std::string& body :
             {std::string("\xc0\x80"),
              std::string("\xed\xa0\x80"),
              std::string("\xf4\x90\x80\x80"),
              std::string("ab\xe2\x82")}) {
            REQUIRE(
                c.send("POST /echo HTTP/1.1\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body));
            const auto r = c.read_response();
            CHECK(r.status == 400);
            const auto j = body_json(r);
            CHECK(j["error"]["code"] == "invalid_value");
            CHECK(j["error"]["type"] == "invalid_request_error");
            CHECK(j["error"]["param"].is_null());
        }
        const std::string emoji = "\xf0\x9f\x98\x80 \xf4\x8f\xbf\xbf";  // U+1F600, U+10FFFF
        REQUIRE(c.send("POST /echo HTTP/1.1\r\nContent-Length: " + std::to_string(emoji.size()) + "\r\n\r\n" + emoji));
        const auto r = c.read_response();
        CHECK(r.status == 200);
        CHECK(r.body == emoji);
    }

    TEST_CASE("http: routing: captures, a last {name*} with '/', percent-decoding, methods") {
        Fixture f(test_settings(), [](srv::Router& r) {
            const auto params = [](const srv::Request& q, srv::Response& w) {
                nlohmann::json j = nlohmann::json::object();
                for (const auto& [k, v] : q.params) {
                    j[k] = v;
                }
                w.send(200, "application/json", j.dump());
            };
            r.add("GET", "/a/{id}", params);
            r.add("GET", "/a/{id}/b", params);
            r.add("GET", "/m/{id*}", params);
        });
        const auto get = [&](const std::string& path) {
            TestClient c(f.port());
            REQUIRE(c.send("GET " + path + " HTTP/1.1\r\n\r\n"));
            return c.read_response();
        };
        auto r = get("/a/x%20y");
        REQUIRE(r.status == 200);
        CHECK(body_json(r) == nlohmann::json{{"id", "x y"}});
        r = get("/a/7/b?q=1");
        REQUIRE(r.status == 200);
        CHECK(body_json(r) == nlohmann::json{{"id", "7"}});
        r = get("/m/org/model%2Fv1");
        REQUIRE(r.status == 200);
        CHECK(body_json(r) == nlohmann::json{{"id", "org/model/v1"}});
        CHECK(get("/a/").status == 404);     // empty capture
        CHECK(get("/a/x/c").status == 404);  // no such route
        CHECK(get("/a/%zz").status == 404);  // bad escape
        CHECK(get("/m/").status == 404);     // empty rest
        CHECK(get("/a//b").status == 404);   // no normalization
        TestClient c(f.port());
        REQUIRE(c.send("POST /a/1 HTTP/1.1\r\n\r\n"));
        r = c.read_response();
        CHECK(r.status == 404);
        CHECK(body_json(r)["error"]["message"] == "Invalid URL (POST /a/1)");
    }
}
