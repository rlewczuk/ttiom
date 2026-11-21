// SPDX-License-Identifier: Apache-2.0

// Request framing end to end (003-SERVER/HTTP spec § Connections and limits, § Statuses; RFC 9112).

#include <doctest/doctest.h>

#include <string>
#include <vector>

#include "http_fixture.hpp"
#include "server/http_parser.hpp"

using namespace ttiom::test::server;  // NOLINT(google-build-using-namespace): the test's own support

namespace {

// The 400 invalid_request, the whole response read, then EOF (the close procedure, not a reset).
void check_bad_request(Fixture& f, const std::string& bytes) {
    CAPTURE(bytes);
    TestClient c(f.port());
    REQUIRE(c.send(bytes));
    const auto r = c.read_response();
    CHECK(r.status == 400);
    CHECK(r.complete);
    CHECK(error_code(r) == "invalid_request");
    CHECK(r.header("Connection") == "close");
    CHECK(c.wait_closed(slack(std::chrono::seconds(2))) == Closed::eof);
}

}  // namespace

TEST_SUITE("http") {
    TEST_CASE("http: framing: Content-Length and chunked bodies reach the handler byte-identical") {
        Fixture f;
        TestClient c(f.port());
        using namespace std::string_literals;
        const std::string body = "h\xc3\xa9llo\r\n\0wor\tld"s;  // the NUL and the bytes after it sent too
        REQUIRE(c.send("POST /echo HTTP/1.1\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body));
        auto r = c.read_response();
        CHECK(r.status == 200);
        CHECK(r.body == body);

        // Extensions ignored, trailers discarded; sizes in either case.
        REQUIRE(
            c.send("POST /echo HTTP/1.1\r\nTransfer-Encoding: Chunked\r\n\r\n"
                   "5;name=value\r\nhello\r\n"
                   "A ; x\r\n, chunked!\r\n"
                   "0\r\nX-Trailer: 1\r\nX-Other: 2\r\n\r\n"));
        r = c.read_response();
        CHECK(r.status == 200);
        CHECK(r.body == "hello, chunked!");

        REQUIRE(c.send("POST /echo HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n"));
        r = c.read_response();
        CHECK(r.status == 200);
        CHECK(r.body.empty());
    }

    TEST_CASE("http: framing: header names match case-insensitively, values OWS-trimmed; LF-only lines") {
        Fixture f;
        TestClient c(f.port());
        REQUIRE(c.send("\r\nGET /inspect?a=1&b HTTP/1.1\r\nX-TeSt: \t value with  spaces \t\r\nHost: h\r\n\r\n"));
        auto r = c.read_response();
        REQUIRE(r.status == 200);
        auto j = body_json(r);
        CHECK(j.at("x_test") == "value with  spaces");
        CHECK(j.at("headers").at(0) == nlohmann::json::array({"X-TeSt", "value with  spaces"}));
        CHECK(j.at("method") == "GET");
        CHECK(j.at("target") == "/inspect?a=1&b");
        CHECK(j.at("path") == "/inspect");
        CHECK(j.at("query") == "a=1&b");
        CHECK(j.at("scheme") == "http");
        CHECK(j.at("client").get<std::string>().rfind("127.0.0.1:", 0) == 0);

        REQUIRE(c.send("POST /inspect HTTP/1.1\nx-test: lf\nContent-Length: 2\n\nok"));
        r = c.read_response();
        REQUIRE(r.status == 200);
        j = body_json(r);
        CHECK(j.at("x_test") == "lf");
        CHECK(j.at("body") == "ok");

        REQUIRE(c.send("POST /echo HTTP/1.1\nTransfer-Encoding: chunked\n\n3\nabc\n0\n\n"));
        r = c.read_response();
        CHECK(r.status == 200);
        CHECK(r.body == "abc");
    }

    TEST_CASE("http: malformed: each gets 400 invalid_request, then close after the whole response") {
        Fixture f;
        const std::vector<std::string> cases = {
            "GARBAGE\r\n\r\n",                                 // bad request line
            "GET  /echo HTTP/1.1\r\n\r\n",                     // two spaces
            "GET /echo HTTP/1.1 extra\r\n\r\n",                // three parts
            "GET /echo\r\n\r\n",                               // no version
            "GET /echo HTTP/1.1\r\nNoColon\r\n\r\n",           // header without ':'
            "GET /echo HTTP/1.1\r\nName : v\r\n\r\n",          // space before ':'
            "GET /echo HTTP/1.1\r\nA: b\r\n  folded\r\n\r\n",  // obs-fold
            "POST /echo HTTP/1.1\r\nContent-Length: 1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n",
            "POST /echo HTTP/1.1\r\nContent-Length: 1\r\nContent-Length: 2\r\n\r\nab",  // two lengths
            "POST /echo HTTP/1.1\r\nContent-Length: abc\r\n\r\n",                       // non-numeric
            "POST /echo HTTP/1.1\r\nContent-Length: 5, 5\r\n\r\nhello",                 // a list
            "POST /echo HTTP/1.1\r\nContent-Length: -1\r\n\r\n",
            "POST /echo HTTP/1.1\r\nTransfer-Encoding: gzip\r\n\r\n",  // another coding
            "POST /echo HTTP/1.1\r\nTransfer-Encoding: gzip, chunked\r\n\r\n0\r\n\r\n",
            "POST /echo HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\nzz\r\n",  // bad chunk size
            "POST /echo HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n1x\r\na\r\n0\r\n\r\n",
            "POST /echo HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n1000000000000000\r\n",    // 16 hex digits
            "POST /echo HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nabcX\r\n0\r\n\r\n",  // no CRLF after data
            "GET /echo HTTP/2.0\r\n\r\n",                                                       // version
            "GET /echo HTTP/1.2\r\n\r\n",
            "GET http://example.com/echo HTTP/1.1\r\n\r\n",  // absolute-form
            "OPTIONS * HTTP/1.1\r\n\r\n",                    // asterisk-form
            "GET /echo HTTP/1.1\r\nA: b\rc\r\n\r\n",         // bare CR
        };
        for (const auto& bytes : cases) {
            check_bad_request(f, bytes);
        }
    }

    TEST_CASE("http: framing: HTTP/1.0 is served and closed after the response") {
        Fixture f;
        TestClient c(f.port());
        REQUIRE(c.send("POST /echo HTTP/1.0\r\nContent-Length: 2\r\n\r\nhi"));
        const auto r = c.read_response();
        CHECK(
            r.raw == "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: 2\r\nConnection: close\r\n\r\nhi");
        CHECK(c.wait_closed(slack(std::chrono::seconds(2))) == Closed::eof);
    }

    TEST_CASE("http: framing: Connection: close from the client closes after the response") {
        Fixture f;
        TestClient c(f.port());
        REQUIRE(c.send("GET /echo HTTP/1.1\r\nConnection: keep-alive, Close\r\n\r\n"));
        const auto r = c.read_response();
        CHECK(r.status == 200);
        CHECK(r.header("Connection") == "close");
        CHECK(c.wait_closed(slack(std::chrono::seconds(2))) == Closed::eof);
    }

    TEST_CASE("http: header limits: a 65 KiB header block and a 101-field one get 431 and close") {
        Fixture f;
        {
            TestClient c(f.port());
            REQUIRE(c.send("GET /echo HTTP/1.1\r\nX-Big: " + std::string(std::size_t{65} * 1024, 'a') + "\r\n\r\n"));
            const auto r = c.read_response();
            CHECK(r.status == 431);
            CHECK(error_code(r) == "headers_too_large");
            CHECK(c.wait_closed(slack(std::chrono::seconds(2))) == Closed::eof);
        }
        {
            std::string req = "GET /echo HTTP/1.1\r\n";
            for (int i = 0; i < 101; ++i) {
                req += "X-F" + std::to_string(i) + ": v\r\n";
            }
            TestClient c(f.port());
            REQUIRE(c.send(req + "\r\n"));
            const auto r = c.read_response();
            CHECK(r.status == 431);
            CHECK(error_code(r) == "headers_too_large");
            CHECK(c.wait_closed(slack(std::chrono::seconds(2))) == Closed::eof);
        }
        {
            // Leading empty lines count toward the 64 KiB: a CRLF flood gets 431, not a buffer without bound.
            TestClient c(f.port());
            std::string flood;
            for (int i = 0; i < 40 * 1024; ++i) {  // 80 KiB
                flood += "\r\n";
            }
            REQUIRE(c.send(flood));
            const auto r = c.read_response();
            CHECK(r.status == 431);
            CHECK(error_code(r) == "headers_too_large");
            CHECK(c.wait_closed(slack(std::chrono::seconds(2))) == Closed::eof);
        }
        {
            std::string req = "GET /echo HTTP/1.1\r\n";  // exactly 100 fields pass
            for (int i = 0; i < 100; ++i) {
                req += "X-F" + std::to_string(i) + ": v\r\n";
            }
            TestClient c(f.port());
            REQUIRE(c.send(req + "\r\n"));
            CHECK(c.read_response().status == 200);
        }
    }

    TEST_CASE("http: framing: the chunk decoder on split input") {
        namespace http = ttiom::server::http;
        const std::string wire = "4;e=1\r\nWiki\r\n5\r\npedia\r\n0\r\nT: 1\r\n\r\nNEXT";
        // Every split point: the decoder resumes where the previous feed stopped.
        for (std::size_t split = 0; split <= wire.size(); ++split) {
            CAPTURE(split);
            http::ChunkDecoder d;
            std::string buf = wire.substr(0, split), body;
            std::size_t pos = 0;
            auto r = d.feed(buf, pos, body, 1024);
            std::size_t used = pos;
            if (r == http::ChunkDecoder::Result::need_more) {
                buf.erase(0, pos);
                buf += wire.substr(split);
                pos = 0;
                r = d.feed(buf, pos, body, 1024);
                used += pos;
            }
            REQUIRE(r == http::ChunkDecoder::Result::done);
            CHECK(body == "Wikipedia");
            CHECK(wire.substr(used) == "NEXT");
        }
        http::ChunkDecoder d;
        std::string body;
        std::size_t pos = 0;
        CHECK(d.feed("10\r\n", pos, body, 15) == http::ChunkDecoder::Result::too_large);
    }
}
