// SPDX-License-Identifier: Apache-2.0

// build/ttiom-server serving HTTP (003-SERVER/HTTP spec § Scope: app/server_main.cpp).

#include <doctest/doctest.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <csignal>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <vector>

#include "fake_engine_command.hpp"
#include "subprocess.hpp"
#include "test_client.hpp"

using nlohmann::json;
using ttiom::test::Subprocess;
using ttiom::test::server::ClientResponse;
using ttiom::test::server::slack;
using ttiom::test::server::TestClient;

namespace {

Subprocess spawn(const std::vector<std::string>& args) {
    std::vector<std::string> argv{TTIOM_SERVER_BIN};
    argv.insert(argv.end(), args.begin(), args.end());
    return Subprocess(argv);
}

std::vector<json> lines_of(const Subprocess::Finished& f) {
    std::vector<json> out;
    out.reserve(f.out.size());
    for (const auto& l : f.out) {
        out.push_back(json::parse(l.text));
    }
    return out;
}

}  // namespace

TEST_SUITE("http") {
    TEST_CASE("http: binary: ttiom-server listens, answers GET /x with 404 and exits 0 on SIGTERM") {
        Subprocess p(
            {TTIOM_SERVER_BIN,
             "--set",
             "listen.http=127.0.0.1:0",
             "--set",
             ttiom::test::server::fake_engine_command()});
        p.close_stdin();
        const auto line_opt = p.wait_line(
            Subprocess::Stream::out,
            [](const std::string& l) { return l.find("\"listening\"") != std::string::npos; },
            Subprocess::Clock::now() + Subprocess::default_timeout());
        REQUIRE(line_opt.has_value());
        const auto& line = *line_opt;  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
        const json listening = json::parse(line.text);
        CHECK(listening.at("scheme") == "http");
        const std::string address = listening.at("address");
        REQUIRE(address.rfind("127.0.0.1:", 0) == 0);
        const int port = std::stoi(address.substr(10));
        CHECK(port > 0);

        TestClient c(static_cast<std::uint16_t>(port));
        REQUIRE(c.send("GET /x HTTP/1.1\r\nHost: localhost\r\n\r\n"));
        const ClientResponse r = c.read_response();
        CHECK(r.status == 404);
        CHECK(json::parse(r.body)["error"]["code"] == "not_found");

        const auto signalled = Subprocess::Clock::now();
        p.signal(SIGTERM);
        const auto f = p.finish(Subprocess::Clock::now() + Subprocess::default_timeout());
        REQUIRE_FALSE(f.killed);
        CHECK(f.exit_code == 0);
        CHECK(f.exited - signalled <= slack(std::chrono::seconds(1)));
        const auto lines = lines_of(f);
        REQUIRE(lines.size() >= 3);
        CHECK(lines[0].at("type") == "config");
        CHECK(lines[1].at("type") == "listening");
        const auto access =
            std::find_if(lines.begin(), lines.end(), [](const json& j) { return j.at("type") == "access"; });
        REQUIRE(access != lines.end());
        CHECK(access->at("path") == "/x");
    }

    TEST_CASE("http: binary: a port already in use is bind_failed, exit 1") {
        const int holder = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
        REQUIRE(holder >= 0);
        sockaddr_in a{};
        a.sin_family = AF_INET;
        a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
        REQUIRE(::bind(holder, reinterpret_cast<const sockaddr*>(&a), sizeof a) == 0);
        REQUIRE(::listen(holder, 1) == 0);
        socklen_t len = sizeof a;
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
        REQUIRE(::getsockname(holder, reinterpret_cast<sockaddr*>(&a), &len) == 0);
        const std::string address = "127.0.0.1:" + std::to_string(ntohs(a.sin_port));

        auto p = spawn({"--set", "listen.http=" + address});
        p.close_stdin();
        const auto f = p.finish(Subprocess::Clock::now() + Subprocess::default_timeout());
        ::close(holder);
        REQUIRE_FALSE(f.killed);
        CHECK(f.exit_code == 1);
        const auto lines = lines_of(f);
        REQUIRE(lines.size() == 2);
        CHECK(lines[0].at("type") == "config");
        CHECK(lines[1].at("type") == "error");
        CHECK(lines[1].at("code") == "bind_failed");
        CHECK(lines[1].at("address") == address);
        CHECK(lines[1].at("message").get<std::string>().find(address) != std::string::npos);
    }

    TEST_CASE("http: binary: an unreadable auth.keys_file is bad_config, exit 2") {
        auto p = spawn({"--set", "auth.keys_file=/nonexistent/ttiom-keys", "--set", "listen.http=127.0.0.1:0"});
        p.close_stdin();
        const auto f = p.finish(Subprocess::Clock::now() + Subprocess::default_timeout());
        REQUIRE_FALSE(f.killed);
        CHECK(f.exit_code == 2);
        const auto lines = lines_of(f);
        REQUIRE(lines.size() == 2);
        CHECK(lines[1].at("code") == "bad_config");
        CHECK(lines[1].at("key") == "auth.keys_file");
    }
}
