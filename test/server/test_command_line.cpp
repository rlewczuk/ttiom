// SPDX-License-Identifier: Apache-2.0

// parse_command_line and build_config in-process, then build/ttiom-server's stdout and exit codes
// (003-SERVER/SERVER-BASE spec § Command line and process).

#include <doctest/doctest.h>
#include <stdlib.h>  // mkdtemp

#include <csignal>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

#include "server/command_line.hpp"
#include "server/config.hpp"
#include "spec_keys.hpp"
#include "subprocess.hpp"

using nlohmann::json;
using ttiom::server::build_config;
using ttiom::server::CommandLine;
using ttiom::server::CommandLineError;
using ttiom::server::ConfigOptions;
using ttiom::server::parse_command_line;
using ttiom::server::Source;
using ttiom::test::engine::Subprocess;

namespace {

CommandLine parse(std::vector<std::string> args) {
    args.insert(args.begin(), "ttiom-server");
    std::vector<char*> argv;
    argv.reserve(args.size() + 1);
    for (auto& a : args) {
        argv.push_back(a.data());
    }
    argv.push_back(nullptr);
    return parse_command_line(static_cast<int>(args.size()), argv.data());
}

std::string parse_error(const std::vector<std::string>& args) {
    try {
        (void)parse(args);
    } catch (const CommandLineError& e) {
        return e.what();
    }
    FAIL("no CommandLineError for " << json(args).dump());
    return "";
}

class TempDir {
public:
    TempDir() {
        const char* tmp = std::getenv("TMPDIR");  // NOLINT(concurrency-mt-unsafe): nothing sets it meanwhile
        std::string templ = std::string(tmp != nullptr && *tmp != '\0' ? tmp : "/tmp") + "/ttiom-server-XXXXXX";
        if (mkdtemp(templ.data()) == nullptr) {
            throw std::runtime_error("mkdtemp " + templ);
        }
        path_ = templ;
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path_, ec);
    }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;

    std::string write(const std::string& name, const std::string& text) const {
        const auto p = path_ / name;
        std::ofstream(p) << text;
        return p.string();
    }

private:
    std::filesystem::path path_;
};

struct Run {
    int exit_code = 0;
    std::vector<std::string> out;
};

Run run_server(const std::vector<std::string>& args) {
    std::vector<std::string> argv{TTIOM_SERVER_BIN};
    argv.insert(argv.end(), args.begin(), args.end());
    Subprocess p(argv);
    p.close_stdin();
    const auto f = p.finish(Subprocess::Clock::now() + Subprocess::default_timeout());
    REQUIRE_FALSE(f.killed);
    Run r{f.exit_code, {}};
    for (const auto& line : f.out) {
        r.out.push_back(line.text);
    }
    return r;
}

// Runs the server until its listening line, then SIGTERM.
Run run_server_until_listening(const std::vector<std::string>& args) {
    std::vector<std::string> argv{TTIOM_SERVER_BIN};
    argv.insert(argv.end(), args.begin(), args.end());
    Subprocess p(argv);
    p.close_stdin();
    const auto listening = p.wait_line(
        Subprocess::Stream::out,
        [](const std::string& l) { return l.find("\"listening\"") != std::string::npos; },
        Subprocess::Clock::now() + Subprocess::default_timeout());
    CHECK(listening.has_value());
    p.signal(SIGTERM);
    const auto f = p.finish(Subprocess::Clock::now() + Subprocess::default_timeout());
    REQUIRE_FALSE(f.killed);
    Run r{f.exit_code, {}};
    for (const auto& line : f.out) {
        r.out.push_back(line.text);
    }
    return r;
}

// Exit 2 with exactly one stdout line, {"t",…,"type":"error","code":"bad_config",…}; returns it.
json bad_config(const std::vector<std::string>& args) {
    const Run r = run_server(args);
    CHECK(r.exit_code == 2);
    REQUIRE(r.out.size() == 1);
    const json e = json::parse(r.out[0]);
    CHECK(e.at("type") == "error");
    CHECK(e.at("code") == "bad_config");
    CHECK(e.at("t").is_number());
    return e;
}

}  // namespace

TEST_SUITE("config") {
    TEST_CASE("command line: options") {
        const CommandLine c = parse({"--set", "a=1", "--config", "f.json", "--set", "b=2", "--print-config"});
        CHECK(c.config_file == std::filesystem::path("f.json"));
        CHECK(c.sets == std::vector<std::string>{"a=1", "b=2"});
        CHECK(c.print_config);
        CHECK_FALSE(c.help);
        CHECK_FALSE(c.version);
        CHECK(parse({"--help"}).help);
        CHECK(parse({"--version"}).version);
        const CommandLine none = parse({});
        CHECK_FALSE(none.config_file);
        CHECK(none.sets.empty());
    }

    TEST_CASE("command line: each error names its option") {
        CHECK(parse_error({"--config", "a", "--config", "b"}).find("--config") != std::string::npos);
        CHECK(parse_error({"--config"}).find("--config") != std::string::npos);
        CHECK(parse_error({"--set"}).find("--set") != std::string::npos);
        CHECK(parse_error({"--set", "novalue"}).find("novalue") != std::string::npos);
        CHECK(parse_error({"--bogus"}).find("--bogus") != std::string::npos);
        CHECK(parse_error({"stray"}).find("stray") != std::string::npos);
    }

    TEST_CASE("build_config: the file first, then the sets in order, wherever --config stands") {
        const TempDir dir;
        const std::string file = dir.write("c.json", R"({"queue":{"max":3,"timeout_s":2},"model.id":"file-model"})");
        ConfigOptions o;
        o.server_dir = "/x";
        const auto c = build_config(parse({"--set", "queue.max=5", "--set", "queue.max=6", "--config", file}), o);
        CHECK(c.get_int("queue.max") == 6);
        CHECK(c.source("queue.max") == Source::set);
        CHECK(c.get_number("queue.timeout_s") == 2.0);
        CHECK(c.source("queue.timeout_s") == Source::file);
        CHECK(c.get_string("model.id") == "file-model");
        CHECK(c.source("model.id") == Source::file);
        CHECK(c.source("queue.max") == Source::set);
        CHECK(c.source("limits.connections") == Source::default_value);
        CHECK(c.get_strings("engine.command") == std::vector<std::string>{"/x/ttiom"});
    }

    TEST_CASE("ttiom-server --print-config: one config line with every key's default") {
        const Run r = run_server({"--print-config"});
        CHECK(r.exit_code == 0);
        REQUIRE(r.out.size() == 1);
        const json e = json::parse(r.out[0]);
        CHECK(r.out[0].rfind("{\"t\":", 0) == 0);
        CHECK(e.at("type") == "config");
        const auto server_dir = std::filesystem::path(TTIOM_SERVER_BIN).parent_path();
        const auto keys = ttiom::test::server::spec_defaults(server_dir);
        CHECK(e.at("config").size() == keys.size());
        for (const auto& [key, def] : keys) {
            CAPTURE(key);
            CHECK(e.at("config").at(key) == def);
            CHECK(e.at("source").at(key) == "default");
        }
    }

    TEST_CASE("ttiom-server: auth.keys never reach stdout; the startup config line, exit 0") {
        for (const bool print : {true, false}) {
            CAPTURE(print);
            std::vector<std::string> args{"--set", "auth.keys=[\"sk-very-secret\"]", "--set", "queue.max=9"};
            Run r;
            if (print) {
                args.emplace_back("--print-config");
                r = run_server(args);
                REQUIRE(r.out.size() == 1);
            } else {
                // Without --print-config the server serves: stop it with SIGTERM once it listens.
                args.insert(args.end(), {"--set", "listen.http=127.0.0.1:0"});
                r = run_server_until_listening(args);
                REQUIRE(r.out.size() >= 2);
                CHECK(json::parse(r.out[1]).at("type") == "listening");
            }
            CHECK(r.exit_code == 0);
            for (const auto& line : r.out) {
                CHECK(line.find("sk-very-secret") == std::string::npos);
            }
            const json e = json::parse(r.out[0]);
            CHECK(e.at("type") == "config");
            CHECK(e.at("config").at("auth.keys") == json::array({"[redacted]"}));
            CHECK(e.at("config").at("queue.max") == 9);
            CHECK(e.at("source").at("queue.max") == "set");
        }
    }

    TEST_CASE("ttiom-server --version and --help") {
        const Run v = run_server({"--version"});
        CHECK(v.exit_code == 0);
        REQUIRE(v.out.size() == 1);
        const std::string prefix = std::string("ttiom-server ") + TTIOM_PROJECT_VERSION + " ";
        REQUIRE(v.out[0].rfind(prefix, 0) == 0);
        std::string commit = v.out[0].substr(prefix.size());
        if (const auto space = commit.find(' '); space != std::string::npos) {
            CHECK(commit.substr(space) == " dirty");
            commit.resize(space);
        }
        CHECK(commit.size() == 40);
        CHECK(commit.find_first_not_of("0123456789abcdef") == std::string::npos);

        const Run h = run_server({"--help"});
        CHECK(h.exit_code == 0);
        REQUIRE_FALSE(h.out.empty());
        CHECK(h.out[0].find("ttiom-server") != std::string::npos);
    }

    TEST_CASE("ttiom-server: bad config is exit 2 with one bad_config line naming the key or option") {
        const json unknown = bad_config({"--set", "listen.ftp=1"});
        CHECK(unknown.at("key") == "listen.ftp");
        CHECK(unknown.at("message").get<std::string>().find("listen.ftp") != std::string::npos);

        const json no_listener = bad_config({"--set", "listen.http=\"\""});  // a finish() check
        CHECK(no_listener.at("key") == "listen.http");

        const TempDir dir;
        const json not_object = bad_config({"--config", dir.write("c.json", "[1]")});
        CHECK_FALSE(not_object.contains("key"));
        CHECK(not_object.at("message").get<std::string>().rfind("--config: ", 0) == 0);

        const json option = bad_config({"--set", "queue.max"});
        CHECK_FALSE(option.contains("key"));
        CHECK(option.at("message").get<std::string>().find("--set") != std::string::npos);
    }
}
