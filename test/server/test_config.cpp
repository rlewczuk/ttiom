// SPDX-License-Identifier: Apache-2.0

// ttiom::server::Config against 003-SERVER/SERVER-BASE's Spec § Keys, in-process, server_dir injected.

#include <doctest/doctest.h>
#include <stdlib.h>  // mkdtemp

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <nlohmann/json.hpp>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "server/config.hpp"
#include "spec_keys.hpp"

using nlohmann::json;
using ttiom::server::Config;
using ttiom::server::ConfigError;
using ttiom::server::ConfigOptions;
using ttiom::server::ListenAddress;
using ttiom::server::parse_listen_address;
using ttiom::server::Source;

namespace {

const std::filesystem::path server_dir = "/opt/ttiom-test/bin";

ConfigOptions options() {
    ConfigOptions o;
    o.server_dir = server_dir;
    return o;
}

// A per-case directory under $TMPDIR, removed with its files at the end of the case.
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

    std::filesystem::path write(const std::string& name, const std::string& text) const {
        const auto p = path_ / name;
        std::ofstream(p) << text;
        return p;
    }

private:
    std::filesystem::path path_;
};

Config finished(const std::vector<std::string>& sets, const std::optional<json>& file = std::nullopt) {
    const TempDir dir;
    Config c(options());
    if (file) {
        c.load_file(dir.write("server.json", file->dump()));
    }
    for (const auto& s : sets) {
        c.apply_set(s);
    }
    c.finish();
    return c;
}

// The ConfigError of a configuration that must fail (at a mutator or at finish()).
ConfigError failure(const std::vector<std::string>& sets, const std::optional<json>& file = std::nullopt) {
    try {
        (void)finished(sets, file);
    } catch (const ConfigError& e) {
        return e;
    }
    FAIL("no ConfigError for " << json(sets).dump() << (file ? " file " + file->dump() : ""));
    return ConfigError("", "");
}

std::string failing_key(const std::vector<std::string>& sets, const std::optional<json>& file = std::nullopt) {
    return failure(sets, file).key();
}

std::vector<std::pair<std::string, json>> spec_defaults() { return ttiom::test::server::spec_defaults(server_dir); }

}  // namespace

TEST_SUITE("config") {
    TEST_CASE("config: every key of spec § Keys has its default, source default") {
        const Config c = finished({});
        for (const auto& [key, def] : spec_defaults()) {
            CAPTURE(key);
            CHECK(c.value(key) == def);
            CHECK(c.source(key) == Source::default_value);
        }
        const json event = json::parse(c.config_event().dump());
        CHECK(event.at("config").size() == spec_defaults().size());
        CHECK(event.at("source").size() == spec_defaults().size());
    }

    TEST_CASE("config: typed getters; numbers are doubles, integers accepted") {
        const Config c = finished({"stream.keepalive_s=0.2", "defaults.temperature=2"});
        CHECK(c.get_string("listen.http") == "127.0.0.1:8080");
        CHECK(c.get_int("queue.max") == 64);
        CHECK(c.get_bool("defaults.thinking"));
        CHECK(c.get_number("stream.keepalive_s") == doctest::Approx(0.2));
        CHECK(c.get_number("defaults.temperature") == 2.0);
        CHECK(c.value("defaults.temperature").is_number_float());
        CHECK(c.get_number("nonstream.keepalive_s") == 60.0);
        CHECK(c.get_string("defaults.effort") == "high");
        CHECK(c.get_string("tls.cert").empty());
        CHECK(c.get_strings("engine.command") == std::vector<std::string>{"/opt/ttiom-test/bin/ttiom"});
        CHECK(c.get_strings("auth.keys").empty());
    }

    TEST_CASE("config: server_dir defaults to the directory of /proc/self/exe") {
        Config c;
        c.finish();
        const auto exe = std::filesystem::read_symlink("/proc/self/exe");
        CHECK(c.get_strings("engine.command") == std::vector<std::string>{(exe.parent_path() / "ttiom").string()});
    }

    TEST_CASE("config: a file with prefixes as nested objects and as dotted names") {
        const json file = {
            {"listen", {{"http", "0.0.0.0:9000"}}},
            {"defaults.max_tokens", {{"chat", 100}}},
            {"defaults", {{"max_tokens.thinking", 200}, {"effort", "max"}}},
            {"log.level", "debug"},
        };
        const Config c = finished({}, file);
        CHECK(c.get_string("listen.http") == "0.0.0.0:9000");
        CHECK(c.get_int("defaults.max_tokens.chat") == 100);
        CHECK(c.get_int("defaults.max_tokens.thinking") == 200);
        CHECK(c.get_string("defaults.effort") == "max");
        CHECK(c.get_string("log.level") == "debug");
        CHECK(c.source("listen.http") == Source::file);
        CHECK(c.source("defaults.max_tokens.chat") == Source::file);
        CHECK(c.source("defaults.max_tokens.max") == Source::default_value);
    }

    TEST_CASE("config: --set values are JSON, else the plain string; sets after the file, in order") {
        const Config c = finished(
            {"model.id=my-model",
             "queue.max=5",
             "defaults.thinking=false",
             "queue.max=7",
             "engine.set=[\"a=1\",\"b=2\"]",
             "listen.http=\"127.0.0.1:1\""},
            json{{"queue", {{"max", 3}}}, {"model", {{"id", "from-file"}}}});
        CHECK(c.get_string("model.id") == "my-model");
        CHECK(c.get_int("queue.max") == 7);
        CHECK_FALSE(c.get_bool("defaults.thinking"));
        CHECK(c.get_strings("engine.set") == std::vector<std::string>{"a=1", "b=2"});
        CHECK(c.get_string("listen.http") == "127.0.0.1:1");
        CHECK(c.source("queue.max") == Source::set);
        CHECK(c.source("model.id") == Source::set);

        const Config f = finished({}, json{{"queue", {{"max", 3}}}});
        CHECK(f.get_int("queue.max") == 3);
        CHECK(f.source("queue.max") == Source::file);
        // "7" is JSON: a number, which a string key refuses; quoted, it is the string.
        CHECK(failing_key({"model.id=7"}) == "model.id");
        CHECK(finished({"model.id=\"7\""}).get_string("model.id") == "7");
        // Only the first '=' splits.
        CHECK(finished({"engine.set=x=y"}).get_strings("engine.set") == std::vector<std::string>{"x=y"});
    }

    TEST_CASE("config: a list key takes a plain string as a one-element list") {
        const Config c =
            finished({"auth.keys=sk-1", "engine.reset_command=/bin/reset"}, json{{"model", {{"aliases", "alias-a"}}}});
        CHECK(c.get_strings("auth.keys") == std::vector<std::string>{"sk-1"});
        CHECK(c.get_strings("engine.reset_command") == std::vector<std::string>{"/bin/reset"});
        CHECK(c.get_strings("model.aliases") == std::vector<std::string>{"alias-a"});
        CHECK(c.value("model.aliases") == json::array({"alias-a"}));
    }

    TEST_CASE("config: wrong types per kind") {
        for (const auto& set : {
                 "defaults.thinking=1",         // boolean
                 "defaults.thinking=\"true\"",  // boolean
                 "queue.max=1.5",               // integer
                 "queue.max=\"5\"",             // integer
                 "stream.keepalive_s=\"15\"",   // number
                 "stream.keepalive_s=true",     // number
                 "model.id=[\"a\"]",            // string
                 "tls.cert=5",                  // path
                 "defaults.effort=5",           // enumeration
                 "listen.http=8080",            // address
                 "auth.keys=5",                 // string list
                 "auth.keys=[1]",               // string list item
                 "engine.command={\"a\":1}",    // string list
             }) {
            CAPTURE(set);
            const std::string s = set;
            const ConfigError e = failure({s});
            CHECK(e.key() == s.substr(0, s.find('=')));
            CHECK(std::string(e.what()).rfind(e.key() + ": ", 0) == 0);
        }
    }

    TEST_CASE("config: range edges") {
        const std::vector<std::string> good = {
            "queue.max=0",
            "queue.max=100000",
            "queue.timeout_s=0",
            "stream.keepalive_s=0.001",
            "defaults.max_tokens.chat=1",
            "defaults.temperature=0",
            "defaults.temperature=2",
            "defaults.top_p=1",
            "defaults.top_p=0.01",
            "limits.connections=1",
            "limits.connections=4096",
            "limits.body_bytes=1",
            "server.shutdown_grace_s=0",
            "engine.reset_command=[]",
            "defaults.effort=minimal",
            "defaults.effort=ultra",
            "log.traffic=all",
            "log.engine=off",
            "responses.dialect=openresponses",
            "listen.https=\"\"",
        };
        for (const auto& s : good) {
            CAPTURE(s);
            // listen.https="" with listen.http default: fine; everything else alone is fine too.
            CHECK_NOTHROW((void)finished({s}));
        }
        const std::vector<std::string> bad = {
            "queue.max=-1",
            "queue.max=100001",
            "queue.timeout_s=-0.5",
            "stream.keepalive_s=0",
            "nonstream.keepalive_s=-1",
            "defaults.max_tokens.chat=0",
            "defaults.max_tokens.max=-5",
            "defaults.temperature=-0.1",
            "defaults.temperature=2.01",
            "defaults.top_p=0",
            "defaults.top_p=1.01",
            "limits.connections=0",
            "limits.connections=4097",
            "limits.body_bytes=0",
            "limits.header_timeout_s=0",
            "limits.idle_timeout_s=0",
            "limits.send_timeout_s=0",
            "engine.startup_timeout_s=0",
            "engine.stop_timeout_s=0",
            "server.shutdown_grace_s=-1",
            "queue.max=18446744073709551615",
            "model.id=\"\"",
            "model.aliases=[\"\"]",
            "auth.keys=[\"a\",\"\"]",
            "engine.command=[]",
            "defaults.effort=extreme",
            "log.level=trace",
            "log.traffic=on",
            "log.engine=some",
            "responses.dialect=anthropic",
        };
        for (const auto& s : bad) {
            CAPTURE(s);
            CHECK(failing_key({s}) == s.substr(0, s.find('=')));
        }
    }

    TEST_CASE("config: unknown keys name the full dotted key") {
        CHECK(failing_key({"listen.ftp=x"}) == "listen.ftp");
        CHECK(failing_key({"nope=1"}) == "nope");
        CHECK(failing_key({"listen=1"}) == "listen");  // a prefix is not a key
        CHECK(failing_key({}, json{{"listen", {{"ftp", "x"}}}}) == "listen.ftp");
        CHECK(failing_key({}, json{{"defaults", {{"max_tokens", {{"min", 1}}}}}}) == "defaults.max_tokens.min");
        CHECK(failing_key({}, json{{"defaults.max_tokens.min", 1}}) == "defaults.max_tokens.min");
        CHECK(failing_key({}, json{{"bogus", {{"a", 1}}}}) == "bogus");
        const ConfigError e = failure({"listen.ftp=x"});
        CHECK(std::string(e.what()) == "listen.ftp: unknown key");
    }

    TEST_CASE("config: --config that is not readable or not one JSON object") {
        const TempDir dir;
        for (const auto& text : {"[1,2]", "{not json", "\"x\""}) {
            CAPTURE(text);
            Config c(options());
            try {
                c.load_file(dir.write("bad.json", text));
                FAIL("no ConfigError");
            } catch (const ConfigError& e) {
                CHECK(e.key().empty());
                CHECK(std::string(e.what()).find("bad.json") != std::string::npos);
            }
        }
        Config c(options());
        CHECK_THROWS_AS(c.load_file(dir.write("x", "") / "missing.json"), ConfigError);
    }

    TEST_CASE("config: finish() checks") {
        CHECK(failing_key({"listen.http=\"\""}) == "listen.http");
        CHECK(failing_key({"listen.https=127.0.0.1:8443"}) == "tls.cert");
        CHECK(failing_key({"listen.https=127.0.0.1:8443", "tls.key=/k"}) == "tls.cert");
        CHECK(failing_key({"listen.https=127.0.0.1:8443", "tls.cert=/c"}) == "tls.key");
        CHECK_NOTHROW((void)finished({"listen.https=127.0.0.1:8443", "tls.cert=/c", "tls.key=/k"}));
        CHECK_NOTHROW((void)finished({"listen.http=\"\"", "listen.https=127.0.0.1:8443", "tls.cert=/c", "tls.key=/k"}));
        CHECK_NOTHROW((void)finished({"tls.cert=/c"}));  // tls.* without listen.https: unused
        const std::vector<std::string> tls = {"tls.cert=/c", "tls.key=/k"};
        const auto with_tls = [&](std::vector<std::string> sets) {
            sets.insert(sets.end(), tls.begin(), tls.end());
            return sets;
        };
        CHECK(failing_key(with_tls({"listen.http=127.0.0.1:8443", "listen.https=127.0.0.1:8443"})) == "listen.https");
        CHECK(failing_key(with_tls({"listen.http=localhost:8443", "listen.https=127.0.0.1:8443"})) == "listen.https");
        CHECK(failing_key(with_tls({"listen.http=[::1]:9", "listen.https=[0:0::1]:9"})) == "listen.https");
        CHECK_NOTHROW((void)finished(with_tls({"listen.http=127.0.0.1:0", "listen.https=127.0.0.1:0"})));
        CHECK_NOTHROW((void)finished(with_tls({"listen.http=127.0.0.1:8443", "listen.https=0.0.0.0:8443"})));
        CHECK(failing_key({"model.aliases=[\"a\",\"a\"]"}) == "model.aliases");
        CHECK(failing_key({"model.aliases=[\"deepseek-v4.1-flash\"]"}) == "model.aliases");
        CHECK_NOTHROW((void)finished({"model.aliases=[\"a\",\"b\"]"}));
        const ConfigError e = failure({"engine.set=[\"a=1\",\"novalue\"]"});
        CHECK(e.key() == "engine.set");
        CHECK(std::string(e.what()).find("novalue") != std::string::npos);
    }

    TEST_CASE("config: listen addresses") {
        const auto parse = [](std::string_view s) {
            const ListenAddress a = parse_listen_address(s);
            return std::make_pair(a.host, a.port);
        };
        CHECK(parse("127.0.0.1:8080") == std::make_pair(std::string("127.0.0.1"), std::uint16_t{8080}));
        CHECK(parse("0.0.0.0:0") == std::make_pair(std::string("0.0.0.0"), std::uint16_t{0}));
        CHECK(parse("[::1]:65535") == std::make_pair(std::string("::1"), std::uint16_t{65535}));
        CHECK(parse("[::]:443") == std::make_pair(std::string("::"), std::uint16_t{443}));
        CHECK(parse("localhost:80") == std::make_pair(std::string("127.0.0.1"), std::uint16_t{80}));
        for (const auto* bad :
             {"127.0.0.1:65536",
              "127.0.0.1",
              "127.0.0.1:",
              "example.com:80",
              "::1:80",
              "[::1]",
              "[::1]80",
              "[127.0.0.1]:80",
              "1.2.3:80",
              "127.0.0.1:-1",
              "127.0.0.1:8o",
              ":80",
              "localhost",
              "[]:80",
              "127.0.0.1:080000"}) {
            CAPTURE(bad);
            CHECK_THROWS_AS((void)parse_listen_address(bad), std::invalid_argument);
            CHECK(failing_key({std::string("listen.http=") + bad}) == "listen.http");
        }
        // Stored as written.
        CHECK(finished({"listen.http=localhost:1"}).get_string("listen.http") == "localhost:1");
    }

    TEST_CASE("config: misuse is std::logic_error") {
        {
            Config c(options());
            CHECK_THROWS_AS((void)c.get_int("queue.max"), std::logic_error);  // before finish()
            c.apply_set("queue.max=1");
            const TempDir dir;
            CHECK_THROWS_AS(c.load_file(dir.write("c.json", "{}")), std::logic_error);  // file after a set
        }
        {
            const TempDir dir;
            Config c(options());
            c.load_file(dir.write("c.json", "{}"));
            CHECK_THROWS_AS(c.load_file(dir.write("c.json", "{}")), std::logic_error);  // twice
        }
        Config c(options());
        c.finish();
        CHECK_THROWS_AS(c.apply_set("queue.max=1"), std::logic_error);
        CHECK_THROWS_AS(c.finish(), std::logic_error);
        CHECK_THROWS_AS((void)c.get_int("nope"), std::logic_error);
        CHECK_THROWS_AS((void)c.value("listen"), std::logic_error);
        CHECK_THROWS_AS((void)c.get_bool("queue.max"), std::logic_error);
        CHECK_THROWS_AS((void)c.get_int("stream.keepalive_s"), std::logic_error);
        CHECK_THROWS_AS((void)c.get_number("queue.max"), std::logic_error);
        CHECK_THROWS_AS((void)c.get_string("auth.keys"), std::logic_error);
        CHECK_THROWS_AS((void)c.get_strings("model.id"), std::logic_error);
        // A ConfigError leaves the object unusable.
        Config broken(options());
        CHECK_THROWS_AS(broken.apply_set("nope=1"), ConfigError);
        CHECK_THROWS_AS(broken.finish(), std::logic_error);
    }

    TEST_CASE("config: the config event redacts auth.keys; the getters return them") {
        const Config c = finished({"auth.keys=[\"sk-secret-1\",\"sk-secret-2\"]", "queue.max=3"});
        CHECK(c.get_strings("auth.keys") == std::vector<std::string>{"sk-secret-1", "sk-secret-2"});
        CHECK(c.value("auth.keys") == json::array({"sk-secret-1", "sk-secret-2"}));
        const auto event = c.config_event();
        const std::string text = event.dump();
        CHECK(text.find("sk-secret") == std::string::npos);
        CHECK(event.at("config").at("auth.keys") == json::array({"[redacted]", "[redacted]"}));
        CHECK(event.at("type") == "config");
        CHECK_FALSE(event.contains("t"));
        CHECK(event.at("version").is_string());
        CHECK(event.at("build").at("ttiom_commit").is_string());
        CHECK(event.at("build").at("ttiom_dirty").is_boolean());
        CHECK(event.at("build").size() == 2);
        CHECK(event.at("config").at("queue.max") == 3);
        CHECK(event.at("source").at("queue.max") == "set");
        CHECK(event.at("source").at("queue.timeout_s") == "default");
        std::vector<std::string> keys;
        for (const auto& item : event.at("config").items()) {
            keys.push_back(item.key());
        }
        CHECK(std::is_sorted(keys.begin(), keys.end()));
    }
}
