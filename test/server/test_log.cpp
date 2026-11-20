// SPDX-License-Identifier: Apache-2.0

// ttiom::server::Log against 003-SERVER/SERVER-BASE's Spec § Logger, on an std::ostringstream.

#include <doctest/doctest.h>

#include <chrono>
#include <cmath>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "server/log.hpp"

using nlohmann::ordered_json;
using ttiom::server::Level;
using ttiom::server::Log;

namespace {

std::vector<std::string> lines_of(const std::string& text) {
    std::vector<std::string> lines;
    std::istringstream in(text);
    for (std::string line; std::getline(in, line);) {
        lines.push_back(line);
    }
    return lines;
}

std::vector<ordered_json> events_of(const std::ostringstream& os) {
    std::vector<ordered_json> events;
    for (const auto& line : lines_of(os.str())) {
        events.push_back(ordered_json::parse(line));
    }
    return events;
}

std::vector<std::string> types_of(const std::ostringstream& os) {
    std::vector<std::string> types;
    for (const auto& e : events_of(os)) {
        types.push_back(e.at("type").get<std::string>());
    }
    return types;
}

void write_one_of_each(Log& log) {
    log.write(Level::debug, {{"type", "d"}});
    log.write(Level::info, {{"type", "i"}});
    log.write(Level::warning, {{"type", "w"}});
    log.always({{"type", "a"}});
    log.warning("code_w", "a warning");
    log.error("code_e", "an error");
}

}  // namespace

TEST_SUITE("config") {
    TEST_CASE("log: log.level filters write and warning; always and error pass at every level") {
        const std::vector<std::pair<Level, std::vector<std::string>>> cases = {
            {Level::warning, {"w", "a", "warning", "error"}},
            {Level::info, {"i", "w", "a", "warning", "error"}},
            {Level::debug, {"d", "i", "w", "a", "warning", "error"}},
        };
        for (const auto& [level, expected] : cases) {
            std::ostringstream os;
            Log log(os, level);
            write_one_of_each(log);
            CHECK(types_of(os) == expected);
        }
        std::ostringstream os;
        const Log log(os, Level::info);
        CHECK(log.enabled(Level::warning));
        CHECK(log.enabled(Level::info));
        CHECK_FALSE(log.enabled(Level::debug));
    }

    TEST_CASE("log: t and type come first, then the event's fields in insertion order") {
        std::ostringstream os;
        Log log(os, Level::debug);
        ordered_json event;
        event["zeta"] = 1;
        event["type"] = "access";
        event["alpha"] = "x";
        event["mid"] = {{"b", 2}, {"a", 1}};
        log.always(event);
        const std::string line = lines_of(os.str()).at(0);
        CHECK(line.rfind("{\"t\":", 0) == 0);
        const auto e = ordered_json::parse(line);
        std::vector<std::string> keys;
        for (const auto& item : e.items()) {
            keys.push_back(item.key());
        }
        CHECK(keys == std::vector<std::string>{"t", "type", "zeta", "alpha", "mid"});
        CHECK(e.at("mid").dump() == R"({"b":2,"a":1})");
    }

    TEST_CASE("log: t is wall-clock Unix seconds with ms resolution") {
        std::ostringstream os;
        Log log(os, Level::info);
        log.always({{"type", "x"}});
        const double now = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
        const auto e = events_of(os).at(0);
        REQUIRE(e.at("t").is_number());
        const double t = e.at("t").get<double>();
        CHECK(std::abs(t - now) < 5.0);
        CHECK(std::abs(t * 1000 - std::round(t * 1000)) < 1e-3);
    }

    TEST_CASE("log: invalid UTF-8 is written as U+FFFD without throwing") {
        std::ostringstream os;
        Log log(os, Level::info);
        CHECK_NOTHROW(log.always(
            {{"type", "x"},
             {"s",
              std::string("a\xff"
                          "b")}}));
        CHECK_NOTHROW(log.warning("bad_utf8", std::string("m\xc3")));
        const auto events = events_of(os);
        REQUIRE(events.size() == 2);
        CHECK(
            events[0].at("s").get<std::string>() ==
            "a\xEF\xBF\xBD"
            "b");
        CHECK(events[1].at("message").get<std::string>() == "m\xEF\xBF\xBD");
    }

    TEST_CASE("log: warning and error lines carry code, message, then extra") {
        std::ostringstream os;
        Log log(os, Level::warning);
        log.warning("slow", "too slow", {{"ms", 12}, {"path", "/v1"}});
        log.error("bad_config", "listen.http: bad", {{"key", "listen.http"}});
        log.error("plain", "no extra");
        const auto events = events_of(os);
        REQUIRE(events.size() == 3);
        CHECK(
            events[0].dump().find(R"("type":"warning","code":"slow","message":"too slow","ms":12,"path":"/v1"})") !=
            std::string::npos);
        CHECK(
            events[1].dump().find(R"("type":"error","code":"bad_config","message":"listen.http: bad",)"
                                  R"("key":"listen.http"})") != std::string::npos);
        CHECK(events[2].size() == 4);
    }

    TEST_CASE("log: an event without type is a caller bug") {
        std::ostringstream os;
        Log log(os, Level::info);
        CHECK_THROWS_AS(log.always({{"x", 1}}), std::logic_error);
        CHECK(os.str().empty());
    }

    TEST_CASE("log: 8 threads x 1000 lines give 8000 parseable lines") {
        std::ostringstream os;
        Log log(os, Level::info);
        std::vector<std::thread> threads;
        threads.reserve(8);
        for (int k = 0; k < 8; ++k) {
            threads.emplace_back([&log, k] {
                for (int i = 0; i < 1000; ++i) {
                    log.write(Level::info, {{"type", "n"}, {"thread", k}, {"i", i}, {"pad", std::string(64, 'x')}});
                }
            });
        }
        for (auto& t : threads) {
            t.join();
        }
        const auto lines = lines_of(os.str());
        REQUIRE(lines.size() == 8000);
        std::vector<int> per_thread(8, 0);
        for (const auto& line : lines) {
            const auto e = ordered_json::parse(line);
            ++per_thread.at(e.at("thread").get<std::size_t>());
        }
        CHECK(per_thread == std::vector<int>(8, 1000));
    }
}
