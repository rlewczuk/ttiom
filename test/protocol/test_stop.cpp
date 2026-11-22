// SPDX-License-Identifier: Apache-2.0

// StopMatcher against 003-SERVER/STOP-TRIM spec § Rules: a match emits the text before it, a prefix of a stop is
// held until it fails, special pieces are never searched or held. Every Step is written out by hand.

#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "protocol_test.hpp"
#include "ttiom/protocol/stop.hpp"

namespace {

using ttiom::protocol::StopMatcher;

struct Piece {
    std::string_view text;
    bool special = false;
};

struct Expected {
    std::string text;
    std::optional<std::string> stop{};
};

// Pushes each piece and checks its Step against the expected one.
void check(StopMatcher& m, const std::vector<Piece>& pieces, const std::vector<Expected>& expected) {
    REQUIRE(pieces.size() == expected.size());
    for (std::size_t i = 0; i < pieces.size(); ++i) {
        CAPTURE(i);
        const StopMatcher::Step step = m.push(pieces[i].text, pieces[i].special);
        CHECK(step.text == expected[i].text);
        CHECK(step.stop == expected[i].stop);
    }
}

void check(std::vector<std::string> stops, const std::vector<Piece>& pieces, const std::vector<Expected>& expected) {
    StopMatcher m(std::move(stops));
    check(m, pieces, expected);
}

}  // namespace

TEST_CASE("stop: without stops every piece comes back whole") {
    StopMatcher m({});
    check(m, {{"ab"}, {""}, {"c"}, {"<x>", true}}, {{"ab"}, {""}, {"c"}, {"<x>"}});
    CHECK(m.release().empty());
}

TEST_CASE("stop: a match inside one piece emits the text before it") { check({"ab"}, {{"xaby"}}, {{"x", "ab"}}); }

TEST_CASE("stop: a match over three pieces emits nothing") {
    check({"abc"}, {{"a"}, {"b"}, {"c"}}, {{""}, {""}, {"", "abc"}});
}

TEST_CASE("stop: a held prefix that fails comes out with the next piece") {
    check({"ab"}, {{"a"}, {"x"}}, {{""}, {"ax"}});
}

TEST_CASE("stop: an overlapping prefix holds only its longest real prefix") {
    check({"aab"}, {{"a"}, {"a"}, {"a"}, {"b"}}, {{""}, {""}, {"a"}, {"", "aab"}});
}

TEST_CASE("stop: the earliest-ending match wins, ties by request order") {
    check({"bcd", "c"}, {{"abcd"}}, {{"ab", "c"}});
    check({"bc", "c"}, {{"abc"}}, {{"a", "bc"}});
    check({"c", "bc"}, {{"abc"}}, {{"ab", "c"}});
}

TEST_CASE("stop: a multi-byte prefix is held whole") { check({"é!"}, {{"aé"}, {"?"}}, {{"a"}, {"é?"}}); }

TEST_CASE("stop: an empty piece emits nothing and keeps the held text") {
    StopMatcher m({"ab"});
    check(m, {{"a"}, {""}}, {{""}, {""}});
    CHECK(m.release() == "a");
}

TEST_CASE("stop: special pieces are never searched or held") {
    check({"ab"}, {{"a"}, {"</think>", true}}, {{""}, {"a</think>"}});
    check({"</think>"}, {{"x"}, {"</think>", true}, {"y"}}, {{"x"}, {"</think>"}, {"y"}});
    check({"ab"}, {{"a"}, {"X", true}, {"b"}}, {{""}, {"aX"}, {"b"}});
}

TEST_CASE("stop: release returns the held text once") {
    StopMatcher m({"abc"});
    check(m, {{"xab"}}, {{"x"}});
    CHECK(m.release() == "ab");
    CHECK(m.release().empty());
}
