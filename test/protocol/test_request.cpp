// SPDX-License-Identifier: Apache-2.0

// serialize(Request), joined(), parse()'s cases outside the golden file, its round trips, and check() against
// parse(serialize()). Expected lines come from docs/ENGINE-JSONL.md § Requests and § Prompts.

#include <algorithm>
#include <cstdint>
#include <limits>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "protocol_test.hpp"
#include "ttiom/protocol/request.hpp"

namespace {

using nlohmann::json;
using namespace ttiom::protocol;

json wire(const Request& r) {
    const std::string line = serialize(r);
    REQUIRE(!line.empty());
    CHECK(line.back() == '\n');
    CHECK(line.find('\n') == line.size() - 1);
    return json::parse(line);
}

const std::string bos = "<｜begin▁of▁sentence｜>";

}  // namespace

TEST_CASE("serialize writes the doc's request lines") {
    CHECK(
        wire(Generate{.id = "r1", .prompt = Text{"Hello"}, .temperature = 0.0, .max_tokens = 4}) ==
        json::parse(R"({"type":"generate","id":"r1","text":"Hello","max_tokens":4,"temperature":0})"));
    CHECK(
        wire(Score{.id = "s1", .tokens = {0, 4740, 1179, 301, 5}}) ==
        json::parse(R"({"type":"score","id":"s1","tokens":[0,4740,1179,301,5]})"));
    CHECK(
        wire(Count{.id = "c1", .prompt = Parts{{Special{bos}, "Hello"}}}) ==
        json::parse(R"({"type":"count","id":"c1","parts":[{"special":"<｜begin▁of▁sentence｜>"},"Hello"]})"));
    CHECK(wire(Cancel{"r1"}) == json::parse(R"({"type":"cancel","id":"r1"})"));
    CHECK(
        wire(Generate{
            .id = "r7",
            .prompt =
                Parts{
                    {Special{bos},
                     "You are a helpful assistant.",
                     Special{"<｜User｜>"},
                     "Is <｜User｜> a token here?",
                     Special{"<｜Assistant｜>"},
                     Special{"</think>"}}},
            .temperature = 0.6,
            .max_tokens = 512}) ==
        json::parse(
            R"({"type":"generate","id":"r7","parts":[{"special":"<｜begin▁of▁sentence｜>"},"You are a helpful assistant.",{"special":"<｜User｜>"},"Is <｜User｜> a token here?",{"special":"<｜Assistant｜>"},{"special":"</think>"}],"max_tokens":512,"temperature":0.6})"));
}

TEST_CASE("serialize writes every generate field, and no field for an empty stop or an absent optional") {
    CHECK(
        wire(Generate{
            .id = "g",
            .prompt = Tokens{{1, 2}},
            .temperature = 0.5,
            .top_p = 0.9,
            .top_k = 40,
            .seed = 18446744073709551615u,
            .max_tokens = 7,
            .stop = {"a", "bc"},
            .ignore_eos = false}) ==
        json::parse(
            R"({"type":"generate","id":"g","tokens":[1,2],"temperature":0.5,"top_p":0.9,"top_k":40,
                "seed":18446744073709551615,"max_tokens":7,"stop":["a","bc"],"ignore_eos":false})"));
    CHECK(wire(Generate{.id = "g", .prompt = Text{"x"}}) == json::parse(R"({"type":"generate","id":"g","text":"x"})"));
    CHECK(serialize(Cancel{"z"}) == "{\"id\":\"z\",\"type\":\"cancel\"}\n");  // sorted keys, compact
}

TEST_CASE("serialize replaces invalid UTF-8 with U+FFFD") {
    const json j = wire(Count{.id = "a\xff", .prompt = Text{"b\xc3"}});
    CHECK(j["id"] == "a\xef\xbf\xbd");
    CHECK(j["text"] == "b\xef\xbf\xbd");
}

TEST_CASE("joined concatenates strings and special names") {
    CHECK(joined(Parts{{Special{bos}, "Hi", "", Special{"<｜User｜>"}, " x"}}) == bos + "Hi<｜User｜> x");
    CHECK(joined(Parts{}).empty());
}

namespace {

const Limits limits{.context_length = 16};

Rejection rejected(std::string_view line, const Limits& l = limits) {
    const Parsed p = parse(line, l);
    const auto* r = std::get_if<Rejection>(&p);
    REQUIRE_MESSAGE(r, line);
    return *r;
}

}  // namespace

TEST_CASE("blank lines are Blank") {
    for (std::string_view line : {"", " ", "\t", "\r", " \t\r ", "\r\r"}) {
        CHECK(std::holds_alternative<Blank>(parse(line, limits)));
    }
    CHECK(rejected(" x").code == ErrorCode::bad_json);
    CHECK(rejected("\n").code == ErrorCode::bad_json);  // '\n' never reaches parse; it is not blank
}

TEST_CASE("raw ill-formed UTF-8 is bad_json") {
    for (std::string_view bad : {"\xff", "\xc3", "\xc0\xaf", "\xed\xa0\x80", "\xf4\x90\x80\x80"}) {
        const Rejection r = rejected(R"({"type":"count","id":"x","text":")" + std::string(bad) + "\"}");
        CHECK(r.code == ErrorCode::bad_json);
        CHECK(r.field.empty());
        CHECK(r.message.rfind("not JSON: ", 0) == 0);
        CHECK(r.id == std::nullopt);
        CHECK(!r.final);
    }
    CHECK(rejected("[1]").message == "not a JSON object");
}

TEST_CASE("Rejection's id, final, seed and prompt_tokens") {
    SUBCASE("no usable id: no id, no final, no seed") {
        const Rejection r = rejected(R"({"type":"generate","id":"","text":"a","seed":5})");
        CHECK(r.id == std::nullopt);
        CHECK(!r.final);
        CHECK(r.seed == std::nullopt);
    }
    SUBCASE("a cancel's extra field: id, no final") {
        const Rejection r = rejected(R"({"type":"cancel","id":"c","seed":5})");
        CHECK(r.id == "c");
        CHECK(!r.final);
        CHECK(r.seed == std::nullopt);
    }
    SUBCASE("generate: the valid seed, 0 for an invalid one, absent when missing") {
        CHECK(rejected(R"({"type":"generate","id":"g","text":"a","seed":7,"top_k":-1})").seed == 7u);
        CHECK(rejected(R"({"type":"generate","id":"g","text":"a","seed":-7})").seed == 0u);
        CHECK(rejected(R"({"type":"generate","id":"g","text":"a","seed":"7"})").seed == 0u);
        CHECK(rejected(R"({"type":"generate","id":"g","top_k":-1})").seed == std::nullopt);
        const Rejection r = rejected(R"({"type":"generate","id":"g","text":"a","top_k":-1})");
        CHECK(r.id == "g");
        CHECK(r.final);
    }
    SUBCASE("a bad type takes the generate rule for its seed") {
        CHECK(rejected(R"({"type":"embed","id":"g","seed":9})").seed == 9u);
        CHECK(rejected(R"({"id":"g"})").seed == std::nullopt);
        CHECK(rejected(R"({"id":"g"})").final);
    }
    SUBCASE("score and count report seed 0") {
        CHECK(rejected(R"({"type":"score","id":"s","tokens":[1]})").seed == 0u);
        CHECK(rejected(R"({"type":"count","id":"c","seed":9})").seed == 0u);
    }
    SUBCASE("context_length_exceeded: prompt_tokens N and the doc's message") {
        const Rejection r = rejected(R"({"type":"count","id":"c","tokens":[1,2,3]})", Limits{.context_length = 3});
        CHECK(r.code == ErrorCode::context_length_exceeded);
        CHECK(r.field == "prompt");
        CHECK(r.message == "prompt: 3 tokens reach the context of 3");
        CHECK(r.prompt_tokens == 3);
        CHECK(r.final);
        CHECK(r.seed == 0u);
        CHECK(
            rejected(R"({"type":"generate","id":"g","tokens":[1,2]})", Limits{.context_length = 2}).prompt_tokens == 2);
    }
}

TEST_CASE("messages keep the engine's wording where the rule is unchanged") {
    const auto msg = [](std::string_view line) { return rejected(line).message; };
    CHECK(msg(R"({"type":"generate","text":"a"})") == "id: missing");
    CHECK(msg(R"({"type":"generate","id":1})") == "id: not a string");
    CHECK(msg(R"({"type":"generate","id":""})") == "id: 0 characters, not 1-128");
    CHECK(msg(R"({"id":"x"})") == "type: missing");
    CHECK(msg(R"({"type":2,"id":"x"})") == "type: not a string");
    CHECK(msg(R"({"type":"embed","id":"x"})") == "type: unknown embed");
    CHECK(msg(R"({"type":"generate","id":"x","text":"a","temperature":-1})") == "temperature: negative");
    CHECK(msg(R"({"type":"generate","id":"x","text":"a","temperature":"1"})") == "temperature: not a number");
    CHECK(msg(R"({"type":"generate","id":"x","text":"a","top_p":0})") == "top_p: outside (0, 1]");
    CHECK(msg(R"({"type":"generate","id":"x","text":"a","top_k":1.5})") == "top_k: not an integer");
    CHECK(msg(R"({"type":"generate","id":"x","text":"a","top_k":-1})") == "top_k: out of range 0..2147483647");
    CHECK(msg(R"({"type":"generate","id":"x","text":"a","seed":-1})") == "seed: not an integer in 0..2^64-1");
    CHECK(
        msg(R"({"type":"generate","id":"x","text":"a","max_tokens":0})") ==
        "max_tokens: out of range 1..9223372036854775807");
    CHECK(msg(R"({"type":"generate","id":"x","text":"a","ignore_eos":0})") == "ignore_eos: not a boolean");
    CHECK(msg(R"({"type":"generate","id":"x","tokens":[-1]})") == "tokens: not an integer in 0..2^31-1");
    CHECK(msg(R"({"type":"score","id":"x","tokens":[1]})") == "tokens: 1 tokens, a score request needs at least 2");
    CHECK(
        rejected(R"({"type":"score","id":"x","tokens":[1,2,3]})", Limits{.context_length = 2}).message ==
        "tokens: 3 tokens pass context_length 2");
    // New wording: the doc names the field first.
    CHECK(msg(R"({"type":"generate","id":"x","text":"a","k":1})") == "k: unknown field");
    CHECK(msg(R"({"type":"cancel","id":"x","k":1})") == "k: unknown field in a cancel");
    CHECK(msg(R"({"type":"generate","id":"x","text":"a","stop":["a",""]})") == "stop[1]: not a non-empty string");
    CHECK(msg(R"({"type":"generate","id":"x","parts":[{"special":1}]})") == "parts[0].special: not a string");
}

TEST_CASE("every request type and prompt form round-trips: parse(serialize(x)) == x") {
    const std::vector<Prompt> prompts{
        Text{"Hello <｜User｜>"}, Tokens{{0, 1, 15}}, Parts{{Special{bos}, "Hi", "", Special{"</think>"}}}};
    std::vector<Request> requests;
    for (const Prompt& p : prompts) {
        requests.push_back(Generate{.id = "g", .prompt = p});
        requests.push_back(Generate{
            .id = std::string("\0id\xc3\xa9", 5),
            .prompt = p,
            .temperature = 0.7,
            .top_p = 0.95,
            .top_k = 50,
            .seed = 18446744073709551615u,
            .max_tokens = 3,
            .stop = {"\n\n", "</s>"},
            .ignore_eos = true});
        requests.push_back(Count{.id = "c", .prompt = p});
    }
    requests.push_back(Generate{
        .id = "gr",
        .prompt = Text{"x"},
        .ignore_eos = false,
        .grammar = "root ::= \"a\\\"b\" [^\\n]*\n# \xc3\xa9 \xe2\x80\x94 \t\x01\n  | <\"</think>\">"});
    requests.push_back(Generate{.id = "gr2", .prompt = Tokens{{1}}, .grammar = "root ::= .*"});
    requests.push_back(Score{.id = "s", .tokens = {3, 2147483647}});
    requests.push_back(Cancel{.id = "r"});
    for (const Request& r : requests) {
        const Parsed p = parse(serialize(r), limits);
        CHECK_MESSAGE(p == Parsed{r}, serialize(r));
    }
}

TEST_CASE("check() gives the rejection of parse(serialize(r)), and nullopt for an accepted request") {
    const Limits l{.context_length = 4};
    const auto g = [](auto change) {
        Generate r{.id = "g", .prompt = Text{"a"}, .seed = 11};
        change(r);
        return Request{r};
    };
    const std::vector<Request> broken{
        Cancel{""},
        Cancel{std::string(129, 'c')},
        Score{.id = "", .tokens = {1, 2}},
        Count{
            .id = std::string(64, '\xff') + std::string(65, 'x'),
            .prompt = Text{"a"}},  // 129 code points once replaced
        g([](Generate& r) { r.prompt = Tokens{}; }),
        g([](Generate& r) { r.prompt = Tokens{{1, -1}}; }),
        g([](Generate& r) { r.prompt = Parts{}; }),
        g([](Generate& r) { r.temperature = -0.5; }),
        g([](Generate& r) { r.temperature = std::numeric_limits<double>::infinity(); }),
        g([](Generate& r) { r.top_p = 0.0; }),
        g([](Generate& r) { r.top_p = 1.01; }),
        g([](Generate& r) { r.top_p = std::numeric_limits<double>::quiet_NaN(); }),
        g([](Generate& r) { r.top_k = -1; }),
        g([](Generate& r) { r.max_tokens = 0; }),
        g([](Generate& r) { r.max_tokens = -5; }),
        g([](Generate& r) { r.stop = std::vector<std::string>(17, "s"); }),
        g([](Generate& r) { r.stop = {"a", "b", ""}; }),
        g([](Generate& r) { r.prompt = Tokens{{1, 2, 3, 4}}; }),
        g([](Generate& r) {
            r.seed.reset();
            r.prompt = Tokens{{1, 2, 3, 4}};
        }),
        g([](Generate& r) {
            r.temperature = -1.0;
            r.top_k = -1;
        }),
        g([](Generate& r) {
            r.prompt = Tokens{{-1, 2, 3, 4, 5}};
            r.stop = {""};
        }),
        g([](Generate& r) {
            r.prompt = Tokens{{1, 2, 3, 4, 5}};
            r.max_tokens = 0;
        }),
        Score{.id = "s", .tokens = {1}},
        Score{.id = "s", .tokens = {}},
        Score{.id = "s", .tokens = {1, 2, 3, 4, 5}},
        Score{.id = "s", .tokens = {-1}},
        Count{.id = "c", .prompt = Tokens{{1, 2, 3, 4}}},
        Count{.id = "c", .prompt = Parts{}},
        Count{.id = "c", .prompt = Tokens{{-3}}},
        g([](Generate& r) { r.grammar = ""; }),
        g([](Generate& r) {
            r.grammar = "root ::= \"a\"";
            r.ignore_eos = true;
        }),
        g([](Generate& r) {
            r.grammar = "root ::= \"a\"";
            r.ignore_eos = true;
            r.prompt = Tokens{{1, 2, 3, 4}};
        }),
        g([](Generate& r) {
            r.grammar = "";
            r.temperature = -1.0;
        }),
    };
    for (const Request& r : broken) {
        const std::string line = serialize(r);
        const Parsed p = parse(line, l);
        const auto* expected = std::get_if<Rejection>(&p);
        REQUIRE_MESSAGE(expected, line);
        const auto got_opt = check(r, l);
        REQUIRE_MESSAGE(got_opt, line);
        const auto& got = *got_opt;  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
        CHECK_MESSAGE(got.code == expected->code, line);
        CHECK_MESSAGE(got.field == expected->field, line);
        CHECK_MESSAGE(got.id == expected->id, line);
        CHECK_MESSAGE(got.final == expected->final, line);
        CHECK_MESSAGE(got.seed == expected->seed, line);
        CHECK_MESSAGE(got.prompt_tokens == expected->prompt_tokens, line);
    }
    const std::vector<Request> fine{
        Cancel{"c"},
        Cancel{std::string(128, '\xff')},
        g([](Generate&) {}),
        g([](Generate& r) {
            r.prompt = Tokens{{0, 1, 2}};
            r.temperature = 0.0;
            r.top_p = 1.0;
            r.top_k = 0;
            r.max_tokens = 1;
            r.stop = std::vector<std::string>(16, "\xc3");
            r.ignore_eos = false;
        }),
        g([](Generate& r) { r.prompt = Parts{{""}}; }),
        g([](Generate& r) {
            r.grammar = "root ::= \"a\"";
            r.ignore_eos = false;
        }),
        g([](Generate& r) { r.prompt = Text{std::string(100, 'x')}; }),
        Score{.id = "s", .tokens = {0, 1, 2, 3}},
        Count{.id = "c", .prompt = Tokens{{1, 2, 3}}},
    };
    for (const Request& r : fine) {
        CHECK_MESSAGE(std::holds_alternative<Request>(parse(serialize(r), l)), serialize(r));
        CHECK_MESSAGE(check(r, l) == std::nullopt, serialize(r));
    }
}

TEST_CASE("grammar: a non-empty string of generate only, not with ignore_eos") {
    CHECK(
        wire(Generate{.id = "g", .prompt = Text{"x"}, .grammar = "root ::= \"a\""}) ==
        json::parse(R"({"type":"generate","id":"g","text":"x","grammar":"root ::= \"a\""})"));
    const auto bad = [](std::string_view line) {
        const Rejection r = rejected(line);
        CHECK_MESSAGE(r.code == ErrorCode::bad_request, line);
        CHECK_MESSAGE(r.field == "grammar", line);
        CHECK_MESSAGE(r.final, line);
        return r.message;
    };
    CHECK(bad(R"({"type":"generate","id":"x","text":"a","grammar":7})") == "grammar: not a string");
    CHECK(bad(R"({"type":"generate","id":"x","text":"a","grammar":null})") == "grammar: not a string");
    CHECK(bad(R"({"type":"generate","id":"x","text":"a","grammar":""})") == "grammar: empty");
    CHECK(
        bad(R"({"type":"generate","id":"x","text":"a","grammar":"root ::= \"a\"","ignore_eos":true})") ==
        "grammar: not with ignore_eos");
    CHECK(
        bad(R"({"type":"generate","id":"x","ignore_eos":true,"grammar":"root ::= \"a\"","text":"a"})") ==
        "grammar: not with ignore_eos");
    CHECK(bad(R"({"type":"count","id":"x","text":"a","grammar":"root ::= \"a\""})") == "grammar: unknown field");
    // Checked once both fields are valid on their own: a bad ignore_eos is named first.
    CHECK(
        rejected(R"({"type":"generate","id":"x","text":"a","grammar":"root ::= \"a\"","ignore_eos":1})").field ==
        "ignore_eos");
    CHECK(std::holds_alternative<Request>(
        parse(R"({"type":"generate","id":"x","text":"a","grammar":"root ::= \"a\"","ignore_eos":false})", limits)));
}

namespace {

// A cache object with every field, over a prompt of `items` items.
GenerateCache full_cache(std::int64_t items) {
    std::vector<std::int64_t> marks;
    for (std::int64_t b = 1; b <= std::min<std::int64_t>(items, 64); ++b) {
        marks.push_back(b);
    }
    return GenerateCache{
        .entry = "chat-\xc3\xa9\xe2\x80\x94",
        .group = "\xe7\xbb\x84",
        .parent = "~0123456789abcdef0123456789abcdef",
        .ttl_s = Ttl{3600},
        .history_end = items,
        .marks = marks,
        .segments = {
            Segment{.end = 1, .kind = "system"},
            Segment{.end = items, .message = 0, .kind = "tool", .tool = "read_\xc3\xa9"}}};
}

}  // namespace

TEST_CASE("serialize writes the commands and every cache field, null for a ttl_s of no expiry") {
    CHECK(wire(CacheStats{"k"}) == json::parse(R"({"type":"cache.stats","id":"k"})"));
    CHECK(wire(CacheGet{"k", "e"}) == json::parse(R"({"type":"cache.get","id":"k","entry":"e"})"));
    CHECK(wire(CacheDelete{"k", "e"}) == json::parse(R"({"type":"cache.delete","id":"k","entry":"e"})"));
    CHECK(
        wire(CachePut{.id = "k", .entry = "e", .from = "f", .ttl_s = Ttl{}}) ==
        json::parse(R"({"type":"cache.put","id":"k","entry":"e","from":"f","ttl_s":null})"));
    CHECK(
        wire(CachePut{.id = "k", .entry = "e", .ttl_s = Ttl{5}}) ==
        json::parse(R"({"type":"cache.put","id":"k","entry":"e","ttl_s":5})"));
    CHECK(
        wire(CheckRender{.id = "k", .entry = "e", .prompt = Tokens{{1, 2}}}) ==
        json::parse(R"({"type":"cache.check_render","id":"k","entry":"e","tokens":[1,2]})"));
    CHECK(
        wire(Generate{
            .id = "g",
            .prompt = Tokens{{1, 2, 3}},
            .cache =
                GenerateCache{
                    .entry = "e",
                    .group = "g",
                    .parent = "p",
                    .ttl_s = Ttl{},
                    .history_end = 2,
                    .marks = {1, 2},
                    .segments =
                        {Segment{.end = 2, .kind = "user"},
                         Segment{.end = 3, .message = 4, .kind = "tool", .tool = "t"}}}}) ==
        json::parse(R"({"type":"generate","id":"g","tokens":[1,2,3],"cache":{"entry":"e","group":"g","parent":"p",
            "ttl_s":null,"history_end":2,"marks":[1,2],"segments":[{"end":2,"kind":"user"},
            {"end":3,"message":4,"kind":"tool","tool":"t"}]}})"));
    // Empty marks and segments write nothing, so {} stays {}.
    CHECK(
        wire(Generate{.id = "g", .prompt = Text{"x"}, .cache = GenerateCache{}}) ==
        json::parse(R"({"type":"generate","id":"g","text":"x","cache":{}})"));
}

TEST_CASE("the new request types and fields round-trip: parse(serialize(x)) == x") {
    const std::vector<Request> requests{
        CacheStats{"\xc3\xa9"},
        CacheGet{"k", "~0123456789abcdef0123456789abcdef"},
        CacheDelete{"k", "\xe2\x80\x94"},
        CachePut{.id = "k", .entry = "\xc3\xa9", .from = "~f", .ttl_s = Ttl{}},
        CachePut{.id = "k", .entry = "e", .ttl_s = Ttl{9223372036854775807}},
        CachePut{.id = "k", .entry = "e", .from = "f"},
        CheckRender{.id = "k", .entry = "e", .prompt = Text{"x"}},
        CheckRender{.id = "k", .entry = "e", .prompt = Tokens{std::vector<std::int32_t>(40, 1)}},  // over L parses
        CheckRender{.id = "k", .entry = "e", .prompt = Parts{{Special{bos}, "a"}}},
        Generate{.id = "g", .prompt = Text{"x"}, .cache = GenerateCache{}},
        Generate{.id = "g", .prompt = Text{"x"}, .cache = GenerateCache{.entry = "e", .ttl_s = Ttl{}}},
        Generate{.id = "g", .prompt = Tokens{std::vector<std::int32_t>(15, 3)}, .cache = full_cache(15)},
        Generate{.id = "g", .prompt = Parts{std::vector<Part>(70, Part{"a"})}, .cache = full_cache(70)},  // 64 marks
    };
    for (const Request& r : requests) {
        const Parsed p = parse(serialize(r), limits);
        CHECK_MESSAGE(p == Parsed{r}, serialize(r));
        CHECK_MESSAGE(check(r, limits) == std::nullopt, serialize(r));
    }
    CHECK(std::get<Generate>(requests.back()).cache->marks.size() == 64);  // NOLINT(bugprone-unchecked-optional-access)
}

TEST_CASE("check() agrees with parse() on the cache fields and the commands") {
    const auto g = [](auto change) {
        Generate r{.id = "g", .prompt = Tokens{{1, 2, 3}}, .seed = 4, .cache = GenerateCache{}};
        change(r);
        return Request{r};
    };
    const auto c = [](auto change) {
        GenerateCache x;
        change(x);
        return x;
    };
    const std::vector<Request> broken{
        g([&](Generate& r) { r.cache = c([](GenerateCache& x) { x.entry = ""; }); }),
        g([&](Generate& r) { r.cache = c([](GenerateCache& x) { x.entry = std::string(257, 'e'); }); }),
        g([&](Generate& r) { r.cache = c([](GenerateCache& x) { x.entry = "~a"; }); }),
        g([&](Generate& r) { r.cache = c([](GenerateCache& x) { x.group = ""; }); }),
        g([&](Generate& r) {
            r.cache = c([](GenerateCache& x) { x.parent = std::string(129, '\xff') + std::string(128, 'p'); });
        }),
        g([&](Generate& r) { r.cache = c([](GenerateCache& x) { x.ttl_s = Ttl{0}; }); }),
        g([&](Generate& r) { r.cache = c([](GenerateCache& x) { x.history_end = 0; }); }),
        g([&](Generate& r) { r.cache = c([](GenerateCache& x) { x.history_end = 4; }); }),
        g([&](Generate& r) {
            r.prompt = Text{"abc"};
            r.cache = c([](GenerateCache& x) { x.history_end = 1; });
        }),
        g([&](Generate& r) {
            r.prompt = Text{"abc"};
            r.cache = c([](GenerateCache& x) { x.marks = {1}; });
        }),
        g([&](Generate& r) { r.cache = c([](GenerateCache& x) { x.marks = std::vector<std::int64_t>(65, 1); }); }),
        g([&](Generate& r) { r.cache = c([](GenerateCache& x) { x.marks = {2, 1}; }); }),
        g([&](Generate& r) { r.cache = c([](GenerateCache& x) { x.marks = {1, 2, 4}; }); }),
        g([&](Generate& r) {
            r.cache = c([](GenerateCache& x) {
                x.segments = {Segment{.end = 2, .kind = "a"}, Segment{.end = 2, .kind = "b"}};
            });
        }),
        g([&](Generate& r) { r.cache = c([](GenerateCache& x) { x.segments = {Segment{.end = 2, .kind = "a"}}; }); }),
        g([&](Generate& r) { r.cache = c([](GenerateCache& x) { x.segments = {Segment{.end = 3, .kind = ""}}; }); }),
        g([&](Generate& r) {
            r.cache = c([](GenerateCache& x) { x.segments = {Segment{.end = 3, .kind = std::string(65, 'k')}}; });
        }),
        g([&](Generate& r) {
            r.cache = c([](GenerateCache& x) { x.segments = {Segment{.end = 3, .message = -1, .kind = "a"}}; });
        }),
        g([&](Generate& r) {
            r.cache = c([](GenerateCache& x) { x.segments = {Segment{.end = 3, .kind = "a", .tool = ""}}; });
        }),
        g([&](Generate& r) {
            r.prompt = Text{"abc"};
            r.cache = c([](GenerateCache& x) { x.segments = {Segment{.end = 1, .kind = "a"}}; });
        }),
        g([&](Generate& r) {  // the cache checks come before the length check
            r.prompt = Tokens{std::vector<std::int32_t>(20, 1)};
            r.cache = c([](GenerateCache& x) { x.entry = ""; });
        }),
        g([&](Generate& r) {  // ... and after grammar's
            r.grammar = "";
            r.cache = c([](GenerateCache& x) { x.entry = ""; });
        }),
        g([&](Generate& r) {  // entry first within cache
            r.cache = c([](GenerateCache& x) {
                x.entry = "";
                x.history_end = 0;
            });
        }),
        Request{CacheGet{"k", ""}},
        Request{CacheDelete{"k", std::string(257, 'e')}},
        Request{CachePut{.id = "k", .entry = "~e", .ttl_s = Ttl{5}}},
        Request{CachePut{.id = "k", .entry = "e"}},
        Request{CachePut{.id = "k", .entry = "e", .from = ""}},
        Request{CachePut{.id = "k", .entry = "e", .ttl_s = Ttl{-1}}},
        Request{CheckRender{.id = "k", .entry = "", .prompt = Text{"a"}}},
        Request{CheckRender{.id = "k", .entry = "e", .prompt = Tokens{}}},
        Request{CacheStats{""}},
    };
    for (const Request& r : broken) {
        const std::string line = serialize(r);
        const Parsed p = parse(line, limits);
        const auto* expected = std::get_if<Rejection>(&p);
        REQUIRE_MESSAGE(expected, line);
        const auto got_opt = check(r, limits);
        REQUIRE_MESSAGE(got_opt, line);
        const auto& got = *got_opt;  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
        CHECK_MESSAGE(got.code == expected->code, line);
        CHECK_MESSAGE(got.field == expected->field, line);
        CHECK_MESSAGE(got.message == expected->message, line);
        CHECK_MESSAGE(got.id == expected->id, line);
        CHECK_MESSAGE(got.final == expected->final, line);
        CHECK_MESSAGE(got.seed == expected->seed, line);
    }
}

TEST_CASE("the cache messages name the deepest field and the commands report seed 0") {
    const auto msg = [](std::string_view line) { return rejected(line).message; };
    CHECK(msg(R"({"type":"generate","id":"x","text":"a","cache":[]})") == "cache: not an object");
    CHECK(msg(R"({"type":"generate","id":"x","text":"a","cache":{"k":1}})") == "cache.k: unknown field");
    CHECK(
        msg(R"({"type":"generate","id":"x","text":"abc","cache":{"history_end":1}})") ==
        "cache.history_end: needs a parts or tokens prompt");
    CHECK(
        msg(R"({"type":"generate","id":"x","tokens":[1,2],"cache":{"marks":[1,3]}})") ==
        "cache.marks[1]: out of range 1..2");
    CHECK(
        msg(R"({"type":"generate","id":"x","tokens":[1,2],"cache":{"segments":[{"end":2,"kind":7}]}})") ==
        "cache.segments[0].kind: not a string");
    CHECK(
        msg(R"({"type":"generate","id":"x","tokens":[1,2],"cache":{"segments":[{"kind":"a"}]}})") ==
        "cache.segments[0].end: missing");
    CHECK(msg(R"({"type":"cache.put","id":"x","entry":"e"})") == "from: missing, and no ttl_s");
    CHECK(msg(R"({"type":"cache.get","id":"x"})") == "entry: missing");
    for (std::string_view line :
         {R"({"type":"cache.stats","id":"x","seed":5})",
          R"({"type":"cache.get","id":"x","seed":5})",
          R"({"type":"cache.put","id":"x","entry":"e"})",
          R"({"type":"cache.delete","id":"x"})",
          R"({"type":"cache.check_render","id":"x","entry":"e"})"}) {
        const Rejection r = rejected(line);
        CHECK_MESSAGE(r.seed == 0u, line);
        CHECK_MESSAGE(r.final, line);
        CHECK_MESSAGE(r.id == "x", line);
    }
}
