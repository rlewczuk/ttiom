// SPDX-License-Identifier: Apache-2.0

// OutputParser over hand-written token streams (003-SERVER/OUTPUT-PARSER spec § Tests): each case checks the exact
// event sequence, shown one event per line by show().

#include <doctest/doctest.h>

#include <cstddef>
#include <initializer_list>
#include <nlohmann/json.hpp>
#include <string>
#include <variant>
#include <vector>

#include "parser_stream.hpp"

namespace {

using namespace ttiom::test::chat;
using ttiom::chat::ArgsDelta;
using ttiom::chat::ContentDelta;
using ttiom::chat::OutputEvent;
using ttiom::chat::ParserOptions;
using ttiom::chat::ReasoningDelta;
using ttiom::chat::Start;
using Tok = ttiom::protocol::TokenEvent;
using Toks = std::vector<Tok>;

Toks cat(std::initializer_list<Toks> parts) {
    Toks out;
    for (const auto& p : parts) {
        out.insert(out.end(), p.begin(), p.end());
    }
    return out;
}

// The tokenizer's split of DeepSeek's DSML: plain `<`/`</`, the flagged ｜DSML｜, the plain tail.
Toks open_calls() { return {tok("\n\n<"), flag(DSML), tok(" calls>\n")}; }
Toks close_calls() { return {tok("</"), flag(DSML), tok(" calls>")}; }
Toks invoke(const std::string& name) { return {tok("<"), flag(DSML), tok(" invoke name=\"" + name + "\">\n")}; }
Toks close_invoke() { return {tok("</"), flag(DSML), tok(" invoke>\n")}; }
Toks param(const std::string& name, bool string, const Toks& value) {
    Toks t{
        tok("<"), flag(DSML), tok(" parameter name=\"" + name + "\" string=\"" + (string ? "true" : "false") + "\">")};
    t.insert(t.end(), value.begin(), value.end());
    t.insert(t.end(), {tok("</"), flag(DSML), tok(" parameter>\n")});
    return t;
}
Toks call(const std::string& name, const Toks& params = {}) { return cat({invoke(name), params, close_invoke()}); }

std::string lines(std::initializer_list<std::string> ls) {
    std::string s;
    for (const auto& l : ls) {
        s += l + "\n";
    }
    return s;
}

std::string joined_content(const std::vector<OutputEvent>& events) {
    std::string s;
    for (const auto& e : events) {
        if (const auto* c = std::get_if<ContentDelta>(&e)) {
            s += c->text;
        }
    }
    return s;
}

int count_warnings(const std::vector<OutputEvent>& events, const std::string& code) {
    int n = 0;
    for (const auto& e : events) {
        if (const auto* w = std::get_if<ttiom::chat::Warning>(&e); w && w->code == code) {
            ++n;
        }
    }
    return n;
}

ParserOptions forced(Start::Kind kind, std::string tool = {}) {
    return {Start{kind, std::move(tool)}, std::nullopt, false};
}

// The events sent by the first n pushes.
std::vector<OutputEvent> before(const Run& r, std::size_t n) {
    return {r.events.begin(), r.events.begin() + static_cast<std::ptrdiff_t>(r.after[n - 1])};
}

const std::string W_CONTENT_DSML = "W:dsml_malformed:DSML outside a calls opener in content";

const std::string OPENER = "↵↵<｜DSML｜ calls>↵";
const std::string F_OPEN = R"(<｜DSML｜ invoke name="f">↵)";

}  // namespace

// The suites stand outside the anonymous namespace: cppcheck 2.13 fails to parse a TEST_SUITE inside one.
TEST_SUITE("parser_basic") {
    TEST_CASE("content passes through, one delta per token; EOS dropped") {
        const auto r = run(chat_mode(), {tok("Hello"), tok(" world"), flag(EOS)});
        CHECK(show(r.events) == lines({R"(C"Hello")", R"(C" world")"}));
        CHECK(r.summary.reasoning_tokens == 0);
        CHECK(r.summary.complete_calls == 0);
        CHECK_FALSE(r.summary.malformed);
    }
    TEST_CASE("EOS with released plain text before it: the text stays, the EOS goes") {
        const auto r = run(chat_mode(), {tok("a"), flag("b" + EOS)});
        CHECK(show(r.events) == lines({R"(C"a")", R"(C"b")"}));
    }
    TEST_CASE("no empty events: empty tokens add nothing") {
        const auto r = run(thinking_mode(), {tok(""), tok("r"), tok(""), flag(THINK_END), tok(""), tok("c"), tok("")});
        CHECK(show(r.events) == lines({R"(R"r")", R"(C"c")"}));
        CHECK(r.after == std::vector<std::size_t>{0, 1, 1, 1, 1, 2, 2, 2});
    }
    TEST_CASE("reasoning_tokens counts the token events before the flagged </think>") {
        const auto r =
            run(thinking_mode(), {tok("a"), tok("b"), tok(""), flag(EOS), flag(THINK_END), tok("c"), flag(EOS)});
        CHECK(show(r.events) == lines({R"(R"a")", R"(R"b")", R"(C"c")"}));
        CHECK(r.summary.reasoning_tokens == 4);
        CHECK(run(chat_mode(), {tok("a"), tok("b")}).summary.reasoning_tokens == 0);
    }
    TEST_CASE("</think> spelled in plain tokens stays reasoning") {
        const auto r = run(thinking_mode(), {tok("x</"), tok("think>"), tok("y"), flag(THINK_END), tok("z")});
        CHECK(show(r.events) == lines({R"(R"x</")", R"(R"think>")", R"(R"y")", R"(C"z")"}));
        CHECK(r.summary.reasoning_tokens == 3);
    }
    TEST_CASE("a flagged </think> with a fused plain prefix: the prefix is reasoning, the token not counted") {
        const auto r = run(thinking_mode(), {tok("a"), flag("b" + THINK_END), tok("c")});
        CHECK(show(r.events) == lines({R"(R"a")", R"(R"b")", R"(C"c")"}));
        CHECK(r.summary.reasoning_tokens == 1);
    }
    TEST_CASE("DSML markers inside reasoning are reasoning text") {
        const auto r = run(thinking_mode(), cat({open_calls(), {flag(THINK_END), tok("ok")}}));
        CHECK(show(r.events) == lines({R"(R"↵↵<")", R"(R"｜DSML｜")", R"(R" calls>↵")", R"(C"ok")"}));
    }
    TEST_CASE("other flagged tokens, and a flagged </think> outside reasoning, are text") {
        const auto r = run(chat_mode(), {tok("a"), flag("<｜User｜>"), flag(THINK_END)});
        CHECK(show(r.events) == lines({R"(C"a")", R"(C"<｜User｜>")", R"(C"</think>")"}));
    }
}

TEST_SUITE("parser_calls") {
    TEST_CASE("hold-back: `a < b` is released by the next token") {
        const auto r = run(chat_mode(), {tok("a"), tok(" <"), tok(" b")});
        CHECK(show(r.events) == lines({R"(C"a")", R"(C" < b")"}));
        CHECK(r.after == std::vector<std::size_t>{1, 1, 2, 2});
    }
    TEST_CASE("hold-back: trailing \\n\\n then EOS is released at finish") {
        const auto r = run(chat_mode(), {tok("Hi"), tok("\n\n"), flag(EOS)});
        CHECK(show(r.events) == lines({R"(C"Hi")", R"(C"↵↵")"}));
        CHECK(r.after == std::vector<std::size_t>{1, 1, 1, 2});
    }
    TEST_CASE("the calls opener drops its \\n\\n; string=\"false\" values come whole at their close") {
        const auto r =
            run(chat_mode(),
                cat(
                    {{tok("Sure.")},
                     open_calls(),
                     call("f", cat({param("a", false, {tok("1")}), param("b", false, {tok(" [1,"), tok(" 2] ")})})),
                     close_calls(),
                     {flag(EOS)}}));
        CHECK(
            show(r.events) == lines(
                                  {R"(C"Sure.")",
                                   "S0:f:",
                                   R"(A0"{"a": 1")",
                                   R"(A0", "b": [1, 2]")",
                                   R"(A0"}")",
                                   R"(D0+"{"a": 1, "b": [1, 2]}")"}));
        CHECK(r.summary.complete_calls == 1);
        CHECK_FALSE(r.summary.malformed);
    }
    TEST_CASE("a string=\"false\" value yields its ArgsDelta only at its close") {
        const auto toks =
            cat({open_calls(), call("f", param("a", false, {tok("{\"x\":"), tok(" 1"), tok("}")})), close_calls()});
        const auto r = run(chat_mode(), toks);
        // tokens: 3 opener, 3 invoke, 3 parameter opener, 3 value, then the parameter close's 3
        for (std::size_t i = 9; i < 14; ++i) {
            CHECK(r.after[i] == r.after[8]);
        }
        CHECK(show(r.events) == lines({"S0:f:", R"(A0"{"a": {"x": 1}")", R"(A0"}")", R"(D0+"{"a": {"x": 1}}")"}));
    }
    TEST_CASE("no parameters: {}") {
        const auto r = run(chat_mode(), cat({open_calls(), call("g"), close_calls()}));
        CHECK(show(r.events) == lines({"S0:g:", R"(A0"{}")", R"(D0+"{}")"}));
    }
    TEST_CASE("two invokes: indices 0 and 1") {
        const auto r = run(
            chat_mode(),
            cat({open_calls(), call("f"), call("g", param("n", false, {tok("null")})), close_calls(), {flag(EOS)}}));
        CHECK(
            show(r.events) ==
            lines(
                {"S0:f:", R"(A0"{}")", R"(D0+"{}")", "S1:g:", R"(A1"{"n": null")", R"(A1"}")", R"(D1+"{"n": null}")"}));
        CHECK(r.summary.complete_calls == 2);
    }
    TEST_CASE("content again after </｜DSML｜ calls>, and a second block") {
        const auto r =
            run(chat_mode(),
                cat({open_calls(), call("f"), close_calls(), {tok("\n\nok")}, open_calls(), call("g"), close_calls()}));
        CHECK(
            show(r.events) ==
            lines({"S0:f:", R"(A0"{}")", R"(D0+"{}")", R"(C"↵↵ok")", "S1:g:", R"(A1"{}")", R"(D1+"{}")"}));
    }
    TEST_CASE("a namespaced name: ns::f gives f and ns") {
        const auto r = run(chat_mode(), cat({open_calls(), call("web::search"), close_calls()}));
        CHECK(show(r.events) == lines({"S0:search:web", R"(A0"{}")", R"(D0+"{}")"}));
    }
    TEST_CASE("< + DSML in content that is not a calls opener: content text plus a warning") {
        const auto r = run(chat_mode(), {tok("x <"), flag(DSML), tok(" foo>")});
        CHECK(show(r.events) == lines({R"(C"x")", R"(C" <｜DSML｜")", W_CONTENT_DSML, R"(C" foo>")"}));
        CHECK_FALSE(r.summary.malformed);
    }
    TEST_CASE("a DSML in content without < before it, and a close in content: content text plus a warning") {
        const auto r = run(chat_mode(), {tok("a"), flag(DSML), tok("b </"), flag(DSML), tok(" calls>")});
        CHECK(
            show(r.events) == lines(
                                  {R"(C"a")",
                                   R"(C"｜DSML｜")",
                                   W_CONTENT_DSML,
                                   R"(C"b </")",
                                   R"(C"｜DSML｜")",
                                   W_CONTENT_DSML,
                                   R"(C" calls>")"}));
        CHECK_FALSE(r.summary.malformed);
    }
    TEST_CASE("< + DSML + a tail past ` calls`: released by the token that rules it out") {
        const auto r = run(chat_mode(), {tok("hi\n\n<"), flag(DSML), tok(" callsX"), tok("more")});
        CHECK(show(before(r, 3)) == lines({R"(C"hi")", R"(C"↵↵<｜DSML｜")", W_CONTENT_DSML, R"(C" callsX")"}));
        CHECK(show(r.events) == show(before(r, 3)) + lines({R"(C"more")"}));
    }
    TEST_CASE("a calls opener cut short by the stream end: content text plus a warning") {
        const auto r = run(chat_mode(), {tok("a\n\n<"), flag(DSML), tok(" cal")});
        CHECK(show(r.events) == lines({R"(C"a")", R"(C"↵↵<｜DSML｜")", W_CONTENT_DSML, R"(C" cal")"}));
    }
}

TEST_SUITE("parser_values") {
    TEST_CASE("string=\"true\": the key prefix comes with the first fragment, then each token, then \"") {
        const auto r =
            run(chat_mode(),
                cat(
                    {open_calls(),
                     call("f", cat({param("k", true, {tok("he"), tok("llo")}), param("k2", true, {tok("x")})})),
                     close_calls()}));
        CHECK(
            show(r.events) == lines(
                                  {"S0:f:",
                                   R"(A0"{"k": "he")",
                                   R"(A0"llo")",
                                   R"(A0""")",
                                   R"(A0", "k2": "x")",
                                   R"(A0""")",
                                   R"(A0"}")",
                                   R"(D0+"{"k": "hello", "k2": "x"}")"}));
    }
    TEST_CASE("value text in the opener's token; a missing string= means true") {
        const auto r = run(
            chat_mode(),
            cat(
                {open_calls(),
                 invoke("f"),
                 {tok("<"), flag(DSML), tok(" parameter name=\"k\">hi"), tok("</"), flag(DSML), tok(" parameter>\n")},
                 close_invoke(),
                 close_calls()}));
        CHECK(show(r.events) == lines({"S0:f:", R"(A0"{"k": "hi")", R"(A0""")", R"(A0"}")", R"(D0+"{"k": "hi"}")"}));
    }
    TEST_CASE("a long string value: one ArgsDelta per token, each joined prefix a JSON-string prefix") {
        Toks value;
        for (int i = 0; i < 200; ++i) {
            value.push_back(tok("ab"));
        }
        const auto toks = cat({open_calls(), invoke("f")});
        const auto popen = Toks{tok("<"), flag(DSML), tok(" parameter name=\"k\" string=\"true\">")};
        const auto pclose = Toks{tok("</"), flag(DSML), tok(" parameter>\n")};
        const auto r = run(chat_mode(), cat({toks, popen, value, pclose, close_invoke(), close_calls()}));
        const std::size_t first = toks.size() + popen.size();
        std::string joined, expected;
        for (std::size_t i = 0; i < 200; ++i) {
            CAPTURE(i);
            REQUIRE(r.after[first + i] == r.after[first + i - 1] + 1);
            const auto& a = std::get<ArgsDelta>(r.events[r.after[first + i] - 1]);
            CHECK(a.text == (i == 0 ? std::string(R"({"k": "ab)") : std::string("ab")));
            joined += a.text;
            expected += "ab";
            CHECK(joined == R"({"k": ")" + expected);
        }
        const auto& close = std::get<ArgsDelta>(r.events[r.after[first + 200 + 2] - 1]);
        CHECK(close.text == "\"");
        const auto& done = std::get<ttiom::chat::CallDone>(r.events.back());
        CHECK(nlohmann::json::parse(done.arguments).at("k").get<std::string>().size() == 400);
    }
    TEST_CASE("held < and </ inside a value, released by the next token") {
        const auto r =
            run(chat_mode(),
                cat(
                    {open_calls(),
                     call("f", param("k", true, {tok("a<"), tok("b"), tok("c</"), tok("d>")})),
                     close_calls()}));
        CHECK(
            show(r.events) == lines(
                                  {"S0:f:",
                                   R"(A0"{"k": "a")",
                                   R"(A0"<b")",
                                   R"(A0"c")",
                                   R"(A0"</d>")",
                                   R"(A0""")",
                                   R"(A0"}")",
                                   R"(D0+"{"k": "a<bc</d>"}")"}));
    }
    TEST_CASE("</ + flagged DSML held inside a value, released when the tail is ruled out") {
        const auto r =
            run(chat_mode(),
                cat(
                    {open_calls(),
                     call("f", param("k", true, {tok("a</"), flag(DSML), tok(" invoke>"), tok("b")})),
                     close_calls()}));
        CHECK(
            show(r.events) == lines(
                                  {"S0:f:",
                                   R"(A0"{"k": "a")",
                                   R"(A0"</｜DSML｜ invoke>")",
                                   R"(A0"b")",
                                   R"(A0""")",
                                   R"(A0"}")",
                                   R"(D0+"{"k": "a</｜DSML｜ invoke>b"}")"}));
    }
    TEST_CASE("</ + flagged DSML + a tail past ` parameter` in a value: released by the token that rules it out") {
        const auto head = cat({open_calls(), invoke("f")});
        const auto popen = Toks{tok("<"), flag(DSML), tok(" parameter name=\"k\" string=\"true\">")};
        const auto value = Toks{tok("a</"), flag(DSML), tok(" parameterX"), tok("bbb")};
        const auto r = run(
            chat_mode(),
            cat({head, popen, value, {tok("</"), flag(DSML), tok(" parameter>\n")}, close_invoke(), close_calls()}));
        CHECK(
            show(before(r, head.size() + popen.size() + 3)) ==
            lines({"S0:f:", R"(A0"{"k": "a")", R"(A0"</｜DSML｜ parameterX")"}));
        CHECK(
            show(r.events) == lines(
                                  {"S0:f:",
                                   R"(A0"{"k": "a")",
                                   R"(A0"</｜DSML｜ parameterX")",
                                   R"(A0"bbb")",
                                   R"(A0""")",
                                   R"(A0"}")",
                                   R"(D0+"{"k": "a</｜DSML｜ parameterXbbb"}")"}));
    }
    TEST_CASE("< + flagged DSML and other flagged tokens are value text") {
        const auto r =
            run(chat_mode(),
                cat(
                    {open_calls(),
                     call("f", param("k", true, {tok("a<"), flag(DSML), flag("<｜User｜>")})),
                     close_calls()}));
        CHECK(
            show(r.events) == lines(
                                  {"S0:f:",
                                   R"(A0"{"k": "a")",
                                   R"(A0"<｜DSML｜")",
                                   R"(A0"<｜User｜>")",
                                   R"(A0""")",
                                   R"(A0"}")",
                                   R"(D0+"{"k": "a<｜DSML｜<｜User｜>"}")"}));
    }
    TEST_CASE("the .</ fusion before a parameter close") {
        const auto r =
            run(chat_mode(),
                cat(
                    {open_calls(),
                     invoke("f"),
                     {tok("<"),
                      flag(DSML),
                      tok(" parameter name=\"k\" string=\"true\">"),
                      tok("x"),
                      tok(".</"),
                      flag(DSML),
                      tok(" parameter>\n")},
                     close_invoke(),
                     close_calls()}));
        CHECK(
            show(r.events) ==
            lines({"S0:f:", R"(A0"{"k": "x")", R"(A0".")", R"(A0""")", R"(A0"}")", R"(D0+"{"k": "x."}")"}));
    }
    TEST_CASE("an empty value sends the key prefix and \"\" at its close") {
        const auto r = run(
            chat_mode(),
            cat({open_calls(), call("f", cat({param("k", true, {}), param("e", true, {tok("")})})), close_calls()}));
        CHECK(
            show(r.events) ==
            lines({"S0:f:", R"(A0"{"k": """)", R"(A0", "e": """)", R"(A0"}")", R"(D0+"{"k": "", "e": ""}")"}));
    }
    TEST_CASE("\", \\, newline and a control character are escaped per token; the value is never trimmed") {
        const auto r =
            run(chat_mode(),
                cat(
                    {open_calls(),
                     call("f", param("k", true, {tok(" \""), tok("\\"), tok("\n"), tok("\x01 ")})),
                     close_calls()}));
        CHECK(
            show(r.events) == lines(
                                  {"S0:f:",
                                   R"(A0"{"k": " \"")",
                                   R"(A0"\\")",
                                   R"(A0"\n")",
                                   R"(A0"\u0001 ")",
                                   R"(A0""")",
                                   R"(A0"}")",
                                   R"(D0+"{"k": " \"\\\n\u0001 "}")"}));
    }
    TEST_CASE("CJK and emoji keys and values pass through unescaped") {
        const auto r =
            run(chat_mode(),
                cat({open_calls(), call("天气", param("城市", true, {tok("北京"), tok("😀")})), close_calls()}));
        CHECK(
            show(r.events) == lines(
                                  {"S0:天气:",
                                   R"(A0"{"城市": "北京")",
                                   R"(A0"😀")",
                                   R"(A0""")",
                                   R"(A0"}")",
                                   R"(D0+"{"城市": "北京😀"}")"}));
    }
    TEST_CASE("bad_json_parameter: a string=\"false\" value that is not JSON becomes a JSON string") {
        const auto r =
            run(chat_mode(), cat({open_calls(), call("f", param("k", false, {tok(" abc\"")})), close_calls()}));
        CHECK(
            show(r.events) ==
            lines({"S0:f:", "W:bad_json_parameter:f", R"(A0"{"k": "abc\""")", R"(A0"}")", R"(D0+"{"k": "abc\""}")"}));
    }
}

TEST_SUITE("parser_forced") {
    TEST_CASE("forced calls: the stream starts inside the block") {
        const auto r = run(
            forced(Start::Kind::calls), cat({call("f", param("k", false, {tok("1")})), close_calls(), {flag(EOS)}}));
        CHECK(show(r.events) == lines({"S0:f:", R"(A0"{"k": 1")", R"(A0"}")", R"(D0+"{"k": 1}")"}));
        CHECK(r.summary.complete_calls == 1);
    }
    TEST_CASE("forced invoke: its CallStart comes with the first push's output") {
        const auto r =
            run(forced(Start::Kind::invoke, "ns::f"),
                cat({param("k", true, {tok("v")}), close_invoke(), close_calls(), {flag(EOS)}}));
        CHECK(show(r.events) == lines({"S0:f:ns", R"(A0"{"k": "v")", R"(A0""")", R"(A0"}")", R"(D0+"{"k": "v"}")"}));
        CHECK(r.after[0] == 1);
    }
    TEST_CASE("forced invoke with no tokens before the length finish: CallStart and CallDone{false} at finish") {
        const auto r = run(forced(Start::Kind::invoke, "f"), {}, /*length=*/true);
        CHECK(show(r.events) == lines({"S0:f:", R"(D0-"")"}));
        CHECK(r.summary.malformed);
        CHECK(r.summary.complete_calls == 0);
    }
}

TEST_SUITE("parser_filter") {
    TEST_CASE("allowed_tools: an invoke not allowed becomes one ContentDelta of its raw text at its close") {
        auto o = chat_mode();
        o.allowed_tools = std::set<std::string>{"g"};
        const auto toks = cat({open_calls(), call("f", param("k", true, {tok("v")})), call("g"), close_calls()});
        const auto r = run(o, toks);
        CHECK(
            show(r.events) ==
            lines(
                {R"(C"<｜DSML｜ invoke name="f">↵<｜DSML｜ parameter name="k" string="true">v</｜DSML｜ parameter>↵</｜DSML｜ invoke>")",
                 "W:tool_not_allowed:f",
                 "S0:g:",
                 R"(A0"{}")",
                 R"(D0+"{}")"}));
        CHECK(r.summary.complete_calls == 1);
        // nothing before its close: 3 opener + 3 invoke + 7 parameter + 3 close tokens
        CHECK(r.after[14] == 0);
        CHECK(r.after[15] == 2);
    }
    TEST_CASE("single_call: invokes after the first returned call emit nothing but a warning each") {
        auto o = chat_mode();
        o.single_call = true;
        const auto r =
            run(o,
                cat(
                    {open_calls(),
                     call("f"),
                     call("g", param("k", true, {tok("v")})),
                     call("h", param("n", false, {tok("x")})),
                     close_calls()}));
        CHECK(
            show(r.events) ==
            lines({"S0:f:", R"(A0"{}")", R"(D0+"{}")", "W:extra_tool_call_dropped:g", "W:extra_tool_call_dropped:h"}));
        CHECK(r.summary.complete_calls == 1);
    }
    TEST_CASE("allowed_tools before single_call: consecutive indices") {
        ParserOptions o = chat_mode();
        o.allowed_tools = std::set<std::string>{"g", "h"};
        o.single_call = true;
        const auto r = run(o, cat({open_calls(), call("f"), call("g"), call("f"), call("h"), close_calls()}));
        CHECK(
            show(r.events) == lines(
                                  {R"(C"<｜DSML｜ invoke name="f">↵</｜DSML｜ invoke>")",
                                   "W:tool_not_allowed:f",
                                   "S0:g:",
                                   R"(A0"{}")",
                                   R"(D0+"{}")",
                                   R"(C"<｜DSML｜ invoke name="f">↵</｜DSML｜ invoke>")",
                                   "W:tool_not_allowed:f",
                                   "W:extra_tool_call_dropped:h"}));
        auto o2 = chat_mode();
        o2.allowed_tools = std::set<std::string>{"a", "b"};
        const auto r2 = run(o2, cat({open_calls(), call("a"), call("x"), call("b"), close_calls()}));
        CHECK(
            show(r2.events) == lines(
                                   {"S0:a:",
                                    R"(A0"{}")",
                                    R"(D0+"{}")",
                                    R"(C"<｜DSML｜ invoke name="x">↵</｜DSML｜ invoke>")",
                                    "W:tool_not_allowed:x",
                                    "S1:b:",
                                    R"(A1"{}")",
                                    R"(D1+"{}")"}));
    }
    TEST_CASE("allowed_tools matches the qualified name") {
        auto o = chat_mode();
        o.allowed_tools = std::set<std::string>{"web::search"};
        const auto r = run(o, cat({open_calls(), call("web::search"), close_calls()}));
        CHECK(show(r.events) == lines({"S0:search:web", R"(A0"{}")", R"(D0+"{}")"}));
    }
}

TEST_SUITE("parser_malformed") {
    TEST_CASE("non-whitespace text between tags: the block from its opener on is content") {
        const auto r = run(chat_mode(), cat({{tok("Hi")}, open_calls(), {tok("x"), tok("more"), flag(EOS)}}));
        CHECK(
            show(r.events) ==
            lines({R"(C"Hi")", "C\"" + OPENER + "x\"", "W:dsml_malformed:text between tags", R"(C"more")"}));
        CHECK(r.summary.malformed);
        CHECK(r.summary.complete_calls == 0);
    }
    TEST_CASE("a flagged DSML in a calls block that is not a marker") {
        const auto r = run(chat_mode(), cat({open_calls(), {flag(DSML), tok(" calls>")}}));
        CHECK(
            show(r.events) == lines(
                                  {"C\"" + OPENER + "｜DSML｜\"",
                                   "W:dsml_malformed:DSML that is not a marker in a calls block",
                                   R"(C" calls>")"}));
        CHECK(r.summary.malformed);
    }
    TEST_CASE("a parameter outside an invoke") {
        const auto r = run(chat_mode(), cat({open_calls(), {tok("<"), flag(DSML), tok(" parameter name=\"k\">v")}}));
        CHECK(
            show(r.events) == lines(
                                  {"C\"" + OPENER + R"(<｜DSML｜ parameter name="k">")",
                                   "W:dsml_malformed:a parameter outside an invoke",
                                   R"(C"v")"}));
        CHECK(r.summary.malformed);
    }
    TEST_CASE("a repeated parameter name: one complete call with both pairs in order") {
        // Not malformed: the grammar allows repeats (Epic § Tool arguments). JSON readers keep the last pair.
        SUBCASE("string=\"false\"") {
            const auto r =
                run(chat_mode(),
                    cat(
                        {open_calls(),
                         call("f", cat({param("k", false, {tok("1")}), param("k", false, {tok("2")})})),
                         close_calls(),
                         {flag(EOS)}}));
            CHECK(
                show(r.events) ==
                lines({"S0:f:", R"(A0"{"k": 1")", R"(A0", "k": 2")", R"(A0"}")", R"(D0+"{"k": 1, "k": 2}")"}));
            CHECK(r.summary.complete_calls == 1);
            CHECK_FALSE(r.summary.malformed);
            CHECK(count_warnings(r.events, "dsml_malformed") == 0);
            const auto& done = std::get<ttiom::chat::CallDone>(r.events.back());
            CHECK(nlohmann::json::parse(done.arguments) == nlohmann::json{{"k", 2}});
        }
        SUBCASE("string=\"true\"") {
            const auto r =
                run(chat_mode(),
                    cat(
                        {open_calls(),
                         call("f", cat({param("k", true, {tok("a")}), param("k", true, {tok("b")})})),
                         close_calls(),
                         {flag(EOS)}}));
            CHECK(
                show(r.events) == lines(
                                      {"S0:f:",
                                       R"(A0"{"k": "a")",
                                       R"(A0""")",
                                       R"(A0", "k": "b")",
                                       R"(A0""")",
                                       R"(A0"}")",
                                       R"(D0+"{"k": "a", "k": "b"}")"}));
            CHECK(r.summary.complete_calls == 1);
            CHECK_FALSE(r.summary.malformed);
            CHECK(count_warnings(r.events, "dsml_malformed") == 0);
            const auto& done = std::get<ttiom::chat::CallDone>(r.events.back());
            CHECK(nlohmann::json::parse(done.arguments) == nlohmann::json{{"k", "b"}});
        }
    }
    TEST_CASE("a close that does not match") {
        const auto r = run(chat_mode(), cat({open_calls(), invoke("f"), param("k", true, {tok("ab")}), close_calls()}));
        CHECK(
            show(r.events) ==
            lines(
                {"S0:f:",
                 R"(A0"{"k": "ab")",
                 R"(A0""")",
                 R"(D0-"{"k": "ab"")",
                 "C\"" + OPENER + F_OPEN +
                     R"(<｜DSML｜ parameter name="k" string="true">ab</｜DSML｜ parameter>↵</｜DSML｜ calls>")",
                 "W:dsml_malformed:a close that does not match"}));
        CHECK(r.summary.malformed);
    }
    TEST_CASE("the stream ending inside a block: earlier calls stand, the raw text from the unfinished invoke") {
        const auto r =
            run(chat_mode(),
                cat(
                    {open_calls(),
                     call("f"),
                     invoke("g"),
                     param("k", true, {tok("x")}),
                     {tok("<"), flag(DSML), tok(" parameter name=\"j\" string=\"true\">"), tok("ab"), tok("<")}}));
        CHECK(
            show(r.events) ==
            lines(
                {"S0:f:",
                 R"(A0"{}")",
                 R"(D0+"{}")",
                 "S1:g:",
                 R"(A1"{"k": "x")",
                 R"(A1""")",
                 R"(A1", "j": "ab")",
                 R"(A1"<")",
                 R"(D1-"{"k": "x", "j": "ab<")",
                 R"(C"<｜DSML｜ invoke name="g">↵<｜DSML｜ parameter name="k" string="true">x</｜DSML｜ parameter>↵<｜DSML｜ parameter name="j" string="true">ab<")",
                 "W:dsml_malformed:the stream ended inside a calls block"}));
        CHECK(r.summary.malformed);
        CHECK(r.summary.complete_calls == 1);
    }
    TEST_CASE("the stream ending between invokes after a completed one: the text after its close") {
        const auto r = run(chat_mode(), cat({open_calls(), call("f"), {tok("<")}}));
        CHECK(
            show(r.events) == lines(
                                  {"S0:f:",
                                   R"(A0"{}")",
                                   R"(D0+"{}")",
                                   "C\"↵<\"",
                                   "W:dsml_malformed:the stream ended inside a calls block"}));
        CHECK(r.summary.complete_calls == 1);
    }
    TEST_CASE("length inside a block: the same path without the warning") {
        const auto r =
            run(chat_mode(),
                cat({{tok("Hi")}, open_calls(), invoke("f"), {tok("<"), flag(DSML)}}),
                /*length=*/true);
        CHECK(show(r.events) == lines({R"(C"Hi")", "S0:f:", R"(D0-"")", "C\"" + OPENER + F_OPEN + "<｜DSML｜\""}));
        CHECK(r.summary.malformed);
        CHECK(r.summary.complete_calls == 0);
    }
    TEST_CASE("a marker tail over 1,024 bytes is not a marker") {
        const std::string name(1100, 'n');
        const auto r =
            run(chat_mode(), cat({open_calls(), {tok("<"), flag(DSML), tok(" invoke name=\"" + name + "\">\n")}}));
        const std::string tail = " invoke name=\"" + name + "\">\n";
        CHECK(
            show(r.events) == lines(
                                  {"C\"" + OPENER + "<｜DSML｜" + tail.substr(0, 1025) + "\"",
                                   "W:dsml_malformed:not a valid DSML marker",
                                   "C\"" + tail.substr(1025, tail.size() - 1026) + "↵\""}));
        CHECK(r.summary.malformed);
        // 1,024 bytes still are
        const std::string ok(1024 - std::string(" invoke name=\"\"").size(), 'n');
        const auto r2 = run(chat_mode(), cat({open_calls(), call(ok), close_calls()}));
        CHECK(show(r2.events) == lines({"S0:" + ok + ":", R"(A0"{}")", R"(D0+"{}")"}));
    }
    TEST_CASE("a marker tail broken by another flagged token is not a marker") {
        const auto r = run(chat_mode(), cat({open_calls(), {tok("<"), flag(DSML), tok(" invo"), flag("<｜User｜>")}}));
        CHECK(
            show(r.events) == lines(
                                  {"C\"" + OPENER + "<｜DSML｜ invo\"",
                                   "W:dsml_malformed:a flagged token inside a DSML marker",
                                   R"(C"<｜User｜>")"}));
        CHECK(r.summary.malformed);
        CHECK(count_warnings(r.events, "dsml_malformed") == 1);
    }
    TEST_CASE("after malformed DSML everything is content, EOS still dropped, no further warnings") {
        const auto r = run(chat_mode(), cat({open_calls(), {tok("x")}, open_calls(), {flag(DSML), flag(EOS)}}));
        CHECK(joined_content(r.events) == "\n\n<｜DSML｜ calls>\nx\n\n<｜DSML｜ calls>\n｜DSML｜");
        CHECK(count_warnings(r.events, "dsml_malformed") == 1);
    }
}
