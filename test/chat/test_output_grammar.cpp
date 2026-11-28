// SPDX-License-Identifier: Apache-2.0

// output_grammar's shapes: the reasoning prefix, free content, the DSML calls block, its names, value forms,
// whitespace and escaping, determinism and the constraint checks. Accepted texts follow encoding.py's templates
// (tool_call_template, tool_calls_template, encode_arguments_to_dsml); refused ones are edits of them.

#include <doctest/doctest.h>

#include <stdexcept>
#include <string>
#include <vector>

#include "grammar_check.hpp"
#include "time_bound.hpp"
#include "ttiom/chat/output_constraint.hpp"

namespace {

using namespace ttiom::chat;
using ttiom::test::chat::accepts;
using ttiom::test::chat::json_content;
using ttiom::test::chat::matcher_for;
using ttiom::test::chat::refusal;
using ttiom::test::chat::with_calls;
using ttiom::test::chat::with_reasoning;

using Calls = OutputConstraint::Calls;

const std::string D = "｜DSML｜";

std::string join(const std::vector<std::string>& v, const std::string& sep) {
    std::string out;
    for (std::size_t i = 0; i < v.size(); ++i) {
        out += (i ? sep : "") + v[i];
    }
    return out;
}
// encoding.py's templates (lines 428-437 and encode_arguments_to_dsml).
std::string param(const std::string& name, bool string, const std::string& value) {
    return "<" + D + " parameter name=\"" + name + "\" string=\"" + (string ? "true" : "false") + "\">" + value + "</" +
           D + " parameter>";
}
std::string invoke(const std::string& name, const std::vector<std::string>& params = {}) {
    return "<" + D + " invoke name=\"" + name + "\">\n" + join(params, "\n") + "\n</" + D + " invoke>";
}
std::string block(const std::vector<std::string>& invokes) {
    return "<" + D + " calls>\n" + join(invokes, "\n") + "\n</" + D + " calls>";
}

ordered_json schema(const char* text) { return ordered_json::parse(text); }

const ConstraintTool weather{"get_weather", schema(R"({"type":"object","properties":{"city":{"type":"string"},
    "days":{"type":"integer"},"units":{"enum":["C","F"]},"when":{"type":["string","null"]}},"required":["city"]})")};
const ConstraintTool search{"web::search", schema(R"({"type":"object","properties":{"q":{"type":"string"}}})")};
const ConstraintTool noop{"misc::noop", schema(R"({"type":"object","properties":{}})")};

const std::string paris = invoke("get_weather", {param("city", true, "Paris")});

}  // namespace

// The suites stand outside the anonymous namespace: cppcheck 2.13 fails to parse a TEST_SUITE inside one.
TEST_SUITE("output_grammar") {
    TEST_CASE("reasoning prefix: free text, then </think>, then the content") {
        const OutputConstraint c = with_reasoning({});
        for (const std::string reasoning : {"", "a < b\nand <tag> 中文 😀\r\n\t", "</think as text", "<｜DSML"}) {
            CAPTURE(reasoning);
            CHECK(refusal(matcher_for(c), reasoning + "</think>Answer.\n") == "");
            CHECK(refusal(matcher_for(c), reasoning + "</think>") == "");
        }
        CHECK(refusal(matcher_for(c), "no end") == "not accepting");
        // A special other than </think> in reasoning, and a second </think>.
        CHECK_FALSE(accepts(c, "a<think>b</think>"));
        CHECK_FALSE(accepts(c, "a｜DSML｜b</think>"));
        CHECK_FALSE(accepts(c, "a</think>b</think>"));
    }

    TEST_CASE("free content is any text without specials") {
        const OutputConstraint c{};
        CHECK(accepts(c, ""));
        CHECK(accepts(c, "Hello, <b>world</b>\n\n中文"));
        CHECK_FALSE(accepts(c, "a</think>"));
        CHECK_FALSE(accepts(c, "a<｜User｜>"));
    }

    TEST_CASE("the same constraint gives the same text") {
        OutputConstraint c =
            with_reasoning(with_calls(Calls::optional, {{"f", schema(R"({"properties":{"x":{"type":"string"}}})")}}));
        c.json = schema(R"({"type":"object","properties":{"a":{"type":"integer"}}})");
        CHECK(output_grammar(c) == output_grammar(c));
        const OutputConstraint copy = c;
        CHECK(output_grammar(copy) == output_grammar(c));
    }

    TEST_CASE("inconsistent constraints throw") {
        CHECK_THROWS_AS(output_grammar(with_calls(Calls::optional)), std::invalid_argument);
        CHECK_THROWS_AS(output_grammar(with_calls(Calls::required)), std::invalid_argument);
        OutputConstraint unknown_first = with_calls(Calls::required, {{"f", nullptr}});
        unknown_first.first_tool = "g";
        CHECK_THROWS_AS(output_grammar(unknown_first), std::invalid_argument);
        CHECK_THROWS_AS(output_grammar(with_calls(Calls::optional, {{"bad\xFF", nullptr}})), std::invalid_argument);
        // Calls::none ignores tools and first_tool.
        OutputConstraint none_first;
        none_first.first_tool = "g";
        CHECK_NOTHROW(matcher_for(none_first));
    }

    // The refusal kinds of spec § Tests, by hand (the oracle's accept:false cases add edits of encoding.py renders):
    // an undeclared tool name, another invoke than first_tool first, a second invoke with single_invoke, an
    // undeclared parameter name, the wrong value form, mistyped or malformed JSON in a string="false" value and in
    // JSON content (test_json_schema_grammar.cpp), text or whitespace after the block, a call with Calls::none,
    // content with Calls::required, a special other than </think> in reasoning (above), an empty output with JSON
    // content (test_json_schema_grammar.cpp).
    TEST_CASE("Calls::optional: content, then an optional block, then EOS") {
        const OutputConstraint c = with_calls(Calls::optional, {weather, search});
        CHECK(refusal(matcher_for(c), "Calling.\n\n" + block({paris})) == "");
        CHECK(accepts(c, "Just text."));
        CHECK(accepts(c, ""));
        CHECK(accepts(c, "\n\n" + block({paris})));
        CHECK(accepts(c, block({paris, invoke("web::search", {param("q", true, "a <b> \"c\"\nd")}), paris})));
        CHECK_FALSE(accepts(c, "x\n\n" + block({paris}) + " "));
        CHECK_FALSE(accepts(c, "x\n\n" + block({paris}) + "\n"));
        CHECK_FALSE(accepts(c, "x\n\n" + block({paris}) + "more"));
        CHECK_FALSE(accepts(c, "x\n\n" + block({paris}) + block({paris})));
        CHECK_FALSE(accepts(c, "x\n\n" + block({})));  // no invoke
    }

    TEST_CASE("Calls::required: the block right after the start; Calls::none: no block") {
        const OutputConstraint req = with_calls(Calls::required, {weather});
        CHECK(accepts(req, block({paris})));
        CHECK(accepts(req, "\n\n" + block({paris})));
        CHECK_FALSE(accepts(req, "Sure.\n\n" + block({paris})));
        CHECK(refusal(matcher_for(req), "") == "not accepting");
        const OutputConstraint think = with_reasoning(with_calls(Calls::required, {weather}));
        CHECK(accepts(think, "Need weather.</think>" + block({paris})));
        CHECK_FALSE(accepts(think, "Need weather.</think>Ok." + block({paris})));
        const OutputConstraint none = with_calls(Calls::none, {weather});
        CHECK_FALSE(accepts(none, "Calling.\n\n" + block({paris})));
        CHECK(accepts(none, "No call."));
    }

    TEST_CASE("invoke names, first_tool and single_invoke") {
        const OutputConstraint c = with_calls(Calls::optional, {weather, search, noop});
        CHECK_FALSE(accepts(c, block({invoke("get_time")})));
        CHECK_FALSE(accepts(c, block({invoke("search", {param("q", true, "x")})})));  // the bare name
        CHECK(accepts(c, block({invoke("misc::noop")})));                             // no parameters: ">\n\n</"
        CHECK_FALSE(accepts(c, block({invoke("misc::noop", {param("x", true, "y")})})));
        OutputConstraint first = c;
        first.calls = Calls::required;
        first.first_tool = "web::search";
        const std::string s = invoke("web::search", {param("q", true, "x")});
        CHECK(accepts(first, block({s})));
        CHECK(accepts(first, block({s, paris, s})));
        CHECK_FALSE(accepts(first, block({paris, s})));
        OutputConstraint single = c;
        single.single_invoke = true;
        CHECK(accepts(single, block({paris})));
        CHECK_FALSE(accepts(single, block({paris, paris})));
        // A repeated tool name: the first one's parameters.
        const OutputConstraint dup = with_calls(Calls::optional, {weather, {"get_weather", nullptr}});
        CHECK_FALSE(accepts(dup, block({invoke("get_weather", {param("other", true, "x")})})));
    }

    TEST_CASE("parameters: declared names, any sequence, their value forms") {
        const OutputConstraint c = with_calls(Calls::optional, {weather});
        CHECK(accepts(c, block({invoke("get_weather", {param("days", false, "3"), param("city", true, "Oslo")})})));
        CHECK(accepts(c, block({invoke("get_weather")})));  // required parameters are not enforced
        CHECK(accepts(c, block({invoke("get_weather", {param("city", true, "a"), param("city", true, "b")})})));
        CHECK_FALSE(accepts(c, block({invoke("get_weather", {param("town", true, "Oslo")})})));
        // The forms: a string property is string="true", others string="false", both for a string-or-null.
        CHECK_FALSE(accepts(c, block({invoke("get_weather", {param("city", false, "\"Oslo\"")})})));
        CHECK_FALSE(accepts(c, block({invoke("get_weather", {param("days", true, "3")})})));
        CHECK(accepts(c, block({invoke("get_weather", {param("when", true, "today")})})));
        CHECK(accepts(c, block({invoke("get_weather", {param("when", false, "null")})})));
        CHECK_FALSE(accepts(c, block({invoke("get_weather", {param("when", false, "1")})})));
        // string="false" values: JSON of the property's schema, no outer whitespace.
        CHECK_FALSE(accepts(c, block({invoke("get_weather", {param("days", false, "\"3\"")})})));
        CHECK_FALSE(accepts(c, block({invoke("get_weather", {param("days", false, "3x")})})));
        CHECK_FALSE(accepts(c, block({invoke("get_weather", {param("days", false, " 3")})})));
        // String enum values are raw literals.
        CHECK(accepts(c, block({invoke("get_weather", {param("units", true, "F")})})));
        CHECK_FALSE(accepts(c, block({invoke("get_weather", {param("units", true, "K")})})));
        CHECK_FALSE(accepts(c, block({invoke("get_weather", {param("units", false, "\"F\"")})})));
    }

    TEST_CASE("tools without properties") {
        const OutputConstraint any = with_calls(Calls::optional, {{"f", nullptr}, {"g", schema("{}")}});
        for (const char* tool : {"f", "g"}) {
            CAPTURE(tool);
            CHECK(accepts(any, block({invoke(tool, {param("x y", true, "free"), param("n", false, "[1, {}]")})})));
            CHECK_FALSE(accepts(any, block({invoke(tool, {param("", true, "v")})})));
            CHECK_FALSE(accepts(any, block({invoke(tool, {param("n", false, "[1,")})})));
        }
        const OutputConstraint none =
            with_calls(Calls::optional, {{"f", schema(R"({"type":"object","additionalProperties":false})")}});
        CHECK(accepts(none, block({invoke("f")})));
        CHECK_FALSE(accepts(none, block({invoke("f", {param("x", true, "v")})})));
    }

    TEST_CASE("whitespace before the opener and inside the block") {
        const ordered_json obj = schema(R"({"type":"object","properties":{"a":{"type":"integer"}}})");
        OutputConstraint json = with_calls(Calls::optional, {weather});
        json.json = obj;
        const OutputConstraint req = with_calls(Calls::required, {weather});
        for (const std::string ws : {" ", "\t", "\n", "\r", "\n\n", " \r\n \t\n\n"}) {
            CAPTURE(ws);
            CHECK(accepts(json, "{\"a\": 1}" + ws + block({paris})));
            CHECK(accepts(req, ws + block({paris})));
            CHECK(accepts(json, ws + block({paris})));
        }
        CHECK(accepts(json, "{\"a\": 1}"));
        CHECK(accepts(json, "{\"a\": 1}\n"));
        CHECK_FALSE(accepts(json, "{\"a\": 1}\n\n"));  // past the bounded whitespace, only a block may follow
        CHECK_FALSE(accepts(json, ""));
        CHECK_FALSE(accepts(json, "{\"a\": \"1\"}\n\n" + block({paris})));
        CHECK_FALSE(accepts(json, "Text.\n\n" + block({paris})));
        // encoding.py's exact layout inside the block.
        std::string spaced = block({paris});
        CHECK_FALSE(accepts(req, spaced.replace(spaced.find('\n'), 1, " \n")));
        std::string newline = block({paris});
        CHECK_FALSE(accepts(req, newline.replace(newline.find('\n'), 1, "\n\n")));
        std::string between = block({paris, paris});
        CHECK_FALSE(accepts(req, between.replace(between.find("invoke>\n") + 7, 1, "\n\n")));
        std::string inner = block({paris});
        CHECK_FALSE(accepts(req, inner.replace(inner.find("parameter>") + 10, 1, " \n")));
    }

    TEST_CASE("client strings are escaped: accepted as written, refused with one byte changed") {
        const std::string name = "a\"b\\c中\td";
        const ConstraintTool tool{name, schema(R"({"type":"object","properties":{
            "k\"\\中":{"enum":["x\"y\\z中", 1]}}})")};
        const OutputConstraint c = with_calls(Calls::optional, {tool});
        const std::string key = "k\"\\中";
        CHECK(accepts(c, block({invoke(name)})));
        CHECK(accepts(c, block({invoke(name, {param(key, true, "x\"y\\z中")})})));
        CHECK(accepts(c, block({invoke(name, {param(key, false, "1")})})));
        CHECK_FALSE(accepts(c, block({invoke("a\"b\\c丁\td")})));
        CHECK_FALSE(accepts(c, block({invoke("a\"b/c中\td")})));
        CHECK_FALSE(accepts(c, block({invoke(name, {param("k'\\中", true, "x\"y\\z中")})})));
        CHECK_FALSE(accepts(c, block({invoke(name, {param(key, true, "x\"y/z中")})})));
        CHECK_FALSE(accepts(c, block({invoke(name, {param(key, true, "x\"y\\z丁")})})));
        // The same enum value as JSON content: its JSON text.
        const OutputConstraint json = json_content(schema(R"({"enum":["x\"y\\z中"]})"));
        CHECK(accepts(json, R"("x\"y\\z中")"));
        CHECK_FALSE(accepts(json, R"("x\"y\\z丁")"));
        CHECK_FALSE(accepts(json, R"("x"y\\z中")"));
    }

    // host_server_constrained_e2e T8's failing output: a repeated object parameter whose last value held a lone
    // surrogate escape, which nlohmann refuses (the server then warned bad_json_parameter and kept it as a string).
    // T8's tool C, its properties in the order T8's (unordered) json gives them.
    TEST_CASE("a string=\"false\" object parameter has no lone surrogate; repeated parameters stay allowed") {
        const ConstraintTool plan{"make_plan", schema(R"({"type": "object",
            "$defs": {"step": {"type": "object", "properties": {"n": {"type": "integer"}, "name": {"type": "string"}},
                               "additionalProperties": false}},
            "properties": {"step": {"$ref": "#/$defs/step"}}})")};
        const OutputConstraint c = with_calls(Calls::optional, {plan});
        const auto last = [](const std::string& escape) {
            return "{\"n\"\n :4266821540\n,\"name\" :\"" + escape + "/\"\t\t\t\t}";
        };
        // The failing output's five step values, the last one given.
        const auto steps = [](const std::string& last_value) {
            const std::vector<std::string> values = {
                "{\"n\":7\n\t\t}",
                "{\"n\"\t\t  \t\t:22,\"name\"\t\t:\"r</4\xF1\x9A\x9D\x85</,<\"}",
                "{\"n\"\t:0}",
                "{\"n\"  :7\n}",
                last_value};
            std::vector<std::string> params;
            for (const std::string& v : values) {
                params.push_back(param("step", false, v));
            }
            return "\n\n" + block({invoke("make_plan", params)});
        };
        const auto one = [](const std::string& value) {
            return block({invoke("make_plan", {param("step", false, value)})});
        };
        const std::string lone = last(R"(\uddd2)"), pair = last(R"(\ud83d\ude00)");
        CHECK_FALSE(accepts(c, one(lone)));
        CHECK(refusal(matcher_for(c), one(pair)) == "");
        CHECK_FALSE(accepts(c, steps(lone)));
        CHECK(refusal(matcher_for(c), steps(pair)) == "");
    }

    TEST_CASE("a grammar over a limit is loosened: every schema any JSON value, names and forms kept") {
        ordered_json values = ordered_json::array();
        for (int i = 0; i < 100'000; ++i) {
            values.push_back("value-" + std::to_string(i));
        }
        values.push_back(0);
        const ConstraintTool big{
            "pick", {{"type", "object"}, {"properties", {{"v", {{"enum", values}}}, {"n", {{"type", "integer"}}}}}}};
        OutputConstraint c = with_calls(Calls::optional, {big});
        c.json = schema(R"({"type":"integer"})");
        const ttiom::test::CpuTimer cpu;
        const std::string text = output_grammar(c);
        const auto m = ttiom::test::chat::matcher_for_text(text);
        const double s = cpu.seconds();
        MESSAGE("build and compile: " << s * 1000 << " ms CPU, " << text.size() << " bytes");
        CHECK(s < 1.0 * ttiom::test::time_scale());
        CHECK(text.size() < 1'048'576);  // the exact grammar is over 1 MiB
        const auto ok = [&](const std::string& out) { return refusal(m, out).empty(); };
        const auto calls = [](const std::vector<std::string>& params) {
            return "\n\n" + block({invoke("pick", params)});
        };
        CHECK(refusal(m, calls({param("v", false, R"({"any": [1, "x"]})")})) == "");
        CHECK(ok(calls({param("v", true, "not-a-value"), param("v", false, "0")})));
        CHECK(ok(calls({param("n", false, R"("text")")})));
        CHECK(ok(calls({param("n", false, "1e99")})));  // a loosened number keeps its bounds
        CHECK_FALSE(ok(calls({param("n", false, "1e100")})));
        CHECK(ok(R"({"a": null})"));  // the content schema too
        CHECK_FALSE(ok("\n\n" + block({invoke("other")})));
        CHECK_FALSE(ok(calls({param("w", false, "1")})));
        CHECK_FALSE(ok(calls({param("n", true, "1")})));  // the forms stay
        CHECK_FALSE(ok(calls({param("v", false, "[1,")})));
    }
}
