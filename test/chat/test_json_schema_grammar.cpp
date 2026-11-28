// SPDX-License-Identifier: Apache-2.0

// The JSON Schema converter through output_grammar(json_content(schema)): one accepted and one refused hand-written
// document per keyword of the subset, the loosening of unsupported keywords, $ref recursion and cycles, numbers and
// whitespace. Expected values come from JSON's grammar and JSON Schema's meaning, not from the converter.

#include <doctest/doctest.h>

#include <cstdint>
#include <format>
#include <string>
#include <utility>
#include <vector>

#include "grammar/vocab.hpp"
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

std::string check(const char* schema, const std::string& doc) {
    return refusal(matcher_for(json_content(ordered_json::parse(schema))), doc);
}
bool ok(const char* schema, const std::string& doc) { return check(schema, doc).empty(); }

// `open` n times, then `leaf`, then `close` n times.
std::string nest(int n, const std::string& open, const std::string& leaf, const std::string& close) {
    std::string out;
    for (int i = 0; i < n; ++i) {
        out += open;
    }
    out += leaf;
    for (int i = 0; i < n; ++i) {
        out += close;
    }
    return out;
}

}  // namespace

TEST_SUITE("output_grammar_json") {
    TEST_CASE("type, including type arrays") {
        CHECK(ok(R"({"type":"string"})", R"("a \"q\" \\ \n é 中")"));
        CHECK_FALSE(ok(R"({"type":"string"})", "1"));
        CHECK_FALSE(ok(R"({"type":"string"})", "\"tab\there\""));  // a raw control character
        CHECK(ok(R"({"type":"boolean"})", "false"));
        CHECK_FALSE(ok(R"({"type":"boolean"})", "\"true\""));
        CHECK(ok(R"({"type":"null"})", "null"));
        CHECK_FALSE(ok(R"({"type":"null"})", "0"));
        const char* either = R"({"type":["string","null"]})";
        CHECK(ok(either, "null"));
        CHECK(ok(either, "\"a\""));
        CHECK_FALSE(ok(either, "1"));
    }

    TEST_CASE("numbers follow JSON's grammar, with Python's json.dumps forms") {
        for (const char* n : {"0", "-1", "2.5", "1e+16", "1e-05", "-0.0", "3.0", "1E3"}) {
            CAPTURE(n);
            CHECK(ok(R"({"type":"number"})", n));
        }
        for (const char* n : {"01", ".5", "1.", "+1", "1e", "NaN", "Infinity", "--1"}) {
            CAPTURE(n);
            CHECK_FALSE(ok(R"({"type":"number"})", n));
        }
        CHECK(ok(R"({"type":"integer"})", "-12"));
        CHECK_FALSE(ok(R"({"type":"integer"})", "1.0"));
        CHECK_FALSE(ok(R"({"type":"integer"})", "1e3"));
    }

    TEST_CASE("numbers are bounded to what nlohmann's parse accepts: 19 integer digits, 2 exponent digits") {
        const std::string long_fraction = "0." + std::string(400, '0') + "1";
        const char* infinite = R"({"type":"object","properties":{"a":{"$ref":"#"}},"required":["a"]})";
        // Exact (type number), any value (jany) and the loosened grammar of a schema with no finite instance.
        for (const char* s : {R"({"type":"number"})", "{}", infinite}) {
            CAPTURE(s);
            for (const std::string& n :
                 {std::string("9999999999999999999"),
                  std::string("-1234567890123456789"),
                  std::string("1e99"),
                  std::string("-1.5E-99"),
                  std::string("1E+99"),
                  long_fraction,
                  std::string("1.5e-0")}) {
                CAPTURE(n);
                CHECK(ok(s, n));
            }
            for (const char* n :
                 {"12345678901234567890",
                  "12345678901234567890.5",
                  "12345678901234567890e1",
                  "1e100",
                  "1e+123",
                  "-6e89485",
                  "4e+3736",
                  "1e309",
                  "-3E3084292924"}) {
                CAPTURE(n);
                CHECK_FALSE(ok(s, n));
            }
        }
        CHECK(ok("{}", "[1e99]"));
        CHECK_FALSE(ok("{}", "[1e100]"));
        CHECK_FALSE(ok("{}", R"({"a": 1e100})"));
        CHECK(ok(R"({"type":"integer"})", "9999999999999999999"));
        CHECK(ok(R"({"type":"integer"})", "-9999999999999999999"));
        CHECK_FALSE(ok(R"({"type":"integer"})", "12345678901234567890"));
        CHECK_FALSE(ok(R"({"type":"integer"})", "-12345678901234567890"));
    }

    TEST_CASE("every number the grammar accepts parses with nlohmann") {
        const std::string nines(19, '9');
        const std::vector<std::string> ints = {"0", "-0", "7", nines, "-" + nines, "12345678901234567890"};
        const std::vector<std::string> fracs = {"", ".5", "." + std::string(400, '3')};
        const std::vector<std::string> exps = {"", "e0", "E+99", "e-99", "e100", "e-100", "e+999"};
        int accepted = 0, refused = 0;
        for (const std::string& i : ints) {
            for (const std::string& f : fracs) {
                for (const std::string& e : exps) {
                    const std::string n = std::string(i).append(f).append(e);
                    CAPTURE(n);
                    const std::size_t int_digits = i.size() - (i.starts_with('-') ? 1 : 0);
                    const std::size_t exp_digits = e.empty() ? 0 : e.size() - ((e[1] == '+' || e[1] == '-') ? 2 : 1);
                    const bool in_bounds = int_digits <= 19 && exp_digits <= 2;
                    if (ok(R"({"type":"number"})", n)) {
                        ++accepted;
                        CHECK(in_bounds);
                        CHECK(ordered_json::accept(n));
                        CHECK_NOTHROW((void)ordered_json::parse(n));
                    } else {
                        ++refused;
                        CHECK_FALSE(in_bounds);
                    }
                }
            }
        }
        CHECK(accepted > 0);
        CHECK(refused > 0);
    }

    TEST_CASE("every \\u escape the grammar accepts parses with nlohmann: no lone surrogate") {
        // A \u escape is a code point outside D800-DFFF, or a high surrogate (D800-DBFF) and then a low (DC00-DFFF).
        const std::vector<std::pair<std::string, bool>> escapes = {
            {R"(\u0041)", true},
            {R"(\u00e9)", true},
            {R"(\ud7ff)", true},
            {R"(\ue000)", true},
            {R"(\uFFFF)", true},
            {R"(\ud83d\ude00)", true},
            {R"(\uD83D\uDE00)", true},
            {R"(\udbff\udfff)", true},
            {R"(\ud800)", false},
            {R"(\udbff)", false},
            {R"(\udc00)", false},
            {R"(\uddd2)", false},
            {R"(\uDFFF)", false},
            {R"(\ude00\ud83d)", false},
            {R"(\ud83d\ud83d)", false},
            {R"(\ud83dx)", false},
            {R"(\ud83d\n)", false},
            {R"(\ud83d\u0041)", false},
        };
        int accepted = 0, refused = 0;
        for (const auto& [e, valid] : escapes) {
            const std::string s = "\"a" + e + "b\"";
            // type string, a jany value and a jany object's key.
            for (const auto& [schema, doc] :
                 {std::pair{R"({"type":"string"})", s},
                  std::pair{"{}", "[" + s + "]"},
                  std::pair{"{}", "{" + s + ": 1}"}}) {
                CAPTURE(doc);
                const bool grammar = ok(schema, doc);
                CHECK(grammar == valid);
                CHECK(ordered_json::accept(doc) == valid);
                ++(grammar ? accepted : refused);
            }
        }
        CHECK(accepted > 0);
        CHECK(refused > 0);
    }

    TEST_CASE("properties and required: declared order, required mandatory, no member twice") {
        const char* s = R"({"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"string"},
                            "c":{"type":"boolean"}},"required":["a","c","missing"]})";
        CHECK(ok(s, R"({"a": 1, "c": true})"));
        CHECK(ok(s, R"({"a":1,"b":"x","c":false})"));
        CHECK_FALSE(ok(s, R"({"b": "x", "a": 1, "c": true})"));  // order
        CHECK_FALSE(ok(s, R"({"a": 1})"));                       // c missing
        CHECK_FALSE(ok(s, R"({"a": 1, "c": true, "a": 2})"));    // a twice
        CHECK_FALSE(ok(s, R"({"a": "1", "c": true})"));          // a mistyped
        CHECK_FALSE(ok(s, R"({"a": 1, "c": true,})"));           // malformed
        const char* optional = R"({"type":"object","properties":{"x":{"type":"integer"},"y":{"type":"integer"}}})";
        CHECK(ok(optional, "{}"));
        CHECK(ok(optional, R"({"y": 1})"));
        CHECK(ok(optional, R"({"x": 1, "y": 2})"));
        CHECK_FALSE(ok(optional, R"({"y": 1, "x": 2})"));
        CHECK_FALSE(ok(optional, R"({"z": 1})"));  // additionalProperties absent: no other member
    }

    TEST_CASE("additionalProperties: false, true, a schema, absent") {
        const std::string props = R"("type":"object","properties":{"a":{"type":"integer"}})";
        const std::string no = "{" + props + R"(,"additionalProperties":false})";
        const std::string yes = "{" + props + R"(,"additionalProperties":true})";
        const std::string typed = "{" + props + R"(,"additionalProperties":{"type":"integer"}})";
        CHECK(ok(no.c_str(), R"({"a": 1})"));
        CHECK_FALSE(ok(no.c_str(), R"({"a": 1, "z": 2})"));
        CHECK(ok(yes.c_str(), R"({"a": 1, "z": [1, {"q": null}], "y": "s"})"));
        CHECK(ok(yes.c_str(), R"({"z": 1})"));
        CHECK_FALSE(ok(yes.c_str(), R"({"z": 1, "a": 1, "a": 2})"));  // a twice
        CHECK_FALSE(ok(yes.c_str(), R"({"a": 1, "a": 2})"));
        CHECK_FALSE(ok(yes.c_str(), R"({"a": "x"})"));  // a declared member keeps its type
        CHECK(ok(yes.c_str(), R"({"aa": "x", "": 1, "b": 2})"));
        CHECK(ok(typed.c_str(), R"({"a": 1, "z": 2})"));
        CHECK_FALSE(ok(typed.c_str(), R"({"a": 1, "z": "s"})"));
        CHECK_FALSE(ok(typed.c_str(), R"({"a": 1, "a": 2})"));
        // Without properties.
        CHECK(ok(R"({"type":"object","additionalProperties":false})", "{ }"));
        CHECK_FALSE(ok(R"({"type":"object","additionalProperties":false})", R"({"a": 1})"));
        CHECK(ok(R"({"type":"object","additionalProperties":{"type":"integer"}})", R"({"k": 1, "j": 2})"));
        CHECK_FALSE(ok(R"({"type":"object","additionalProperties":{"type":"integer"}})", R"({"k": "x"})"));
    }

    TEST_CASE("items") {
        const char* s = R"({"type":"array","items":{"type":"integer"}})";
        CHECK(ok(s, "[]"));
        CHECK(ok(s, "[1, 2, -3]"));
        CHECK_FALSE(ok(s, R"([1, "x"])"));
        CHECK_FALSE(ok(s, "[1, 2,]"));
        CHECK(ok(R"({"type":"array"})", R"([1, "x", [null], {}])"));
        CHECK_FALSE(ok(R"({"type":"array"})", "{}"));
    }

    TEST_CASE("enum and const: the values' JSON texts as nlohmann writes them") {
        const char* s = R"({"enum":["red",1,null,{"a":[1]},"中\"q"]})";
        for (const char* v : {R"("red")", "1", "null", R"({"a":[1]})", R"("中\"q")"}) {
            CAPTURE(v);
            CHECK(ok(s, v));
        }
        for (const char* v : {R"("blue")", "2", R"({"a": [1]})", "1.0"}) {
            CAPTURE(v);
            CHECK_FALSE(ok(s, v));
        }
        CHECK(ok(R"({"const":"x"})", R"("x")"));
        CHECK_FALSE(ok(R"({"const":"x"})", R"("y")"));
        // const wins over its siblings (plan decision 2).
        CHECK(ok(R"({"const":3,"type":"string"})", "3"));
    }

    TEST_CASE("anyOf and oneOf are alternatives") {
        for (const char* key : {"anyOf", "oneOf"}) {
            CAPTURE(key);
            const std::string s =
                std::string(R"({")") + key + R"(":[{"type":"string"},{"type":"integer"},)" + R"({"type":"string"}]})";
            CHECK(ok(s.c_str(), R"("a")"));
            CHECK(ok(s.c_str(), "3"));
            CHECK_FALSE(ok(s.c_str(), "true"));
        }
    }

    TEST_CASE("nullable adds null") {
        CHECK(ok(R"({"type":"string","nullable":true})", "null"));
        CHECK(ok(R"({"type":"string","nullable":true})", R"("s")"));
        CHECK_FALSE(ok(R"({"type":"string","nullable":true})", "1"));
        CHECK_FALSE(ok(R"({"type":"string"})", "null"));
    }

    TEST_CASE("$ref into $defs and definitions") {
        const char* defs = R"({"$defs":{"p":{"type":"integer"}},"type":"object",
                               "properties":{"x":{"$ref":"#/$defs/p"}},"required":["x"]})";
        CHECK(ok(defs, R"({"x": 1})"));
        CHECK_FALSE(ok(defs, R"({"x": "a"})"));
        const char* definitions = R"({"definitions":{"a/b":{"enum":["v"]}},"$ref":"#/definitions/a~1b"})";
        CHECK(ok(definitions, R"("v")"));
        CHECK_FALSE(ok(definitions, R"("w")"));
        // An unresolvable or remote $ref is any value.
        CHECK(ok(R"({"$ref":"#/$defs/none"})", "[1]"));
        CHECK(ok(R"({"$ref":"https://example.com/s.json"})", R"({"a": 1})"));
    }

    TEST_CASE("a recursive $ref") {
        const char* tree = R"({"$defs":{"node":{"type":"object","properties":{"v":{"type":"integer"},
                               "kids":{"type":"array","items":{"$ref":"#/$defs/node"}}},"required":["v"]}},
                               "$ref":"#/$defs/node"})";
        CHECK(ok(tree, R"({"v": 1, "kids": [{"v": 2, "kids": [{"v": 3}, {"v": 4, "kids": []}]}]})"));
        CHECK_FALSE(ok(tree, R"({"v": 1, "kids": [{"v": 2, "kids": [{"v": "3"}]}]})"));
        CHECK_FALSE(ok(tree, R"({"v": 1, "kids": [{"kids": []}]})"));
        // The root itself.
        const char* list = R"({"type":"object","properties":{"next":{"$ref":"#"}}})";
        CHECK(ok(list, R"({"next": {"next": {}}})"));
        CHECK_FALSE(ok(list, R"({"next": {"next": 1}})"));
    }

    TEST_CASE("a $ref cycle that consumes nothing is any value; a schema with no finite instance loosens") {
        CHECK(ok(R"({"$ref":"#"})", R"([1, {"a": "b"}])"));
        CHECK(ok(R"({"anyOf":[{"$ref":"#"},{"type":"integer"}]})", R"("s")"));
        CHECK(ok(R"({"$defs":{"a":{"$ref":"#/$defs/b"},"b":{"$ref":"#/$defs/a"}},"$ref":"#/$defs/a"})", "null"));
        const char* infinite = R"({"type":"object","properties":{"a":{"$ref":"#"}},"required":["a"]})";
        CHECK(ok(infinite, "1"));
        CHECK(ok(infinite, R"({"b": []})"));
    }

    TEST_CASE("unsupported keywords only loosen") {
        CHECK(ok(R"({"type":"string","pattern":"^a$","minLength":5})", R"("zzz")"));
        CHECK_FALSE(ok(R"({"type":"string","pattern":"^a$"})", "1"));
        CHECK(ok(R"({"type":"integer","minimum":5})", "1"));
        CHECK(ok(R"({"allOf":[{"type":"string"}]})", "1"));
        CHECK(ok("{}", R"({"any": [true]})"));
    }

    TEST_CASE("json_object is {\"type\":\"object\"}") {
        const char* s = R"({"type":"object"})";
        CHECK(ok(s, "{}"));
        CHECK(ok(s, R"({"a": {"b": [1, {"c": null}], "d": "e"}})"));
        for (const char* v : {"[]", "1", R"("x")", ""}) {
            CAPTURE(v);
            CHECK_FALSE(ok(s, v));
        }
    }

    TEST_CASE("bounded whitespace between JSON tokens") {
        const char* s = R"({"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"array"}}})";
        CHECK(ok(s, R"({"a": 1})"));
        CHECK(ok(s, "{\n  \"a\": 1,\n  \"b\": [\n    1,\n    2\n  ]\n}"));  // json.dumps(indent=2)
        CHECK(ok(s, "\t{\"a\":1}\n"));
        CHECK(ok(s, "{\"a\":" + std::string(20, ' ') + "1}"));
        CHECK_FALSE(ok(s, "{\"a\":" + std::string(21, ' ') + "1}"));
        CHECK_FALSE(ok(s, "{\"a\":\n\n1}"));
        CHECK_FALSE(ok(s, "{\"a\": \n1}"));  // the newline comes first
        CHECK_FALSE(ok(s, "\n\n{}"));
    }

    TEST_CASE("an empty output is refused with JSON content") {
        CHECK(check(R"({"type":"string"})", "") == "not accepting");
        CHECK(check("{}", "") == "not accepting");
    }

    // GRAMMAR r-002 R2-1: ambiguity nested in the left corner multiplies the matcher's stacks per level. Two 40-level
    // $defs chains of anyOf over $refs, arrays and objects stay linear; at 2^40 stacks they would never finish. (The
    // schemas are unambiguous: one whose $refs may skip a level makes the stacks grow at run time, by design.)
    TEST_CASE("40-level $defs chains compile fast and match their 40-deep documents") {
        constexpr int levels = 40;
        const auto def = [](const char* name, int i) { return "#/$defs/" + std::string(name) + std::to_string(i); };
        ordered_json defs = ordered_json::object();
        for (int i = 0; i < levels; ++i) {
            const ordered_json next = {{"$ref", def("d", i + 1)}};
            defs["d" + std::to_string(i)] = {
                {"anyOf", {{{"$ref", def("o", i)}}, {{"type", "array"}, {"items", next}}}}};
            defs["o" + std::to_string(i)] = {{"type", "object"}, {"properties", {{"k", next}}}, {"required", {"k"}}};
            // A chain that consumes nothing between levels: c_i is c_{i+1} or the number i.
            defs["c" + std::to_string(i)] = {{"anyOf", {{{"$ref", def("c", i + 1)}}, {{"const", i}}}}};
        }
        defs["d" + std::to_string(levels)] = {{"type", "integer"}};
        defs["c" + std::to_string(levels)] = {{"const", levels}};
        const ordered_json nested_schema = {{"$defs", defs}, {"$ref", "#/$defs/d0"}};
        const ordered_json chain_schema = {{"$defs", defs}, {"$ref", "#/$defs/c0"}};
        const auto nested = [](int n, const std::string& leaf) {
            std::string doc = leaf;
            for (int i = 0; i < n; ++i) {
                doc = i % 2 ? std::format("[{}]", doc) : std::format("{{\"k\": {}}}", doc);
            }
            return doc;
        };
        const ttiom::test::CpuTimer cpu;
        CHECK(refusal(matcher_for(json_content(nested_schema)), nested(levels, "7")) == "");
        CHECK_FALSE(refusal(matcher_for(json_content(nested_schema)), nested(levels, "\"7\"")).empty());
        CHECK_FALSE(refusal(matcher_for(json_content(nested_schema)), nested(levels - 1, "7")).empty());
        CHECK_FALSE(refusal(matcher_for(json_content(nested_schema)), "[" + nested(levels, "7") + "]").empty());
        CHECK(refusal(matcher_for(json_content(chain_schema)), "17") == "");
        CHECK(refusal(matcher_for(json_content(chain_schema)), "40") == "");
        CHECK_FALSE(refusal(matcher_for(json_content(chain_schema)), "41").empty());
        const double s = cpu.seconds();
        CHECK(s < 1.0 * ttiom::test::time_scale());
    }

    // An additional member's key is any string in dump()'s spelling but the declared keys, also where they hold
    // escapes, controls and non-ASCII characters (nlohmann's spellings: \", \\, \u0001).
    TEST_CASE("additional members' keys exclude the declared keys") {
        const char* s = R"({"type":"object","properties":{"a\"b\\":{"type":"integer"},"\u0001":{"type":"integer"},
                            "中":{"type":"integer"},"ab":{"type":"integer"}},"additionalProperties":{"type":"string"}})";
        CHECK(ok(s, R"({"a\"b\\": 1, "\u0001": 2, "中": 3, "ab": 4})"));
        for (const char* key : {R"("a\"b\\")", R"("\u0001")", R"("中")", R"("ab")"}) {
            CAPTURE(std::string(key));
            CHECK_FALSE(ok(s, std::string("{") + key + R"(: "x"})"));  // a declared member mistyped
        }
        for (const char* key :
             {R"("a")",
              R"("a\"")",
              R"("a\"b")",
              R"("a\"b\\\\")",
              R"("a\"c")",
              R"("\u0002")",
              R"("\u00011")",
              R"("\u0001\n")",
              R"("\t")",
              R"("中中")",
              R"("丁")",
              R"("abc")",
              R"("b")",
              R"("")"}) {
            CAPTURE(std::string(key));
            CHECK(ok(s, std::string("{") + key + R"(: "x"})"));
            CHECK_FALSE(ok(s, std::string("{") + key + ": 1}"));
        }
        CHECK_FALSE(ok(s, R"({"a\u0022b\\": "x"})"));  // an escaped spelling of a declared key
        CHECK_FALSE(ok(s, R"({"ab": 4, "ab": 5})"));
        CHECK_FALSE(ok(s, R"({"ab": 4, "ab": "x"})"));
    }

    // nlohmann's spelling of a key (dump(), ensure_ascii false): raw but for ", \ and controls; \", \\, \b, \f, \n,
    // \r, \t; \u00XX in lowercase hex for the other controls. An additional key is written so, and unlike every
    // declared key, so no declared member appears twice or mistyped in any spelling.
    TEST_CASE("additional members' keys are in dump()'s spelling") {
        const char* s = R"({"type":"object","properties":{"a":{"type":"integer"},"a/b":{"type":"integer"},
                            "é":{"type":"integer"},"\"":{"type":"integer"},"\n":{"type":"integer"},
                            "\u0001":{"type":"integer"}},"additionalProperties":{"type":"string"}})";
        const auto both_refused = [&](const std::string& key) {
            CAPTURE(key);
            CHECK_FALSE(ok(s, "{" + key + R"(: "x"})"));
            CHECK_FALSE(ok(s, "{" + key + ": 1}"));
        };
        // Escaped spellings of the declared keys.
        for (const char* key :
             {R"("\u0061")", R"("a\/b")", R"("\u00e9")", R"("\u00E9")", R"("\u0022")", R"("\u000a")", R"("\u000A")"}) {
            both_refused(key);
        }
        for (const char* key : {R"("a")", R"("a/b")", R"("é")", R"("\"")", R"("\n")", R"("\u0001")"}) {
            CAPTURE(std::string(key));
            CHECK(ordered_json::parse(key).dump() == key);
            CHECK(ok(s, std::string("{") + key + ": 1}"));
            CHECK_FALSE(ok(s, std::string("{") + key + R"(: "x"})"));
        }
        CHECK_FALSE(ok(s, R"({"a": 1, "\u0061": 2})"));
        CHECK_FALSE(ok(s, R"({"\u0061": "x"})"));
        const char* any = R"({"type":"object","properties":{"a":{"type":"integer"}},"additionalProperties":true})";
        CHECK_FALSE(ok(any, R"({"a": 1, "\u0061": 2})"));  // r-004 R4-1
        CHECK_FALSE(ok(any, R"({"\u0061": "x"})"));
        for (const char* key :
             {R"("b")",
              R"("ab")",
              R"("a/")",
              R"("éé")",
              R"("\\")",
              R"("\t")",
              R"("\u000b")",
              R"("\u001f")",
              R"("中")",
              R"("😀")",
              R"("")"}) {
            CAPTURE(std::string(key));
            CHECK(ordered_json::parse(key).dump() == key);
            CHECK(ok(s, std::string("{") + key + R"(: "x"})"));
            CHECK_FALSE(ok(s, std::string("{") + key + ": 1}"));
        }
        // Undeclared keys in another spelling.
        for (const char* key : {R"("\u0062")", R"("\/")", R"("\u000B")", R"("\u0009")", R"("\ud83d\ude00")"}) {
            both_refused(key);
        }
        // Unchanged: keys of an object without declared keys, and string values.
        CHECK(ok(R"({"type":"object","additionalProperties":{"type":"integer"}})", R"({"\u0061": 1, "\/": 2})"));
        CHECK(ok(s, R"({"a": 1, "b": "\u00E9\/"})"));
    }

    // r-002 R2-1: were an additional member's key any string, the declared key "c" would open two paths per level
    // (2.8x the mask time per level, seconds by depth 16).
    TEST_CASE("a recursive schema with declared and additional members keeps one path per level") {
        const OutputConstraint c = json_content(ordered_json::parse(
            R"({"type":"object","properties":{"c":{"$ref":"#"}},"additionalProperties":{"$ref":"#"}})"));
        constexpr int depth = 30;
        auto m = matcher_for(c);
        const ttiom::test::CpuTimer cpu;
        for (int i = 0; i < depth; ++i) {
            REQUIRE(m.accept_bytes(R"({"c": )"));
        }
        const ttiom::grammar::Vocabulary v(ttiom::test::grammar::byte_tokens(), ttiom::test::grammar::byte_eos);
        std::vector<std::uint64_t> bits(v.words());
        m.mask(bits);
        const double s = cpu.seconds();
        MESSAGE("accept and mask at depth " << depth << ": " << s * 1000 << " ms CPU");
        CHECK(s < 0.5 * ttiom::test::time_scale());
        CHECK(refusal(matcher_for(c), nest(depth, R"({"c": )", R"({"x": {}})", "}")) == "");
        CHECK_FALSE(refusal(matcher_for(c), nest(depth, R"({"c": )", R"({"x": {}, "c": {}})", "}")).empty());
    }

    // r-002 R2-2: the converter walks each schema node once, however many paths reach it.
    TEST_CASE("converter work is linear in the schema: shared $refs and repeated types") {
        constexpr int levels = 30;
        // Tool parameter forms through a $defs chain whose every level reaches the next twice (2^levels paths).
        ordered_json defs = ordered_json::object();
        for (int i = 0; i < levels; ++i) {
            const ordered_json next = {{"$ref", "#/$defs/d" + std::to_string(i + 1)}};
            defs["d" + std::to_string(i)] = {{"anyOf", {next, {{"$ref", next["$ref"]}, {"description", "again"}}}}};
        }
        defs["d" + std::to_string(levels)] = {{"enum", {"x", "y"}}};
        const ordered_json params = {
            {"type", "object"}, {"properties", {{"p", {{"$ref", "#/$defs/d0"}}}}}, {"$defs", defs}};
        ttiom::test::CpuTimer cpu;
        const OutputConstraint tool = with_calls(OutputConstraint::Calls::required, {{"f", params}});
        matcher_for(tool);
        CHECK(cpu.seconds() < 0.5 * ttiom::test::time_scale());
        OutputConstraint content = json_content(params);
        CHECK(refusal(matcher_for(content), R"({"p": "y"})") == "");
        CHECK_FALSE(refusal(matcher_for(content), R"({"p": "z"})").empty());
        // A type array that names object twice, nested.
        std::string schema = R"({"type":"integer"})";
        for (int i = 0; i < levels; ++i) {
            schema = std::format(R"({{"type":["object","object"],"properties":{{"a":{}}}}})", schema);
        }
        cpu = {};
        const auto m = matcher_for(json_content(ordered_json::parse(schema)));
        CHECK(cpu.seconds() < 0.5 * ttiom::test::time_scale());
        CHECK(refusal(m, nest(levels, R"({"a": )", "1", "}")) == "");
        CHECK_FALSE(refusal(m, nest(levels, R"({"a": )", "\"1\"", "}")).empty());
    }

    // r-002 R2-3: the converter recurses once per schema level; past max_schema_depth (256) a sub-schema is any
    // value, so a deep client schema neither crashes the process nor builds a deep grammar. Copying a json value
    // recurses once per level too (and overflows ASan's stack at 10k), so every deep value is parsed or moved into
    // place, never copied.
    TEST_CASE("a 10k-deep schema builds, and below the depth cap any value is accepted") {
        constexpr int deep = 10'000;
        const std::string any_of_text = nest(deep, R"({"anyOf":[)", R"({"type":"string"})", "]}");
        const ttiom::test::CpuTimer cpu;
        const auto m = matcher_for(
            json_content(ordered_json::parse(nest(deep, R"({"type":"array","items":)", R"({"type":"integer"})", "}"))));
        CHECK(refusal(m, "[[], []]") == "");
        CHECK(refusal(m, nest(300, "[", R"({"any": "value"})", "]")) == "");
        CHECK_FALSE(refusal(m, nest(200, "[", R"({"any": "value"})", "]")).empty());  // above the cap it holds
        // The same through $refs, anyOf (both walkers, as a tool parameter's forms) and a deep const value.
        ordered_json defs = ordered_json::object();
        for (int i = 0; i < deep; ++i) {
            defs["d" + std::to_string(i)] = {{"$ref", "#/$defs/d" + std::to_string(i + 1)}};
        }
        defs["d" + std::to_string(deep)] = {{"type", "integer"}};
        ordered_json refs = {{"$ref", "#/$defs/d0"}};
        refs["$defs"] = std::move(defs);
        CHECK(accepts(json_content(std::move(refs)), R"("anything")"));
        ordered_json params = ordered_json::object();
        params["properties"]["p"] = ordered_json::parse(any_of_text);
        std::vector<ConstraintTool> tools;
        tools.push_back({"f", std::move(params)});
        matcher_for(with_calls(OutputConstraint::Calls::required, std::move(tools)));
        CHECK(accepts(json_content(ordered_json::parse(any_of_text)), "[1]"));
        CHECK(accepts(json_content(ordered_json::parse(R"({"const":)" + nest(deep, "[", "1", "]") + "}")), "{}"));
        const double s = cpu.seconds();
        MESSAGE("10k-deep schemas: " << s * 1000 << " ms CPU");
        CHECK(s < 1.0 * ttiom::test::time_scale());
    }
}
