// SPDX-License-Identifier: Apache-2.0

// The test-side JSON Schema validator: one accepting and one rejecting value per keyword, nested $ref, oneOf as
// anyOf, and the unsupported keywords.

#include "json_schema_check.hpp"

#include <doctest/doctest.h>

#include <nlohmann/json.hpp>
#include <optional>
#include <string>

using nlohmann::json;
using ttiom::test::server::schema_violation;

namespace {

bool ok(const char* schema, const char* value) {
    const auto v = schema_violation(json::parse(schema), json::parse(value));
    if (v) {
        MESSAGE(schema << " " << value << ": " << *v);
    }
    return !v;
}

// The violation, which must exist.
std::string why(const char* schema, const char* value) {
    const auto v = schema_violation(json::parse(schema), json::parse(value));
    REQUIRE_MESSAGE(v, schema << " accepted " << value);
    return *v;  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
}

}  // namespace

TEST_SUITE("json_schema_check") {
    TEST_CASE("type: each name, integer as an integral number, and an array of names") {
        CHECK(ok(R"({"type":"string"})", R"("a")"));
        CHECK(!why(R"({"type":"string"})", "1").empty());
        CHECK(ok(R"({"type":"number"})", "1.5"));
        CHECK(ok(R"({"type":"number"})", "2"));
        CHECK(!why(R"({"type":"number"})", R"("2")").empty());
        CHECK(ok(R"({"type":"integer"})", "-3"));
        CHECK(ok(R"({"type":"integer"})", "4.0"));
        CHECK(!why(R"({"type":"integer"})", "4.5").empty());
        CHECK(ok(R"({"type":"boolean"})", "false"));
        CHECK(!why(R"({"type":"boolean"})", "0").empty());
        CHECK(ok(R"({"type":"null"})", "null"));
        CHECK(!why(R"({"type":"null"})", "false").empty());
        CHECK(ok(R"({"type":"object"})", "{}"));
        CHECK(!why(R"({"type":"object"})", "[]").empty());
        CHECK(ok(R"({"type":"array"})", "[1]"));
        CHECK(!why(R"({"type":"array"})", "{}").empty());
        CHECK(ok(R"({"type":["number","null"]})", "null"));
        CHECK(ok(R"({"type":["number","null"]})", "7"));
        CHECK(!why(R"({"type":["number","null"]})", R"("7")").empty());
    }

    TEST_CASE("properties: a present property validates against its schema") {
        const char* s = R"({"type":"object","properties":{"a":{"type":"integer"}}})";
        CHECK(ok(s, R"({"a":1})"));
        CHECK(ok(s, R"({})"));
        CHECK(why(s, R"({"a":"x"})").starts_with("/a:"));
    }

    TEST_CASE("required: every name present") {
        const char* s = R"({"type":"object","properties":{"a":{}},"required":["a"]})";
        CHECK(ok(s, R"({"a":null})"));
        CHECK(why(s, R"({"b":1})").find("required") != std::string::npos);
    }

    TEST_CASE("additionalProperties: absent allows, false refuses, a schema validates") {
        CHECK(ok(R"({"properties":{"a":{}}})", R"({"a":1,"b":2})"));
        CHECK(ok(R"({"properties":{"a":{}},"additionalProperties":false})", R"({"a":1})"));
        CHECK(why(R"({"properties":{"a":{}},"additionalProperties":false})", R"({"a":1,"b":2})").starts_with("/b:"));
        CHECK(ok(R"({"additionalProperties":{"type":"string"}})", R"({"b":"x"})"));
        CHECK(why(R"({"additionalProperties":{"type":"string"}})", R"({"b":1})").starts_with("/b:"));
        CHECK(ok(R"({"additionalProperties":true})", R"({"b":1})"));
    }

    TEST_CASE("items: every element") {
        const char* s = R"({"type":"array","items":{"type":"string"}})";
        CHECK(ok(s, R"(["a","b"])"));
        CHECK(ok(s, R"([])"));
        CHECK(why(s, R"(["a",2])").starts_with("/1:"));
    }

    TEST_CASE("enum and const, by JSON equality") {
        CHECK(ok(R"({"enum":["red",1,null]})", R"("red")"));
        CHECK(ok(R"({"enum":["red",1,null]})", "1.0"));
        CHECK(!why(R"({"enum":["red",1,null]})", R"("blue")").empty());
        CHECK(ok(R"({"const":{"k":[1]}})", R"({"k":[1]})"));
        CHECK(!why(R"({"const":{"k":[1]}})", R"({"k":[2]})").empty());
    }

    TEST_CASE("anyOf, and oneOf checked as anyOf") {
        const char* any = R"({"anyOf":[{"type":"string"},{"type":"integer"}]})";
        CHECK(ok(any, R"("a")"));
        CHECK(ok(any, "3"));
        CHECK(!why(any, "true").empty());
        // A value matching both branches: 2020-12's oneOf would refuse it; the subset's oneOf is anyOf.
        const char* one = R"({"oneOf":[{"type":"number"},{"type":"integer"}]})";
        CHECK(ok(one, "3"));
        CHECK(!why(one, R"("3")").empty());
    }

    TEST_CASE("nullable adds null") {
        CHECK(ok(R"({"type":"string","nullable":true})", "null"));
        CHECK(ok(R"({"type":"string","nullable":true})", R"("a")"));
        CHECK(!why(R"({"type":"string","nullable":false})", "null").empty());
    }

    TEST_CASE("$ref into $defs and definitions, nested") {
        const char* s = R"({"$defs":{"p":{"type":"object","properties":{"q":{"$ref":"#/definitions/q"}}}},
                            "definitions":{"q":{"type":"integer"}},
                            "type":"object","properties":{"p":{"$ref":"#/$defs/p"}}})";
        CHECK(ok(s, R"({"p":{"q":5}})"));
        CHECK(why(s, R"({"p":{"q":"x"}})").starts_with("/p/q:"));
        CHECK(why(R"({"$ref":"#/$defs/none"})", "1").find("$ref") != std::string::npos);
        CHECK(why(R"({"$ref":"other.json#/a"})", "1").find("$ref") != std::string::npos);
        // A $ref that only leads back to itself is a violation, not a hang.
        CHECK(!why(R"({"$defs":{"a":{"$ref":"#/$defs/a"}},"$ref":"#/$defs/a"})", "1").empty());
    }

    TEST_CASE("boolean schemas") {
        CHECK(ok("true", "1"));
        CHECK(!why("false", "1").empty());
    }

    TEST_CASE("annotations are ignored; any other keyword is unsupported, wherever it sits") {
        CHECK(ok(R"({"$schema":"x","title":"t","description":"d","default":1,"examples":[1],"type":"integer"})", "1"));
        CHECK(why(R"({"type":"string","minLength":1})", R"("a")").find("unsupported keyword") != std::string::npos);
        // In a schema the value never reaches.
        CHECK(why(R"({"properties":{"a":{"pattern":"x"}}})", "{}").find("unsupported keyword") != std::string::npos);
        CHECK(why(R"({"$defs":{"d":{"allOf":[]}}})", "1").find("unsupported keyword") != std::string::npos);
    }
}
