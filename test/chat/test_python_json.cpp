// SPDX-License-Identifier: Apache-2.0

// to_json, encoding.py's json.dumps(v, ensure_ascii=False). Expected strings are Python 3's output for the same
// values, pasted in.

#include <doctest/doctest.h>

#include <cstdint>
#include <limits>
#include <string>

#include "chat/python_json.hpp"

namespace {

using ttiom::chat::ordered_json;
using ttiom::chat::detail::to_json;

}  // namespace

// The suites stand outside the anonymous namespace: cppcheck 2.13 fails to parse a TEST_SUITE inside one.
TEST_SUITE("python_json") {
    TEST_CASE("separators and key order") {
        const ordered_json v = ordered_json::parse(R"({"b":1,"a":[1,2,{"z":null,"y":true}]})");
        CHECK(to_json(v) == R"({"b": 1, "a": [1, 2, {"z": null, "y": true}]})");
        CHECK(to_json(ordered_json::parse(R"({"":""})")) == R"({"": ""})");
        CHECK(to_json(ordered_json::parse("[true, false, null, [], {}]")) == "[true, false, null, [], {}]");
    }

    TEST_CASE("string escapes") {
        CHECK(to_json("q\"b\\n\nr\rt\tb\bf\f\x01\x1f\x7f") == "\"q\\\"b\\\\n\\nr\\rt\\tb\\bf\\f\\u0001\\u001f\x7f\"");
        CHECK(to_json("\x1b") == "\"\\u001b\"");
        CHECK(to_json("中文😀") == "\"中文😀\"");
        CHECK(to_json("/<>&'") == "\"/<>&'\"");
    }

    TEST_CASE("integers") {
        CHECK(to_json(-5) == "-5");
        CHECK(to_json(std::uint64_t{1} << 63) == "9223372036854775808");
        CHECK(to_json(std::numeric_limits<std::uint64_t>::max()) == "18446744073709551615");
        CHECK(to_json(std::numeric_limits<std::int64_t>::min()) == "-9223372036854775808");
    }

    TEST_CASE("floats as Python repr") {
        CHECK(to_json(0.1) == "0.1");
        CHECK(to_json(1e-05) == "1e-05");
        CHECK(to_json(0.0001) == "0.0001");
        CHECK(to_json(1e15) == "1000000000000000.0");
        CHECK(to_json(1e16) == "1e+16");
        CHECK(to_json(1.5e16) == "1.5e+16");
        CHECK(to_json(1.2345678901234568e+17) == "1.2345678901234568e+17");
        CHECK(to_json(-0.0) == "-0.0");
        CHECK(to_json(3.0) == "3.0");
        CHECK(to_json(5e-324) == "5e-324");
        CHECK(to_json(1.7976931348623157e+308) == "1.7976931348623157e+308");
        CHECK(to_json(123456.789) == "123456.789");
        CHECK(to_json(1e-7) == "1e-07");
        CHECK(to_json(2.5e-300) == "2.5e-300");
        CHECK(to_json(std::numeric_limits<double>::quiet_NaN()) == "NaN");
        CHECK(to_json(std::numeric_limits<double>::infinity()) == "Infinity");
        CHECK(to_json(-std::numeric_limits<double>::infinity()) == "-Infinity");
    }
}
