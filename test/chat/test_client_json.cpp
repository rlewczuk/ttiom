// SPDX-License-Identifier: Apache-2.0

// parse_json, the depth-checked parse of client JSON: the depth rule and its boundary, discarded versus too deep.

#include <doctest/doctest.h>

#include <cstddef>
#include <string>

#include "ttiom/chat/client_json.hpp"

namespace {

using ttiom::chat::parse_json;

std::string nest_arrays(std::size_t n) { return std::string(n, '[') + std::string(n, ']'); }

std::string nest_objects(std::size_t n) {
    std::string s;
    for (std::size_t i = 0; i < n; ++i) {
        s += R"({"a":)";
    }
    s += "1";
    return s + std::string(n, '}');
}

}  // namespace

TEST_SUITE("client_json") {
    TEST_CASE("parse_json: depth boundary") {
        const auto ok = parse_json(nest_arrays(256));  // the deepest array opens at depth 255
        CHECK_FALSE(ok.too_deep);
        CHECK(ok.value.is_array());
        const auto deep = parse_json(nest_arrays(257));
        CHECK(deep.too_deep);
        CHECK(deep.value.is_discarded());

        const auto ok_o = parse_json(nest_objects(256));
        CHECK_FALSE(ok_o.too_deep);
        CHECK(ok_o.value.is_object());
        CHECK(parse_json(nest_objects(257)).too_deep);
    }

    TEST_CASE("parse_json: very deep, broken and valid text") {
        const auto deep = parse_json(nest_arrays(300000));
        CHECK(deep.too_deep);
        CHECK(deep.value.is_discarded());

        const auto broken = parse_json("{");
        CHECK_FALSE(broken.too_deep);
        CHECK(broken.value.is_discarded());

        const auto valid = parse_json(R"({"b":[1,{"c":null}],"a":"x"})");
        CHECK_FALSE(valid.too_deep);
        CHECK(valid.value.dump() == R"({"b":[1,{"c":null}],"a":"x"})");
    }
}
