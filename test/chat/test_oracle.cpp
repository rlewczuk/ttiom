// SPDX-License-Identifier: Apache-2.0

// The cases of test/chat/encoding_oracle.py (test/data/chat/encoding_cases.jsonl, expected from DeepSeek's
// encode_messages) through the port.

#include <doctest/doctest.h>

#include <sstream>
#include <string>

#include "cases.hpp"
#include "chat/encode.hpp"

namespace {

using namespace ttiom::test::chat;

}  // namespace

// The suites stand outside the anonymous namespace: cppcheck 2.13 fails to parse a TEST_SUITE inside one.
TEST_SUITE("oracle") {
    TEST_CASE("encoding.py's oracle cases") {
        std::istringstream in(read_file(TTIOM_SOURCE_DIR "/test/data/chat/encoding_cases.jsonl"));
        int n = 0;
        for (std::string line; std::getline(in, line); ++n) {
            const auto j = ttiom::chat::ordered_json::parse(line);
            const std::string name = j.at("name").get<std::string>();
            CAPTURE(name);
            const Case c = load_case(j.at("case"));
            const auto parts = ttiom::chat::detail::encode_messages(c.messages, c.mode, c.effort, c.drop_thinking);
            check_case(parts, j.at("expected").get<std::string>());
        }
        CHECK(n >= 20);
    }
}
