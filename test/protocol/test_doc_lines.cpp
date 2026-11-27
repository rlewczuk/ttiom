// SPDX-License-Identifier: Apache-2.0

// Every line of every fenced block of docs/ENGINE-JSONL.md parses strictly (requests through parse() with the default
// Limits, events through strict parse_event()), and re-serialized it is JSON-equal to the original.

#include <algorithm>
#include <array>
#include <nlohmann/json.hpp>
#include <string>
#include <string_view>
#include <variant>

#include "protocol_test.hpp"
#include "ttiom/protocol/event.hpp"
#include "ttiom/protocol/request.hpp"

namespace {

using nlohmann::json;
using namespace ttiom::protocol;

bool is_request_type(const json& j) {
    constexpr std::array<std::string_view, 9> types{
        "generate",
        "score",
        "count",
        "cancel",
        "cache.stats",
        "cache.get",
        "cache.put",
        "cache.delete",
        "cache.check_render"};
    const auto it = j.find("type");
    return it != j.end() && it->is_string() &&
           std::find(types.begin(), types.end(), it->get_ref<const std::string&>()) != types.end();
}

}  // namespace

TEST_CASE("every fenced line of the doc parses strictly and re-serializes JSON-equal") {
    const auto lines = test::fenced_lines();
    CHECK(lines.size() >= 45);  // 50 when written
    for (const std::string& line : lines) {
        const json original = json::parse(line);
        std::string again;
        if (is_request_type(original)) {
            const Parsed p = parse(line, Limits{});
            const auto* r = std::get_if<Request>(&p);
            REQUIRE_MESSAGE(r, line);
            again = serialize(*r);
        } else {
            const auto p = parse_event(line, Mode::strict);
            const auto* e = std::get_if<Event>(&p);
            REQUIRE_MESSAGE(e, line, " ", std::get<BadLine>(p).message);
            again = serialize(*e);
        }
        CHECK_MESSAGE(json::parse(again) == original, line, "\n", again);
    }
}
