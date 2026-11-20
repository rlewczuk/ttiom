// SPDX-License-Identifier: Apache-2.0

// test/data/protocol/requests.jsonl: one {"line", "code", "field"} per case, the expected code and field written by
// hand from docs/ENGINE-JSONL.md § Requests and § Prompts ("code": null, "field": "" for an accepted line). The lines
// are parsed with context_length 16, so that the length rules fit on short lines; CONFORMANCE replays the file against
// an engine started with context_length=16.

#include <nlohmann/json.hpp>
#include <string>
#include <variant>
#include <vector>

#include "protocol_test.hpp"
#include "ttiom/protocol/request.hpp"

namespace {

using nlohmann::json;
using namespace ttiom::protocol;

std::vector<json> golden() {
    std::vector<json> out;
    for (const std::string& l :
         test::lines_of(test::read_file(TTIOM_SOURCE_DIR "/test/data/protocol/requests.jsonl"))) {
        out.push_back(json::parse(l));
    }
    return out;
}

}  // namespace

TEST_CASE("every golden request line gets the code and field of the doc") {
    const auto cases = golden();
    REQUIRE(cases.size() >= 100);
    int accepted = 0;
    for (const json& c : cases) {
        const std::string line = c.at("line").get<std::string>();
        const Parsed p = parse(line, Limits{.context_length = 16});
        if (c.at("code").is_null()) {
            ++accepted;
            CHECK_MESSAGE(std::holds_alternative<Request>(p), line);
            continue;
        }
        const auto* r = std::get_if<Rejection>(&p);
        REQUIRE_MESSAGE(r, line);
        CHECK_MESSAGE(name(r->code) == c.at("code").get<std::string>(), line, " ", r->message);
        CHECK_MESSAGE(r->field == c.at("field").get<std::string>(), line, " ", r->message);
        CHECK_MESSAGE(r->message.rfind(r->field.empty() ? "not " : r->field + ": ", 0) == 0, r->message);
    }
    CHECK(accepted >= 7);  // each request type and prompt form
}
