// SPDX-License-Identifier: Apache-2.0

// The enums' strings against the code tables of docs/ENGINE-JSONL.md, and fatal_code against § Exit codes.

#include <optional>
#include <set>
#include <string>

#include "protocol_test.hpp"
#include "ttiom/protocol/version.hpp"

namespace {

using namespace ttiom::protocol;
using ttiom::protocol::test::doc;
using ttiom::protocol::test::lines_of;

// The first-column codes (`code`) of the table that follows the line `heading` in the doc.
std::set<std::string> table_codes(const std::string& heading) {
    std::set<std::string> codes;
    bool after = false, in_table = false;
    for (const std::string& line : lines_of(doc())) {
        if (line == heading) {
            after = true;
        } else if (after && line.rfind("| `", 0) == 0) {
            in_table = true;
            const auto end = line.find('`', 3);
            codes.insert(line.substr(3, end - 3));
        } else if (in_table) {
            break;
        }
    }
    return codes;
}

// Every enumerator before `unknown`: the enums are contiguous from 0.
template <class E, class Parse>
void check_enum(const std::set<std::string>& codes, Parse parse) {
    REQUIRE(!codes.empty());
    std::set<std::string> named;
    for (int i = 0; i < static_cast<int>(E::unknown); ++i) {
        named.insert(std::string(name(static_cast<E>(i))));
    }
    CHECK(named == codes);
    for (const std::string& c : codes) {
        CHECK_MESSAGE(name(parse(c)) == c, c);
    }
    CHECK(parse("") == E::unknown);
    CHECK(parse("no_such_code") == E::unknown);
}

}  // namespace

TEST_CASE("ErrorCode holds exactly the codes of § Error codes") {
    check_enum<ErrorCode>(table_codes("## Error codes"), parse_error_code);
}

TEST_CASE("WarningCode holds exactly the codes of the warning table") {
    check_enum<WarningCode>(table_codes("Warning codes:"), parse_warning_code);
}

TEST_CASE("FinishReason holds the five reasons of § stdout") {
    check_enum<FinishReason>({"stop", "length", "done", "cancel", "error"}, parse_finish_reason);
}

TEST_CASE("fatal_code maps exits 2-5 to the fatal codes of § Exit codes") {
    CHECK(fatal_code(2) == ErrorCode::bad_config);
    CHECK(fatal_code(3) == ErrorCode::startup_failed);
    CHECK(fatal_code(4) == ErrorCode::backend_error);
    CHECK(fatal_code(5) == ErrorCode::step_timeout);
    for (int s : {0, 1, 6, -1}) {
        CHECK(fatal_code(s) == std::nullopt);
    }
    CHECK(name(ExitCode::ok) == "ok");
    CHECK(name(ExitCode::bad_config) == "bad_config");
    CHECK(name(ExitCode::step_timeout) == "step_timeout");
    CHECK(static_cast<int>(ExitCode::backend_error) == 4);
}

TEST_CASE("the constants of § Requests and § Lines and versions") {
    CHECK(version == 4);
    CHECK(max_id_code_points == 128);
    CHECK(max_stop_strings == 16);
    CHECK(default_max_line_bytes == 8388608);
    CHECK(Limits{}.context_length == 131072);
    CHECK(Limits{}.max_line_bytes == default_max_line_bytes);
}
