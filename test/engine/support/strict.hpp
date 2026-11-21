// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <doctest/doctest.h>

#include <optional>
#include <string>
#include <string_view>
#include <variant>

#include "ttiom/protocol/event.hpp"

namespace ttiom::test::engine {

// Why `line` fails ttiom_protocol's strict parse_event (on `stream` when given), or nullopt: every protocol line the
// engine's cases read keeps to docs/ENGINE-JSONL.md.
inline std::optional<std::string> strict_problem(std::string_view line, std::optional<ttiom::protocol::Stream> stream) {
    const auto parsed = ttiom::protocol::parse_event(line, ttiom::protocol::Mode::strict, stream);
    if (const auto* bad = std::get_if<ttiom::protocol::BadLine>(&parsed)) {
        return "not a strict protocol line (" + bad->message + "): " + std::string(line);
    }
    return std::nullopt;
}

// Fails the case on a strict_problem.
inline void check_strict(std::string_view line, std::optional<ttiom::protocol::Stream> stream) {
    if (const auto problem = strict_problem(line, stream)) {
        FAIL_CHECK(*problem);
    }
}

}  // namespace ttiom::test::engine
