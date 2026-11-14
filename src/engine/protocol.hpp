// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <functional>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <string_view>
#include <variant>

#include "engine/request.hpp"
#include "ttiom/engine/backend.hpp"

// The JSONL protocol's arrival checks and event fields (002-ENGINE/ENGINE spec § Protocol; REQUESTS spec § Protocol).
namespace ttiom::engine::protocol {

struct Blank {};  // a blank line: ignored

struct Rejection {
    std::string code;  // bad_json or bad_request
    std::string message{};
    std::optional<std::string> id{};  // set when usable
    bool final = false;               // the id is accepted: a final `error` too, not only the stderr `error`
    std::uint64_t seed = 0;
};

struct Cancel {
    std::string id;
};

using Parsed = std::variant<Blank, Rejection, Cancel, detail::Request>;

// One stdin line, checked in decision 6's order. `live` tells whether an id is queued or running.
Parsed parse(
    std::string_view line,
    const detail::Limits&,
    const std::function<bool(const std::string&)>& live,
    detail::Clock::time_point now);

// A `final` event with every field of decision 2.
nlohmann::json final_event(
    const std::string& id,
    std::string_view reason,
    std::int64_t prompt_tokens,
    std::int64_t completion_tokens,
    std::uint64_t seed,
    bool reproducible,
    const detail::Timings&,
    const Counters& stats);

nlohmann::json error_object(std::string_view code, std::string_view message);
// One stdout or stderr line of the protocol: the event as compact JSON (invalid UTF-8 replaced) and a newline. The
// only serialiser of protocol lines: Engine's events and the foreign-output lines written without an Engine.
std::string event_line(const nlohmann::json& event);
Counters operator-(const Counters& a, const Counters& b);
double per_second(std::int64_t n, double ms);  // 0 when ms is 0
// One phase of final.timings.breakdown: steps, total_ms, every component, other_ms = total_ms − their sum, counts.
nlohmann::json phase_breakdown(const perf::Totals&, double total_ms);

}  // namespace ttiom::engine::protocol
