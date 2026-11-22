// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <nlohmann/json.hpp>
#include <string>

#include "engine/request.hpp"
#include "ttiom/engine/backend.hpp"
#include "ttiom/protocol/event.hpp"

namespace ttiom {
struct PromotionReport;  // ttiom/moe/moe_step.hpp
}

// The engine's side of the protocol 2 events (docs/ENGINE-JSONL.md § stdout): the values ttiom_protocol's FinalEvent
// carries, computed from the engine's timings and counters.
namespace ttiom::engine::detail {

// A `final` event with every field § stdout gives it.
protocol::FinalEvent final_event(
    const std::string& id,
    protocol::FinishReason reason,
    std::int64_t prompt_tokens,
    std::int64_t completion_tokens,
    std::uint64_t seed,
    bool reproducible,
    const Timings&,
    const Counters& stats);

Counters operator-(const Counters& a, const Counters& b);
double per_second(std::int64_t n, double ms);  // 0 when ms is 0
// One phase of final.timings.breakdown: steps, total_ms, every component, other_ms = total_ms − their sum, counts,
// then the phase's picks and reader bytes.
nlohmann::json phase_breakdown(const perf::Totals&, const PhaseCounts&, double total_ms);
// The log.level debug diag of one Promotion's Result: {"promotion": {id, layer, expert, copy, source, status,
// duplicate}}.
nlohmann::json promotion_diag(const PromotionReport&);

}  // namespace ttiom::engine::detail
