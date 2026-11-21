// SPDX-License-Identifier: Apache-2.0

#include "engine/events.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace ttiom::engine::detail {

using nlohmann::json;

Counters operator-(const Counters& a, const Counters& b) {
    return {
        .routed_picks = a.routed_picks - b.routed_picks,
        .hot_picks = a.hot_picks - b.hot_picks,
        .promotions = a.promotions - b.promotions,
        .promotion_failures = a.promotion_failures - b.promotion_failures,
        .evictions = a.evictions - b.evictions};
}

double per_second(std::int64_t n, double ms) { return ms > 0 ? static_cast<double>(n) * 1000.0 / ms : 0.0; }

json phase_breakdown(const perf::Totals& t, double total_ms) {
    json j{{"steps", t.steps}, {"total_ms", total_ms}};
    for (std::size_t i = 0; i < perf::kParts; ++i) {
        j[std::string(perf::kPartNames[i])] = t.ms[i];
    }
    j["other_ms"] = total_ms - t.sum_ms();
    j["writes"] = t.writes;
    j["readbacks"] = t.readbacks;
    j["replays"] = t.replays;
    return j;
}

protocol::FinalEvent final_event(
    const std::string& id,
    protocol::FinishReason reason,
    std::int64_t prompt_tokens,
    std::int64_t completion_tokens,
    std::uint64_t seed,
    bool reproducible,
    const Timings& t,
    const Counters& stats) {
    return {
        .id = id,
        .finish_reason = reason,
        .prompt_tokens = prompt_tokens,
        .completion_tokens = completion_tokens,
        .seed = seed,
        .reproducible = reproducible,
        .timings =
            {.queue_ms = t.queue_ms,
             .tokenize_ms = t.tokenize_ms,
             .prefill_ms = t.prefill_ms,
             .decode_ms = t.decode_ms,
             .score_ms = t.score_ms,
             .prefill_tok_s = per_second(prompt_tokens, t.prefill_ms),
             .decode_tok_s = per_second(completion_tokens, t.decode_ms),
             .breakdown =
                 {{"prefill", phase_breakdown(t.prefill, t.prefill_ms)},
                  {"decode", phase_breakdown(t.decode, t.decode_ms)},
                  {"score", phase_breakdown(t.score, t.score_ms)}}},
        .stats = {
            {"routed_picks", stats.routed_picks},
            {"hot_picks", stats.hot_picks},
            {"promotions", stats.promotions},
            {"promotion_failures", stats.promotion_failures},
            {"evictions", stats.evictions}}};
}

}  // namespace ttiom::engine::detail
