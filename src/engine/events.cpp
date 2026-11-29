// SPDX-License-Identifier: Apache-2.0

#include "engine/events.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "ttiom/moe/moe_step.hpp"

namespace ttiom::engine::detail {

using nlohmann::json;

Counters operator-(const Counters& a, const Counters& b) {
    return {
        .routed_picks = a.routed_picks - b.routed_picks,
        .hot_picks = a.hot_picks - b.hot_picks,
        .promotions = a.promotions - b.promotions,
        .promotion_failures = a.promotion_failures - b.promotion_failures,
        .evictions = a.evictions - b.evictions,
        .host_picks = a.host_picks - b.host_picks,
        .offline_picks = a.offline_picks - b.offline_picks,
        .ssd_demand_bytes = a.ssd_demand_bytes - b.ssd_demand_bytes,
        .ssd_promotion_bytes = a.ssd_promotion_bytes - b.ssd_promotion_bytes,
        .ssd_prefetch_bytes = a.ssd_prefetch_bytes - b.ssd_prefetch_bytes,
        .ssd_fill_bytes = a.ssd_fill_bytes - b.ssd_fill_bytes,
        .ssd_cache_bytes = a.ssd_cache_bytes - b.ssd_cache_bytes,
        .promotions_from_host = a.promotions_from_host - b.promotions_from_host,
        .promotion_bytes = a.promotion_bytes - b.promotion_bytes,
        .promotion_upload_ms = a.promotion_upload_ms - b.promotion_upload_ms,
        .skipped_picks = a.skipped_picks - b.skipped_picks,
        .substituted_picks = a.substituted_picks - b.substituted_picks,
        .drives = drive_delta(a.drives, b.drives)};
}

std::vector<DriveCounters> drive_delta(const std::vector<DriveCounters>& a, const std::vector<DriveCounters>& b) {
    std::vector<DriveCounters> out = a;  // disk and rate_bps: the later value's
    for (std::size_t i = 0; i < out.size() && i < b.size(); ++i) {
        out[i].demand -= b[i].demand;
        out[i].promotion -= b[i].promotion;
        out[i].prefetch -= b[i].prefetch;
        out[i].fill -= b[i].fill;
        out[i].cache -= b[i].cache;
    }
    return out;
}

void add_drive_bytes(std::vector<DriveCounters>& sum, const std::vector<DriveCounters>& delta) {
    if (sum.size() < delta.size()) {
        sum.resize(delta.size());
    }
    for (std::size_t i = 0; i < delta.size(); ++i) {
        sum[i].disk = delta[i].disk;
        sum[i].demand += delta[i].demand;
        sum[i].promotion += delta[i].promotion;
        sum[i].prefetch += delta[i].prefetch;
        sum[i].fill += delta[i].fill;
        sum[i].cache += delta[i].cache;
    }
}

namespace {

// final.stats.drives (with rate_bps) or a phase's drives.
json drives_json(const std::vector<DriveCounters>& drives, bool rate) {
    json out = json::array();
    for (const DriveCounters& d : drives) {
        json j{
            {"disk", d.disk},
            {"demand", d.demand},
            {"promotion", d.promotion},
            {"prefetch", d.prefetch},
            {"fill", d.fill},
            {"cache", d.cache}};
        if (rate) {
            j["rate_bps"] = d.rate_bps;
        }
        out.push_back(std::move(j));
    }
    return out;
}

}  // namespace

json promotion_diag(const PromotionReport& r) {
    const char* status = r.status == placement::Result::Status::done     ? "done"
                         : r.status == placement::Result::Status::failed ? "failed"
                                                                         : "cancelled";
    return {
        {"promotion",
         {{"id", r.id},
          {"layer", r.layer},
          {"expert", r.expert},
          {"copy", r.copy},
          {"source", r.from_host ? "host" : "ssd"},
          {"status", status},
          {"duplicate", r.duplicate}}}};
}

double per_second(std::int64_t n, double ms) { return ms > 0 ? static_cast<double>(n) * 1000.0 / ms : 0.0; }

json phase_breakdown(const perf::Totals& t, const PhaseCounts& c, double total_ms) {
    json j{{"steps", t.steps}, {"total_ms", total_ms}};
    for (std::size_t i = 0; i < perf::kParts; ++i) {
        j[std::string(perf::kPartNames[i])] = t.ms[i];
    }
    j["other_ms"] = total_ms - t.sum_ms();
    j["writes"] = t.writes;
    j["readbacks"] = t.readbacks;
    j["replays"] = t.replays;
    j["stall_ms"] = t.stall_ms;  // within cold_ms: not part of other_ms's subtraction
    j["demand_reads"] = t.demand_reads;
    j["demand_bytes"] = t.demand_bytes;
    j["demand_queue_ms"] = t.demand_queue_ms;
    j["demand_read_ms"] = t.demand_read_ms;
    const std::optional<double> p50 = t.demand_ms.p50();  // queue + read per demand read; null without one
    j["demand_ms_p50"] = p50 ? json(*p50) : json(nullptr);
    const std::optional<double> up50 = t.demand_ms_uploading.p50();  // the reads submitted during an upload
    j["demand_ms_p50_uploading"] = up50 ? json(*up50) : json(nullptr);
    j["demand_offline_bytes"] = t.demand_offline_bytes;  // steps of ≤ 32 rows: their distinct Offline Experts
    j["stream_reads"] = t.stream_reads;  // chunk steps (PREFILL-STREAM); their reads are in demand_* too
    j["stream_bytes"] = t.stream_bytes;
    j["stream_offline_bytes"] = t.stream_offline_bytes;
    j["stream_joins"] = t.stream_joins;
    j["stream_stall_ms"] = t.stream_stall_ms;
    j["stream_span_ms"] = t.stream_span_ms;
    j["routed_picks"] = c.routed_picks;
    j["hot_picks"] = c.hot_picks;
    j["host_picks"] = c.host_picks;
    j["offline_picks"] = c.offline_picks;
    j["ssd_demand_bytes"] = c.ssd_demand_bytes;
    j["ssd_promotion_bytes"] = c.ssd_promotion_bytes;
    j["ssd_prefetch_bytes"] = c.ssd_prefetch_bytes;
    j["ssd_fill_bytes"] = c.ssd_fill_bytes;
    j["ssd_cache_bytes"] = c.ssd_cache_bytes;
    j["drives"] = drives_json(c.drives, false);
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
    const Counters& stats,
    double own_stall_ms,
    std::int64_t cached_tokens) {
    return {
        .id = id,
        .finish_reason = reason,
        .prompt_tokens = prompt_tokens,
        .completion_tokens = completion_tokens,
        .cached_tokens = cached_tokens,
        .seed = seed,
        .reproducible = reproducible,
        .timings =
            {.queue_ms = t.queue_ms,
             .tokenize_ms = t.tokenize_ms,
             .prefill_ms = t.prefill_ms,
             .decode_ms = t.decode_ms,
             .score_ms = t.score_ms,
             .prefill_tok_s = per_second(prompt_tokens - cached_tokens, t.prefill_ms),
             .decode_tok_s = per_second(completion_tokens, t.decode_ms),
             .grammar_ms = t.grammar_ms,
             .mask_ms = t.mask_ms,
             .breakdown =
                 {{"prefill", phase_breakdown(t.prefill, t.prefill_counts, t.prefill_ms)},
                  {"decode", phase_breakdown(t.decode, t.decode_counts, t.decode_ms)},
                  {"score", phase_breakdown(t.score, t.score_counts, t.score_ms)}}},
        .stats = {
            {"routed_picks", stats.routed_picks},
            {"hot_picks", stats.hot_picks},
            {"promotions", stats.promotions},
            {"promotions_from_host", stats.promotions_from_host},
            {"promotion_bytes", stats.promotion_bytes},
            {"promotion_upload_ms", stats.promotion_upload_ms},
            {"promotion_failures", stats.promotion_failures},
            {"evictions", stats.evictions},
            {"host_picks", stats.host_picks},
            {"offline_picks", stats.offline_picks},
            {"skipped_picks", stats.skipped_picks},
            {"substituted_picks", stats.substituted_picks},
            {"ssd_demand_bytes", stats.ssd_demand_bytes},
            {"ssd_promotion_bytes", stats.ssd_promotion_bytes},
            {"ssd_prefetch_bytes", stats.ssd_prefetch_bytes},
            {"ssd_fill_bytes", stats.ssd_fill_bytes},
            {"ssd_cache_bytes", stats.ssd_cache_bytes},
            {"drives", drives_json(stats.drives, true)},
            // The steps that carried the request's rows (Timings: each step's delta charged to every request in it).
            {"stall_ms", t.prefill.stall_ms + t.decode.stall_ms + t.score.stall_ms},
            {"own_stall_ms", own_stall_ms}}};
}

}  // namespace ttiom::engine::detail
