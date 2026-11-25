// SPDX-License-Identifier: Apache-2.0

// A routing trace's facts for the model runs (engine_tier_caps, engine_tiered_cap, batch_repro_capped): the picks and
// their Offline share, and what the Policy moved after the fill.

#pragma once

#include <doctest/doctest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <variant>
#include <vector>

#include "ttiom/placement/policy.hpp"
#include "ttiom/placement/trace.hpp"

namespace ttiom::test::engine {

struct TraceFacts {
    std::uint64_t picks = 0, offline = 0;
    // The last tick with any Prefetch Result (id >= kFirstPrefetchId; 1-based; 0: none), and the ticks from it on
    // with admit, host_evict, prefetch or promote. The fill's end only for a Policy whose every Prefetch is a fill
    // load (static, engine_tier_caps); for one with its own Prefetches (tiered) use fill_done_tick below.
    std::size_t ticks = 0, last_prefetch_result_tick = 0;
    std::size_t moved_from_last_prefetch_result = 0;
    // With trace_facts' fill_loads > 0: the tick at which every fill load (ids kFirstPrefetchId ..
    // kFirstPrefetchId + fill_loads - 1) has its Result (1-based; 0: the fill never completes in the trace), and the
    // ticks after it with admit, with host_evict.
    std::size_t fill_done_tick = 0, fill_results = 0;
    std::uint32_t first_own_prefetch = 0;  // the Policy's least Prefetch id in Decisions; 0: none
    std::size_t admit_after_fill = 0, evict_after_fill = 0;
};

inline TraceFacts trace_facts(const std::filesystem::path& path, std::uint64_t fill_loads = 0) {
    TraceFacts f;
    std::vector<std::uint8_t> fill_seen(fill_loads, 0);
    std::vector<ttiom::placement::TickRecord> ticks;
    ttiom::placement::TraceReader reader(path);
    CHECK(reader.header().minor == 1);
    while (const auto rec = reader.next()) {
        if (const auto* s = std::get_if<ttiom::placement::StepRecord>(&*rec)) {
            CHECK(s->tiers.size() == s->experts.size());
            for (const ttiom::placement::Tier t : s->tiers) {
                ++f.picks;
                f.offline += t == ttiom::placement::Tier::offline ? 1 : 0;
            }
            continue;
        }
        ticks.push_back(std::get<ttiom::placement::TickRecord>(*rec));
        CHECK(ticks.back().host);
        for (const ttiom::placement::Prefetch& q : ticks.back().decisions.prefetch) {
            f.first_own_prefetch = f.first_own_prefetch == 0 ? q.id : std::min(f.first_own_prefetch, q.id);
        }
        for (const ttiom::placement::Result& r : ticks.back().results) {
            if (r.id >= ttiom::placement::kFirstPrefetchId) {
                f.last_prefetch_result_tick = ticks.size();
                const std::uint64_t i = r.id - ttiom::placement::kFirstPrefetchId;
                if (i < fill_loads && fill_seen[i] == 0) {
                    fill_seen[i] = 1;
                    f.fill_done_tick = ++f.fill_results == fill_loads ? ticks.size() : f.fill_done_tick;
                }
            }
        }
    }
    CHECK_FALSE(reader.truncated());
    f.ticks = ticks.size();
    for (std::size_t t = f.last_prefetch_result_tick == 0 ? 0 : f.last_prefetch_result_tick - 1; t < ticks.size();
         ++t) {
        const ttiom::placement::Decisions& d = ticks[t].decisions;
        if (!d.admit.empty() || !d.host_evict.empty() || !d.prefetch.empty() || !d.promote.empty()) {
            ++f.moved_from_last_prefetch_result;
        }
    }
    for (std::size_t t = f.fill_done_tick; f.fill_done_tick > 0 && t < ticks.size(); ++t) {  // the ticks after it
        f.admit_after_fill += ticks[t].decisions.admit.empty() ? 0 : 1;
        f.evict_after_fill += ticks[t].decisions.host_evict.empty() ? 0 : 1;
    }
    return f;
}

}  // namespace ttiom::test::engine
