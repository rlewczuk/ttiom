// SPDX-License-Identifier: Apache-2.0

#include "ttiom/prompt_cache/retention.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <utility>

namespace ttiom::prompt_cache {

namespace {

constexpr double inf = std::numeric_limits<double>::infinity();
constexpr double warn_interval_s = 60;

std::string_view kind_name(const Ref& r) {
    if (!r.point) {
        return "block";
    }
    switch (r.point->kind) {
        case PointKind::segment: return "segment";
        case PointKind::mark: return "mark";
        case PointKind::prompt_end: return "prompt_end";
        case PointKind::generation_end: return "generation_end";
        case PointKind::render: return "render";
    }
    return "point";
}

}  // namespace

RetentionPolicy::RetentionPolicy(RetentionConfig cfg, Warn warn) : cfg_(cfg), warn_(std::move(warn)) {}

bool RetentionPolicy::stores(std::int32_t prompt_tokens) const { return prompt_tokens >= cfg_.min_tokens; }

double RetentionPolicy::expires_at(const Entry& e) const {
    switch (e.ttl.mode) {
        case Ttl::never: return inf;
        case Ttl::fixed: return e.last_used + e.ttl.seconds;
        case Ttl::inherit: break;
    }
    return e.last_used + cfg_.ttl_s;
}

double RetentionPolicy::drop_at(const ObjectFacts& f) const {
    if (std::isnan(f.unreferenced_since)) {
        return inf;  // referenced: std::max would carry the NaN
    }
    return std::max(f.unreferenced_since, f.last_used) + cfg_.orphan_ttl_s;
}

// The first row of spec.md's table that matches the ref.
int RetentionPolicy::ref_rank(const Ref& r, double now) const {
    const Entry& e = *r.entry;
    if (now >= expires_at(e)) {
        return expired;
    }
    const auto turns = static_cast<std::int32_t>(e.turns.size());
    if (r.point && r.point->turn >= 0 && r.point->turn < turns) {  // else (a restored Entry) by the rows below
        const std::int32_t t = r.point->turn;
        if (r.point->kind == PointKind::prompt_end) {
            const std::int32_t generation_end = e.turns[static_cast<std::size_t>(t)].generation_end;
            for (std::int32_t u = t + 1; u < turns; ++u) {
                if (e.turns[static_cast<std::size_t>(u)].matched >= generation_end) {
                    return unreferenced;  // superseded: a later Request matched through the turn's generation
                }
            }
        }
        if ((r.point->kind == PointKind::segment || r.point->kind == PointKind::render) &&
            t < turns - cfg_.segment_turns) {
            return old_segment;
        }
    }
    return e.ttl.mode == Ttl::inherit ? kept : explicit_ttl;
}

int RetentionPolicy::rank(const ObjectFacts& f, double now) const {
    if (f.refs.empty()) {
        return now >= drop_at(f) ? expired : unreferenced;
    }
    int out = expired;
    for (const Ref& r : f.refs) {
        out = std::max(out, ref_rank(r, now));
    }
    return out;
}

void RetentionPolicy::evicting(const ObjectFacts& f, int rank, Tier tier, double now) const {
    if (rank != explicit_ttl || !warn_) {
        return;
    }
    if (warned_.size() > 64) {
        std::erase_if(warned_, [&](const auto& w) { return now - w.second >= warn_interval_s; });
    }
    for (const Ref& r : f.refs) {
        if (ref_rank(r, now) != explicit_ttl) {
            continue;
        }
        const auto [it, fresh] = warned_.try_emplace(r.entry->id, now);
        if (!fresh) {
            if (now - it->second < warn_interval_s) {
                continue;  // also a second ref of the same Entry in this call
            }
            it->second = now;
        }
        warn_(
            "prompt_cache_evict_explicit",
            "evicting " + std::string(kind_name(r)) + " at " + std::to_string(f.object.position) + " of Entry " +
                r.entry->id + " (explicit TTL) from " + (tier == Tier::host ? "host" : "ssd"));
    }
}

}  // namespace ttiom::prompt_cache
