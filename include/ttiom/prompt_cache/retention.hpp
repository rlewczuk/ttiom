// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <unordered_map>

#include "ttiom/prompt_cache/store.hpp"

// The Prompt Cache's retention (006-CACHE/RETENTION): sliding TTLs with per-Entry overrides, the orphan rule,
// min_tokens, which Restore Points an Entry keeps, and the ranks every Tier evicts by.
namespace ttiom::prompt_cache {

struct RetentionConfig {
    double ttl_s = 3 * 86400;        // prompt_cache.ttl: sliding, from Entry::last_used
    double orphan_ttl_s = 600;       // prompt_cache.orphan_ttl
    std::int32_t min_tokens = 1024;  // prompt_cache.min_tokens: shorter prompts are read, not stored
    std::int32_t segment_turns = 4;  // segment points kept for the last N turns
};

// Lower is evicted first. An object ranks as its most demanding ref; with no ref, unreferenced until drop_at.
enum Rank : int { expired = 0, unreferenced = 1, old_segment = 2, kept = 3, explicit_ttl = 4 };

class RetentionPolicy final : public Policy {
public:
    using Warn = std::function<void(std::string_view code, std::string_view message)>;
    explicit RetentionPolicy(RetentionConfig, Warn warn = {});

    bool stores(std::int32_t prompt_tokens) const override;
    double expires_at(const Entry&) const override;
    double drop_at(const ObjectFacts&) const override;
    int rank(const ObjectFacts&, double now) const override;
    // Warns prompt_cache_evict_explicit for each explicit-TTL Entry naming it, at most once per Entry per 60 s.
    void evicting(const ObjectFacts&, int rank, Tier, double now) const override;

private:
    int ref_rank(const Ref&, double now) const;

    RetentionConfig cfg_;
    Warn warn_;
    mutable std::unordered_map<std::string, double> warned_;  // Entry id → last warning; the Store serialises calls
};

}  // namespace ttiom::prompt_cache
