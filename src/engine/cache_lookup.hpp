// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "ttiom/engine/backend.hpp"
#include "ttiom/prompt_cache/key.hpp"
#include "ttiom/prompt_cache/store.hpp"
#include "ttiom/protocol/event.hpp"

// The Prompt Cache's lookup at admission and for `count` (006-CACHE/ENGINE-RESTORE spec §§ Lookup, Session choice;
// docs/architecture.md § 8.2.5 rule 3): pure host functions over a prompt, the store and the Sessions' resident
// chains, with no Backend.
namespace ttiom::engine::detail {

// One Session's resident chain, the Step Thread's record (published for `count` under PromptCache's lock).
struct Resident {
    std::shared_ptr<const std::vector<std::int32_t>> tokens;  // the ids fed since its reset or restore; null: none
    std::int64_t position = 0;                                // tokens' count
    std::int64_t reach = 0;                                   // Backend::point_reach: the lowest in-place R
    bool busy = false;
    std::int64_t last_used = -1;  // the admission number of its last Request; −1 never used
    std::int64_t stored = 0;      // the deepest Restore Point committed for tokens at its last end; 0: none
    std::span<const std::int32_t> ids() const {
        return tokens ? std::span<const std::int32_t>(*tokens) : std::span<const std::int32_t>();
    }
};

enum class LookupMode : std::uint8_t { admission, count };
// none; in_place: nothing uploaded; snapshot: a stored point's ring and state uploaded, the rows resident; rows: rows
// from upload.from, then the point's ring and state, uploaded.
enum class MatchSource : std::uint8_t { none, in_place, snapshot, rows };

struct SessionPlan {
    std::int64_t R = 0;
    MatchSource source = MatchSource::none;
};

struct MatchPoint {
    bool live = false;  // a cut of the Session's own ring
    std::int64_t position = 0;
    prompt_cache::Key key{};                        // a stored point's
    std::optional<prompt_cache::PointKind> kind{};  // a stored point's, from an Entry naming it
};

struct Upload {
    std::int64_t from = 0;    // e: the first uploaded row's position; rows below it are the Session's own
    prompt_cache::Hold hold;  // the Blocks overlapping [from, ⌊R/B⌋·B), then the point
};

struct Reference {  // the Entry break detection compares with
    std::string entry;
    std::int64_t common = 0;  // its tokens' common prefix with the prompt
};

struct CacheMatch {
    std::int64_t prompt_tokens = 0;
    std::int32_t blocks = 0;                  // k: leading Cache Blocks present
    std::vector<std::int64_t> shared;         // m_s per Session, busy ones too
    std::vector<SessionPlan> in_place, best;  // I_s and R_s per Session; 0 for a busy one
    std::int32_t session = -1;                // choose_session's; −1 when none is idle and for a count
    std::int64_t cached_tokens = 0, matched_tokens = 0;
    MatchSource source = MatchSource::none;
    MatchPoint point{};
    Upload upload{};
    std::optional<protocol::Tier> tier{};  // none at R = 0
    std::optional<Reference> reference{};  // admission only
};

// Read-only for `count` (no touch, no hold, no choice): R is the maximum over the idle Sessions and the store alone.
// At admission it chooses the Session, holds and touches what it restores, and names the reference (`entry`:
// generate.cache.entry). Any thread: the Store locks itself.
// max_R (SSD-READS' redo after a missing object): no stored object restored past it; in-place cuts are not limited.
CacheMatch lookup(
    std::span<const std::int32_t> prompt,
    prompt_cache::Store&,
    std::span<const Resident>,
    LookupMode,
    std::optional<std::string_view> entry = std::nullopt,
    std::int64_t max_R = -1);

// The idle Session with the largest in_place R > 0 (ties: lowest index); else the least recently used one (never
// used first, ties lowest index); −1 when none is idle. A match without per-Session plans (a score) is no match.
std::int32_t choose_session(const CacheMatch&, std::span<const Resident>);

// Rows [first, end) out of `rows`, rows [begin, end) in rows_bytes' layout (first and begin even, begin <= first).
std::vector<std::byte> slice_rows(
    const KvLayout&, std::int64_t begin, std::int64_t end, std::int64_t first, std::span<const std::byte> rows);

}  // namespace ttiom::engine::detail
