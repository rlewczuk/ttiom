// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "engine/cache_lookup.hpp"
#include "engine/scheduler.hpp"
#include "ttiom/engine/backend.hpp"
#include "ttiom/engine/codec.hpp"
#include "ttiom/prompt_cache/key.hpp"
#include "ttiom/prompt_cache/retention.hpp"
#include "ttiom/prompt_cache/store.hpp"
#include "ttiom/protocol/event.hpp"
#include "ttiom/protocol/request.hpp"

// The engine's side of the Prompt Cache (006-CACHE/ENGINE-SAVE, ENGINE-RESTORE; docs/engine.md § Prompt Cache): the
// lookup and restore at admission, a generate's Restore Point targets, the reads after its prompt calls and at its
// end, the commit of its Cache Entry, and the Sessions' resident chains.
namespace ttiom::engine::detail {

class Running;   // engine/request.hpp
struct Request;  // engine/request.hpp

// The namespace of `kv_identity` (ModelInfo's: `name:checksum` lines, split at the last ':', become files,
// `host.form=<f>` the Host Form, any other line a file with no checksum), the salt and the backend's kv_format, at
// Block size 512.
prompt_cache::Key prompt_cache_ns(std::string_view kv_identity, std::string_view salt, std::uint32_t kv_format);

// p(b) for every boundary b = 0 .. items (docs/ENGINE-JSONL.md § Prompt Cache, Boundary → position): the number of
// the prompt's `ids` that end at or before the end of item b − 1, a token spanning two adjacent strings falling
// after their boundary; b itself for a tokens prompt. Empty for a text prompt, and when the ids' bytes do not add up
// to the items' (a tokenizer that normalizes): such a prompt gets no boundary targets.
std::vector<std::int64_t> boundary_positions(const protocol::Prompt&, std::span<const std::int32_t> ids, const Codec&);

// generate.cache.segments in token positions (pos: boundary_positions'): [previous end, p(end)) each, message −1 and
// tool "" when absent. Empty when pos is.
std::vector<prompt_cache::Segment> segment_map(std::span<const protocol::Segment>, std::span<const std::int64_t> pos);

// A Restore Point kind's wire name (docs/ENGINE-JSONL.md § Prompt Cache).
const char* point_kind_name(prompt_cache::PointKind);

// A Restore Point's payload: read_point(R)'s bytes, then read_rows(⌊R/B⌋·B, R)'s (none when R is a multiple of B).
std::uint64_t point_payload_bytes(const KvLayout&, std::int64_t R, std::int32_t block_tokens);

// Step Thread only, but residents(), resident(tokens, kv_tokens) and the Store, which are thread-safe. Made only while
// the Prompt Cache is on.
class PromptCache {
public:
    struct Options {
        std::uint64_t host_bytes = 0;
        prompt_cache::Key ns;
        prompt_cache::RetentionConfig retention;
        std::int32_t sessions = 1;         // the KV sets: every one has a Resident, the choice ranges over them
        std::int32_t device_sessions = 0;  // of them, those beyond the running sessions: cache.stats' device Tier
        std::function<void(std::string_view code, std::string_view message)> warn;
    };
    PromptCache(Options, const KvLayout&);

    prompt_cache::Key ns() const { return store_->ns(); }
    std::int32_t device_sessions() const { return device_sessions_; }
    const std::shared_ptr<prompt_cache::Store>& store() const { return store_; }

    // A generate's lookup at admission against the Sessions (busy: begun and not yet ended or idle), with its Session
    // chosen.
    CacheMatch admit(std::span<const std::int32_t> prompt, const Request&, Backend&);
    // A score's Session: choose_session's no-match rule.
    std::int32_t free_session() const;
    // Running::begin, the `admission`-th request: with `match` (a generate's) its restore, else reset; the Session
    // busy, its resident chain the restored prompt rows. A stored object failing its check is discarded and looked
    // up once more, else R = 0, with warning prompt_cache_restore_failed; `match` is left as restored. Returns the time
    // the restore (or reset) returned: the end of restore_ms.
    std::chrono::steady_clock::time_point begin(
        const Running&, CacheMatch* match, std::uint64_t admission, std::span<const std::int32_t> prompt);
    // The request in `session` is gone: the Session idle.
    void idle(std::int32_t session);
    // A generate's targets after admission (Running::cache_targets): off under min_tokens; else on from R, with the
    // end of prompt, marks and segment ends of its generate.cache.
    CacheTargets targets(const Running&, std::span<const std::int32_t> ids, std::int64_t R);
    // Right after a call that carried r's prompt rows, before any other call: reads `points` (Runner::due_points).
    void after_call(const Running&, std::span<const PlannedPoint> points);
    // At the end of a generate that reached the backend, before its final: the end-of-generation point, the missing
    // Blocks of [0, F), the Entry's commit. The final's `cache` and the request diag's `cache` object.
    struct End {
        protocol::FinalCache cache;
        nlohmann::json diag;
    };
    End end(const Running&);
    // The Sessions' resident chains, a copy (any thread); one of them (the Step Thread, or once run() returned).
    std::vector<Resident> residents() const;
    const Resident& resident(std::int32_t session) const;
    // Any thread: the lowest idle Session whose fed ids are the head's KV rows, tokens[0, kv_tokens). A running
    // Session holds only its restored rows and is never resident.
    std::optional<std::int32_t> resident(std::span<const std::int32_t> tokens, std::int32_t kv_tokens) const;

    // cache.check_render (006-CACHE/RENDER-CHECK/CHECK-ENGINE): the last turn end() committed to a named Entry.
    struct LastTurn {
        std::string request;  // the engine id of the Request
        std::int32_t session = 0;
        std::int64_t admission = 0;  // its Resident's last_used
        std::int32_t turn = 0;       // the index of `record` in Entry::turns
        prompt_cache::TurnRecord record;
    };
    // The Entry's last turn when `request` committed it and it is still the Entry's last; null: stale.
    const LastTurn* last_turn(const prompt_cache::EntryInfo&, std::string_view request) const;
    enum class PointStatus : std::uint8_t { saved, exists, out_of_reach, session_reused, dropped, stale };
    struct RenderPoint {
        PointStatus status = PointStatus::exists;
        std::optional<std::int64_t> point;  // the position serving D: saved or already there
    };
    // The Restore Point serving the render's first difference D (the mismatch's) at u, D clamped to [H, F] and made
    // even below F: exists when the Entry holds a point at u, else saved as kind render from the idle Session's ring
    // when it still holds the turn and reaches u. stale: the Entry changed or went away since `entry` was read;
    // dropped: the host Tier had no room.
    RenderPoint render_point(const LastTurn&, const prompt_cache::EntryInfo& entry, std::int64_t D, Backend&);

private:
    struct Pending {
        CacheTargets targets;  // on false: no reads, no commit
        std::vector<std::int32_t> prompt;
        std::optional<prompt_cache::Chain> chain;  // the prompt's, while on
        std::vector<prompt_cache::Segment> segments;
        std::vector<std::int64_t> marks;  // all of the request's marks, (0, P]; targets.marks only the ones to save
        std::vector<prompt_cache::NewObject> objects;
        std::vector<prompt_cache::PointRef> points;
        double snapshot_ms = 0;
        std::uint64_t stored_bytes = 0;
        std::vector<std::string> dropped;  // what a failed allocation left out
    };
    struct PointRead {
        prompt_cache::PointRef ref;
        std::optional<prompt_cache::NewObject> object;  // none: the store holds the point already
    };
    // The point at `point` from `session`'s ring and tail rows; nullopt when the host Tier has no room.
    std::optional<PointRead> read_point(Backend&, std::int32_t session, const prompt_cache::Chain&, PlannedPoint);
    // read_point into `p`, one point per position.
    void save_point(const Running&, Pending& p, const prompt_cache::Chain&, PlannedPoint);
    // match's upload and restore into r's Session; false (nothing written) when a held object fails its check.
    bool restore(const Running&, const CacheMatch&, std::span<const std::int32_t> prompt);
    std::vector<Resident> residents_for(const Backend&);
    // The admission lookup of `prompt` for `request` (its generate.cache.entry the reference) against `residents`.
    CacheMatch lookup_for(std::span<const std::int32_t> prompt, const Request&, std::span<const Resident> residents);
    void publish(std::int32_t session, const Resident&);
    void remember(const std::string& entry, LastTurn);

    std::shared_ptr<prompt_cache::Store> store_;
    KvLayout layout_;
    std::function<void(std::string_view, std::string_view)> warn_;
    std::int32_t device_sessions_;
    std::vector<Pending> pending_;
    std::map<std::string, LastTurn, std::less<>> last_turns_;  // by Entry; pruned of gone Entries past prune_at_
    std::size_t prune_at_ = 64;
    // Guards residents_: written by the Step Thread, read by the stdin reader (`count`'s copy, cache.get's resident()).
    mutable std::mutex resident_mutex_;
    std::vector<Resident> residents_;
};

}  // namespace ttiom::engine::detail
