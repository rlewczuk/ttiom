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
#include "ttiom/prompt_cache/ssd.hpp"
#include "ttiom/prompt_cache/store.hpp"
#include "ttiom/protocol/event.hpp"
#include "ttiom/protocol/request.hpp"

// The engine's side of the Prompt Cache (006-CACHE/ENGINE-SAVE, ENGINE-RESTORE; docs/engine.md § Prompt Cache): the
// lookup and restore at admission, a generate's Restore Point targets, the reads after its prompt calls and at its
// end, the commit of its Cache Entry, and the Sessions' resident chains.
namespace ttiom::engine {
class DelayedPreadReader;  // engine/cache_reads.hpp
}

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

// The positions planned whatever segment_gap says (CacheTargets::keep), unfiltered, over a segment_map: the Anchor,
// the end of the leading run of header, system, tools and tool_schema segments when it holds one that is not the
// header (chat::marks' rule, src/chat/template.cpp), and the start of the last message ending at or before H (the
// begin of its first segment).
std::vector<std::int64_t> kept_points(std::span<const prompt_cache::Segment> map, std::int64_t H);

// Q, CacheTargets::pre_token, unfiltered: the position of the first token at or after ttiom::join_start of the run
// of adjacent strings that ends at item b − 1 (pos: boundary_positions'). A later prompt that appends to this one
// (a join) can merge that last pre-token with the joined text, moving the shared prefix before p(b); every token before
// Q stays. Strings after b play no part: the bound holds for any appended text. nullopt unless the prompt is parts
// with boundaries and item b − 1 is a string (after a special nothing merges); a tokens prompt has no text, and its ids
// need not be canonical.
std::optional<std::int64_t> pre_token_point(
    const protocol::Prompt&,
    std::span<const std::int32_t> ids,
    std::span<const std::int64_t> pos,
    const Codec&,
    std::int64_t b);

// A Restore Point kind's wire name (docs/ENGINE-JSONL.md § Prompt Cache).
const char* point_kind_name(prompt_cache::PointKind);

// A Restore Point's payload: read_point(R)'s bytes, then read_rows(⌊R/B⌋·B, R)'s (none when R is a multiple of B).
std::uint64_t point_payload_bytes(const KvLayout&, std::int64_t R, std::int32_t block_tokens);

// A generate's arrival prefetch (SSD-READS): its chain up to the Restore Point held against eviction, the objects only
// on SSD being read into the host Tier. Its Hold is freed only after the fetch's done ran or its cancel returned
// (SSD-STORE R2-1). Destroyed with at most queue_mutex held, never out_mutex: it may cancel through the Tier, which
// takes the Store's lock. A closed Tier (Link::tier null) has cancelled and waited for every read already.
class Prefetch {
public:
    struct Link {
        std::mutex mutex;
        prompt_cache::SsdTier* tier = nullptr;
    };
    Prefetch(std::shared_ptr<Link>, prompt_cache::Hold);
    ~Prefetch();
    Prefetch(const Prefetch&) = delete;
    Prefetch& operator=(const Prefetch&) = delete;
    // Ends the fetch: its unfinished reads cancelled; then its result (indexes into hold().objects()).
    const prompt_cache::FetchResult& finish();
    const prompt_cache::Hold& hold() const { return hold_; }

private:
    friend class PromptCache;
    struct State {
        std::mutex mutex;
        bool done = false;
        prompt_cache::FetchResult result;
    };
    void cancel();

    std::shared_ptr<Link> link_;
    prompt_cache::Hold hold_;
    std::shared_ptr<State> state_ = std::make_shared<State>();
    std::uint64_t fetch_ = 0;
    bool started_ = false, finished_ = false;
};

// Step Thread only, but residents(), resident(tokens, kv_tokens), prefetch() and the Store, which are thread-safe.
// Made only while the Prompt Cache is on.
class PromptCache {
public:
    struct Options {
        std::uint64_t host_bytes = 0;
        prompt_cache::Key ns;
        prompt_cache::RetentionConfig retention;
        std::int32_t sessions = 1;         // the KV sets: every one has a Resident, the choice ranges over them
        std::int32_t device_sessions = 0;  // of them, those beyond the running sessions: cache.stats' device Tier
        std::function<void(std::string_view code, std::string_view message)> warn;
        std::vector<int> cpus;  // the Store's sweeper and the SSD Tier's writer; empty: the creating thread's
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

    // The SSD Tier (SSD-READS), opened by run() before `ready` over the usable dirs: a failure is one
    // prompt_cache_dir_unusable per dir and no Tier. `reads` is the read interface, kept until close_ssd.
    struct SsdSettings {
        std::vector<PromptCacheDir> dirs;
        bool persist = true, fsync = false;
        double write_bytes_per_s = 256.0 * 1048576;
    };
    void open_ssd(const SsdSettings&, std::unique_ptr<prompt_cache::ObjectReader> reads);
    bool ssd_open() const { return ssd_ != nullptr; }
    // Any thread while open: ready.prompt_cache.ssd, and the Tier's figures for cache.stats.
    nlohmann::json ssd_ready() const;
    std::optional<prompt_cache::SsdStats> ssd_stats() const;
    // The clean exit: every due and pending write, unthrottled, then the prompt_cache_flush diag's fields.
    prompt_cache::FlushResult flush_ssd();
    // Destroys the Tier (its reads cancelled and waited for), then the read interface; a fake one's log is kept.
    void close_ssd();
    const DelayedPreadReader* fake_reads() const { return fake_reads_; }
    // The stdin reader, while the Tier is open: a passed generate's store-only lookup (no touch, held) and the read of
    // its objects only on SSD, at priority cache. Null with no Tier, or nothing held.
    std::shared_ptr<Prefetch> prefetch(std::span<const std::int32_t> ids);
    // Between admit and begin, the Step Thread: the held objects still only on SSD are read, waited for until
    // `deadline`, the unfinished ones cancelled. With any missing, the lookup is redone below the first of them, with
    // no new reads, until every held object has its payload; tier `ssd` when a restored object was read; one
    // prompt_cache_read_failed for the missing ones that failed or timed out.
    void load(
        const Running&,
        CacheMatch&,
        std::span<const std::int32_t> prompt,
        std::chrono::steady_clock::time_point deadline,
        Prefetch* arrival = nullptr);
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
    // Destroyed in reverse: the Tier before its read interface, both before the Store.
    std::unique_ptr<prompt_cache::ObjectReader> ssd_reads_;
    const DelayedPreadReader* fake_reads_ = nullptr;
    std::unique_ptr<prompt_cache::SsdTier> ssd_;
    std::shared_ptr<Prefetch::Link> link_ = std::make_shared<Prefetch::Link>();
    KvLayout layout_;
    std::function<void(std::string_view, std::string_view)> warn_;
    std::vector<int> cpus_;  // Options::cpus
    std::int32_t device_sessions_;
    std::vector<Pending> pending_;
    std::map<std::string, LastTurn, std::less<>> last_turns_;  // by Entry; pruned of gone Entries past prune_at_
    std::size_t prune_at_ = 64;
    // Guards residents_: written by the Step Thread, read by the stdin reader (`count`'s copy, cache.get's resident()).
    mutable std::mutex resident_mutex_;
    std::vector<Resident> residents_;
};

}  // namespace ttiom::engine::detail
