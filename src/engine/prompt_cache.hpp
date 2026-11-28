// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "engine/scheduler.hpp"
#include "ttiom/engine/backend.hpp"
#include "ttiom/engine/codec.hpp"
#include "ttiom/prompt_cache/key.hpp"
#include "ttiom/prompt_cache/retention.hpp"
#include "ttiom/prompt_cache/store.hpp"
#include "ttiom/protocol/event.hpp"
#include "ttiom/protocol/request.hpp"

// The engine's side of the Prompt Cache (006-CACHE/ENGINE-SAVE; docs/engine.md § Prompt Cache): a generate's Restore
// Point targets, the reads after its prompt calls and at its end, and the commit of its Cache Entry.
namespace ttiom::engine::detail {

class Running;  // engine/request.hpp

// The namespace of `kv_identity` (ModelInfo's: `name:checksum` lines, split at the last ':', become files,
// `host.form=<f>` the Host Form, any other line a file with no checksum), the salt and the backend's kv_format, at
// Block size 512.
prompt_cache::Key prompt_cache_ns(std::string_view kv_identity, std::string_view salt, std::uint32_t kv_format);

// p(b) for every boundary b = 0 .. items (docs/ENGINE-JSONL.md § Prompt Cache, Boundary → position): the number of
// the prompt's `ids` that end at or before the end of item b − 1, a token spanning two adjacent strings falling
// after their boundary; b itself for a tokens prompt. Empty for a text prompt, and when the ids' bytes do not add up
// to the items' (a tokenizer that normalizes): such a prompt gets no boundary targets.
std::vector<std::int64_t> boundary_positions(const protocol::Prompt&, std::span<const std::int32_t> ids, const Codec&);

// A Restore Point kind's wire name (docs/ENGINE-JSONL.md § Prompt Cache).
const char* point_kind_name(prompt_cache::PointKind);

// A Restore Point's payload: read_point(R)'s bytes, then read_rows(⌊R/B⌋·B, R)'s (none when R is a multiple of B).
std::uint64_t point_payload_bytes(const KvLayout&, std::int64_t R, std::int32_t block_tokens);

// A Session's resident chain once its last generate ended: the ids fed, [0, F), and how far the store holds them.
struct SessionChain {
    std::vector<std::int32_t> ids;
    std::int64_t stored = 0;  // the deepest Restore Point committed for them; 0: none
};

// Step Thread only, but for resident(); the Store itself is thread-safe. Made only while the Prompt Cache is on.
class PromptCache {
public:
    struct Options {
        std::uint64_t host_bytes = 0;
        prompt_cache::Key ns;
        prompt_cache::RetentionConfig retention;
        std::int32_t sessions = 1;
        std::function<void(std::string_view code, std::string_view message)> warn;
    };
    PromptCache(Options, const KvLayout&);

    prompt_cache::Key ns() const { return store_->ns(); }
    const std::shared_ptr<prompt_cache::Store>& store() const { return store_; }

    // A generate's targets at admission (Running::cache_targets): off under min_tokens; else on, with the end of
    // prompt, marks and segment ends of its generate.cache.
    CacheTargets targets(const Running&, std::span<const std::int32_t> ids);
    // Running::begin: the Session is reset, its resident chain gone.
    void begin(std::int32_t session);
    // Right after a call that carried r's prompt rows, before any other call: reads `points` (Runner::due_points).
    void after_call(const Running&, std::span<const PlannedPoint> points);
    // At the end of a generate that reached the backend, before its final: the end-of-generation point, the missing
    // Blocks of [0, F), the Entry's commit. The final's `cache` and the request diag's `cache` object.
    struct End {
        protocol::FinalCache cache;
        nlohmann::json diag;
    };
    End end(const Running&);
    const SessionChain& chain(std::int32_t session) const;
    // Any thread: the lowest idle Session whose fed ids are the head's KV rows, tokens[0, kv_tokens). A running
    // Session's chain is cleared at its begin(), so it is never resident.
    std::optional<std::int32_t> resident(std::span<const std::int32_t> tokens, std::int32_t kv_tokens) const;

private:
    struct Pending {
        CacheTargets targets;  // on false: no reads, no commit
        std::vector<std::int32_t> prompt;
        std::optional<prompt_cache::Chain> chain;  // the prompt's, while on
        std::vector<prompt_cache::Segment> segments;
        std::vector<prompt_cache::NewObject> objects;
        std::vector<prompt_cache::PointRef> points;
        double snapshot_ms = 0;
        std::uint64_t stored_bytes = 0;
        std::vector<std::string> dropped;  // what a failed allocation left out
    };
    bool read_point(const Running&, Pending&, const prompt_cache::Chain&, PlannedPoint);

    std::shared_ptr<prompt_cache::Store> store_;
    KvLayout layout_;
    std::function<void(std::string_view, std::string_view)> warn_;
    std::vector<Pending> pending_;
    mutable std::mutex
        chains_mutex_;  // guards chains_ against resident(); the Step Thread, its only writer, reads freely
    std::vector<SessionChain> chains_;
};

}  // namespace ttiom::engine::detail
