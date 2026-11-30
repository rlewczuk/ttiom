// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <vector>

#include "ttiom/engine/backend.hpp"

// The step choice of the request loop (docs/architecture.md § 8.2.5): pure host functions over the running
// requests as lanes, with no Backend.
namespace ttiom::engine::detail {

inline constexpr std::size_t step_rows = 32;  // a 32-row step's rows, and a short prompt's at most

// A prompt's next call (rule 5), at each of its turns: with `left` rows still to feed, a chunk of at most `rows`
// (min(left, cap), cap = the sweep's limit, prefill.sweep_tokens; the chooser may cut it, rule 1) if over 32 rows are
// left or at sessions = 1 (v1), else its tail as a short-prompt part of `rows` = left.
struct PromptFeed {
    bool chunk;
    std::int64_t rows;
};
PromptFeed prompt_feed(std::int64_t left, std::int64_t cap, std::int32_t sessions);

// prefill.layer_skip (docs/architecture.md § 3.1): a prompt chunk of `rows` with `left` rows to the next exactness
// target (its own included: to P, or with the Prompt Cache on to the next mark or end of prompt, target_left) ends
// at or before X − T when left − rows >= T, X that target; it then skips the source's FFN and the layers after, and
// its Backend::prefill full_from is `rows`. Else 0: every row runs every layer. `tail` 0 (the key off) never skips,
// nor does a chunk of at most 32 rows (a 32-row step's shape, never a chunk step's), nor a Prefill Sweep (more rows
// than `chunk`, prefill.chunk_tokens), wherever it ends.
std::int64_t full_from(std::int64_t left, std::int64_t rows, std::int64_t chunk, std::int64_t tail);

// Restore Points (docs/architecture.md § 8.2.5 rule 7): where a generate's points fall and the calls a mark, or an
// odd end of prompt or odd Q, cuts. Positions are Session positions: a point at R holds the KV of tokens [0, R).
inline constexpr std::int64_t segment_gap = 1024;  // a segment point's least distance to the points beside it
enum class PointKind : std::uint8_t { segment, prompt_end, mark, generation_end, render };  // PROTOCOL's names
struct PlannedPoint {
    std::int64_t position;
    PointKind kind;
    bool operator==(const PlannedPoint&) const = default;
};
struct CacheTargets {  // one generate's, Session positions; on false: the Prompt Cache is off for it
    bool on = false;
    std::int64_t start = 0;                     // the Session's position before its first prompt call (a restore's R)
    std::optional<std::int64_t> prompt_end;     // H, from generate.cache.history_end
    std::vector<std::int64_t> segments, marks;  // ascending, unique, each in (start, P]
    std::vector<std::int64_t> keep;             // segment ends planned whatever segment_gap says; as segments
    std::optional<std::int64_t> pre_token;      // Q: kept as `keep`, but read exactly (PromptCache::targets)
};

// The rows from `at` to the next exactness target, the next mark or H after `at`, else to P (the `left` of
// full_from); P − at with the cache off.
std::int64_t target_left(const CacheTargets&, std::int64_t at, std::int64_t prompt);
// prompt_feed's offer [at, at + rows), ending at the first mark, odd H or odd Q in (at, at + rows): the cut call is a
// short-prompt part when of at most 32 rows at sessions > 1, else a chunk. prompt_feed with the cache off.
PromptFeed cache_feed(
    const CacheTargets&, std::int64_t at, std::int64_t prompt, std::int64_t cap, std::int32_t sessions);
// The points after the call [first, end): the marks, H and the segment ends R with first < R <= end, R >= `lowest`
// (what the ring reaches) and R even unless R = end (an odd segment end moves to R − 1); segment ends thinned to
// segment_gap from `last_point` (the request's previous point, else start) and before the next H, mark or P, none
// after H. A `keep` position is a segment end that skips both gap tests (the Anchor and the last message's start,
// PromptCache::targets). Q (`pre_token`, at most H) skips them too and is read where it lies, as a mark: an odd Q
// moved to Q − 1 would leave its join's merged token to recompute, and the user wants none (cache_feed cuts there).
// Ascending, one per position (mark, then prompt_end, then segment). Empty with the cache off.
std::vector<PlannedPoint> call_points(
    const CacheTargets&,
    std::int64_t first,
    std::int64_t end,
    std::int64_t prompt,
    std::int64_t lowest,
    std::int64_t last_point);
// The end of generation's point at the Session's `position` at the Request's end, if > start and >= `lowest`.
std::optional<PlannedPoint> final_point(const CacheTargets&, std::int64_t position, std::int64_t lowest);

// A prompt's calls alone (cache_feed's sequence from targets.start, uncut by the chooser, at most max(chunk_tokens,
// sweep_tokens) rows), each with its full_from and its points (call_points with `lowest` = max(first, the end of the
// last skipped call + tail − 1), the plan's model of the ring's reach); flag false skips nothing. A pure function of
// its arguments (rules 5 and 6).
struct PlannedChunk {
    std::int64_t first, rows;
    bool chunk;  // false: a short-prompt part, which never skips
    std::int64_t full_from;
    std::vector<PlannedPoint> points{};
    bool operator==(const PlannedChunk&) const = default;
};
std::vector<PlannedChunk> prompt_plan(
    std::int64_t prompt,
    std::int64_t chunk_tokens,
    std::int64_t sweep_tokens,
    std::int32_t sessions,
    std::int64_t tail,
    bool flag,
    const CacheTargets& targets = {});

// The lowest free session (rule 3); -1 when every one is used.
std::int32_t lowest_free(const std::vector<bool>& used);

struct ReadyPart {
    PartKind kind;
    std::size_t rows;     // decode 1, score <= 16, prompt <= 32
    std::uint64_t since;  // the step count at which the part became ready
};

// A running request as the chooser sees it: prefilling (the most rows its next chunk may take), with a part ready,
// or neither.
struct Lane {
    std::uint64_t admission;  // increasing in admission order
    std::int64_t chunk = 0;   // > 0: prefilling
    std::optional<ReadyPart> part{};
};

struct StepChoice {
    std::optional<std::size_t> chunk;  // the lane whose chunk runs, with
    std::int64_t rows = 0;             // the chunk's rows; or
    std::vector<std::size_t> parts;    // the lanes of a 32-row step, in row order
    bool empty() const { return !chunk && parts.empty(); }
};

// The chunk sizes (rule 1): a chunk takes at most `chunk` rows (prefill.chunk_tokens) while no other lane has a part
// ready, else at most `shared` (prefill.shared_chunk_tokens, <= chunk); always at most `shared` when
// `always_shared` (Reproducible Mode at sessions > 1, so a request's calls stay a function of the configuration).
// Where it may take `chunk`, a turn may take up to `sweep` rows (prefill.sweep_tokens, a multiple of chunk), a Prefill
// Sweep when over `chunk`; 0 or `chunk`: no sweep.
struct ChunkRule {
    std::int64_t chunk, shared;
    bool always_shared;
    std::int64_t sweep = 0;
};

// Chooses each next step (rules 1 and 2). Rule 1: while a lane has a part ready and another is prefilling, chunks
// and 32-row steps alternate (a 32-row step first); chunk turns go round-robin in admission order, one chunk a
// turn; the chunk's rows are min(the lane's chunk, the rule's size for what is ready at this choice). Rule 2: parts
// oldest-ready first (ties in admission order) while their rows fit in 32, stopping at the first that does not fit;
// rows placed score, then prompt, then decode parts, each in admission order.
class StepChooser {
    static constexpr std::int64_t no_cut = std::numeric_limits<std::int64_t>::max();

public:
    // The default never cuts a lane's chunk.
    explicit StepChooser(ChunkRule rule = {.chunk = no_cut, .shared = no_cut, .always_shared = false}) : rule_(rule) {}
    StepChoice next(std::span<const Lane> lanes);

private:
    ChunkRule rule_;
    enum class Ran : std::uint8_t { nothing, chunk, window };
    Ran last_ = Ran::nothing;
    std::optional<std::uint64_t> last_chunk_;  // the admission of the last chunk's lane
};

}  // namespace ttiom::engine::detail
