// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "engine/cache_lookup.hpp"
#include "engine/scheduler.hpp"
#include "ttiom/engine/backend.hpp"
#include "ttiom/engine/codec.hpp"
#include "ttiom/grammar/grammar.hpp"
#include "ttiom/perf/breakdown.hpp"
#include "ttiom/protocol/event.hpp"
#include "ttiom/protocol/request.hpp"

// What a request kind plugs into (002-ENGINE/ENGINE/REQUESTS spec § Hook for SCORE): the Request and the runner's
// dispatch by `kind`.
namespace ttiom::engine::detail {

// The perf_layers diag's object (perf.sync_segments): per layer the median over the phase's steps that ran the
// segment, null where none did (a layer-skip chunk runs no segment past its source's A).
nlohmann::json perf_layers(std::string_view phase, const std::vector<perf::SegmentTimes>& records);

using Clock = std::chrono::steady_clock;

class Prefetch;  // engine/prompt_cache.hpp

enum class Kind : std::uint8_t { generate, score };

// A generate's passed prompt checks (§ Prompts) and, with grammar, its compile (§ Grammars), made on the reader:
// admission neither tokenizes nor compiles it again.
struct Compiled {
    std::vector<std::int32_t> ids;
    std::optional<grammar::Grammar> grammar;  // a generate with grammar's
    double tokenize_ms = 0, grammar_ms = 0;
};

struct Request {
    std::string id;
    Kind kind = Kind::generate;
    protocol::Prompt prompt{};           // a generate's
    std::vector<std::int32_t> tokens{};  // a score's
    Sampling sampling{};
    bool asks_sampling = false;  // set temperature != 0, seed != 0, top_p != 1 or top_k != 0 (sampling_overridden)
    std::optional<std::int64_t> max_tokens{};
    std::vector<std::string> stop{};
    bool ignore_eos = false;
    std::optional<std::string> grammar{};
    std::optional<protocol::GenerateCache> cache{};  // a generate's generate.cache
    // Set by the reader from the Codec's hand-off on; admission checks and compiles only without it (a line read
    // before the hand-off).
    std::optional<Compiled> compiled{};
    Clock::time_point arrived;  // queue_ms's start: the end of the reader's checks when it made them
    // A generate's arrival prefetch (SSD-READS), while queued; moved out at admission. Destroyed with at most
    // queue_mutex held.
    std::shared_ptr<Prefetch> prefetch{};
};

// One phase's tier picks (the request's own rows) and reader bytes by class (engine-wide), named as the JSON fields.
struct PhaseCounts {
    std::uint64_t routed_picks = 0, hot_picks = 0, host_picks = 0, offline_picks = 0;
    std::uint64_t ssd_demand_bytes = 0, ssd_promotion_bytes = 0, ssd_prefetch_bytes = 0, ssd_fill_bytes = 0;
    std::uint64_t ssd_cache_bytes = 0;
    std::vector<DriveCounters> drives;  // the ssd_* bytes per drive (rate_bps unused)
};

struct Timings {  // ms
    double queue_ms = 0, tokenize_ms = 0, prefill_ms = 0, decode_ms = 0, score_ms = 0, grammar_ms = 0, mask_ms = 0;
    // Backend::breakdown() deltas over the same intervals as prefill_ms, decode_ms and score_ms.
    perf::Totals prefill, decode, score;
    // The picks and bytes charged to each phase; the three sum to stats' fields of the same names.
    PhaseCounts prefill_counts, decode_counts, score_counts;
};

struct EngineState;

enum class Phase : std::uint8_t { prefill, decode, score };

// The request on the Step Thread, as its runner sees it: its counts, timings and events, from admission to its
// final.
class Running {
public:
    Running(EngineState&, Request, Backend&, const Codec&, const ModelInfo&, const grammar::Vocabulary&);

    const Request request;
    Backend& backend;
    const Codec& codec;
    const ModelInfo info;
    const grammar::Vocabulary& vocabulary;  // run()'s, for a compile at admission
    std::int32_t session = -1;              // its slot, chosen after Runner::start()
    std::int64_t prompt_tokens = 0, completion_tokens = 0;
    std::vector<std::int32_t> completion_ids;  // a generate's sampled ids, in order
    std::optional<std::int64_t> positions;     // a score request's rows so far; every final of it carries them
    std::int64_t prefill_skipped_rows = 0;  // Σ Backend::prefill full_from: rows that skipped S's FFN and later layers
    // A generate admitted while the Prompt Cache is on: R, the prompt tokens restored; and the lookup's start to the
    // restore's (or reset's) return.
    std::optional<std::int64_t> cached_tokens;
    double restore_ms = 0;
    Timings timings;

    bool cancelled() const;     // its cancel, request_stop() or fail()
    bool cancel_asked() const;  // its cancel or fail(), not request_stop()
    // The request reached the backend: counters() before, then reset(session), or with the Prompt Cache on its
    // restore of `match` (a generate's lookup of `prompt`, started at `lookup`; null for a score), the `admission`-th,
    // and restore_ms.
    void begin(
        CacheMatch* match = nullptr,
        std::uint64_t admission = 0,
        std::span<const std::int32_t> prompt = {},
        Clock::time_point lookup = {},
        Prefetch* arrival = nullptr);
    bool ended() const { return ended_; }
    // The start of the first backend call that carried its rows.
    std::optional<Clock::time_point> first_call;
    // A backend call that carried its rows: its breakdown delta, segment records and `own` picks (its Session's
    // session_picks() delta over the call) belong to `phase`, and so do the reader's bytes from its previous charged
    // call (from begin() for the first) to `now`, the counters() read after the call.
    void charge(
        Phase,
        const perf::Totals& delta,
        const std::vector<perf::SegmentTimes>& segments,
        const Picks& own,
        const Counters& now);
    // The counts and timings so far, for fail(), and the stdout `events` they count, in one section: a fail()
    // final counts exactly the token and score lines written before it.
    void publish(std::vector<protocol::Event> events = {});
    // The final event: id, counts, seed, reproducible, timings, stats, `stop_text` and `error`; then the diag, and a
    // perf_layers diag per phase with segment records.
    void final(
        protocol::FinishReason,
        std::optional<std::string> stop_text = std::nullopt,
        std::optional<protocol::FinalError> error = std::nullopt);
    // A start-time check failed: stderr `error` and final `error` (bad_request).
    void reject(const std::string& message);
    // The grammar is refused at admission: the final `error` alone, with no diag and every timing but queue_ms,
    // tokenize_ms and grammar_ms 0.
    void refuse(protocol::FinalError);
    std::int64_t context_limit() const;  // L = min(context_length, info.max_context)
    bool reproducible() const;
    void warning(std::string_view code, std::string_view message);
    bool breakdown_timed() const;       // perf.breakdown
    std::int64_t sweep_tokens() const;  // a prompt call's limit: info.sweep_tokens
    std::int32_t sessions() const;      // the sessions key
    // A generate's Restore Point targets for its prompt `ids` from its restored R (docs/architecture.md § 8.2.5
    // rule 7); {} while the Prompt Cache is off.
    CacheTargets cache_targets(std::span<const std::int32_t> ids, std::int64_t R) const;

private:
    void diag(nlohmann::json body);  // a stderr diag with its id

    EngineState& state_;
    std::vector<std::pair<std::string_view, std::vector<perf::SegmentTimes>>> segments_;
    Counters before_{}, last_{};         // counters() at begin(), and at the last charged call
    std::optional<Phase> last_phase_{};  // the last charged call's: the final's remainder of bytes goes there
    bool reached_ = false, ended_ = false, quiet_ = false;  // quiet_: no diags after the final
};

// The rows a request feeds next: a prefill chunk, or a part of a 32-row step.
struct Feed {
    bool chunk;
    PartKind kind;  // prompt for a chunk
    std::span<const std::int32_t> ids;
    std::span<float> logits;  // a score part's
    std::int64_t left = 0;    // a prompt chunk's: the rows to the next exactness target, its own included
};

inline Phase phase_of(const Feed& f) {
    if (f.chunk || f.kind == PartKind::prompt) {
        return Phase::prefill;
    }
    return f.kind == PartKind::decode ? Phase::decode : Phase::score;
}

// A request kind's steps (002-ENGINE/BATCH/SCHEDULER plan § Approach): the loop asks what it feeds next, runs the
// step, and hands back the results; the runner writes its own events and final.
class Runner {
public:
    explicit Runner(Running& r) : r_(r) {}
    virtual ~Runner() = default;
    Runner(const Runner&) = delete;
    Runner& operator=(const Runner&) = delete;

    // At admission, before the backend: tokenization and start checks; false after reject().
    virtual bool start() = 0;
    // A generate's prompt ids once start() passed (the Prompt Cache's lookup); empty for other kinds.
    virtual std::span<const std::int32_t> prompt_ids() const { return {}; }
    // Its Session is chosen and begin() ran (`match`: a generate's lookup while the Prompt Cache is on, else null):
    // the admission progress.
    virtual void admitted(const CacheMatch* match) = 0;
    virtual std::optional<Feed> feed() = 0;  // nullopt: nothing to feed now
    virtual void fed(std::size_t rows) = 0;  // its feed() ran, with its first `rows` ids (a chunk the chooser cut)
    // Its prompt is all fed and end_prompt is due (after the cancel check).
    virtual bool prompt_due() const { return false; }
    // Prompt rows fed without end_prompt: a cancel ends the prompt with completed false.
    virtual bool prompt_open() const { return false; }
    // end_prompt ran, completed or cut short: the prefill's wall time ends here either way.
    virtual void prompt_ended(bool /*completed*/) {}
    // The Restore Points of the prompt call just fed (call_points, `lowest` what the ring reaches after it), at most
    // once per call: empty after a decode step, a second time, or with the Prompt Cache off.
    virtual std::vector<PlannedPoint> due_points(std::int64_t /*lowest*/) { return {}; }
    // The sample its rows of this step need: the settings, the completion index and its mask (empty: none), valid
    // until after_step.
    struct SampleWant {
        Sampling sampling;
        std::uint64_t step;
        std::span<const std::uint64_t> allowed;
    };
    virtual std::optional<SampleWant> sample() { return std::nullopt; }
    // The step it took part in is done: its events, and its final if it ends; `id` the sample it asked for.
    virtual void after_step(std::optional<std::int32_t> id) = 0;

protected:
    Running& r_;
};

std::unique_ptr<Runner> make_generate(Running&);
std::unique_ptr<Runner> make_score(Running&);  // score.cpp

using RunnerFactory = std::unique_ptr<Runner> (*)(Running&);
inline const std::array<std::pair<Kind, RunnerFactory>, 2> runners{
    {{Kind::generate, &make_generate}, {Kind::score, &make_score}}};

}  // namespace ttiom::engine::detail
