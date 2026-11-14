// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "ttiom/engine/backend.hpp"
#include "ttiom/engine/codec.hpp"
#include "ttiom/perf/breakdown.hpp"

// What a request kind plugs into (002-ENGINE/ENGINE/REQUESTS spec § Hook for SCORE): the Request, the parser's
// dispatch by `type` and the runner's dispatch by `kind`.
namespace ttiom::engine::detail {

using Clock = std::chrono::steady_clock;

enum class Kind : std::uint8_t { generate, score };

struct Request {
    std::string id;
    Kind kind = Kind::generate;
    std::optional<std::string> text;
    std::vector<std::int32_t> tokens;
    Sampling sampling;
    bool asks_sampling = false;  // set temperature != 0, seed != 0, top_p != 1 or top_k != 0 (sampling_overridden)
    std::optional<std::int64_t> max_tokens;
    std::vector<std::string> stop;
    bool ignore_eos = false;
    Clock::time_point arrived;
};

struct Timings {  // ms
    double queue_ms = 0, tokenize_ms = 0, prefill_ms = 0, decode_ms = 0, score_ms = 0;
    // Backend::breakdown() deltas over the same intervals as prefill_ms, decode_ms and score_ms.
    perf::Totals prefill, decode, score;
};

// What arrival checks know besides the line.
struct Limits {
    std::int64_t context_length;
};

// A field that fails an arrival check; message names the field.
class BadField : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// Fills `request` from the line's object (type, id and unknown fields already checked); throws BadField.
using ParseFn = void (*)(const nlohmann::json&, Request&, const Limits&);
struct Parser {
    std::string_view type;
    ParseFn parse;
    std::span<const std::string_view> fields;  // besides `type` and `id`
};

void parse_generate(const nlohmann::json&, Request&, const Limits&);
inline constexpr std::array<std::string_view, 9> generate_fields{
    "text", "tokens", "temperature", "top_p", "top_k", "seed", "max_tokens", "stop", "ignore_eos"};

void parse_score(const nlohmann::json&, Request&, const Limits&);  // score.cpp
inline constexpr std::array<std::string_view, 1> score_fields{"tokens"};

inline const std::array<Parser, 2> parsers{
    {{"generate", &parse_generate, generate_fields}, {"score", &parse_score, score_fields}}};

struct EngineState;

enum class Phase : std::uint8_t { prefill, decode, score };

// The request on the Step Thread, as its runner sees it: its counts, timings and events, from admission to its
// final.
class Running {
public:
    Running(EngineState&, Request, Backend&, const Codec&, const ModelInfo&, std::int32_t session);

    const Request request;
    Backend& backend;
    const Codec& codec;
    const ModelInfo info;
    const std::int32_t session;  // its slot
    std::int64_t prompt_tokens = 0, completion_tokens = 0;
    std::optional<std::int64_t> positions;  // a score request's rows so far; every final of it carries them
    Timings timings;

    bool cancelled() const;  // its cancel, request_stop() or fail()
    void begin();            // counters() before, then reset(session): the request reached the backend
    bool ended() const { return ended_; }
    // The start of the first backend call that carried its rows.
    std::optional<Clock::time_point> first_call;
    // A backend call that carried its rows: its breakdown delta and segment records belong to `phase`.
    void charge(Phase, const perf::Totals& delta, const std::vector<perf::SegmentTimes>& segments);
    // The counts and timings so far, for fail(), and the stdout `events` they count, in one section: a fail()
    // final counts exactly the token and score lines written before it.
    void publish(std::vector<nlohmann::json> events = {});
    // The final event: id, counts, seed, reproducible, timings, stats, merged with `extra`; then the diag, and a
    // perf_layers diag per phase with segment records.
    void final(std::string_view reason, const nlohmann::json& extra = nlohmann::json::object());
    // A start-time check failed: stderr `error` and final `error` (bad_request).
    void reject(const std::string& message);
    std::int64_t context_limit() const;  // L = min(context_length, info.max_context)
    bool reproducible() const;
    void warning(std::string_view code, std::string_view message);
    bool breakdown_timed() const;       // perf.breakdown
    std::int64_t chunk_tokens() const;  // prefill.chunk_tokens
    std::int32_t sessions() const;      // the sessions key

private:
    EngineState& state_;
    std::vector<std::pair<std::string_view, std::vector<perf::SegmentTimes>>> segments_;
    Counters before_{};
    bool reached_ = false, ended_ = false;
};

// The rows a request feeds next: a prefill chunk, or a part of a 32-row step.
struct Feed {
    bool chunk;
    PartKind kind;  // prompt for a chunk
    std::span<const std::int32_t> ids;
    std::span<float> logits;  // a score part's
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
    virtual std::optional<Feed> feed() = 0;  // nullopt: nothing to feed now
    virtual void fed() = 0;                  // its feed() ran
    // Its prompt is all fed and end_prompt is due (after the cancel check).
    virtual bool prompt_due() const { return false; }
    // Prompt rows fed without end_prompt: a cancel ends the prompt with completed false.
    virtual bool prompt_open() const { return false; }
    // end_prompt ran, completed or cut short: the prefill's wall time ends here either way.
    virtual void prompt_ended(bool /*completed*/) {}
    // The sample its rows of this step need: the settings and the completion index.
    virtual std::optional<std::pair<Sampling, std::uint64_t>> sample() const { return std::nullopt; }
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
