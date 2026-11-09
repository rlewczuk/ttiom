// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <chrono>
#include <cstdint>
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

// The request on the Step Thread, as its runner sees it.
class Running {
public:
    Running(EngineState&, Request, Backend&, const Codec&, const ModelInfo&);

    const Request request;
    Backend& backend;
    const Codec& codec;
    const ModelInfo info;
    std::int64_t prompt_tokens = 0, completion_tokens = 0;
    std::optional<std::int64_t> positions;  // a score request's rows so far; every final of it carries them
    Timings timings;

    bool cancelled() const;  // cancel, request_stop() or fail()
    const Progress& progress() const { return progress_; }
    void begin();  // counters() before, then reset(): the request reached the backend
    bool reached_backend() const { return reached_; }
    void publish();              // the counts and timings so far, for fail()
    void event(nlohmann::json);  // a stdout event
    // The final event: id, counts, seed, reproducible, timings, stats, merged with `extra`; then the diag, and a
    // perf_layers diag per phase with segment records.
    void final(std::string_view reason, const nlohmann::json& extra = nlohmann::json::object());
    // A start-time check failed: stderr `error` and final `error` (bad_request).
    void reject(const std::string& message);
    std::int64_t context_limit() const;  // L = min(context_length, info.max_context)
    bool reproducible() const;
    void warning(std::string_view code, std::string_view message);
    bool breakdown_timed() const;  // perf.breakdown
    // The backend's segment records since the last call belong to `phase` (a literal); final() writes their diag.
    void take_segments(std::string_view phase);

private:
    EngineState& state_;
    std::vector<std::pair<std::string_view, std::vector<perf::SegmentTimes>>> segments_;
    Progress progress_;
    Counters before_{};
    bool reached_ = false;
};

void run_generate(Running&);
void run_score(Running&);  // score.cpp

using RunFn = void (*)(Running&);
inline const std::array<std::pair<Kind, RunFn>, 2> runners{
    {{Kind::generate, &run_generate}, {Kind::score, &run_score}}};

}  // namespace ttiom::engine::detail
