// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "ttiom/protocol/version.hpp"

// The events of docs/ENGINE-JSONL.md § stdout and § stderr: one struct per type, serialize() (the engine's writer)
// and parse_event() (the server's reader, strict for tests). Opaque bodies are JSON objects.
namespace ttiom::protocol {

using nlohmann::json;

// The Prompt Cache's Tiers, slowest last; name() and parse_tier() as the enums of version.hpp.
enum class Tier : std::uint8_t { device, host, ssd, unknown };
std::string_view name(Tier);
Tier parse_tier(std::string_view);

// stdout
struct TokenEvent {
    std::string id{};
    std::int32_t token = 0;
    std::string text{};
    double ms = 0;
    bool special = false;  // written only when true
    bool operator==(const TokenEvent&) const = default;
};
struct ScoreEvent {
    std::string id{};
    std::int64_t pos = 0;
    std::int32_t target = 0;
    double logp = 0;
    std::int32_t argmax = 0;
    double logp_argmax = 0;
    double logp_eos = 0;
    std::vector<std::pair<std::int32_t, double>> top{};  // [id, logp]
    bool operator==(const ScoreEvent&) const = default;
};
// A generate's lookup and restore, on its admission progress while the Prompt Cache is on.
struct ProgressCache {
    std::int64_t matched_tokens = 0, cached_tokens = 0;
    std::optional<Tier> tier{};  // the slowest Tier read; absent on a miss
    double restore_ms = 0;
    bool operator==(const ProgressCache&) const = default;
};
struct ProgressEvent {
    std::string id{};
    std::int64_t prompt_tokens = 0;
    std::int64_t prefilled = 0;
    std::int64_t session = 0;  // the Session the request runs in
    std::optional<ProgressCache> cache{};
    bool operator==(const ProgressEvent&) const = default;
};
// Id-less: the engine is inside a backend call that is making progress (a Host Cache fill join), and stdout has been
// silent for `ms`.
struct BusyEvent {
    double ms = 0;
    bool operator==(const BusyEvent&) const = default;
};
struct Timings {
    double queue_ms = 0, tokenize_ms = 0, prefill_ms = 0, decode_ms = 0, score_ms = 0, prefill_tok_s = 0,
           decode_tok_s = 0, grammar_ms = 0, mask_ms = 0;
    json breakdown = json::object();
    bool operator==(const Timings&) const = default;
};
struct FinalError {
    ErrorCode code = ErrorCode::unknown;
    std::string message{};
    bool operator==(const FinalError&) const = default;
};
// What a started generate left in the Prompt Cache, on its final while the cache is on.
struct FinalCache {
    std::optional<std::string> entry{};  // absent: nothing stored
    std::int64_t dropped_tokens = 0, stored_tokens = 0;
    std::optional<std::int64_t> expires_at{};  // Unix seconds; absent: no expiry
    bool operator==(const FinalCache&) const = default;
};
struct FinalEvent {
    std::string id{};
    FinishReason finish_reason = FinishReason::unknown;
    std::int64_t prompt_tokens = 0;
    std::int64_t completion_tokens = 0;
    std::int64_t cached_tokens = 0;           // prompt tokens taken from reused KV (a count's: the estimate)
    std::optional<std::int64_t> positions{};  // score requests
    std::uint64_t seed = 0;
    bool reproducible = false;
    Timings timings{};
    json stats = json::object();
    std::optional<std::string> stop_text{};
    std::optional<FinalError> error{};
    std::optional<FinalCache> cache{};
    std::optional<json> result{};  // a command's answer, an object; only with finish_reason done
    bool operator==(const FinalEvent&) const = default;
};

// stderr; `t` is seconds since the engine started.
struct ConfigEvent {
    double t = 0;
    std::int64_t protocol = 0;
    std::string version{};
    json build = json::object();
    json config = json::object();  // flat, dotted keys
    json source = json::object();
    std::optional<json> hardware{};  // {cores, cap (MiB), row (null: no row)}: the hardware-defaults key
    bool operator==(const ConfigEvent&) const = default;
};
struct MemoryLedgerEvent {
    double t = 0;
    json body = json::object();  // the event without type and t
    bool operator==(const MemoryLedgerEvent&) const = default;
};
struct ReadyEvent {
    double t = 0;
    std::int64_t protocol = 0;
    double startup_ms = 0;
    double kv_mib = 0;
    std::int64_t cache_slots = 0;
    std::int64_t vocab = 0;
    std::int64_t sessions = 0;
    std::int64_t context_length = 0;
    std::optional<json> prompt_cache{};  // absent: the Prompt Cache is off
    bool operator==(const ReadyEvent&) const = default;
};
struct CacheLoadedEvent {
    double t = 0;
    double ms = 0;
    std::int64_t experts = 0;
    std::int64_t failed = 0;
    bool operator==(const CacheLoadedEvent&) const = default;
};
struct HostCacheLoadedEvent {  // the Host Cache fill's end
    double t = 0;
    double ms = 0;
    std::int64_t experts = 0;
    std::int64_t bytes = 0;
    std::int64_t failed = 0;
    bool operator==(const HostCacheLoadedEvent&) const = default;
};
struct WarningEvent {
    double t = 0;
    std::string code{};  // any code in tolerant mode; parse_warning_code() names the known ones
    std::string message{};
    bool operator==(const WarningEvent&) const = default;
};
struct ErrorEvent {
    double t = 0;
    ErrorCode code = ErrorCode::unknown;
    std::string message{};
    std::optional<std::string> id{};
    bool operator==(const ErrorEvent&) const = default;
};
struct FatalEvent {
    double t = 0;
    ErrorCode code = ErrorCode::unknown;
    std::string message{};
    bool operator==(const FatalEvent&) const = default;
};
struct DiagEvent {
    double t = 0;
    std::optional<std::string> id{};
    json body = json::object();  // the event without type, t and id
    bool operator==(const DiagEvent&) const = default;
};

// cache_break: where a generate's prompt left its reference Entry's tokens. The wire names old and new are the
// members old_side and new_side, and old_dump and new_dump in Dumps.
struct BreakPoint {
    std::int64_t position = 0;
    std::string kind{};  // prompt_end, generation_end, segment, mark, render or resident
    bool operator==(const BreakPoint&) const = default;
};
struct Span {
    std::int64_t start = 0, end = 0;
    bool operator==(const Span&) const = default;
};
struct SegmentAt {  // a segment entry as token positions
    std::int64_t index = 0, start = 0, end = 0;
    std::optional<std::int64_t> message{};
    std::string kind{};
    std::optional<std::string> tool{};
    bool operator==(const SegmentAt&) const = default;
};
struct BreakSide {
    std::int64_t tokens = 0;
    std::optional<SegmentAt> segment{};  // the one holding the break
    std::vector<SegmentAt> segments{};   // its message's entries (or tools run), then the next one; at most 256
    std::int64_t token_offset = 0, char_offset = 0;
    std::string after{};
    bool operator==(const BreakSide&) const = default;
};
struct Dumps {
    std::string old_dump{}, new_dump{}, diff{};
    bool operator==(const Dumps&) const = default;
};
struct CacheBreakEvent {
    double t = 0;
    std::string id{};
    std::string kind{};  // break, branch or miss (strict checks it)
    std::optional<std::string> entry{};
    std::string reference{};
    std::int64_t offset = 0, matched_tokens = 0, cached_tokens = 0, dropped_tokens = 0;
    std::optional<BreakPoint> point{};
    std::optional<Span> generated_span{};
    std::string before{};
    BreakSide old_side{}, new_side{};
    std::optional<Dumps> dumps{};
    bool operator==(const CacheBreakEvent&) const = default;
};

// Any other type (tolerant mode only).
struct UnknownEvent {
    std::string type{};
    json object = json::object();  // the whole line
    bool operator==(const UnknownEvent&) const = default;
};

using Event = std::variant<
    TokenEvent,
    ScoreEvent,
    ProgressEvent,
    FinalEvent,
    BusyEvent,
    ConfigEvent,
    MemoryLedgerEvent,
    ReadyEvent,
    CacheLoadedEvent,
    HostCacheLoadedEvent,
    WarningEvent,
    ErrorEvent,
    FatalEvent,
    DiagEvent,
    CacheBreakEvent,
    UnknownEvent>;

// Tolerant: unknown types and fields are kept or ignored, missing fields take 0, empty or absent, unknown enum strings
// become `unknown`. Strict (FAKE-ENGINE, CONFORMANCE): all of those are a BadLine, as are `special` not true,
// stop_text without finish_reason stop, error present but finish_reason not error (or the reverse), result without
// finish_reason done, a cache_break kind other than break, branch and miss, and, with a Stream
// given, an event of the other stream. In both modes a field of the wrong JSON type, an integer field holding a float
// and a per-request event (token, score, progress, final) without a string id are a BadLine, as is JSON nested deeper
// than 256 levels.
enum class Mode : std::uint8_t { tolerant, strict };
enum class Stream : std::uint8_t { out, err };
struct BadLine {
    std::string field{};  // "" when the line is not a JSON object; "type", a key, "timings.queue_ms", "top[3]"
    std::string message{};
    bool operator==(const BadLine&) const = default;
};
std::variant<BadLine, Event> parse_event(std::string_view line, Mode = Mode::tolerant, std::optional<Stream> = {});
// One line: compact JSON with sorted keys and '\n', `t` only on stderr events, `special` only when true, invalid UTF-8
// replaced. Throws std::invalid_argument for an `unknown` enum or an UnknownEvent.
std::string serialize(const Event&);

std::optional<std::int64_t> config_int(const ConfigEvent&, std::string_view key);  // absent or not an integer: nullopt
std::optional<std::int64_t> sessions(const ConfigEvent&);
std::optional<std::int64_t> context_length(const ConfigEvent&);
std::optional<std::int64_t> step_timeout_ms(const ConfigEvent&);
std::optional<std::int64_t> max_line_bytes(const ConfigEvent&);  // input.max_line_bytes

}  // namespace ttiom::protocol
