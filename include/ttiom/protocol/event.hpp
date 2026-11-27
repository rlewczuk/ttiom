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
struct ProgressEvent {
    std::string id{};
    std::int64_t prompt_tokens = 0;
    std::int64_t prefilled = 0;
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
struct FinalEvent {
    std::string id{};
    FinishReason finish_reason = FinishReason::unknown;
    std::int64_t prompt_tokens = 0;
    std::int64_t completion_tokens = 0;
    std::optional<std::int64_t> positions{};  // score requests
    std::uint64_t seed = 0;
    bool reproducible = false;
    Timings timings{};
    json stats = json::object();
    std::optional<std::string> stop_text{};
    std::optional<FinalError> error{};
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
    UnknownEvent>;

// Tolerant: unknown types and fields are kept or ignored, missing fields take 0, empty or absent, unknown enum strings
// become `unknown`. Strict (FAKE-ENGINE, CONFORMANCE): all of those are a BadLine, as are `special` not true,
// stop_text without finish_reason stop, error present but finish_reason not error (or the reverse), and, with a Stream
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
