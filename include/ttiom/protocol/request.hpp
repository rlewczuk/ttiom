// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "ttiom/protocol/version.hpp"

// The request lines of docs/ENGINE-JSONL.md § Requests and § Prompts: types, parse() (the engine's arrival checks
// that need no engine state), check() and serialize() (the server's writer).
namespace ttiom::protocol {

// Prompts
struct Special {
    std::string name{};  // {"special": "<｜User｜>"}
    bool operator==(const Special&) const = default;
};
using Part = std::variant<std::string, Special>;
struct Text {
    std::string text{};
    bool operator==(const Text&) const = default;
};
struct Tokens {
    std::vector<std::int32_t> ids{};
    bool operator==(const Tokens&) const = default;
};
struct Parts {
    std::vector<Part> parts{};
    bool operator==(const Parts&) const = default;
};
using Prompt = std::variant<Text, Tokens, Parts>;
std::string joined(const Parts&);  // strings and special names concatenated (CHAT-TEMPLATE's golden check)

// The Prompt Cache fields of a generate (§ Prompt Cache). A boundary counts prompt items: parts items or token ids.
using Ttl = std::optional<std::int64_t>;  // seconds >= 1; nullopt: no expiry (null on the wire)
struct Segment {
    std::int64_t end = 0;                   // the boundary the segment ends at
    std::optional<std::int64_t> message{};  // the driver's message index, opaque to the engine
    std::string kind{};
    std::optional<std::string> tool{};
    bool operator==(const Segment&) const = default;
};
struct GenerateCache {
    std::optional<std::string> entry{}, group{}, parent{};
    std::optional<Ttl> ttl_s{};  // absent: prompt_cache.ttl
    std::optional<std::int64_t> history_end{};
    std::vector<std::int64_t> marks{};  // empty: no field
    std::vector<Segment> segments{};    // empty: no field
    bool operator==(const GenerateCache&) const = default;
};

// Requests: absent optionals are absent fields; an empty stop is no field.
struct Generate {
    std::string id{};
    Prompt prompt{};
    std::optional<double> temperature{}, top_p{};
    std::optional<std::int32_t> top_k{};
    std::optional<std::uint64_t> seed{};
    std::optional<std::int64_t> max_tokens{};
    std::vector<std::string> stop{};
    std::optional<bool> ignore_eos{};
    std::optional<std::string> grammar{};  // the grammar text (§ Grammars)
    std::optional<GenerateCache> cache{};
    bool operator==(const Generate&) const = default;
};
struct Score {
    std::string id{};
    std::vector<std::int32_t> tokens{};
    bool operator==(const Score&) const = default;
};
struct Count {
    std::string id{};
    Prompt prompt{};
    bool operator==(const Count&) const = default;
};
struct Cancel {
    std::string id{};
    bool operator==(const Cancel&) const = default;
};
// The Prompt Cache commands, answered by a final with a result.
struct CacheStats {
    std::string id{};
    bool operator==(const CacheStats&) const = default;
};
struct CacheGet {
    std::string id{}, entry{};
    bool operator==(const CacheGet&) const = default;
};
struct CacheDelete {
    std::string id{}, entry{};
    bool operator==(const CacheDelete&) const = default;
};
struct CachePut {
    std::string id{}, entry{};
    std::optional<std::string> from{};
    std::optional<Ttl> ttl_s{};
    bool operator==(const CachePut&) const = default;
};
struct CheckRender {
    std::string id{}, entry{};
    Prompt prompt{};
    bool operator==(const CheckRender&) const = default;
};
using Request = std::variant<Generate, Score, Count, Cancel, CacheStats, CacheGet, CachePut, CacheDelete, CheckRender>;

struct Blank {
    bool operator==(const Blank&) const = default;
};
struct Rejection {
    ErrorCode code{};  // bad_json, bad_request or context_length_exceeded
    // "" (bad_json), "id", "type", "prompt" (not exactly one form), a key, "stop[2]", "parts[3].special",
    // "cache.marks[2]", "cache.segments[1].kind"
    std::string field{};
    std::string message{};            // "<field>: <reason>", the engine's wording
    std::optional<std::string> id{};  // a usable id
    // A usable id and not a cancel: the doc gives the line a final (the engine adds its live-id check).
    bool final = false;
    // The line's seed when valid, 0 when present but invalid, absent when missing; 0 for score, count and commands.
    std::optional<std::uint64_t> seed{};
    std::optional<std::int64_t> prompt_tokens{};  // context_length_exceeded: N
    bool operator==(const Rejection&) const = default;
};
using Parsed = std::variant<Blank, Rejection, Request>;

// One stdin line, checked in the order of § Requests: blank, JSON, an object, id, cancel extras, type, unknown fields,
// then each field. Never throws. Limits::max_line_bytes is not read: LineSplitter caps lines before.
Parsed parse(std::string_view line, const Limits&);
// The code, field, id, final and seed that parse(serialize(r)) gives, without the JSON round trip; nullopt when it
// would accept r. Invalid UTF-8 is not checked: serialize() replaces it.
std::optional<Rejection> check(const Request&, const Limits&);
// One line: compact JSON with sorted keys and '\n'; invalid UTF-8 replaced by U+FFFD.
std::string serialize(const Request&);

}  // namespace ttiom::protocol
