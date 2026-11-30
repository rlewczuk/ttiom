// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "server/cache_log.hpp"
#include "server/config.hpp"
#include "server/log.hpp"
#include "server/request.hpp"
#include "server/scheduler.hpp"
#include "ttiom/chat/output_constraint.hpp"
#include "ttiom/chat/start.hpp"
#include "ttiom/protocol/event.hpp"
#include "ttiom/protocol/request.hpp"

// The API-neutral generation core (003-SERVER/GENERATION spec) between SCHEDULER and the API adapters: a neutral chat
// Request, its rules into an engine `generate` (model, mode and effort, sampling, max_tokens, stop, seed, tool_choice,
// parallel_tool_calls, response_format), the output events with finish and usage, and the mapping of every engine
// and scheduler failure onto HTTP's error object.
namespace ttiom::server::generation {

enum class Role : std::uint8_t { system, developer, user, assistant, tool };
enum class Effort : std::uint8_t { none, minimal, low, medium, high, xhigh, max, ultra };
std::optional<Effort> parse_effort(std::string_view);  // the eight wire names

struct ToolCall {
    std::string id, name, arguments;
    bool custom = false;  // arguments = the raw input
};
struct Message {
    Role role = Role::user;
    std::string content, reasoning;  // content: text parts already joined
    std::vector<ToolCall> tool_calls;
    std::string tool_call_id;
    bool prefix = false;  // assistant, Chat Completions only: the last message is an open prefix to continue
};
struct Tool {
    std::string name, description;
    nlohmann::ordered_json parameters;  // client key order: it is rendered into the prompt as given
    bool custom = false;
};
struct ToolChoice {  // Kind is scoped: its `allowed` would clash with the member
    enum class Kind : std::uint8_t { auto_, none, required, named, allowed } kind = Kind::auto_;
    std::string name;
    std::vector<std::string> allowed;
    bool allowed_required = false;
};
struct ResponseFormat {
    enum class Kind : std::uint8_t { text, json_object, json_schema } kind = Kind::text;
    std::string name, description;
    nlohmann::ordered_json schema;
    bool strict = false;
};
// The Request's Prompt Cache identities (cache::resolve_identity), sent as generate.cache with the segment map.
struct CacheIdentity {
    std::optional<std::string> entry, group, parent;
    std::optional<protocol::Ttl> ttl_s;  // absent: the engine's TTL; a nullopt Ttl: no expiry
    std::vector<std::int64_t> marks;     // ttiom:cache.marks as message indexes; -1: the Anchor
    bool echo = false;                   // the response carries the ttiom:cache object
};
struct Request {
    std::optional<std::string> model;
    std::vector<Message> messages;
    std::vector<Tool> tools;
    std::optional<bool> thinking;
    std::optional<Effort> effort;
    std::optional<double> temperature, top_p;
    bool penalties = false;  // nonzero penalties or logit_bias given
    std::optional<std::int64_t> max_tokens;
    std::vector<std::string> stop;
    std::optional<std::uint64_t> seed;
    ToolChoice tool_choice;
    std::optional<bool> parallel_tool_calls;
    ResponseFormat response_format;
    bool stream = false;
    CacheIdentity cache;
    std::string log_id;  // the access line's id
};

enum class Finish : std::uint8_t { stop, length, tool_calls };
std::string_view name(Finish);
struct UsageCache {
    std::optional<std::string> tier;   // the admission progress's cache.tier; absent on a miss
    std::optional<double> restore_ms;  // set when the admission progress had a cache
    nlohmann::ordered_json final;      // the final's cache by its wire names; null when absent
};
// total = prompt + completion; cached = the final's cached_tokens.
struct Usage {
    std::int64_t prompt = 0, completion = 0, reasoning = 0, cached = 0;
    UsageCache cache;
    bool thinking = false;  // the resolved mode
};
struct ToolCallStart {
    int index = 0;
    std::string call_id, name;
    bool custom = false;
};
struct ApiError {
    int status = 0;
    std::string type, code;
    std::optional<std::string> param;  // a neutral field name
    std::string message;
    std::optional<int> retry_after_s;
};

// Every call on generate()'s thread; false: the client is gone (GENERATION then cancels once and calls no more).
struct Sink {
    virtual ~Sink() = default;
    virtual bool headers() = 0;
    virtual bool keepalive(std::int64_t prompt_tokens) = 0;  // 0 before the count
    virtual bool reasoning(std::string_view) = 0;
    virtual bool content(std::string_view) = 0;
    virtual bool tool_call_start(const ToolCallStart&) = 0;
    virtual bool tool_call_arguments(int index, std::string_view delta) = 0;
    virtual bool tool_call_done(int index, std::string_view input) = 0;  // input: custom calls only
    // A started call the parser ended incomplete (malformed DSML, or the token limit inside the block); its raw text
    // follows as content. input: a custom call's input so far. Only Responses marks it; the default ignores it.
    virtual bool tool_call_incomplete(int /*index*/, std::string_view /*input*/) { return true; }
    // Once, for a Request whose output starts in reasoning, where the reasoning ended (empty or not): before the first
    // content, call or finish, never on an error. Only Responses marks it; the default ignores it.
    virtual bool reasoning_end() { return true; }
    virtual void finish(Finish, const Usage&) = 0;
    virtual void error(const ApiError&, bool headers_sent) = 0;  // terminal
};

struct Prepared {
    protocol::Generate generate;  // id empty: SCHEDULER assigns it
    chat::Start start;            // OUTPUT-PARSER's options, agreeing with the prompt
    std::optional<std::set<std::string>> allowed;
    bool single_call = false, json_output = false;
    bool thinking = false;
    int effort = 0;                                    // 50, 75 or 100; 0 in chat mode
    std::set<std::string> custom_tools;                // names whose calls get no argument deltas
    std::optional<chat::OutputConstraint> constraint;  // nullopt: no grammar; else generate.grammar is its grammar
    // For the cache_break cause, under log.cache breaks or all: the render's prompt and segments only (nullptr when
    // off).
    std::shared_ptr<const chat::Rendered> render;
    // A bound Request's chat as rendered, for the render check's next-shaped render (nullptr: unbound, or an open
    // assistant prefix, which no check follows).
    std::shared_ptr<const chat::Chat> chat;
};
struct Outcome {
    std::optional<Finish> finish;
    std::string error_code;  // "" unless an error ended it
    Usage usage;             // usage.thinking: the resolved mode, once prepare succeeded
    double queue_ms = 0, prefill_ms = 0, decode_ms = 0;
    bool client_gone = false;  // a sink call returned false, or the client disconnected
};

// The error rows of the spec's § Errors.
ApiError model_not_found(std::string_view model);
ApiError invalid_value(std::string param, std::string message);
ApiError api_error(const Failure&);               // scheduler-raised and the count phase's
ApiError api_error(const protocol::FinalEvent&);  // an engine final with finish_reason error

// Thread-safe: one Generation serves every connection thread.
class Generation {
public:
    Generation(const Config&, Scheduler&, Log&);

    std::variant<Prepared, ApiError> prepare(const Request&) const;             // pure: the test seam
    Outcome generate(const Request&, Sink&, DisconnectSignal*, AccessRecord*);  // blocks until finish or error
    std::variant<Counted, ApiError> count(const Request&, DisconnectSignal*);   // prompt and cached tokens

private:
    std::string new_call_id();
    // The render check after a bound turn's response ended (006-CACHE/RENDER-CHECK/CHECK-RECORD).
    void render_check(Handle&, const Prepared&, const Message& turn, const protocol::FinalEvent&);
    void log_error(const ApiError&, const std::string& log_id);

    const Config& config_;
    Scheduler& scheduler_;
    Log& log_;
    const bool log_text_;  // log.traffic != off: log lines may carry prompt and output text
    const LogCache log_cache_;
    std::mutex rng_mutex_;
    std::mt19937_64 rng_;
};

}  // namespace ttiom::server::generation
