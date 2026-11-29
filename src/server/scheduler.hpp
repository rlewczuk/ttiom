// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <variant>

#include "server/config.hpp"
#include "server/http_parser.hpp"
#include "server/log.hpp"
#include "server/request.hpp"
#include "server/response.hpp"
#include "server/router.hpp"
#include "server/supervisor.hpp"
#include "ttiom/protocol/event.hpp"
#include "ttiom/protocol/request.hpp"

// The server's Request FIFO in front of the Supervisor's engine (003-SERVER spec § Scheduler and timing, SCHEDULER
// spec): arrival checks, parking while the engine is not ready, dispatch of at most `sessions` generates, requeue once
// after an engine end, cancel on disconnect, the header rule and keep-alive clock, and GET /health.
namespace ttiom::server {

// HTTP's disconnect signal is the Response itself: only gone() is called, on the consumer's thread.
using DisconnectSignal = Response;

struct HeadersDue {};  // send the headers now
struct KeepaliveDue {  // the n-th keep-alive is due (one per next(), the latest when several are)
    int n = 0;
};
struct Counted {
    std::int64_t prompt_tokens = 0;
    std::int64_t cached_tokens = 0;  // the count's estimate
};
struct Failure {
    enum class Kind : std::uint8_t { queue_full, queue_timeout, engine_restarting, context_length_exceeded } kind{};
    std::optional<std::int64_t> prompt_tokens{};      // N; none from the line pre-check
    int context_length = 0;                           // L, from EngineInfo
    std::int64_t line_bytes = 0, max_line_bytes = 0;  // the line pre-check: B (without '\n') and M
    std::int64_t queue_max = 0;                       // queue_full: Q
    double queue_timeout_s = 0;                       // queue_timeout: T
};
struct Disconnected {};
using RequestEvent = std::variant<
    HeadersDue,
    KeepaliveDue,
    Counted,
    protocol::ProgressEvent,
    protocol::TokenEvent,
    protocol::FinalEvent,
    Failure,
    Disconnected>;

// Sees every progress, cache_break and final (or EngineEnded) of the generate's current engine id, also once the
// Request is dropped (cancelled, client gone); never tokens. On a pipe or the control thread, outside the Scheduler's
// lock. Must not block.
using EngineObserver = std::function<void(const EngineEvent&)>;

struct SubmitOptions {
    bool stream = false;
    DisconnectSignal* disconnect = nullptr;  // nullptr: never disconnects
    AccessRecord* access = nullptr;          // queue_ms and id, written by next()
    EngineObserver observer{};               // empty: none
    // A bound Request whose cache.check_render follows (006-CACHE/RENDER-CHECK): at its stop or length final, while
    // the engine's Prompt Cache is on, every generate dispatch is held until its Handle sends the check or declines
    // it, 1 s at most.
    bool render_check = false;
};

struct SchedulerOptions {
    std::int64_t queue_max = 64;  // waiting Requests (parked, counting or counted; not sent)
    ms queue_timeout{0};          // 0: off
    ms stream_keepalive{15'000}, nonstream_keepalive{60'000}, shutdown_grace{30'000};
    static SchedulerOptions from(const Config&);
};

class Handle;

class Scheduler {
public:
    Scheduler(SchedulerOptions options, Supervisor& supervisor, Log& log);
    ~Scheduler();
    Scheduler(const Scheduler&) = delete;
    Scheduler& operator=(const Scheduler&) = delete;

    Handle submit(protocol::Generate request, const SubmitOptions& options);  // request.id is ignored
    // A count outside the FIFO and queue.max, parked like a Request; on the caller's thread.
    std::variant<Counted, Failure, protocol::FinalEvent, Disconnected> count(
        protocol::Prompt prompt, DisconnectSignal* disconnect);
    // A Prompt Cache command (cache.*), outside the FIFO and queue.max like a count; its id is assigned here. Its
    // final as the engine sent it (done with a result, or an error). Like a count, it is under queue.timeout_s while
    // parked or sent: past it, Failure{queue_timeout}, and a final that comes later is dropped. Another request type
    // is invalid_argument.
    std::variant<protocol::FinalEvent, Failure, Disconnected> command(
        protocol::Request command, DisconnectSignal* disconnect);
    void on_engine_state(EngineState state, const EngineInfo* info);  // the Supervisor's listener
    void add_routes(Router& router);                                  // GET /health

    // For run's shutdown sequence.
    struct Active {
        std::size_t running = 0, queued = 0;  // sent generates; waiting Requests, counts and commands
    };
    void begin_shutdown();  // submit, count and command → Failure{engine_restarting}; dispatch goes on
    Active active() const;
    std::size_t fail_all();  // waiting → Failure; sent → one cancel and Failure; returns how many were cancelled

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};

// One Request's events, for one consumer thread. The Scheduler must outlive its Handles.
class Handle {
public:
    Handle(Handle&&) noexcept;
    Handle& operator=(Handle&&) noexcept;
    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;
    ~Handle();  // decline_check(), and cancel() unless ended

    // Blocks until the next event; Final, Failure and Disconnected end the Request (a later call is a logic_error).
    RequestEvent next();
    void output_started();  // ends the streaming keep-alives
    void cancel();          // idempotent: waiting → removed; sent → one engine cancel; next() → Disconnected
    std::optional<std::int64_t> prompt_tokens() const;

    // The render check (SubmitOptions::render_check), after the Request's final. check_due: a hold was set for it and
    // neither the check nor a decline has followed. check_render: the cache.check_render command with this Request's
    // engine id, like Scheduler::command without a disconnect signal; sending it releases the hold, and an engine end
    // gives Failure{engine_restarting} (it is not resent). decline_check releases the hold (~Handle declines too).
    bool check_due() const;
    std::variant<protocol::FinalEvent, Failure, Disconnected> check_render(protocol::CheckRender check);
    void decline_check();

    struct Entry;

private:
    friend class Scheduler;
    Handle(std::shared_ptr<Entry> entry, Scheduler::Impl* scheduler);
    std::shared_ptr<Entry> entry_;
    Scheduler::Impl* scheduler_ = nullptr;
};

// The HTTP error of a scheduler-raised Failure (queue_full, queue_timeout, engine_restarting), Retry-After: 10.
struct ErrorReply {
    int status = 0;
    std::string type, code;
    std::optional<std::string> param;
    std::string message;
    Headers headers;
};
ErrorReply error_for(const Failure& failure);  // a logic_error for context_length_exceeded
void send_error(Response& response, const ErrorReply& reply);

}  // namespace ttiom::server
