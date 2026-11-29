// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <sys/types.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "server/config.hpp"
#include "server/log.hpp"
#include "ttiom/protocol/event.hpp"

// The engine supervisor (003-SERVER spec § Supervisor, SUPERVISOR spec): runs engine.command as a child over its
// JSONL pipes, routes its events to the Requests that sent them, resets and restarts it after a failure, and stops it.
namespace ttiom::server {

using ms = std::chrono::milliseconds;

enum class EngineState : std::uint8_t { starting, ready, restarting, failed, stopped };
struct EngineInfo {
    int sessions = 0;
    int context_length = 0;
    std::int64_t max_line_bytes = 0;
    std::int64_t step_timeout_ms = 0;
    bool prompt_cache = false;  // ready.prompt_cache is present
};
struct EngineEnded {
    bool admitted = false;  // the process ended with no usable final for this id; admitted: it had a progress
};
using EngineEvent = std::variant<
    protocol::ProgressEvent,
    protocol::TokenEvent,
    protocol::FinalEvent,
    EngineEnded,
    protocol::CacheBreakEvent>;
using EventSink = std::function<void(EngineEvent&&)>;  // must not block
using StateListener = std::function<void(EngineState, const EngineInfo*)>;

enum class EngineLog : std::uint8_t { all, warnings, off };  // log.engine

struct SupervisorOptions {                              // from(Config); tests set the durations directly
    std::vector<std::string> argv;                      // engine.command, --config, one --set per engine.set
    std::vector<std::string> reset_command;             // engine.reset_command: an argv run with execvp; empty: none
    ms startup_timeout{600'000}, stop_timeout{60'000};  // engine.startup_timeout_s, engine.stop_timeout_s
    ms liveness_margin{30'000}, backoff_base{1'000}, backoff_cap{60'000}, healthy_reset{600'000};
    ms drain{1'000}, reset_timeout{300'000};
    EngineLog log_engine = EngineLog::warnings;
    bool traffic = false;  // log.traffic all
    static SupervisorOptions from(const Config&);
};

// Thread-safe. The control thread (start() to stop()) forks every engine and reset command and is the only caller of
// the listener; each child has a stdout reader, a stderr reader and a stdin writer thread.
// stop() must not be called from a sink or the listener: they run on the threads it joins.
class Supervisor {
public:
    Supervisor(SupervisorOptions options, Log& log, StateListener listener);
    ~Supervisor();  // stop()
    Supervisor(const Supervisor&) = delete;
    Supervisor& operator=(const Supervisor&) = delete;

    void start();  // spawns the first engine, returns at once
    EngineState state() const;
    std::optional<EngineInfo> info() const;  // from the last ready; empty before the first
    std::string new_id();                    // "<boot>-<counter>", ASCII, never reused
    // line: a protocol::serialize result (generate or count) whose id is `id`. False (nothing sent) unless ready, or
    // when `id` is live. The sink gets the id's progress and token events, then exactly one final or EngineEnded; it
    // runs on a pipe thread or the control thread, never under the Supervisor's lock, and may call send and cancel.
    bool send(std::string id, std::string line, EventSink sink);
    void cancel(const std::string& id);  // one cancel line per live id; otherwise nothing
    std::size_t in_flight() const;       // ids sent without a final or EngineEnded
    pid_t pid() const;                   // the current child, or 0
    void stop();                         // the engine stop sequence; blocks; idempotent

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};

}  // namespace ttiom::server
