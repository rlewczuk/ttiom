// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <variant>

#include "server/log.hpp"
#include "server/scheduler.hpp"
#include "server/supervisor.hpp"
#include "ttiom/chat/template.hpp"
#include "ttiom/protocol/event.hpp"

// One generate's Prompt Cache record under log.cache (006-CACHE/BREAK-LOG spec § Server record): the cache_break line
// when its engine event comes, and, under `all`, the cache line at its final. Fed by the Scheduler with every
// progress, cache_break and final of the Request's engine id, the client gone or not. Thread-safe: the cache_break
// comes on the stderr reader, progress and final on the stdout reader.
namespace ttiom::server {

enum class LogCache : std::uint8_t { off, breaks, all };
LogCache log_cache(const Config&);  // log.cache

class CacheRecord {
public:
    // render: the new prompt's, which the event's new-side segment indices count (nullptr: none, the cause is
    // unknown). entry: the Request's generate.cache.entry. log_text: log.traffic != off, the excerpts are logged.
    CacheRecord(
        Log& log,
        LogCache mode,
        bool log_text,
        std::shared_ptr<const chat::Rendered> render,
        std::optional<std::string> entry);

    void observe(const EngineEvent& event);

private:
    void on_break(const protocol::CacheBreakEvent&);
    void on_final(const protocol::FinalEvent&);

    Log& log_;
    const LogCache mode_;
    const bool log_text_;
    const std::shared_ptr<const chat::Rendered> render_;
    const std::optional<std::string> entry_;

    std::mutex mutex_;
    std::string id_;  // the engine id seen last: a requeued generate starts over
    bool admitted_ = false;
    std::optional<protocol::ProgressCache> cache_;
    std::optional<std::string> break_;  // the kind of the cache_break line written
};

// The record of a bound turn's render check (006-CACHE/RENDER-CHECK/CHECK-RECORD spec § Record): a mismatch is a
// render_mismatch line (always, unless log.cache is off), a stale answer or the error unknown_entry a debug
// render_check_stale line, anything else a render_check_failed warning. classify_render places and names the mismatch.
struct RenderCheckFacts {
    std::string id, entry;       // the generate's engine id and cache.entry
    std::int64_t P = 0, C = 0;   // the generate's prompt_tokens and completion_tokens
    const chat::Rendered& next;  // the next-shaped render
    std::int64_t sent_from = 0;  // the parts index the sent slice starts at (the Request's history_end)
    const chat::Message& turn;   // the produced assistant message
};
using CheckAnswer = std::variant<protocol::FinalEvent, Failure, Disconnected>;
void log_render_check(Log& log, LogCache mode, bool log_text, const RenderCheckFacts& facts, const CheckAnswer& answer);
// The render_check_failed warning; reason: an error code, a finish reason, a Failure kind, render_error or malformed.
void log_render_check_failed(Log& log, const std::string& id, std::string_view reason, std::string_view message);

}  // namespace ttiom::server
