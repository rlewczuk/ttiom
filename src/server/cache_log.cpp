// SPDX-License-Identifier: Apache-2.0

#include "server/cache_log.hpp"

#include <nlohmann/json.hpp>
#include <stdexcept>
#include <utility>
#include <variant>

#include "ttiom/chat/cache_cause.hpp"
#include "ttiom/protocol/version.hpp"

namespace ttiom::server {

namespace p = protocol;
using nlohmann::ordered_json;

namespace {

ordered_json side_json(const p::BreakSide& s) {
    ordered_json j = ordered_json::object();
    if (s.segment) {
        if (s.segment->message) {
            j["message"] = *s.segment->message;
        }
        j["kind"] = s.segment->kind;
        if (s.segment->tool) {
            j["tool"] = *s.segment->tool;
        }
    }
    j["token_offset"] = s.token_offset;
    j["char_offset"] = s.char_offset;
    return j;
}

const chat::Rendered& empty_render() {
    static const chat::Rendered r{};
    return r;
}

std::string event_id(const EngineEvent& event) {
    if (const auto* x = std::get_if<p::ProgressEvent>(&event)) {
        return x->id;
    }
    if (const auto* x = std::get_if<p::FinalEvent>(&event)) {
        return x->id;
    }
    if (const auto* x = std::get_if<p::CacheBreakEvent>(&event)) {
        return x->id;
    }
    return {};
}

std::string_view failure_name(Failure::Kind k) {
    switch (k) {
        case Failure::Kind::queue_full: return "queue_full";
        case Failure::Kind::queue_timeout: return "queue_timeout";
        case Failure::Kind::engine_restarting: return "engine_restarting";
        case Failure::Kind::context_length_exceeded: return "context_length_exceeded";
    }
    return "failure";
}

void log_mismatch(Log& log, LogCache mode, bool log_text, const RenderCheckFacts& f, const chat::RenderCheck& check) {
    if (mode == LogCache::off) {
        return;
    }
    const chat::RenderCause cause = chat::classify_render(check, f.next, f.sent_from, f.P, f.turn);
    const std::int64_t d = check.start + check.offset.value_or(0);
    ordered_json j{{"type", "render_mismatch"}, {"id", f.id}, {"entry", f.entry}, {"position", d}, {"offset", d - f.P}};
    ordered_json segment{{"kind", cause.segment.kind}};
    if (cause.segment.message >= 0) {
        segment["message"] = cause.segment.message;
    }
    if (!cause.segment.tool.empty()) {
        segment["tool"] = cause.segment.tool;
    }
    if (!cause.segment.argument.empty()) {
        segment["argument"] = cause.segment.argument;
    }
    j["segment"] = std::move(segment);
    j["cause"] = chat::name(cause.cause);
    j["render_tokens"] = check.new_side.tokens;
    j["generated_tokens"] = f.C;
    j["point"] = check.point_status;
    if (check.dumps) {
        j["files"] = {{"old", (*check.dumps)[0]}, {"new", (*check.dumps)[1]}, {"diff", (*check.dumps)[2]}};
    }
    if (log_text) {  // prompt and output text: only with log.traffic http or all
        j["context"] = check.before;
        j["old_text"] = check.old_side.after;
        j["new_text"] = check.new_side.after;
    }
    log.always(std::move(j));
}

void log_stale(Log& log, const std::string& id) {
    log.write(Level::debug, {{"type", "render_check_stale"}, {"id", id}});
}

}  // namespace

void log_render_check_failed(Log& log, const std::string& id, std::string_view reason, std::string_view message) {
    log.warning("render_check_failed", message, {{"id", id}, {"reason", reason}});
}

void log_render_check(Log& log, LogCache mode, bool log_text, const RenderCheckFacts& f, const CheckAnswer& answer) {
    if (const auto* x = std::get_if<Failure>(&answer)) {
        log_render_check_failed(log, f.id, failure_name(x->kind), "the render check was not answered");
        return;
    }
    if (std::holds_alternative<Disconnected>(answer)) {
        log_render_check_failed(log, f.id, "disconnected", "the render check was not answered");
        return;
    }
    const auto& final = std::get<p::FinalEvent>(answer);
    if (final.finish_reason == p::FinishReason::done && final.result) {
        chat::RenderCheck check;
        try {
            check = chat::read_render_check(*final.result);
        } catch (const std::invalid_argument& e) {
            log_render_check_failed(log, f.id, "malformed", std::string("the render check's answer: ") + e.what());
            return;
        }
        switch (check.result) {
            case chat::RenderCheck::Result::match: return;
            case chat::RenderCheck::Result::stale: log_stale(log, f.id); return;
            case chat::RenderCheck::Result::mismatch: log_mismatch(log, mode, log_text, f, check); return;
        }
        return;
    }
    if (final.error && final.error->code == p::ErrorCode::unknown_entry) {
        log_stale(log, f.id);  // the Entry is gone: as stale
        return;
    }
    if (final.error) {
        log_render_check_failed(log, f.id, p::name(final.error->code), final.error->message);
    } else if (final.finish_reason == p::FinishReason::done) {
        log_render_check_failed(log, f.id, "malformed", "the render check's answer has no result");
    } else {
        log_render_check_failed(log, f.id, p::name(final.finish_reason), "the render check ended without an answer");
    }
}

LogCache log_cache(const Config& c) {
    const std::string v = c.get_string("log.cache");
    return v == "off" ? LogCache::off : v == "all" ? LogCache::all : LogCache::breaks;
}

CacheRecord::CacheRecord(
    Log& log,
    LogCache mode,
    bool log_text,
    std::shared_ptr<const chat::Rendered> render,
    std::optional<std::string> entry) :
    log_(log), mode_(mode), log_text_(log_text), render_(std::move(render)), entry_(std::move(entry)) {}

void CacheRecord::observe(const EngineEvent& event) {
    if (mode_ == LogCache::off || std::holds_alternative<p::TokenEvent>(event)) {
        return;
    }
    const std::lock_guard lock(mutex_);
    if (std::string id = event_id(event); !id.empty() && id != id_) {
        id_ = std::move(id);
        admitted_ = false;
        cache_.reset();
        break_.reset();
    }
    if (const auto* b = std::get_if<p::CacheBreakEvent>(&event)) {
        on_break(*b);
    } else if (const auto* pr = std::get_if<p::ProgressEvent>(&event)) {
        if (!admitted_) {  // the admission progress holds the lookup
            admitted_ = true;
            cache_ = pr->cache;
        }
    } else if (const auto* f = std::get_if<p::FinalEvent>(&event)) {
        on_final(*f);
    }
}

void CacheRecord::on_break(const p::CacheBreakEvent& e) {
    const chat::BreakCause cause = chat::classify_break(e, render_ ? *render_ : empty_render());
    ordered_json j{{"type", "cache_break"}, {"id", e.id}};
    if (e.entry) {
        j["entry"] = *e.entry;
    }
    j["kind"] = e.kind;
    j["cause"] = chat::name(cause.kind);
    if (!cause.detail.empty()) {
        j["detail"] = cause.detail;
    }
    j["reference"] = e.reference;
    j["prompt_tokens"] = e.new_side.tokens;
    j["reference_tokens"] = e.old_side.tokens;
    j["matched_tokens"] = e.offset;
    j["dropped_tokens"] = e.dropped_tokens;
    j["cached_tokens"] = e.cached_tokens;
    if (e.point) {
        j["point"] = {{"position", e.point->position}, {"kind", e.point->kind}};
    }
    j["old"] = side_json(e.old_side);
    j["new"] = side_json(e.new_side);
    if (e.generated_span) {
        j["generated_span"] = {{"start", e.generated_span->start}, {"end", e.generated_span->end}};
    }
    if (e.dumps) {
        j["files"] = {{"old", e.dumps->old_dump}, {"new", e.dumps->new_dump}, {"diff", e.dumps->diff}};
    }
    if (log_text_) {  // prompt text: only with log.traffic http or all
        j["context"] = e.before;
        j["old_text"] = e.old_side.after;
        j["new_text"] = e.new_side.after;
    }
    log_.always(std::move(j));
    break_ = e.kind;
}

void CacheRecord::on_final(const p::FinalEvent& f) {
    if (mode_ != LogCache::all || !admitted_) {
        return;
    }
    const p::ProgressCache c = cache_.value_or(p::ProgressCache{});
    ordered_json j{{"type", "cache"}, {"id", f.id}};
    if (f.cache && f.cache->entry) {
        j["entry"] = *f.cache->entry;
    } else if (entry_) {
        j["entry"] = *entry_;
    }
    j["prompt_tokens"] = f.prompt_tokens;
    j["matched_tokens"] = c.matched_tokens;
    j["cached_tokens"] = c.cached_tokens;
    j["recomputed_tokens"] = c.matched_tokens - c.cached_tokens;
    j["dropped_tokens"] = f.cache ? f.cache->dropped_tokens : 0;
    j["stored_tokens"] = f.cache ? f.cache->stored_tokens : 0;
    if (c.tier) {
        j["tier"] = p::name(*c.tier);
    }
    if (cache_) {
        j["restore_ms"] = c.restore_ms;
    }
    if (break_) {
        j["break"] = *break_;
    }
    log_.always(std::move(j));
}

}  // namespace ttiom::server
