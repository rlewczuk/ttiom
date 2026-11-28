// SPDX-License-Identifier: Apache-2.0

#include "server/cache_api.hpp"

#include <algorithm>
#include <utility>

#include "server/cache_identity.hpp"
#include "server/wire_json.hpp"

namespace ttiom::server::cache {

namespace gen = ttiom::server::generation;
namespace p = ttiom::protocol;
using nlohmann::ordered_json;

namespace {

constexpr std::int64_t max_ttl_s = 365LL * 86400;
constexpr std::size_t max_marks = 16;
constexpr std::size_t anonymous_hex = 32;

// An anonymous Entry's name: `~` and 32 lowercase hex digits (docs/ENGINE-JSONL.md § The cache object).
bool anonymous_name(std::string_view s) {
    return s.size() == 1 + anonymous_hex && s.front() == '~' &&
           std::all_of(s.begin() + 1, s.end(), [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); });
}

gen::ApiError bad_ttl(const std::string& param) {
    return gen::invalid_value(
        param, param + " must be a string <n><unit> (n >= 1, unit s, m, h or d, at most 365d), or null");
}

}  // namespace

std::variant<p::Ttl, gen::ApiError> parse_ttl(const ordered_json& value, const std::string& param) {
    if (value.is_null()) {
        return p::Ttl{};
    }
    if (!value.is_string()) {
        return bad_ttl(param);
    }
    const std::string& s = value.get_ref<const std::string&>();
    if (s.size() < 2) {
        return bad_ttl(param);
    }
    std::int64_t unit = 0;
    switch (s.back()) {
        case 's': unit = 1; break;
        case 'm': unit = 60; break;
        case 'h': unit = 3600; break;
        case 'd': unit = 86400; break;
        default: return bad_ttl(param);
    }
    std::int64_t n = 0;
    for (std::size_t i = 0; i + 1 < s.size(); ++i) {
        const char c = s[i];
        if (c < '0' || c > '9') {
            return bad_ttl(param);
        }
        n = n * 10 + (c - '0');
        if (n * unit > max_ttl_s) {  // checked per digit: never overflows
            return bad_ttl(param);
        }
    }
    if (n < 1) {
        return bad_ttl(param);
    }
    return p::Ttl{n * unit};
}

std::optional<gen::ApiError> request_field(
    const ordered_json& body,
    const server::Request& http,
    const std::vector<std::int64_t>& item_messages,
    gen::CacheIdentity& id) {
    const ordered_json* tc = wire::field(body, "ttiom:cache");
    id.echo = tc != nullptr || http.header("X-Ttiom-Cache-Entry").has_value();
    if (tc == nullptr || !tc->is_object()) {
        return std::nullopt;  // resolve_identity refused a non-object
    }
    if (const auto t = tc->find("ttl"); t != tc->end()) {  // null is a value here: no expiry
        auto ttl = parse_ttl(*t, "ttiom:cache.ttl");
        if (auto* e = std::get_if<gen::ApiError>(&ttl)) {
            return std::move(*e);
        }
        id.ttl_s = std::get<p::Ttl>(ttl);
    }
    const ordered_json* marks = wire::field(*tc, "marks");
    if (marks == nullptr) {
        return std::nullopt;
    }
    const std::string param = "ttiom:cache.marks";
    if (!marks->is_array() || marks->size() > max_marks) {
        return gen::invalid_value(param, param + " must be an array of at most 16 distinct item indexes");
    }
    const auto items = static_cast<std::int64_t>(item_messages.size());
    std::vector<std::int64_t> seen;
    for (std::size_t i = 0; i < marks->size(); ++i) {
        const ordered_json& m = (*marks)[i];
        const std::string at = wire::at(param, i);
        if (!m.is_number_integer()) {
            return gen::invalid_value(at, at + " must be an integer item index");
        }
        const std::int64_t k = m.get<std::int64_t>();  // one past INT64_MAX wraps negative: refused below
        if (k < 0 || k >= items) {
            return gen::invalid_value(at, at + " must be an item index from 0 to " + std::to_string(items - 1));
        }
        if (std::find(seen.begin(), seen.end(), k) != seen.end()) {
            return gen::invalid_value(at, at + " repeats item " + std::to_string(k));
        }
        seen.push_back(k);
    }
    id.marks.clear();
    for (const std::int64_t k : seen) {
        id.marks.push_back(item_messages[static_cast<std::size_t>(k)]);
    }
    return std::nullopt;
}

ordered_json response_object(const gen::CacheIdentity& id, const gen::Usage& usage) {
    if (!id.echo) {
        return nullptr;
    }
    const ordered_json& f = usage.cache.final;
    const auto from_final = [&](const char* key, ordered_json fallback) {
        return f.is_object() && f.contains(key) ? f[key] : std::move(fallback);
    };
    return {
        {"entry", from_final("entry", id.entry ? ordered_json(*id.entry) : ordered_json(nullptr))},
        {"tier", usage.cache.tier ? ordered_json(*usage.cache.tier) : ordered_json(nullptr)},
        {"dropped_tokens", from_final("dropped_tokens", 0)},
        {"expires_at", from_final("expires_at", nullptr)}};
}

namespace {

void request_error(Log& log, Response& r, const gen::ApiError& e) {
    log.write(Level::info, {{"type", "request_error"}, {"code", e.code}, {"status", e.status}, {"message", e.message}});
    send_error(r, wire::reply_of(e));
}

gen::ApiError not_found(const std::string& param) {
    return {404, "invalid_request_error", "cache_entry_not_found", param, "No Cache Entry named by " + param + ".", {}};
}

using Answer = std::variant<p::FinalEvent, Failure, Disconnected>;

bool unknown_entry(const p::FinalEvent& f) { return f.error && f.error->code == p::ErrorCode::unknown_entry; }

// A command's answer as HTTP: done → 200 with `head` and then every result field as sent; unknown_entry → 404.
void relay(Log& log, Response& r, const Answer& answer, ordered_json head) {
    if (std::holds_alternative<Disconnected>(answer)) {
        return;  // the client is gone
    }
    if (const auto* f = std::get_if<Failure>(&answer)) {
        request_error(log, r, gen::api_error(*f));
        return;
    }
    const auto& final = std::get<p::FinalEvent>(answer);
    if (final.finish_reason == p::FinishReason::done) {
        if (final.result && final.result->is_object()) {
            for (const auto& [k, v] : final.result->items()) {
                head[k] = v;
            }
        }
        r.send(200, "application/json", wire::dump(head));
        return;
    }
    if (unknown_entry(final)) {
        // NOLINTNEXTLINE(bugprone-unchecked-optional-access): unknown_entry() checked it
        request_error(log, r, not_found(final.error->message.starts_with("from:") ? "from" : "entry"));
        return;
    }
    request_error(log, r, gen::api_error(final));
}

// The path's {entry}: a valid name, or (anonymous) a `~` name; else 400 invalid_value.
std::optional<std::string> path_entry(Log& log, const Request& q, Response& r, bool anonymous) {
    const auto it = q.params.find("entry");
    const std::string entry = it == q.params.end() ? "" : it->second;
    if (valid_entry_name(entry) || (anonymous && anonymous_name(entry))) {
        return entry;
    }
    request_error(
        log,
        r,
        gen::invalid_value(
            "entry",
            anonymous ? "entry must be a Cache Entry name or ~ and 32 lowercase hex digits"
                      : "entry must be 1-128 bytes of ASCII letters, digits, '_', '.', ':' or '-'"));
    return std::nullopt;
}

ordered_json entry_head(const char* object, const std::string& entry) { return {{"object", object}, {"id", entry}}; }

}  // namespace

void add_routes(Router& router, Scheduler& scheduler, Log& log) {
    router.add("GET", "/v1/ttiom/cache", [&scheduler, &log](const Request&, Response& r) {
        relay(log, r, scheduler.command(p::CacheStats{}, &r), {{"object", "ttiom.cache"}});
    });
    router.add("GET", "/v1/ttiom/cache/{entry}", [&scheduler, &log](const Request& q, Response& r) {
        if (const auto entry = path_entry(log, q, r, true)) {
            relay(log, r, scheduler.command(p::CacheGet{"", *entry}, &r), entry_head("ttiom.cache.entry", *entry));
        }
    });
    router.add("DELETE", "/v1/ttiom/cache/{entry}", [&scheduler, &log](const Request& q, Response& r) {
        if (const auto entry = path_entry(log, q, r, true)) {
            ordered_json head = entry_head("ttiom.cache.entry.deleted", *entry);
            head["deleted"] = true;
            relay(log, r, scheduler.command(p::CacheDelete{"", *entry}, &r), std::move(head));
        }
    });
    router.add("PUT", "/v1/ttiom/cache/{entry}", [&scheduler, &log](const Request& q, Response& r) {
        const auto entry = path_entry(log, q, r, false);
        if (!entry) {
            return;
        }
        auto body = wire::parse_body_object(q.body);
        if (const auto* e = std::get_if<gen::ApiError>(&body)) {
            request_error(log, r, *e);
            return;
        }
        const ordered_json& b = std::get<ordered_json>(body);
        p::CachePut put{"", *entry, std::nullopt, std::nullopt};
        if (const ordered_json* from = wire::field(b, "from")) {
            if (!from->is_string() || (!valid_entry_name(from->get_ref<const std::string&>()) &&
                                       !anonymous_name(from->get_ref<const std::string&>()))) {
                request_error(
                    log, r, gen::invalid_value("from", "from must be a Cache Entry name or ~ and 32 lowercase hex"));
                return;
            }
            put.from = from->get<std::string>();
        }
        if (const auto t = b.find("ttl"); t != b.end()) {  // null is a value: no expiry
            auto ttl = parse_ttl(*t, "ttl");
            if (const auto* e = std::get_if<gen::ApiError>(&ttl)) {
                request_error(log, r, *e);
                return;
            }
            put.ttl_s = std::get<p::Ttl>(ttl);
        }
        if (!put.from && !put.ttl_s) {
            request_error(
                log,
                r,
                {400,
                 "invalid_request_error",
                 "missing_required_parameter",
                 std::nullopt,
                 "PUT needs from, ttl or both.",
                 {}});
            return;
        }
        const Answer answer = scheduler.command(put, &r);
        if (const auto* f = std::get_if<p::FinalEvent>(&answer); f != nullptr && unknown_entry(*f)) {
            // The cache off answers every Entry as unknown: tell that apart with one cache.stats.
            const Answer stats = scheduler.command(p::CacheStats{}, &r);
            if (std::holds_alternative<Disconnected>(stats)) {
                return;
            }
            const auto* s = std::get_if<p::FinalEvent>(&stats);
            if (s != nullptr && s->result && s->result->value("enabled", true) == false) {
                request_error(
                    log,
                    r,
                    {400,
                     "invalid_request_error",
                     "cache_disabled",
                     std::nullopt,
                     "The engine's Prompt Cache is off.",
                     {}});
                return;
            }
        }
        relay(log, r, answer, entry_head("ttiom.cache.entry", *entry));
    });
}

}  // namespace ttiom::server::cache
