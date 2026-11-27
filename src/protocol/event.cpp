// SPDX-License-Identifier: Apache-2.0

#include "ttiom/protocol/event.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <set>
#include <stdexcept>
#include <type_traits>
#include <string>
#include <utility>

#include "json_util.hpp"

namespace ttiom::protocol {

namespace {

constexpr std::int64_t int32_min = std::numeric_limits<std::int32_t>::min();
constexpr std::int64_t int32_max = std::numeric_limits<std::int32_t>::max();
constexpr std::int64_t int64_min = std::numeric_limits<std::int64_t>::min();
constexpr std::int64_t int64_max = std::numeric_limits<std::int64_t>::max();

// Each event type lists its fields once, in fields(v, e); a Reader and a Writer walk that list. v(key, x) is a
// documented field (required in strict mode), v(key, optional) one that may be absent, v.id(x) the id that per-request
// events need in both modes, v.flag(key, b) a field written only when true, v.rest(body, keys) the opaque rest of the
// object.

template <class V>
void fields(V& v, TokenEvent& e) {
    v.id(e.id);
    v("token", e.token);
    v("text", e.text);
    v("ms", e.ms);
    v.flag("special", e.special);
}

template <class V>
void fields(V& v, ScoreEvent& e) {
    v.id(e.id);
    v("pos", e.pos);
    v("target", e.target);
    v("logp", e.logp);
    v("argmax", e.argmax);
    v("logp_argmax", e.logp_argmax);
    v("logp_eos", e.logp_eos);
    v("top", e.top);
}

template <class V>
void fields(V& v, ProgressCache& e) {
    v("matched_tokens", e.matched_tokens);
    v("cached_tokens", e.cached_tokens);
    v("tier", e.tier);
    v("restore_ms", e.restore_ms);
}

template <class V>
void fields(V& v, ProgressEvent& e) {
    v.id(e.id);
    v("prompt_tokens", e.prompt_tokens);
    v("prefilled", e.prefilled);
    v("session", e.session);
    v("cache", e.cache);
}

template <class V>
void fields(V& v, BusyEvent& e) {
    v("ms", e.ms);
}

template <class V>
void fields(V& v, Timings& e) {
    v("queue_ms", e.queue_ms);
    v("tokenize_ms", e.tokenize_ms);
    v("prefill_ms", e.prefill_ms);
    v("decode_ms", e.decode_ms);
    v("score_ms", e.score_ms);
    v("prefill_tok_s", e.prefill_tok_s);
    v("decode_tok_s", e.decode_tok_s);
    v("grammar_ms", e.grammar_ms);
    v("mask_ms", e.mask_ms);
    v("breakdown", e.breakdown);
}

template <class V>
void fields(V& v, FinalError& e) {
    v("code", e.code);
    v("message", e.message);
}

template <class V>
void fields(V& v, FinalCache& e) {
    v("entry", e.entry);
    v("dropped_tokens", e.dropped_tokens);
    v("stored_tokens", e.stored_tokens);
    v("expires_at", e.expires_at);
}

template <class V>
void fields(V& v, FinalEvent& e) {
    v.id(e.id);
    v("finish_reason", e.finish_reason);
    v("prompt_tokens", e.prompt_tokens);
    v("completion_tokens", e.completion_tokens);
    v("cached_tokens", e.cached_tokens);
    v("positions", e.positions);
    v("seed", e.seed);
    v("reproducible", e.reproducible);
    v("timings", e.timings);
    v("stats", e.stats);
    v("stop_text", e.stop_text);
    v("error", e.error);
    v("cache", e.cache);
    v("result", e.result);
}

template <class V>
void fields(V& v, ConfigEvent& e) {
    v("t", e.t);
    v("protocol", e.protocol);
    v("version", e.version);
    v("build", e.build);
    v("config", e.config);
    v("source", e.source);
    v("hardware", e.hardware);
}

template <class V>
void fields(V& v, MemoryLedgerEvent& e) {
    v("t", e.t);
    v.rest(e.body, {"t"});
}

template <class V>
void fields(V& v, ReadyEvent& e) {
    v("t", e.t);
    v("protocol", e.protocol);
    v("startup_ms", e.startup_ms);
    v("kv_mib", e.kv_mib);
    v("cache_slots", e.cache_slots);
    v("vocab", e.vocab);
    v("sessions", e.sessions);
    v("context_length", e.context_length);
    v("prompt_cache", e.prompt_cache);
}

template <class V>
void fields(V& v, CacheLoadedEvent& e) {
    v("t", e.t);
    v("ms", e.ms);
    v("experts", e.experts);
    v("failed", e.failed);
}

template <class V>
void fields(V& v, HostCacheLoadedEvent& e) {
    v("t", e.t);
    v("ms", e.ms);
    v("experts", e.experts);
    v("bytes", e.bytes);
    v("failed", e.failed);
}

template <class V>
void fields(V& v, WarningEvent& e) {
    v("t", e.t);
    v("code", e.code);
    v("message", e.message);
}

template <class V>
void fields(V& v, ErrorEvent& e) {
    v("t", e.t);
    v("code", e.code);
    v("message", e.message);
    v("id", e.id);
}

template <class V>
void fields(V& v, FatalEvent& e) {
    v("t", e.t);
    v("code", e.code);
    v("message", e.message);
}

template <class V>
void fields(V& v, DiagEvent& e) {
    v("t", e.t);
    v("id", e.id);
    v.rest(e.body, {"t", "id"});
}

template <class V>
void fields(V& v, BreakPoint& e) {
    v("position", e.position);
    v("kind", e.kind);
}

template <class V>
void fields(V& v, Span& e) {
    v("start", e.start);
    v("end", e.end);
}

template <class V>
void fields(V& v, SegmentAt& e) {
    v("index", e.index);
    v("start", e.start);
    v("end", e.end);
    v("message", e.message);
    v("kind", e.kind);
    v("tool", e.tool);
}

template <class V>
void fields(V& v, BreakSide& e) {
    v("tokens", e.tokens);
    v("segment", e.segment);
    v("segments", e.segments);
    v("token_offset", e.token_offset);
    v("char_offset", e.char_offset);
    v("after", e.after);
}

template <class V>
void fields(V& v, Dumps& e) {
    v("old", e.old_dump);
    v("new", e.new_dump);
    v("diff", e.diff);
}

template <class V>
void fields(V& v, CacheBreakEvent& e) {
    v("t", e.t);
    v.id(e.id);
    v("kind", e.kind);
    v("entry", e.entry);
    v("reference", e.reference);
    v("offset", e.offset);
    v("matched_tokens", e.matched_tokens);
    v("cached_tokens", e.cached_tokens);
    v("dropped_tokens", e.dropped_tokens);
    v("point", e.point);
    v("generated_span", e.generated_span);
    v("before", e.before);
    v("old", e.old_side);
    v("new", e.new_side);
    v("dumps", e.dumps);
}

// Each type's name and stream.
template <class E>
struct Traits;
#define TTIOM_EVENT(E, NAME, STREAM)                     \
    template <>                                          \
    struct Traits<E> {                                   \
        static constexpr std::string_view name = NAME;   \
        static constexpr Stream stream = Stream::STREAM; \
    }
TTIOM_EVENT(TokenEvent, "token", out);
TTIOM_EVENT(ScoreEvent, "score", out);
TTIOM_EVENT(ProgressEvent, "progress", out);
TTIOM_EVENT(FinalEvent, "final", out);
TTIOM_EVENT(BusyEvent, "busy", out);
TTIOM_EVENT(ConfigEvent, "config", err);
TTIOM_EVENT(MemoryLedgerEvent, "memory_ledger", err);
TTIOM_EVENT(ReadyEvent, "ready", err);
TTIOM_EVENT(CacheLoadedEvent, "cache_loaded", err);
TTIOM_EVENT(HostCacheLoadedEvent, "host_cache_loaded", err);
TTIOM_EVENT(WarningEvent, "warning", err);
TTIOM_EVENT(ErrorEvent, "error", err);
TTIOM_EVENT(FatalEvent, "fatal", err);
TTIOM_EVENT(DiagEvent, "diag", err);
TTIOM_EVENT(CacheBreakEvent, "cache_break", err);
#undef TTIOM_EVENT

// Reads one object. A wrong JSON type (or a missing per-request id) is an error in both modes; a missing field, an
// unknown enum or `special` false is a strict-only fault. Each keeps its first; finish() adds the unknown fields.
class Reader {
public:
    Reader(const json& o, Mode mode, std::string prefix) : o_(o), mode_(mode), prefix_(std::move(prefix)) {}

    template <class T>
    void operator()(std::string_view key, T& x) {
        if (const json* v = take(key)) {
            read(*v, path(key), x);
        } else {
            strict_fault(path(key), "missing");
        }
    }

    template <class T>
    void operator()(std::string_view key, std::optional<T>& x) {
        if (const json* v = take(key)) {
            T value{};
            read(*v, path(key), value);
            x = std::move(value);
        }
    }

    void id(std::string& x) {
        if (const json* v = take("id")) {
            read(*v, path("id"), x);
        } else {
            fault(path("id"), "missing");
        }
    }

    void flag(std::string_view key, bool& x) {
        if (const json* v = take(key)) {
            read(*v, path(key), x);
            if (!x) {
                strict_fault(path(key), "not true");
            }
        }
    }

    void rest(json& body, std::initializer_list<std::string_view> others) {
        body = json::object();
        for (const auto& item : o_.items()) {
            if (item.key() != "type" && std::find(others.begin(), others.end(), item.key()) == others.end()) {
                body[item.key()] = item.value();
                read_.insert(item.key());
            }
        }
    }

    // The first error, else in strict mode the first fault or unknown field.
    std::optional<BadLine> finish() {
        if (error_) {
            return error_;
        }
        if (mode_ != Mode::strict) {
            return std::nullopt;
        }
        if (strict_) {
            return strict_;
        }
        for (const auto& item : o_.items()) {
            if ((!prefix_.empty() || item.key() != "type") && !read_.contains(item.key())) {
                return bad_line(path(item.key()), "unknown field");
            }
        }
        return std::nullopt;
    }

    void strict_fault(const std::string& field, std::string_view reason) {
        if (!strict_) {
            strict_ = bad_line(field, reason);
        }
    }

private:
    static BadLine bad_line(const std::string& field, std::string_view reason) {
        return BadLine{field, field + ": " + std::string(reason)};
    }

    void fault(const std::string& field, std::string_view reason) {
        if (!error_) {
            error_ = bad_line(field, reason);
        }
    }

    std::string path(std::string_view key) const { return prefix_ + std::string(key); }

    const json* take(std::string_view key) {
        const auto it = o_.find(key);
        if (it == o_.end()) {
            return nullptr;
        }
        read_.insert(std::string(key));
        return &*it;
    }

    void read(const json& v, const std::string& field, std::string& x) {
        if (!v.is_string()) {
            return fault(field, "not a string");
        }
        x = v.get<std::string>();
    }

    void read(const json& v, const std::string& field, bool& x) {
        if (!v.is_boolean()) {
            return fault(field, "not a boolean");
        }
        x = v.get<bool>();
    }

    void read(const json& v, const std::string& field, double& x) {
        if (!v.is_number()) {
            return fault(field, "not a number");
        }
        x = v.get<double>();
    }

    template <class I>
    void read_integer(const json& v, const std::string& field, I& x, std::int64_t min, std::int64_t max) {
        const auto i = detail::integer_in(v, min, max);
        if (!i) {
            return fault(field, "not an integer in " + std::to_string(min) + ".." + std::to_string(max));
        }
        x = static_cast<I>(*i);
    }

    void read(const json& v, const std::string& field, std::int32_t& x) {
        read_integer(v, field, x, int32_min, int32_max);
    }
    void read(const json& v, const std::string& field, std::int64_t& x) {
        read_integer(v, field, x, int64_min, int64_max);
    }

    void read(const json& v, const std::string& field, std::uint64_t& x) {
        if (!v.is_number_unsigned()) {
            return fault(field, "not an integer in 0..2^64-1");
        }
        x = v.get<std::uint64_t>();
    }

    void read(const json& v, const std::string& field, json& x) {
        if (!v.is_object()) {
            return fault(field, "not an object");
        }
        x = v;
    }

    void read(const json& v, const std::string& field, std::vector<std::pair<std::int32_t, double>>& x) {
        if (!v.is_array()) {
            return fault(field, "not an array");
        }
        x.clear();
        for (std::size_t i = 0; i < v.size(); ++i) {
            const json& p = v[i];
            const auto id =
                p.is_array() && p.size() == 2 ? detail::integer_in(p[0], int32_min, int32_max) : std::nullopt;
            if (!id || !p[1].is_number()) {
                return fault(field + "[" + std::to_string(i) + "]", "not an [id, logp] pair");
            }
            x.emplace_back(static_cast<std::int32_t>(*id), p[1].get<double>());
        }
    }

    template <class E, class Parse>
    void read_enum(const json& v, const std::string& field, E& x, Parse parse) {
        if (!v.is_string()) {
            return fault(field, "not a string");
        }
        x = parse(v.get_ref<const std::string&>());
        if (x == E::unknown) {
            strict_fault(field, "unknown value " + v.get<std::string>());
        }
    }

    void read(const json& v, const std::string& field, FinishReason& x) { read_enum(v, field, x, parse_finish_reason); }
    void read(const json& v, const std::string& field, ErrorCode& x) { read_enum(v, field, x, parse_error_code); }
    void read(const json& v, const std::string& field, Tier& x) { read_enum(v, field, x, parse_tier); }

    // A nested object (timings, error): its own Reader, whose findings come back as this one's.
    template <class T>
    void read_nested(const json& v, const std::string& field, T& x) {
        if (!v.is_object()) {
            return fault(field, "not an object");
        }
        Reader child(v, mode_, field + ".");
        fields(child, x);
        if (child.error_) {
            fault(child.error_->field, child.error_->message.substr(child.error_->field.size() + 2));
        }
        if (child.strict_) {
            strict_fault(child.strict_->field, child.strict_->message.substr(child.strict_->field.size() + 2));
        }
        if (mode_ == Mode::strict && !child.strict_ && !child.error_) {
            if (auto unknown = child.finish()) {
                strict_fault(unknown->field, "unknown field");
            }
        }
    }

    void read(const json& v, const std::string& field, Timings& x) { read_nested(v, field, x); }
    void read(const json& v, const std::string& field, FinalError& x) { read_nested(v, field, x); }
    void read(const json& v, const std::string& field, ProgressCache& x) { read_nested(v, field, x); }
    void read(const json& v, const std::string& field, FinalCache& x) { read_nested(v, field, x); }
    void read(const json& v, const std::string& field, BreakPoint& x) { read_nested(v, field, x); }
    void read(const json& v, const std::string& field, Span& x) { read_nested(v, field, x); }
    void read(const json& v, const std::string& field, SegmentAt& x) { read_nested(v, field, x); }
    void read(const json& v, const std::string& field, BreakSide& x) { read_nested(v, field, x); }
    void read(const json& v, const std::string& field, Dumps& x) { read_nested(v, field, x); }

    void read(const json& v, const std::string& field, std::vector<SegmentAt>& x) {
        if (!v.is_array()) {
            return fault(field, "not an array");
        }
        x.assign(v.size(), SegmentAt{});
        for (std::size_t i = 0; i < v.size(); ++i) {
            read_nested(v[i], field + "[" + std::to_string(i) + "]", x[i]);
        }
    }

    const json& o_;
    Mode mode_;
    std::string prefix_;
    std::set<std::string> read_;
    std::optional<BadLine> error_, strict_;
};

class Writer {
public:
    json out = json::object();

    template <class T>
    void operator()(std::string_view key, const T& x) {
        out[std::string(key)] = write(key, x);
    }

    template <class T>
    void operator()(std::string_view key, const std::optional<T>& x) {
        if (x) {
            out[std::string(key)] = write(key, *x);
        }
    }

    void id(const std::string& x) { out["id"] = x; }

    void flag(std::string_view key, bool x) {
        if (x) {
            out[std::string(key)] = true;
        }
    }

    void rest(const json& body, std::initializer_list<std::string_view> others) {
        for (const auto& item : body.items()) {
            if (item.key() != "type" && std::find(others.begin(), others.end(), item.key()) == others.end()) {
                out[item.key()] = item.value();
            }
        }
    }

private:
    template <class T>
    static json write(std::string_view, const T& x) {
        return json(x);
    }

    template <class E>
    static json write_enum(std::string_view key, E e) {
        if (e == E::unknown) {
            throw std::invalid_argument(std::string(key) + ": unknown is not written");
        }
        return name(e);
    }

    static json write(std::string_view key, FinishReason e) { return write_enum(key, e); }
    static json write(std::string_view key, ErrorCode e) { return write_enum(key, e); }
    static json write(std::string_view key, Tier e) { return write_enum(key, e); }

    static json write(std::string_view key, const std::vector<std::pair<std::int32_t, double>>& top) {
        json a = json::array();
        for (const auto& [id, logp] : top) {
            a.push_back(json::array({id, logp}));
        }
        (void)key;
        return a;
    }

    template <class T>
    static json write_nested(T x) {
        Writer w;
        fields(w, x);
        return w.out;
    }

    static json write(std::string_view, const Timings& x) { return write_nested(x); }
    static json write(std::string_view, const FinalError& x) { return write_nested(x); }
    static json write(std::string_view, const ProgressCache& x) { return write_nested(x); }
    static json write(std::string_view, const FinalCache& x) { return write_nested(x); }
    static json write(std::string_view, const BreakPoint& x) { return write_nested(x); }
    static json write(std::string_view, const Span& x) { return write_nested(x); }
    static json write(std::string_view, const SegmentAt& x) { return write_nested(x); }
    static json write(std::string_view, const BreakSide& x) { return write_nested(x); }
    static json write(std::string_view, const Dumps& x) { return write_nested(x); }

    static json write(std::string_view, const std::vector<SegmentAt>& xs) {
        json a = json::array();
        for (const SegmentAt& x : xs) {
            a.push_back(write_nested(x));
        }
        return a;
    }
};

// The checks of strict mode that span fields.
std::optional<BadLine> strict_check(const FinalEvent& e) {
    if (e.stop_text && e.finish_reason != FinishReason::stop) {
        return BadLine{"stop_text", "stop_text: present without finish_reason stop"};
    }
    if (e.error.has_value() != (e.finish_reason == FinishReason::error)) {
        return BadLine{"error", e.error ? "error: present without finish_reason error" : "error: missing"};
    }
    if (e.result && e.finish_reason != FinishReason::done) {
        return BadLine{"result", "result: present without finish_reason done"};
    }
    return std::nullopt;
}

std::optional<BadLine> strict_check(const CacheBreakEvent& e) {
    if (e.kind != "break" && e.kind != "branch" && e.kind != "miss") {
        return BadLine{"kind", "kind: unknown value " + e.kind};
    }
    return std::nullopt;
}

std::optional<BadLine> strict_check(const WarningEvent& e) {
    if (parse_warning_code(e.code) == WarningCode::unknown) {
        return BadLine{"code", "code: unknown value " + e.code};
    }
    return std::nullopt;
}

template <class E>
std::optional<BadLine> strict_check(const E&) {
    return std::nullopt;
}

template <class E>
std::variant<BadLine, Event> read_event(const json& o, Mode mode) {
    E e;
    Reader r(o, mode, "");
    fields(r, e);
    if (auto b = r.finish()) {
        return *b;
    }
    if (mode == Mode::strict) {
        if (auto b = strict_check(e)) {
            return *b;
        }
    }
    return Event{std::move(e)};
}

struct Kind {
    std::string_view name;
    Stream stream;
    std::variant<BadLine, Event> (*read)(const json&, Mode);
};

template <class... E>
constexpr std::array<Kind, sizeof...(E)> kinds_of() {
    return {Kind{Traits<E>::name, Traits<E>::stream, &read_event<E>}...};
}

constexpr auto kinds = kinds_of<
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
    CacheBreakEvent>();

}  // namespace

std::string_view name(Tier t) {
    constexpr std::array<std::string_view, 4> names{"device", "host", "ssd", "unknown"};
    const auto i = static_cast<std::size_t>(t);
    return i < names.size() ? names[i] : names.back();
}

Tier parse_tier(std::string_view s) {
    for (Tier t : {Tier::device, Tier::host, Tier::ssd}) {
        if (name(t) == s) {
            return t;
        }
    }
    return Tier::unknown;
}

// Opaque bodies are copied, and copying a json value recurses once per level, so a line nested deeper than this is
// rejected while it is parsed (the parser itself does not recurse).
constexpr int max_depth = 256;

struct TooDeep {};

std::variant<BadLine, Event> parse_event(std::string_view line, Mode mode, std::optional<Stream> stream) {
    json o;
    try {
        o = json::parse(line, [](int depth, json::parse_event_t event, json&) {
            if (depth >= max_depth &&
                (event == json::parse_event_t::object_start || event == json::parse_event_t::array_start)) {
                throw TooDeep{};
            }
            return true;
        });
    } catch (const json::exception& e) {
        return BadLine{"", std::string("not JSON: ") + e.what()};
    } catch (const TooDeep&) {
        return BadLine{"", "not JSON: nested deeper than " + std::to_string(max_depth) + " levels"};
    }
    if (!o.is_object()) {
        return BadLine{"", "not a JSON object"};
    }
    const auto type = o.find("type");
    if (type == o.end()) {
        return BadLine{"type", "type: missing"};
    }
    if (!type->is_string()) {
        return BadLine{"type", "type: not a string"};
    }
    const std::string& name = type->get_ref<const std::string&>();
    const auto kind = std::find_if(kinds.begin(), kinds.end(), [&](const Kind& k) { return k.name == name; });
    if (kind == kinds.end()) {
        if (mode == Mode::strict) {
            return BadLine{"type", "type: unknown " + name};
        }
        return Event{UnknownEvent{.type = name, .object = std::move(o)}};
    }
    if (mode == Mode::strict && stream && kind->stream != *stream) {
        return BadLine{"type", "type: " + name + " on the other stream"};
    }
    return kind->read(o, mode);
}

std::string serialize(const Event& event) {
    return std::visit(
        [](const auto& e) -> std::string {
            using E = std::decay_t<decltype(e)>;
            if constexpr (std::is_same_v<E, UnknownEvent>) {
                throw std::invalid_argument("type: an UnknownEvent " + e.type + " is not written");
            } else {
                Writer w;
                fields(w, const_cast<E&>(e));  // Writer only reads
                w.out["type"] = Traits<E>::name;
                return detail::line_of(w.out);
            }
        },
        event);
}

std::optional<std::int64_t> config_int(const ConfigEvent& c, std::string_view key) {
    if (!c.config.is_object()) {
        return std::nullopt;
    }
    const auto it = c.config.find(key);
    if (it == c.config.end()) {
        return std::nullopt;
    }
    return detail::integer_in(*it, int64_min, int64_max);
}

std::optional<std::int64_t> sessions(const ConfigEvent& c) { return config_int(c, "sessions"); }
std::optional<std::int64_t> context_length(const ConfigEvent& c) { return config_int(c, "context_length"); }
std::optional<std::int64_t> step_timeout_ms(const ConfigEvent& c) { return config_int(c, "step_timeout_ms"); }
std::optional<std::int64_t> max_line_bytes(const ConfigEvent& c) { return config_int(c, "input.max_line_bytes"); }

}  // namespace ttiom::protocol
