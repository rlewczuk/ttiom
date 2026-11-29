// SPDX-License-Identifier: Apache-2.0

#include "model.hpp"

#include <fcntl.h>
#include <pthread.h>
#include <sys/prctl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <list>
#include <map>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

#include "ttiom/protocol/event.hpp"
#include "ttiom/protocol/line_splitter.hpp"
#include "ttiom/protocol/request.hpp"

namespace ttiom::fake {

namespace p = ttiom::protocol;

namespace {

constexpr std::string_view reply_text = "The quick brown fox jumps over the lazy dog. ";
constexpr std::int32_t byte_offset = 3;
constexpr auto exit_deadline = std::chrono::seconds(5);

double ms_between(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

bool write_all(int fd, std::string_view text) {
    while (!text.empty()) {
        const ssize_t n = ::write(fd, text.data(), text.size());
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        text.remove_prefix(static_cast<std::size_t>(n));
    }
    return true;
}

bool on_stdout(const p::Event& e) {
    return std::holds_alternative<p::TokenEvent>(e) || std::holds_alternative<p::ScoreEvent>(e) ||
           std::holds_alternative<p::ProgressEvent>(e) || std::holds_alternative<p::FinalEvent>(e);
}

bool write_line(int fd, std::string text) {
    if (text.empty() || text.back() != '\n') {
        text += '\n';
    }
    return write_all(fd, text);
}

std::string dump(const json& j) { return j.dump(-1, ' ', false, json::error_handler_t::replace); }

// Both streams under one lock, one whole line per write(2). Muted (hang all): nothing is written. A failed stdout
// write marks stdout broken and drops later stdout lines.
class Output {
public:
    explicit Output(Clock::time_point start) : start_(start) {}
    double t() const { return std::chrono::duration<double>(Clock::now() - start_).count(); }
    void line(bool to_stdout, std::string text) {
        if (text.empty() || text.back() != '\n') {
            text += '\n';
        }
        const std::lock_guard lock(mutex_);
        if (muted_ || (to_stdout && broken_)) {
            return;
        }
        if (!write_all(to_stdout ? 1 : 2, text) && to_stdout) {
            broken_ = true;
        }
    }
    void event(const p::Event& e) { line(on_stdout(e), p::serialize(e)); }
    bool broken() const { return broken_; }
    void mute() {
        const std::lock_guard lock(mutex_);
        muted_ = true;
    }

private:
    Clock::time_point start_;
    std::mutex mutex_;
    bool muted_ = false;
    std::atomic<bool> broken_ = false;
};

json zero_breakdown() {
    json phase = json::object();
    for (const char* k :
         {"total_ms",
          "device_a_ms",
          "device_b_ms",
          "device_h_ms",
          "dispatch_ms",
          "cold_ms",
          "promotion_ms",
          "engram_ms",
          "sync_ms",
          "routing_ms",
          "sampling_ms",
          "other_ms"}) {
        phase[k] = 0.0;
    }
    for (const char* k : {"steps", "writes", "readbacks", "replays"}) {
        phase[k] = 0;
    }
    return {{"prefill", phase}, {"decode", phase}, {"score", phase}};
}

json zero_stats() {
    return {{"routed_picks", 0}, {"hot_picks", 0}, {"promotions", 0}, {"promotion_failures", 0}, {"evictions", 0}};
}

p::Timings timings() {
    p::Timings t;
    t.breakdown = zero_breakdown();
    return t;
}

struct Counted {
    std::int64_t tokens = 0;
    std::optional<std::string> problem{};  // bad_request
};

// ByteCodec's counts: one per byte, its three special texts one each in text; one per special item in parts.
Counted count_prompt(const p::Prompt& prompt, std::int64_t vocab) {
    Counted c;
    if (const auto* t = std::get_if<p::Text>(&prompt)) {
        const std::string_view s = t->text;
        for (std::size_t i = 0; i < s.size();) {
            std::size_t len = 1;
            for (std::size_t k = 0; k < byte_codec_specials; ++k) {
                if (s.substr(i).starts_with(specials()[k])) {
                    len = specials()[k].size();
                    break;
                }
            }
            i += len;
            ++c.tokens;
        }
    } else if (const auto* ids = std::get_if<p::Tokens>(&prompt)) {
        c.tokens = static_cast<std::int64_t>(ids->ids.size());
        for (std::size_t i = 0; i < ids->ids.size(); ++i) {
            if (ids->ids[i] >= vocab) {
                c.problem = "tokens[" + std::to_string(i) + "]: " + std::to_string(ids->ids[i]) +
                            " is not below vocab " + std::to_string(vocab);
                return c;
            }
        }
    } else {
        const auto& parts = std::get<p::Parts>(prompt).parts;
        for (std::size_t i = 0; i < parts.size(); ++i) {
            if (const auto* s = std::get_if<std::string>(&parts[i])) {
                c.tokens += static_cast<std::int64_t>(s->size());
            } else {
                const auto& name = std::get<p::Special>(parts[i]).name;
                if (std::find(specials().begin(), specials().end(), name) == specials().end()) {
                    c.problem = "parts[" + std::to_string(i) + "].special: not a special token: " + name;
                    return c;
                }
                ++c.tokens;
            }
        }
    }
    if (!c.problem && c.tokens == 0) {
        c.problem = "prompt: no tokens";
    }
    return c;
}

std::optional<std::string> prompt_text(const p::Prompt& prompt) {
    if (const auto* t = std::get_if<p::Text>(&prompt)) {
        return t->text;
    }
    if (const auto* parts = std::get_if<p::Parts>(&prompt)) {
        return p::joined(*parts);
    }
    return std::nullopt;
}

// Held text (ENGINE-JSONL § Stop strings and held text), over plain-token text only.
class StopHolder {
public:
    explicit StopHolder(std::vector<std::string> stops) : stops_(std::move(stops)) {}
    // The text of a plain token's line; `matched` is set when a stop string completes. `last` releases the held text.
    std::string plain(const std::string& text, bool last, std::optional<std::string>& matched) {
        std::string buf = std::move(held_) + text;
        held_.clear();
        std::optional<std::size_t> best_end, best_pos;
        for (const auto& s : stops_) {
            const auto pos = buf.find(s);
            if (pos != std::string::npos && (!best_end || pos + s.size() < *best_end)) {
                best_end = pos + s.size();
                best_pos = pos;
                matched = s;
            }
        }
        if (best_pos) {
            return buf.substr(0, *best_pos);
        }
        if (last) {
            return buf;
        }
        std::size_t keep = 0;
        for (const auto& s : stops_) {
            for (std::size_t k = std::min(buf.size(), s.size() - 1); k > keep; --k) {
                if (std::string_view(buf).substr(buf.size() - k) == std::string_view(s).substr(0, k)) {
                    keep = k;
                    break;
                }
            }
        }
        held_ = buf.substr(buf.size() - keep);
        buf.resize(buf.size() - keep);
        return buf;
    }
    std::string special(const std::string& text) {
        std::string s = std::move(held_) + text;
        held_.clear();
        return s;
    }

private:
    std::vector<std::string> stops_;
    std::string held_;
};

// Whether a line of the grammar matches ^[ \t]*root[ \t]*::=: what the fake takes for a
// grammar ttiom would compile, so that its default refusal agrees with ttiom's before and after ENGINE-MASK.
bool has_root_line(std::string_view grammar) {
    std::size_t start = 0;
    for (;;) {
        const std::size_t end = std::min(grammar.find('\n', start), grammar.size());
        std::string_view line = grammar.substr(start, end - start);
        const auto skip = [&] {
            while (!line.empty() && (line.front() == ' ' || line.front() == '\t')) {
                line.remove_prefix(1);
            }
        };
        skip();
        if (line.starts_with("root")) {
            line.remove_prefix(4);
            skip();
            if (line.starts_with("::=")) {
                return true;
            }
        }
        if (end == grammar.size()) {
            return false;
        }
        start = end + 1;
    }
}

struct Queued {
    std::string id{};
    p::Generate g{};
    const Rule* rule = nullptr;
    Clock::time_point arrived{};
    std::uint64_t seed = 0;
};

struct Running {
    Queued q{};
    std::int64_t session = 0;  // the lowest slot free at admission
    std::int64_t prompt_tokens = 0;
    Clock::time_point admitted{}, prefill_start{}, prefill_end{}, last_token{}, due{};
    std::int64_t chunks = 0, chunk_done = 0;
    double chunk_ms = 0;
    std::int64_t written = 0, max_tokens = 0;
    enum class Phase : std::uint8_t { prefill, decode, final } phase = Phase::prefill;
    bool scheduled = false;  // the next op's step has begun; it runs at `due`
    std::deque<const Action*> actions{};
    bool cancel = false;
    StopHolder holder{{}};
    std::optional<std::string> stop_text{};
    p::FinishReason end = p::FinishReason::stop;
};

class Model {
public:
    explicit Model(Options o) :
        opt_(std::move(o)),
        out_(opt_.start),
        step_timeout_ms_(opt_.config.get_int("step_timeout_ms", 1)),
        chunk_tokens_(opt_.config.get_int("prefill.chunk_tokens", 1)),
        max_line_bytes_(opt_.config.get_int("input.max_line_bytes", 1)),
        step_ms_(opt_.config.get_int("fake.step_ms", 0)),
        eos_after_(opt_.config.get_int("fake.eos_after", -1)),
        hang_at_(opt_.config.get_int("fake.hang_at_step", -1)),
        throw_at_(opt_.config.get_int("fake.throw_at_step", -1)),
        warn_at_(opt_.config.get_int("fake.warn_at_step", -1)),
        rng_(std::random_device{}()) {
        const Startup& s = opt_.script.startup;
        protocol_ = s.protocol.value_or(p::version);
        ready_.protocol = protocol_;
        ready_.vocab = 259;
        ready_.sessions = opt_.config.get_int("sessions", 1);
        ready_.context_length = opt_.config.get_int("context_length", 1);
        const json& r = s.ready;
        ready_.sessions = r.value("sessions", ready_.sessions);
        ready_.context_length = r.value("context_length", ready_.context_length);
        ready_.vocab = r.value("vocab", ready_.vocab);
        ready_.cache_slots = r.value("cache_slots", ready_.cache_slots);
        ready_.protocol = r.value("protocol", ready_.protocol);
        ready_.kv_mib = r.value("kv_mib", ready_.kv_mib);
        if (r.contains("prompt_cache")) {
            ready_.prompt_cache = r["prompt_cache"];
        }
        uses_.resize(opt_.script.rules.size());
    }

    [[noreturn]] void serve() {
        const Startup& s = opt_.script.startup;
        for (const RawLine& l : s.before_config) {
            out_.line(l.to_stdout, l.text);
        }
        if (s.exit && !s.exit->after_config) {
            fatal_exit(s.exit->code, s.exit->message);
        }
        write_config();
        start_signal_thread();
        std::thread([this] { read_input(); }).detach();

        std::unique_lock lock(mutex_);
        if (s.never_ready) {
            cv_.wait(lock, [this] { return stop_pending_; });
            request_stop_locked();
            std::_Exit(0);
        }
        cv_.wait_until(lock, opt_.start + std::chrono::milliseconds(s.ready_ms), [] { return false; });
        if (s.exit) {
            if (s.exit->code == 3) {
                fail_locked(3, p::ErrorCode::startup_failed, s.exit->message, true, true);
            }
            fatal_exit(s.exit->code, s.exit->message);
        }
        p::ReadyEvent ready = ready_;
        ready.t = out_.t();
        ready.startup_ms = s.ready.value("startup_ms", ms_between(opt_.start, Clock::now()));
        out_.event(ready);
        serving_ = true;
        if (stop_pending_) {
            request_stop_locked();
        }
        out_.event(p::CacheLoadedEvent{.t = out_.t(), .ms = 0, .experts = 0, .failed = 0});
        loop(lock);
        std::_Exit(0);
    }

private:
    // ---- startup ----

    void write_config() {
        p::ConfigEvent c;
        c.t = out_.t();
        c.protocol = protocol_;
        c.version = TTIOM_PROJECT_VERSION;
        c.build = {{"ttiom_commit", "unknown"}, {"ttiom_dirty", false}, {"tt_metal_commit", "unknown"}};
        c.config = opt_.config.values;
        c.source = opt_.config.sources;
        out_.event(c);
    }

    [[noreturn]] void fatal_exit(int code, const std::string& message) {
        // NOLINTNEXTLINE(bugprone-unchecked-optional-access): the script's exit codes are 2-5 (script.cpp checks them)
        out_.event(p::FatalEvent{.t = out_.t(), .code = *p::fatal_code(code), .message = message});
        std::_Exit(code);
    }

    void start_signal_thread() {
        std::thread([this] {
            sigset_t set;
            sigemptyset(&set);
            sigaddset(&set, SIGTERM);
            sigaddset(&set, SIGINT);
            for (;;) {
                int sig = 0;
                if (sigwait(&set, &sig) == 0 && !opt_.script.startup.ignore_sigterm) {
                    const std::lock_guard lock(mutex_);
                    if (serving_) {
                        request_stop_locked();
                    } else {
                        stop_pending_ = true;
                        cv_.notify_all();
                    }
                }
            }
        }).detach();
    }

    // ---- output helpers ----

    void error_event(p::ErrorCode code, const std::string& message, const std::optional<std::string>& id) {
        out_.event(p::ErrorEvent{.t = out_.t(), .code = code, .message = message, .id = id});
    }

    void warning(const std::string& code, const std::string& message) {
        out_.event(p::WarningEvent{.t = out_.t(), .code = code, .message = message});
    }

    static p::FinalEvent final_event(const std::string& id, p::FinishReason reason, std::uint64_t seed) {
        p::FinalEvent f;
        f.id = id;
        f.finish_reason = reason;
        f.seed = seed;
        f.timings = timings();
        f.stats = zero_stats();
        return f;
    }

    p::FinalEvent unstarted(const Queued& q, p::FinishReason reason) const {
        p::FinalEvent f = final_event(q.id, reason, q.seed);
        f.timings.queue_ms = ms_between(q.arrived, Clock::now());
        return f;
    }

    p::FinalEvent running_final(const Running& r, p::FinishReason reason) const {
        p::FinalEvent f = final_event(r.q.id, reason, r.q.seed);
        f.prompt_tokens = r.prompt_tokens;
        if (r.q.rule != nullptr) {
            f.cached_tokens = r.q.rule->cached_tokens;
        }
        f.completion_tokens = r.written;
        const auto now = Clock::now();
        f.timings.queue_ms = ms_between(r.q.arrived, r.admitted);
        const auto prefill_end = r.phase == Running::Phase::prefill ? now : r.prefill_end;
        f.timings.prefill_ms = ms_between(r.prefill_start, prefill_end);
        if (r.phase != Running::Phase::prefill) {
            f.timings.decode_ms = ms_between(r.prefill_end, now);
        }
        if (f.timings.prefill_ms > 0 && r.phase != Running::Phase::prefill) {
            f.timings.prefill_tok_s = 1000.0 * static_cast<double>(r.prompt_tokens) / f.timings.prefill_ms;
        }
        if (f.timings.decode_ms > 0) {
            f.timings.decode_tok_s = 1000.0 * static_cast<double>(r.written) / f.timings.decode_ms;
        }
        return f;
    }

    void diag(const p::FinalEvent& f) {
        out_.event(p::DiagEvent{
            .t = out_.t(),
            .id = f.id,
            .body = {
                {"prompt_tokens", f.prompt_tokens},
                {"completion_tokens", f.completion_tokens},
                {"prefill_tok_s", f.timings.prefill_tok_s},
                {"decode_tok_s", f.timings.decode_tok_s},
                {"hot_share", 0.0}}});
    }

    // The computed final with a rule's `final` merged in. A merge that does not parse back, or that serialize
    // refuses (an error code or finish_reason the protocol does not know), is written as the merged JSON.
    void write_final(const p::FinalEvent& f, const Rule* rule) {
        if (rule == nullptr || rule->final.empty()) {
            out_.event(f);
            return;
        }
        json j = json::parse(p::serialize(f));
        j.merge_patch(rule->final);
        if (const auto result = rule->final.find("result"); result != rule->final.end() && !result->is_null()) {
            j["result"] = *result;  // as given: a merge patch would drop its nulls
        }
        auto parsed = p::parse_event(dump(j), p::Mode::tolerant);
        if (const auto* e = std::get_if<p::Event>(&parsed)) {
            try {
                out_.line(on_stdout(*e), p::serialize(*e));
                return;
            } catch (const std::invalid_argument&) {  // NOLINT(bugprone-empty-catch): an unknown enum falls through
                // to the merged JSON below
            }
        }
        out_.line(true, dump(j));
    }

    // ---- stop and failure ----

    void request_stop_locked() {
        if (stop_) {
            return;
        }
        stop_ = true;
        for (const Queued& q : queue_) {
            out_.event(unstarted(q, p::FinishReason::cancel));
            live_.erase(q.id);
        }
        queue_.clear();
        for (Running& r : running_) {
            r.cancel = true;
        }
        cv_.notify_all();
    }

    // As the engine's fail(): the exit thread first, then the finals (running, then queued), then the fatal.
    [[noreturn]] void fail_locked(int code, p::ErrorCode error, const std::string& message, bool finals, bool fatal) {
        if (code == 0) {
            std::_Exit(0);
        }
        std::thread([code] {
            std::this_thread::sleep_for(exit_deadline);
            std::_Exit(code);
        }).detach();
        stop_ = true;
        if (finals) {
            const p::FinalError e{.code = error, .message = message};
            for (const Running& r : running_) {
                p::FinalEvent f = running_final(r, p::FinishReason::error);
                f.error = e;
                out_.event(f);
            }
            for (const Queued& q : queue_) {
                p::FinalEvent f = unstarted(q, p::FinishReason::error);
                f.error = e;
                out_.event(f);
            }
        }
        if (fatal) {
            out_.event(p::FatalEvent{.t = out_.t(), .code = error, .message = message});
        }
        std::_Exit(code);
    }

    // ---- the reader ----

    void read_input() {
        p::LineSplitter splitter(static_cast<std::size_t>(max_line_bytes_));
        std::vector<p::Line> lines;
        std::vector<char> buf(65536);
        for (;;) {
            const ssize_t n = ::read(0, buf.data(), buf.size());
            if (n < 0 && errno == EINTR) {
                continue;
            }
            lines.clear();
            if (n <= 0) {
                if (auto last = splitter.finish()) {
                    lines.push_back(std::move(*last));
                }
            } else {
                splitter.push(std::string_view(buf.data(), static_cast<std::size_t>(n)), lines);
            }
            // One lock for all the lines of a read: at step_ms 0 the step loop holds the lock across its steps, so
            // a line handed over under a lock of its own may come only after the steps (and a throw) have run.
            const std::lock_guard lock(mutex_);
            for (const p::Line& line : lines) {
                if (opt_.transcript != nullptr) {
                    opt_.transcript->write({{"line", line.text}});
                }
                if (!stop_) {
                    handle_locked(line);
                }
            }
            if (n <= 0) {
                break;
            }
        }
        if (opt_.script.startup.ignore_eof) {
            return;
        }
        const std::lock_guard lock(mutex_);
        input_done_ = true;
        cv_.notify_all();
    }

    bool live(const std::string& id) const { return live_.contains(id); }

    // The first rule of `type` that matches; `prompt` null for a command without one.
    const Rule* match(const std::string& type, const p::Prompt* prompt, bool grammar = false) {
        const std::int64_t index = indexes_[type]++;
        const auto text = prompt != nullptr ? prompt_text(*prompt) : std::nullopt;
        for (std::size_t i = 0; i < opt_.script.rules.size(); ++i) {
            const Rule& r = opt_.script.rules[i];
            if (r.type != type || (r.index && *r.index != index) || (r.times && uses_[i] >= *r.times)) {
                continue;
            }
            if ((r.grammar && *r.grammar != grammar) || (r.refuse_grammar && !grammar)) {
                continue;
            }
            if (r.contains && (!text || text->find(*r.contains) == std::string::npos)) {
                continue;
            }
            ++uses_[i];
            return &r;
        }
        return nullptr;
    }

    void handle_locked(const p::Line& line) {
        if (line.truncated) {
            error_event(
                p::ErrorCode::line_too_long,
                "line over input.max_line_bytes (" + std::to_string(max_line_bytes_) + " bytes): skipped",
                std::nullopt);
            return;
        }
        const p::Limits limits{
            .context_length = ready_.context_length, .max_line_bytes = static_cast<std::size_t>(max_line_bytes_)};
        p::Parsed parsed = p::parse(line.text, limits);
        if (std::holds_alternative<p::Blank>(parsed)) {
            return;
        }
        if (auto* r = std::get_if<p::Rejection>(&parsed)) {
            if (r->final && r->id && live(*r->id)) {
                live_error(*r->id);
            } else if (r->code == p::ErrorCode::context_length_exceeded && r->id) {
                p::FinalEvent f = final_event(*r->id, p::FinishReason::error, r->seed.value_or(0));
                f.prompt_tokens = r->prompt_tokens.value_or(0);
                f.error = p::FinalError{.code = r->code, .message = r->message};
                out_.event(f);
            } else {
                error_event(r->code, r->message, r->id);
                if (r->final && r->id) {
                    p::FinalEvent f = final_event(*r->id, p::FinishReason::error, r->seed.value_or(0));
                    f.error = p::FinalError{.code = r->code, .message = r->message};
                    out_.event(f);
                }
            }
            return;
        }
        auto& request = std::get<p::Request>(parsed);
        if (auto* c = std::get_if<p::Cancel>(&request)) {
            cancel_locked(c->id);
            return;
        }
        const std::string id = std::visit([](const auto& x) { return x.id; }, request);
        if (live(id)) {
            live_error(id);
            return;
        }
        if (std::holds_alternative<p::Score>(request)) {
            bad_request_final(id, "type: score is not modelled by ttiom-fake-engine", 0, 0);
        } else if (auto* count = std::get_if<p::Count>(&request)) {
            answer_count(*count);
        } else if (!std::holds_alternative<p::Generate>(request)) {
            answer_command(request, id);
        } else {
            auto& g = std::get<p::Generate>(request);
            Queued q;
            q.id = g.id;
            q.rule = match("generate", &g.prompt, g.grammar.has_value());
            q.arrived = Clock::now();
            q.seed = g.seed ? *g.seed : rng_();
            q.g = std::move(g);
            if (q.g.grammar && serving_ && !start_checks(q)) {  // ended at arrival, never live (§ Grammars)
                return;
            }
            live_.insert(q.id);
            queue_.push_back(std::move(q));
            cv_.notify_all();
        }
    }

    void live_error(const std::string& id) {
        error_event(p::ErrorCode::bad_request, "id: a queued or running request has it", id);
    }

    void bad_request_final(const std::string& id, const std::string& message, std::uint64_t seed, std::int64_t n) {
        error_event(p::ErrorCode::bad_request, message, id);
        p::FinalEvent f = final_event(id, p::FinishReason::error, seed);
        f.prompt_tokens = n;
        f.error = p::FinalError{.code = p::ErrorCode::bad_request, .message = message};
        out_.event(f);
    }

    void cancel_locked(const std::string& id) {
        const auto q = std::find_if(queue_.begin(), queue_.end(), [&](const Queued& x) { return x.id == id; });
        if (q != queue_.end()) {
            out_.event(unstarted(*q, p::FinishReason::cancel));
            live_.erase(id);
            queue_.erase(q);
            return;
        }
        const auto r = std::find_if(running_.begin(), running_.end(), [&](const Running& x) { return x.q.id == id; });
        if (r != running_.end()) {
            r->cancel = true;
            cv_.notify_all();
            return;
        }
        warning("unknown_cancel", "cancel of " + id + ": no queued or running request has it");
    }

    void answer_count(const p::Count& c) {
        const Rule* rule = match("count", &c.prompt);
        if (!serving_) {
            bad_request_final(c.id, "count: before ready", 0, 0);
            return;
        }
        const auto t0 = Clock::now();
        const Counted counted = count_prompt(c.prompt, ready_.vocab);
        const std::int64_t n = rule != nullptr && rule->prompt_tokens ? *rule->prompt_tokens : counted.tokens;
        p::FinalEvent f = final_event(c.id, p::FinishReason::done, 0);
        f.prompt_tokens = n;
        f.timings.tokenize_ms = ms_between(t0, Clock::now());
        if (counted.problem && !(rule != nullptr && rule->prompt_tokens)) {
            bad_request_final(c.id, *counted.problem, 0, 0);
            return;
        }
        if (n >= ready_.context_length) {
            f.finish_reason = p::FinishReason::error;
            f.error = length_error(n);
        } else if (rule != nullptr && rule->error) {
            f.finish_reason = p::FinishReason::error;
            f.error = p::FinalError{.code = rule->error->code, .message = rule->error->message};
        }
        answer(f, rule);
    }

    // A command (cache.*) as ttiom answers it with the Prompt Cache off (script.hpp).
    void answer_command(const p::Request& request, const std::string& id) {
        const std::string type = json::parse(p::serialize(request)).at("type").get<std::string>();
        const auto* render = std::get_if<p::CheckRender>(&request);
        const Rule* rule = match(type, render != nullptr ? &render->prompt : nullptr);
        if (!serving_) {
            bad_request_final(id, type + ": the engine is not ready", 0, 0);
            return;
        }
        p::FinalEvent f = final_event(id, p::FinishReason::done, 0);
        if (rule != nullptr && rule->error) {
            f.finish_reason = p::FinishReason::error;
            f.error = p::FinalError{.code = rule->error->code, .message = rule->error->message};
        } else if (std::holds_alternative<p::CacheStats>(request)) {
            f.result = off_stats();
        } else {
            const auto* put = std::get_if<p::CachePut>(&request);
            f.finish_reason = p::FinishReason::error;
            f.error = p::FinalError{
                .code = p::ErrorCode::unknown_entry,
                .message = put != nullptr && put->from ? "from: no Cache Entry" : "entry: no Cache Entry"};
        }
        answer(f, rule);
    }

    static json off_stats() {
        const json tier{{"capacity_bytes", 0}, {"used_bytes", 0}, {"blocks", 0}, {"points", 0}};
        json ssd = tier;
        ssd["dirs"] = json::array();
        json counters = json::object();
        for (const char* c :
             {"lookups", "hits", "matched_tokens", "cached_tokens", "stored_tokens", "evictions", "evicted_bytes"}) {
            counters[c] = 0;
        }
        return {
            {"enabled", false},
            {"ns", nullptr},
            {"tiers", {{"device", {{"sessions", 0}}}, {"host", tier}, {"ssd", ssd}}},
            {"counters", counters},
            {"entries", json::array()}};
    }

    // A reader's answer (count, command): now, or after the rule's delay_ms.
    void answer(const p::FinalEvent& f, const Rule* rule) {
        if (rule == nullptr || rule->delay_ms == 0) {
            write_final(f, rule);
            return;
        }
        ++delayed_counts_;  // EOF waits for these answers
        std::thread([this, f, rule] {
            std::this_thread::sleep_for(std::chrono::milliseconds(rule->delay_ms));
            const std::lock_guard lock(mutex_);
            write_final(f, rule);
            --delayed_counts_;
            cv_.notify_all();
        }).detach();
    }

    p::FinalError length_error(std::int64_t n) const {
        return {
            .code = p::ErrorCode::context_length_exceeded,
            .message = "prompt: " + std::to_string(n) + " tokens reach the context of " +
                       std::to_string(ready_.context_length)};
    }

    // ---- the step loop ----

    void loop(std::unique_lock<std::mutex>& lock) {
        for (;;) {
            if (out_.broken()) {
                request_stop_locked();
            }
            if (watchdog_ && Clock::now() >= *watchdog_) {
                fail_locked(
                    5,
                    p::ErrorCode::step_timeout,
                    "step made no progress for " + std::to_string(step_timeout_ms_) + " ms",
                    true,
                    true);
            }
            if (!frozen_) {
                admit();
                if (queue_.empty() && running_.empty() && ((input_done_ && delayed_counts_ == 0) || stop_)) {
                    return;
                }
                Running* next = nullptr;
                for (Running& r : running_) {
                    if (next == nullptr || r.due < next->due) {
                        next = &r;
                    }
                }
                if (next != nullptr && Clock::now() >= next->due) {
                    advance(*next);
                    continue;
                }
                auto until = Clock::now() + std::chrono::milliseconds(50);
                if (next != nullptr) {
                    until = std::min(until, next->due);
                }
                if (watchdog_) {
                    until = std::min(until, *watchdog_);
                }
                cv_.wait_until(lock, until);
            } else {
                cv_.wait_until(lock, watchdog_.value_or(Clock::now() + std::chrono::milliseconds(50)));
            }
        }
    }

    void admit() {
        while (!stop_ && !queue_.empty() && static_cast<std::int64_t>(running_.size()) < ready_.sessions) {
            Queued q = std::move(queue_.front());
            queue_.pop_front();
            const Rule* rule = q.rule;
            std::int64_t n = 0;
            if (!start_checks(q, &n)) {
                continue;
            }
            if (rule != nullptr && rule->error) {
                live_.erase(q.id);
                p::FinalEvent f = unstarted(q, p::FinishReason::error);
                f.prompt_tokens = n;
                f.error = p::FinalError{.code = rule->error->code, .message = rule->error->message};
                write_final(f, rule);
                continue;
            }
            std::int64_t session = 0;
            while (
                std::any_of(running_.begin(), running_.end(), [&](const Running& x) { return x.session == session; })) {
                ++session;
            }
            Running& r = running_.emplace_back();
            r.session = session;
            r.q = std::move(q);
            r.prompt_tokens = n;
            r.admitted = r.prefill_start = r.last_token = r.due = Clock::now();
            r.max_tokens = r.q.g.max_tokens.value_or(ready_.context_length - n);
            r.holder = StopHolder(r.q.g.stop);
            r.chunks = rule != nullptr && rule->progress ? *rule->progress : (n + chunk_tokens_ - 1) / chunk_tokens_;
            const std::int64_t prefill_ms =
                rule != nullptr && rule->prefill_ms ? *rule->prefill_ms : r.chunks * step_ms_;
            r.chunk_ms = static_cast<double>(prefill_ms) / static_cast<double>(r.chunks);
            if (rule != nullptr && rule->cache) {
                // The cache as the script gives it, not through serialize.
                json j = json::parse(p::serialize(p::Event{p::ProgressEvent{
                    .id = r.q.id, .prompt_tokens = n, .prefilled = rule->cached_tokens, .session = r.session}}));
                j["cache"] = *rule->cache;
                out_.line(true, dump(j));
            } else {
                out_.event(p::ProgressEvent{.id = r.q.id, .prompt_tokens = n, .prefilled = 0, .session = r.session});
            }
            if (rule != nullptr && rule->cache_break) {
                write_cache_break(r, *rule->cache_break);
            }
            queue_actions(r, Action::At::admission, 0);
            // At admission is right after the admission progress, so before the next admission: a hang there stops
            // the requests read with this one. A sleep leaves the rest to advance().
            while (!r.actions.empty() && !frozen_ && Clock::now() >= r.due) {
                const Action* a = r.actions.front();
                r.actions.pop_front();
                run_action(r, *a);
            }
            boundary(r);
            if (frozen_) {
                return;
            }
        }
    }

    // Admission's prompt checks, then a grammar's refusal (doc § Grammars: line, prompt, compile): at arrival for a
    // grammar read while serving, else at admission. Writes the final and returns false when the request ends there;
    // `n` gets the prompt's tokens.
    bool start_checks(const Queued& q, std::int64_t* n = nullptr) {
        const Rule* rule = q.rule;
        const auto t0 = Clock::now();
        const Counted counted = count_prompt(q.g.prompt, ready_.vocab);
        const double tokenize_ms = ms_between(t0, Clock::now());
        const bool scripted_n = rule != nullptr && rule->prompt_tokens.has_value();
        const std::int64_t tokens = scripted_n ? *rule->prompt_tokens : counted.tokens;
        if (n != nullptr) {
            *n = tokens;
        }
        if (counted.problem && !scripted_n) {
            live_.erase(q.id);
            bad_request_final(q.id, *counted.problem, q.seed, 0);
            return false;
        }
        if (tokens >= ready_.context_length) {
            live_.erase(q.id);
            p::FinalEvent f = unstarted(q, p::FinishReason::error);
            f.prompt_tokens = tokens;
            f.error = length_error(tokens);
            out_.event(f);
            return false;
        }
        if (!q.g.grammar) {
            return true;
        }
        std::optional<std::string> refusal;
        if (rule != nullptr && rule->refuse_grammar) {
            refusal = *rule->refuse_grammar;
        } else if (!has_root_line(*q.g.grammar)) {
            refusal = "grammar: no root rule";
        }
        if (!refusal) {
            return true;
        }
        live_.erase(q.id);
        p::FinalEvent f = final_event(q.id, p::FinishReason::error, q.seed);  // every timing but tokenize_ms 0
        f.prompt_tokens = tokens;
        f.timings.tokenize_ms = tokenize_ms;
        f.error = p::FinalError{.code = p::ErrorCode::unsupported_grammar, .message = std::move(*refusal)};
        write_final(f, rule);
        return false;
    }

    void write_cache_break(const Running& r, json b) {
        b["type"] = "cache_break";
        b["t"] = out_.t();
        b["id"] = r.q.id;
        out_.line(false, dump(b));
    }

    void queue_actions(Running& r, Action::At at, std::int64_t after) {
        if (r.q.rule == nullptr) {
            return;
        }
        for (const Action& a : r.q.rule->actions) {
            if (a.at == at && (at != Action::At::tokens || a.after == after)) {
                r.actions.push_back(&a);
            }
        }
    }

    // FakeBackend's begin_step: the hooks fire when step n starts.
    void begin_step() {
        const std::int64_t n = steps_++;
        if (n == hang_at_) {
            hang(false, true);
        }
        if (n == throw_at_) {
            fail_locked(4, p::ErrorCode::backend_error, "fake.throw_at_step " + std::to_string(n), true, true);
        }
        if (n == warn_at_) {
            warning("promotion_failed", "fake.warn_at_step " + std::to_string(n));
        }
    }

    void hang(bool all, bool watchdog) {
        frozen_ = true;
        if (all) {
            out_.mute();
        }
        if (watchdog && !watchdog_) {
            watchdog_ = Clock::now() + std::chrono::milliseconds(step_timeout_ms_);
        }
    }

    bool scripted_tokens(const Running& r) const { return r.q.rule != nullptr && r.q.rule->tokens.has_value(); }
    // The rule's tokens, where scripted_tokens(r).
    static const std::vector<ScriptToken>& tokens_of(const Running& r) {
        return *r.q.rule->tokens;  // NOLINT(bugprone-unchecked-optional-access): the callers check scripted_tokens(r)
    }

    bool has_token(const Running& r) const {
        return !scripted_tokens(r) || r.written < static_cast<std::int64_t>(tokens_of(r).size());
    }

    std::chrono::nanoseconds token_delay(const Running& r) const {
        double ms = r.written == 0 ? 0.0 : static_cast<double>(step_ms_);
        if (r.q.rule != nullptr && r.q.rule->token_ms) {
            ms = static_cast<double>(*r.q.rule->token_ms);
        }
        if (scripted_tokens(r)) {
            const auto& t = tokens_of(r)[static_cast<std::size_t>(r.written)];
            if (t.ms) {
                ms = static_cast<double>(*t.ms);
            }
        }
        return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::duration<double, std::milli>(ms));
    }

    // Starts the next op of r: its step (hooks) and its due time.
    void schedule(Running& r) {
        r.scheduled = true;
        const auto now = Clock::now();
        switch (r.phase) {
            case Running::Phase::prefill:
                begin_step();
                r.due = now + std::chrono::duration_cast<std::chrono::nanoseconds>(
                                  std::chrono::duration<double, std::milli>(r.chunk_ms));
                break;
            case Running::Phase::decode:
                if (!has_token(r)) {
                    r.phase = Running::Phase::final;
                    r.due = now;
                    break;
                }
                if (r.written >= 1) {
                    begin_step();
                }
                r.due = now + token_delay(r);
                break;
            case Running::Phase::final: r.due = now; break;
        }
    }

    void advance(Running& r) {
        if (!r.actions.empty()) {
            const Action* a = r.actions.front();
            r.actions.pop_front();
            run_action(r, *a);
            return;
        }
        if (!r.scheduled) {
            schedule(r);
            return;
        }
        r.scheduled = false;
        switch (r.phase) {
            case Running::Phase::prefill: {
                ++r.chunk_done;
                const bool even = r.q.rule != nullptr && r.q.rule->progress;
                const std::int64_t prefilled = r.chunk_done == r.chunks ? r.prompt_tokens
                                               : even                   ? r.prompt_tokens * r.chunk_done / r.chunks
                                                      : std::min(r.prompt_tokens, r.chunk_done * chunk_tokens_);
                out_.event(p::ProgressEvent{
                    .id = r.q.id, .prompt_tokens = r.prompt_tokens, .prefilled = prefilled, .session = r.session});
                if (r.chunk_done == r.chunks) {
                    r.prefill_end = Clock::now();
                    r.phase = Running::Phase::decode;
                    queue_actions(r, Action::At::tokens, 0);
                }
                break;
            }
            case Running::Phase::decode:
                write_token(r);
                queue_actions(r, Action::At::tokens, r.written);
                break;
            case Running::Phase::final: finish(r); return;
        }
        boundary(r);
    }

    void write_token(Running& r) {
        p::TokenEvent t;
        t.id = r.q.id;
        std::string text;
        bool special = false;
        if (scripted_tokens(r)) {
            const ScriptToken& s = tokens_of(r)[static_cast<std::size_t>(r.written)];
            t.token = *s.token;  // NOLINT(bugprone-unchecked-optional-access): the script sets every token's id
            text = s.text;
            special = s.special;
        } else if (r.written == eos_after_ && !r.q.g.ignore_eos.value_or(false)) {
            t.token = 1;
            text = eos_text;
            special = true;
        } else {
            const auto byte =
                static_cast<unsigned char>(reply_text[static_cast<std::size_t>(r.written) % reply_text.size()]);
            t.token = byte_offset + byte;
            text = std::string(1, static_cast<char>(byte));
        }
        const std::int64_t n = r.written + 1;
        const bool eos = special && text == eos_text && !r.q.g.ignore_eos.value_or(false);
        const bool list_end = scripted_tokens(r) && n == static_cast<std::int64_t>(tokens_of(r).size());
        const bool length = n >= r.max_tokens || r.prompt_tokens + n >= ready_.context_length;
        const bool last = eos || list_end || length;
        if (special) {
            t.text = r.holder.special(text);
        } else {
            t.text = r.holder.plain(text, last, r.stop_text);
        }
        t.special = special;
        const auto now = Clock::now();
        t.ms = ms_between(r.last_token, now);
        r.last_token = now;
        r.written = n;
        out_.event(t);
        if (r.stop_text || eos || list_end) {
            r.end = p::FinishReason::stop;
            r.phase = Running::Phase::final;
        } else if (length) {
            r.end = p::FinishReason::length;
            r.phase = Running::Phase::final;
        }
    }

    // The final, or the actions "at": "final" in its place.
    void finish(Running& r) {
        if (r.q.rule != nullptr) {
            const auto& actions = r.q.rule->actions;
            if (std::any_of(
                    actions.begin(), actions.end(), [](const Action& a) { return a.at == Action::At::final; })) {
                r.phase = Running::Phase::final;
                r.q.rule = nullptr;  // the request now ends with no final
                for (const Action& a : actions) {
                    if (a.at == Action::At::final) {
                        r.actions.push_back(&a);
                    }
                }
                r.end = p::FinishReason::unknown;
                return;
            }
        }
        if (r.end == p::FinishReason::unknown) {
            remove(r);
            return;
        }
        p::FinalEvent f = running_final(r, r.end);
        f.stop_text = r.stop_text;
        write_final(f, r.q.rule);
        diag(f);
        remove(r);
    }

    void remove(Running& r) {
        live_.erase(r.q.id);
        running_.remove_if([&](const Running& x) { return &x == &r; });
        cv_.notify_all();
    }

    // A step boundary: a cancel ends r here.
    void boundary(Running& r) {
        if (!r.cancel || frozen_) {
            return;
        }
        p::FinalEvent f = running_final(r, p::FinishReason::cancel);
        out_.event(f);
        diag(f);
        remove(r);
    }

    void run_action(Running& r, const Action& a) {
        r.due = Clock::now();
        switch (a.kind) {
            case Action::Kind::exit:
                // NOLINTNEXTLINE(bugprone-unchecked-optional-access): 0 (as 4) or 2-5: script.cpp checks a.code
                fail_locked(a.code, *p::fatal_code(a.code == 0 ? 4 : a.code), "scripted exit", a.finals, a.fatal);
            case Action::Kind::signal: {
                (void)prctl(PR_SET_DUMPABLE, 0);
                (void)std::signal(a.signo, SIG_DFL);
                sigset_t set;
                sigemptyset(&set);
                sigaddset(&set, a.signo);
                (void)pthread_sigmask(SIG_UNBLOCK, &set, nullptr);
                (void)std::raise(a.signo);
                std::_Exit(128 + a.signo);
            }
            case Action::Kind::hang: hang(a.hang_all, a.watchdog); return;
            case Action::Kind::emit: out_.line(a.to_stdout, dump(a.line)); break;
            case Action::Kind::raw: {
                std::string text;
                text.reserve(a.text.size() * static_cast<std::size_t>(a.repeat));
                for (std::int64_t i = 0; i < a.repeat; ++i) {
                    text += a.text;
                }
                out_.line(a.to_stdout, text);
                break;
            }
            case Action::Kind::sleep: r.due += std::chrono::milliseconds(a.sleep_ms); break;
            case Action::Kind::cache_break: write_cache_break(r, a.line); break;
        }
        boundary(r);
    }

    Options opt_;
    Output out_;
    std::int64_t step_timeout_ms_, chunk_tokens_, max_line_bytes_, step_ms_, eos_after_, hang_at_, throw_at_, warn_at_;
    std::int64_t protocol_ = p::version;
    p::ReadyEvent ready_{};
    std::mt19937_64 rng_;

    std::mutex mutex_;  // everything below; taken before Output's
    std::condition_variable cv_;
    bool serving_ = false, stop_pending_ = false, stop_ = false, input_done_ = false, frozen_ = false;
    std::optional<Clock::time_point> watchdog_{};
    std::deque<Queued> queue_{};
    std::list<Running> running_{};  // admission order
    std::set<std::string> live_{};
    std::vector<std::int64_t> uses_{};
    std::map<std::string, std::int64_t> indexes_{};  // per rule type, the lines read in this boot
    std::int64_t steps_ = 0, delayed_counts_ = 0;
};

}  // namespace

Transcript::Transcript(const std::string& path, std::int64_t boot, Clock::time_point start) :
    boot_(boot), start_(start) {
    fd_ = ::open(path.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
    if (fd_ < 0) {
        throw ConfigError("fake.transcript " + path + ": cannot be opened");
    }
}

Transcript::~Transcript() {
    if (fd_ >= 0) {
        ::close(fd_);
    }
}

void Transcript::write(json entry) {
    if (!entry.contains("t")) {
        entry["t"] = std::chrono::duration<double>(Clock::now() - start_).count();
    }
    entry["boot"] = boot_;
    entry["pid"] = ::getpid();
    const std::lock_guard lock(mutex_);
    (void)write_all(fd_, dump(entry) + "\n");
}

void exit_bad_config(Clock::time_point start, const std::string& message) {
    (void)write_line(
        2,
        p::serialize(p::FatalEvent{
            .t = std::chrono::duration<double>(Clock::now() - start).count(),
            .code = p::ErrorCode::bad_config,
            .message = message}));
    std::_Exit(2);
}

void serve(Options options) {
    // NOLINTNEXTLINE(cppcoreguidelines-owning-memory): lives until _Exit, with its detached threads
    auto* model = new Model(std::move(options));
    model->serve();
}

}  // namespace ttiom::fake
