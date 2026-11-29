// SPDX-License-Identifier: Apache-2.0

#include "ttiom/engine/engine.hpp"

#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <istream>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <optional>
#include <ostream>
#include <random>
#include <set>
#include <span>
#include <streambuf>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

#include "dense/cpu_mask.hpp"
#include "engine/cache_reads.hpp"
#include "engine/events.hpp"
#include "engine/cache_commands.hpp"
#include "engine/cache_break.hpp"
#include "engine/cache_dump.hpp"
#include "engine/prompt_cache.hpp"
#include "engine/prompt_check.hpp"
#include "engine/render_check.hpp"
#include "engine/request.hpp"
#include "engine/scheduler.hpp"
#include "ttiom/engine/codec.hpp"
#include "ttiom/engine/config.hpp"
#include "ttiom/engine/watchdog.hpp"
#include "ttiom/grammar/grammar.hpp"
#include "ttiom/hostcache/host_cache.hpp"
#include "ttiom/protocol/event.hpp"
#include "ttiom/protocol/line_splitter.hpp"
#include "ttiom/protocol/request.hpp"

namespace ttiom::engine {

using nlohmann::json;

namespace detail {

namespace {

double ms_since(Clock::time_point a) { return std::chrono::duration<double, std::milli>(Clock::now() - a).count(); }

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const std::size_t n = v.size();
    return n % 2 == 1 ? v[n / 2] : (v[(n / 2) - 1] + v[n / 2]) / 2;
}

// The perf_events diag's object: per event the per-layer medians over the phase's steps (null where a layer never
// reached it) and the median over all its layer steps.
json perf_events(std::string_view phase, const std::vector<perf::SegmentTimes>& records) {
    json layers = json::object(), all = json::object();
    for (std::size_t e = 0; e < perf::kEvents; ++e) {
        json per_layer = json::array();
        std::vector<double> every;
        for (std::size_t l = 0; l < static_cast<std::size_t>(perf::kLayers); ++l) {
            std::vector<double> v;
            for (const perf::SegmentTimes& r : records) {
                if (const float ms = r.events[l][e]; !std::isnan(ms)) {
                    v.push_back(ms);
                }
            }
            every.insert(every.end(), v.begin(), v.end());
            per_layer.push_back(v.empty() ? json(nullptr) : json(median(std::move(v))));
        }
        const std::string name(perf::kEventNames[e]);
        layers[name] = std::move(per_layer);
        all[name] = every.empty() ? json(nullptr) : json(median(std::move(every)));
    }
    return {{"phase", phase}, {"steps", records.size()}, {"layers", std::move(layers)}, {"median", std::move(all)}};
}

// The perf_writes diag's object: the phase's writes per step, by class.
json perf_writes(std::string_view phase, const perf::Totals& t) {
    json j{{"phase", phase}, {"steps", t.steps}};
    for (std::size_t i = 0; i < perf::kWrites; ++i) {
        j[std::string(perf::kWriteNames[i])] = static_cast<double>(t.class_writes[i]) / static_cast<double>(t.steps);
    }
    return j;
}

// A request's seed when its line has none: drawn at arrival (§ Requests).
std::uint64_t arrival_seed() {
    std::random_device rd;
    return (static_cast<std::uint64_t>(rd()) << 32) | rd();
}

Request from_generate(protocol::Generate g, Clock::time_point now) {
    Request r{.id = std::move(g.id), .kind = Kind::generate, .prompt = std::move(g.prompt), .arrived = now};
    r.sampling.seed = g.seed ? *g.seed : arrival_seed();
    if (g.temperature) {
        r.sampling.temperature = static_cast<float>(*g.temperature);
    }
    if (g.top_p) {
        r.sampling.top_p = static_cast<float>(*g.top_p);
    }
    if (g.top_k) {
        r.sampling.top_k = *g.top_k;
    }
    r.asks_sampling = (g.temperature && *g.temperature != 0) || (g.top_p && *g.top_p != 1) ||
                      (g.top_k && *g.top_k != 0) || (g.seed && *g.seed != 0);
    r.max_tokens = g.max_tokens;
    r.stop = std::move(g.stop);
    r.ignore_eos = g.ignore_eos.value_or(false);
    r.grammar = std::move(g.grammar);
    r.cache = std::move(g.cache);
    return r;
}

// A Prompt Cache command's wire type.
std::string_view command_type(const protocol::Request& r) {
    if (std::holds_alternative<protocol::CacheStats>(r)) {
        return "cache.stats";
    }
    if (std::holds_alternative<protocol::CacheGet>(r)) {
        return "cache.get";
    }
    if (std::holds_alternative<protocol::CachePut>(r)) {
        return "cache.put";
    }
    if (std::holds_alternative<protocol::CacheDelete>(r)) {
        return "cache.delete";
    }
    return "cache.check_render";
}

}  // namespace

json perf_layers(std::string_view phase, const std::vector<perf::SegmentTimes>& records) {
    const auto over = [&](auto get) {
        std::vector<double> v;
        v.reserve(records.size());
        for (const perf::SegmentTimes& r : records) {
            if (const double ms = get(r); !std::isnan(ms)) {
                v.push_back(ms);
            }
        }
        return v.empty() ? json(nullptr) : json(median(std::move(v)));
    };
    json a = json::array(), b = json::array();
    for (std::size_t l = 0; l < static_cast<std::size_t>(perf::kLayers); ++l) {
        a.push_back(over([l](const perf::SegmentTimes& r) { return r.a_ms[l]; }));
        b.push_back(over([l](const perf::SegmentTimes& r) { return r.b_ms[l]; }));
    }
    return {
        {"phase", phase},
        {"steps", records.size()},
        {"a_ms", std::move(a)},
        {"b_ms", std::move(b)},
        {"h_ms", over([](const perf::SegmentTimes& r) { return r.h_ms; })}};
}

// A cache.check_render past the reader's checks, for the Step Thread (006-CACHE/RENDER-CHECK/CHECK-ENGINE).
struct RenderCheck {
    std::string id, entry;
    std::vector<std::int32_t> ids;     // the render's tokens
    std::vector<std::int64_t> starts;  // its part starts (compare_render's)
};

// Everything the reader, the Step Thread and the fail()/request_stop() callers share. Lock order: queue_mutex
// before out_mutex; neither is held across a Backend or Codec call.
struct EngineState {
    EngineState(const Config& config, std::istream& in_, std::ostream& out_, std::ostream& err_, Clock::time_point t0) :
        context_length(config.get_int("context_length")),
        limits{
            .context_length = context_length,
            .max_line_bytes = static_cast<std::size_t>(config.get_int("input.max_line_bytes"))},
        sessions(static_cast<std::int32_t>(config.get_int("sessions"))),
        beat(std::min<std::int64_t>(config.get_int("step_timeout_ms") / 2, 10'000)),
        chunk_tokens(config.get_int("prefill.chunk_tokens")),
        shared_chunk_tokens(config.get_int("prefill.shared_chunk_tokens")),
        reproducible(config.get_bool("reproducible")),
        writable(!config.placement().profile.read_only && !config.placement().profile.shipped_only),
        request_diag(config.get_string("log.level") != "warning"),
        breakdown(config.get_bool("perf.breakdown")),
        sync_segments(config.get_bool("perf.sync_segments")),
        layer_events(config.get_bool("perf.layer_events")),
        aux_cpus(config.get_cpus("threads.aux_cpus")),
        retention{
            .ttl_s = static_cast<double>(config.get_int("prompt_cache.ttl")),
            .orphan_ttl_s = static_cast<double>(config.get_int("prompt_cache.orphan_ttl")),
            .min_tokens = static_cast<std::int32_t>(config.get_int("prompt_cache.min_tokens"))},
        salt(config.get_string("prompt_cache.salt")),
        break_tokens(config.get_int("prompt_cache.log.break_tokens")),
        dump_dir(config.get_string("prompt_cache.log.dir")),
        ssd_persist(config.get_bool("prompt_cache.ssd.persist")),
        ssd_fsync(config.get_bool("prompt_cache.ssd.fsync")),
        ssd_write_mib_s(config.get_int("prompt_cache.ssd.write_mib_s")),
        cache_read_ms(config.fake() ? static_cast<int>(config.get_int("fake.cache_read_ms")) : 0),
        in(in_),
        out(out_),
        err(err_),
        start(t0),
        last_out(t0) {}

    struct RunningState {  // a running request as fail() reports it: its counts and timings so far
        std::string id;
        std::uint64_t seed;
        bool cancel = false;  // a cancel line named it
        std::int64_t prompt_tokens = 0, completion_tokens = 0;
        std::optional<std::int64_t> positions;  // a score request's
        std::int64_t cached_tokens = 0;         // a generate's R
        Timings timings;
    };

    const std::int64_t context_length;  // the config's; L is min(context_length, info.max_context)
    protocol::Limits limits;            // parse()'s; queue_mutex
    const std::int32_t sessions;
    // step_progress()'s `busy` after this much stdout silence: with a mark at least every step_timeout_ms, stdout is
    // silent for at most beat + step_timeout_ms, under the Liveness guarantee's step_timeout_ms + 30 s.
    const std::chrono::milliseconds beat;
    const std::int64_t chunk_tokens, shared_chunk_tokens;  // the shared size clamped to the chunk (Config::finish)
    const bool reproducible, writable, request_diag, breakdown, sync_segments, layer_events;
    const std::vector<int> aux_cpus;
    const prompt_cache::RetentionConfig retention;  // prompt_cache.ttl, orphan_ttl, min_tokens
    const std::string salt;                         // prompt_cache.salt
    const std::int64_t break_tokens;                // prompt_cache.log.break_tokens
    // The Prompt Cache, made by run() before `ready` while it is on, else null (fully off): the Step Thread's part,
    // and the store it owns (thread-safe), which outlives run() for Engine::prompt_cache().
    std::unique_ptr<PromptCache> prompt_cache;
    const std::string dump_dir;          // prompt_cache.log.dir
    const bool ssd_persist, ssd_fsync;   // prompt_cache.ssd.persist, .fsync
    const std::int64_t ssd_write_mib_s;  // prompt_cache.ssd.write_mib_s
    const int cache_read_ms;             // fake.cache_read_ms: FakeBackend's SSD reads' delay
    // The cache_break dump writer, made by run() with prompt_cache (no thread without dump_dir) and reset before run()
    // returns: it drains its queue there, and run()'s Codec must outlive it. Its warnings come from its own thread.
    std::unique_ptr<CacheDump> dump;
    std::istream& in;
    std::ostream& out;
    std::ostream& err;
    const Clock::time_point start;

    std::mutex queue_mutex;  // guards the members down to out_mutex
    std::condition_variable queue_cv;
    std::deque<Request> queue;
    std::set<std::string, std::less<>> live;  // queued and running ids
    std::vector<RunningState> running;        // in admission order
    std::deque<RenderCheck> checks;           // run by the Step Thread before its next admission
    std::optional<std::string> checking;      // the check the Step Thread runs; its id, never live
    bool reader_started = false, input_done = false;
    bool counting = false;  // while the reader encodes, compiles or answers a cache command with the hand-off below
    // The hand-off to the reader's arrival checks (a count, every generate; docs/ENGINE-JSONL.md § Prompts):
    // run()'s Codec, ModelInfo and Vocabulary, set before `ready` and revoked before run() returns; L is
    // limits.context_length.
    const Codec* codec = nullptr;
    ModelInfo info{};
    std::optional<grammar::Vocabulary> vocabulary;
    const PromptCache* commands = nullptr;  // prompt_cache, for the reader's cache commands; null while off
    PromptCache* arrival = nullptr;         // prompt_cache with its SSD Tier open, for the arrival prefetch

    std::mutex out_mutex;        // guards writes to out and err, and `silent`
    Clock::time_point last_out;  // the last stdout line's write (out_mutex)
    bool silent = false;         // fail() has written its last line, or the engine is gone

    // Grouped by size, not meaning, against padding.
    std::atomic<bool> stop{false}, failed{false}, out_bad{false};
    std::atomic<bool> deadline_started{false};
    std::atomic<int> fail_code{0};
    std::atomic<std::int64_t> exit_deadline_ms{0};  // 0: off

    double t() const { return std::chrono::duration<double>(Clock::now() - start).count(); }

    // One line, flushed, with `t` on stderr; out_mutex held.
    void write_locked(std::ostream& s, protocol::Event& e) {
        if (&s == &err) {
            std::visit(
                [this](auto& x) {
                    if constexpr (requires { x.t; }) {
                        x.t = t();
                    }
                },
                e);
        }
        s << protocol::serialize(e);
        s.flush();
        if (&s == &out) {
            last_out = Clock::now();
            if (!out.good()) {
                out_bad = true;
            }
        }
    }

    // A caller seeing out_bad afterwards calls check_out() once it holds no lock.
    void emit(std::ostream& s, protocol::Event e) {
        const std::lock_guard lock(out_mutex);
        if (!silent) {
            write_locked(s, e);
        }
    }

    void check_out() {
        if (out_bad && !stop) {
            request_stop();
        }
    }

    void error_event(protocol::ErrorCode code, std::string message, const std::optional<std::string>& id) {
        emit(err, protocol::ErrorEvent{.code = code, .message = std::move(message), .id = id});
    }

    void warning(std::string_view code, std::string_view message) {
        emit(err, protocol::WarningEvent{.code = std::string(code), .message = std::string(message)});
    }

    std::uint64_t reported_seed(std::uint64_t seed) const { return reproducible ? 0 : seed; }

    // The final of a request that never started; queue_mutex held.
    protocol::FinalEvent unstarted_final(const Request& r, protocol::FinishReason reason) const {
        Timings timings;
        timings.queue_ms = ms_since(r.arrived);
        protocol::FinalEvent f =
            final_event(r.id, reason, 0, 0, reported_seed(r.sampling.seed), reproducible, timings, {});
        if (r.kind == Kind::score) {
            f.positions = 0;
        }
        return f;
    }

    // A command's final (§ Commands): every count and timing 0.
    protocol::FinalEvent command_final(const std::string& id, protocol::FinishReason reason) const {
        return final_event(id, reason, 0, 0, 0, reproducible, {}, {});
    }

    // Writes stay best effort (a throwing allocation or stream loses the remaining lines); the state change does not.
    void request_stop() noexcept {
        {
            const std::lock_guard lock(queue_mutex);
            if (stop.exchange(true)) {
                return;
            }
            try {
                for (const Request& r : queue) {
                    emit(out, unstarted_final(r, protocol::FinishReason::cancel));
                }
                for (const RenderCheck& c : checks) {
                    emit(out, command_final(c.id, protocol::FinishReason::cancel));
                }
            } catch (...) {  // NOLINT(bugprone-empty-catch): the finals are lost, the queue still goes
            }
            for (const Request& r : queue) {
                live.erase(r.id);
            }
            queue.clear();
            checks.clear();
        }
        queue_cv.notify_all();
    }

    void fail(int exit_code, protocol::ErrorCode code, std::string_view message) noexcept {
        std::deque<Request> dropped;
        // Before any lock: the reader may hold queue_mutex, blocked on a full stdout pipe.
        if (const std::int64_t ms = exit_deadline_ms; ms > 0 && !deadline_started.exchange(true)) {
            try {
                std::thread([ms, exit_code] {
                    std::this_thread::sleep_for(std::chrono::milliseconds(ms));
                    std::_Exit(exit_code);
                }).detach();
            } catch (...) {  // NOLINT(bugprone-empty-catch): system_error or bad_alloc: no thread, no deadline
            }
        }
        {
            const std::lock_guard queue_lock(queue_mutex);
            const std::lock_guard out_lock(out_mutex);
            if (failed) {
                return;
            }
            fail_code = exit_code;
            failed = true;
            stop = true;
            if (!silent) {
                try {
                    write_fail_locked(code, message);
                } catch (...) {  // NOLINT(bugprone-empty-catch): the remaining lines are lost, the silence holds
                }
            }
            silent = true;
            dropped.swap(queue);  // destroyed below, unlocked: an arrival prefetch may take the Store's lock
            checks.clear();
            checking.reset();
            live.clear();
            running.clear();
        }
        queue_cv.notify_all();
    }

    // The fail() code once fail() has written its last line: it holds queue_mutex throughout. queue_mutex not held.
    int fail_exit() {
        const std::lock_guard lock(queue_mutex);
        return fail_code;
    }

    // fail()'s finals and fatal; both mutexes held.
    void write_fail_locked(protocol::ErrorCode code, std::string_view message) {
        const protocol::FinalError error{.code = code, .message = std::string(message)};
        for (const RunningState& running : running) {
            protocol::FinalEvent f = final_event(
                running.id,
                protocol::FinishReason::error,
                running.prompt_tokens,
                running.completion_tokens,
                running.seed,
                reproducible,
                running.timings,
                {},
                0,
                running.cached_tokens);
            f.positions = running.positions;
            f.error = error;
            protocol::Event e = std::move(f);
            write_locked(out, e);
        }
        const auto command = [&](const std::string& id) {
            protocol::FinalEvent f = command_final(id, protocol::FinishReason::error);
            f.error = error;
            protocol::Event e = std::move(f);
            write_locked(out, e);
        };
        if (checking) {
            command(*checking);
        }
        for (const Request& r : queue) {
            protocol::FinalEvent f = unstarted_final(r, protocol::FinishReason::error);
            f.error = error;
            protocol::Event e = std::move(f);
            write_locked(out, e);
        }
        for (const RenderCheck& c : checks) {
            command(c.id);
        }
        protocol::Event fatal = protocol::FatalEvent{.code = code, .message = std::string(message)};
        write_locked(err, fatal);
        out.flush();
        err.flush();
    }

    // queue_mutex held.
    RunningState* find_running(std::string_view id) {
        const auto it = std::find_if(running.begin(), running.end(), [&](const RunningState& r) { return r.id == id; });
        return it == running.end() ? nullptr : &*it;
    }

    // A rejected line's stderr `error` and, when the doc gives it one, its `final`; queue_mutex held.
    void reject_line(const protocol::Rejection& r) {
        if (has_stderr_error(r.code)) {
            error_event(r.code, r.message, r.id);
        }
        if (r.final && r.id) {
            protocol::FinalEvent f = final_event(
                *r.id,
                protocol::FinishReason::error,
                r.prompt_tokens.value_or(0),
                0,
                reported_seed(r.seed ? *r.seed : arrival_seed()),
                reproducible,
                {},
                {});
            f.error = protocol::FinalError{.code = r.code, .message = r.message};
            emit(out, std::move(f));
        }
    }

    void reject_live(const std::string& id) {
        error_event(protocol::ErrorCode::bad_request, "id: a queued or running request has it", id);
    }

    void queue_request(Request r) {
        live.insert(r.id);
        queue.push_back(std::move(r));
        queue_cv.notify_all();
    }

    void cancel_locked(const std::string& id) {
        const auto it = std::find_if(queue.begin(), queue.end(), [&](const Request& q) { return q.id == id; });
        if (it != queue.end()) {
            live.erase(it->id);
            emit(out, unstarted_final(*it, protocol::FinishReason::cancel));
            queue.erase(it);
        } else if (RunningState* r = find_running(id)) {
            r->cancel = true;
        } else {
            warning("unknown_cancel", "cancel of " + id + ": no queued or running request has it");
        }
    }

    // A line whose prompt the reader checks once it has released queue_mutex: a count, or a generate read from
    // `ready` on (§ Prompts), queued only once it passes its prompt checks and, with grammar, its compile
    // (§ Grammars).
    struct ArrivalJob {
        std::string id;
        protocol::Prompt prompt;
        const Codec* codec;
        ModelInfo info;
        std::int64_t limit;
        std::optional<Request> generate{};                // its prompt moved to `prompt`; nullopt for a count
        std::optional<grammar::Vocabulary> vocabulary{};  // a generate's
        PromptCache* cache = nullptr;                     // a generate's arrival prefetch; null while off
    };
    // A cache command the reader answers from the store once it has released queue_mutex (§ Prompt Cache).
    struct CommandJob {
        std::string id;
        protocol::Request command;
        const PromptCache* cache;
    };
    // A cache.check_render the reader checks and tokenizes once it has released queue_mutex, then queues for the
    // Step Thread (§ Prompt Cache, Commands).
    struct RenderJob {
        std::string id, entry;
        protocol::Prompt prompt;
        const Codec* codec;
        ModelInfo info;
        std::int64_t limit;
        const PromptCache* cache;
    };
    using ReaderJob = std::variant<ArrivalJob, CommandJob, RenderJob>;

    // One stdin line; queue_mutex held. ttiom_protocol's parse() makes every check that needs no engine state; the
    // live id is checked here, before the line's own faults (§ Requests). A count, a generate once the Codec is
    // known, or a cache command while the Prompt Cache is on, past those checks is returned, with `counting` set: the
    // store is never called with queue_mutex held.
    std::optional<ReaderJob> handle_locked(const std::string& line) {
        const auto now = Clock::now();
        auto parsed = protocol::parse(line, limits);
        if (auto* r = std::get_if<protocol::Rejection>(&parsed)) {
            if (r->final && r->id && live.contains(*r->id)) {
                reject_live(*r->id);
            } else {
                reject_line(*r);
            }
            return std::nullopt;
        }
        auto* request = std::get_if<protocol::Request>(&parsed);
        if (request == nullptr) {
            return std::nullopt;  // blank
        }
        if (auto* c = std::get_if<protocol::Cancel>(request)) {
            cancel_locked(c->id);
            return std::nullopt;
        }
        const std::string& id = std::visit([](const auto& x) -> const std::string& { return x.id; }, *request);
        if (live.contains(id)) {
            reject_live(id);
        } else if (auto* g = std::get_if<protocol::Generate>(request)) {
            Request r = from_generate(std::move(*g), now);
            if (codec == nullptr) {
                queue_request(std::move(r));  // checked and compiled at admission
                return std::nullopt;
            }
            counting = true;
            ArrivalJob job{
                .id = r.id,
                .prompt = std::exchange(r.prompt, {}),
                .codec = codec,
                .info = info,
                .limit = limits.context_length};
            job.generate = std::move(r);
            job.vocabulary = vocabulary;
            job.cache = arrival;
            return job;
        } else if (auto* sc = std::get_if<protocol::Score>(request)) {
            queue_request(
                Request{.id = std::move(sc->id), .kind = Kind::score, .tokens = std::move(sc->tokens), .arrived = now});
        } else if (auto* count = std::get_if<protocol::Count>(request)) {
            if (codec == nullptr) {
                reject_line(protocol::Rejection{
                    .code = protocol::ErrorCode::bad_request,
                    .message = "count: the engine is not ready",
                    .id = count->id,
                    .final = true,
                    .seed = 0});
                return std::nullopt;
            }
            counting = true;
            return ArrivalJob{
                .id = std::move(count->id),
                .prompt = std::move(count->prompt),
                .codec = codec,
                .info = info,
                .limit = limits.context_length};
        } else if (auto* check = std::get_if<protocol::CheckRender>(request); check && codec && commands) {
            counting = true;
            return RenderJob{
                .id = std::move(check->id),
                .entry = std::move(check->entry),
                .prompt = std::move(check->prompt),
                .codec = codec,
                .info = info,
                .limit = limits.context_length,
                .cache = commands};
        } else if (codec != nullptr && commands != nullptr && !check) {
            counting = true;
            std::string command_id = id;
            return CommandJob{.id = std::move(command_id), .command = std::move(*request), .cache = commands};
        } else {
            answer_command(*request);
        }
        return std::nullopt;
    }

    // A Prompt Cache command (§ Prompt Cache), answered here on the reader, never queued, while the Prompt Cache is
    // off (stats reports it off and no Entry exists). queue_mutex held.
    void answer_command(const protocol::Request& request) {
        const std::string& id = std::visit([](const auto& x) -> const std::string& { return x.id; }, request);
        if (codec == nullptr) {
            reject_line(protocol::Rejection{
                .code = protocol::ErrorCode::bad_request,
                .message = std::string(command_type(request)) + ": the engine is not ready",
                .id = id,
                .final = true,
                .seed = 0});
            return;
        }
        protocol::FinalEvent f = command_final(id, protocol::FinishReason::done);
        if (std::holds_alternative<protocol::CacheStats>(request)) {
            f.result = off_stats_result();
        } else {
            const auto* put = std::get_if<protocol::CachePut>(&request);
            f.finish_reason = protocol::FinishReason::error;
            f.error = protocol::FinalError{
                .code = protocol::ErrorCode::unknown_entry,
                .message = put && put->from ? "from: no Cache Entry" : "entry: no Cache Entry"};
        }
        emit(out, std::move(f));
    }

    // The job's prompt check, and a generate's compile when it has grammar, without queue_mutex (§ Prompts,
    // § Grammars). A generate that passes both is queued with them; every other job gets its final, with no diag
    // and queue_ms 0: a count's (§ stdout, count's final), or a generate's as its admission would write a failed
    // prompt check, else the grammar's refusal.
    void answer(ArrivalJob job) {
        PromptCheck c;
        GrammarCheck g;
        try {
            c = check_prompt(job.prompt, *job.codec, job.info, job.limit);
            if (job.generate && job.generate->grammar && !c.rejection) {
                // NOLINTNEXTLINE(bugprone-unchecked-optional-access): a generate job has the Vocabulary
                g = check_grammar(*job.generate->grammar, *job.vocabulary);
            }
        } catch (...) {  // bad_alloc: the reader's failure path, once run() may return
            end_count();
            throw;
        }
        const bool count = !job.generate;
        if (!count && !c.rejection && (!job.generate->grammar || g.grammar)) {
            job.generate->prompt = std::move(job.prompt);  // its boundaries place the Prompt Cache's targets
            if (job.cache != nullptr) {  // without queue_mutex: the store's lock is never taken under it here
                try {
                    job.generate->prefetch = job.cache->prefetch(c.ids);
                } catch (...) {
                    end_count();
                    throw;
                }
            }
            queue_checked(
                std::move(*job.generate),
                Compiled{
                    .ids = std::move(c.ids),
                    .grammar = std::move(g.grammar),
                    .tokenize_ms = c.tokenize_ms,
                    .grammar_ms = g.ms});
            return;
        }
        // A count's estimate (§ Prompt Cache): the store and copies of the Sessions' records, read-only.
        std::int64_t estimate = 0;
        if (count && !c.rejection && prompt_cache) {
            try {
                const std::vector<Resident> residents = prompt_cache->residents();
                estimate = lookup(c.ids, *prompt_cache->store(), residents, LookupMode::count).cached_tokens;
            } catch (...) {
                end_count();
                throw;
            }
        }
        end_count();
        Timings timings;
        timings.tokenize_ms = c.tokenize_ms;
        timings.grammar_ms = g.ms;
        const auto n = c.rejection ? c.rejection->prompt_tokens : static_cast<std::int64_t>(c.ids.size());
        protocol::FinalEvent f = final_event(
            job.id,
            c.rejection || !count ? protocol::FinishReason::error : protocol::FinishReason::done,
            n,
            0,
            count ? 0 : reported_seed(job.generate->sampling.seed),
            reproducible,
            timings,
            {},
            0,
            estimate);
        if (!count && !c.rejection) {
            f.error = protocol::FinalError{.code = protocol::ErrorCode::unsupported_grammar, .message = g.refusal};
        }
        if (c.rejection) {
            if (has_stderr_error(c.rejection->code)) {
                error_event(c.rejection->code, c.rejection->message, job.id);
            }
            f.error = protocol::FinalError{.code = c.rejection->code, .message = c.rejection->message};
        }
        emit(out, std::move(f));
    }

    // A cache command from the store's index (cache_commands.hpp), without queue_mutex: count's final with its result
    // or its unknown_entry error.
    void answer(const CommandJob& job) {
        std::variant<json, protocol::FinalError> a;
        try {
            a = answer_cache(job.command, *job.cache);
        } catch (...) {  // bad_alloc: the reader's failure path, once run() may return
            end_count();
            throw;
        }
        end_count();
        protocol::FinalEvent f = command_final(job.id, protocol::FinishReason::done);
        if (auto* result = std::get_if<json>(&a)) {
            f.result = std::move(*result);
        } else {
            f.finish_reason = protocol::FinishReason::error;
            f.error = std::get<protocol::FinalError>(std::move(a));
        }
        emit(out, std::move(f));
    }

    // cache.check_render's reader part, without queue_mutex: the Entry (unknown_entry), the prompt checks
    // (bad_request, with its stderr error), the tokens; then queued for the Step Thread as queue_checked queues.
    void answer(RenderJob job) {
        PromptCheck c;
        bool known = false;
        std::vector<std::int64_t> starts;
        try {
            known = job.cache->store()->entry(job.entry).has_value();
            if (known) {
                c = check_prompt(job.prompt, *job.codec, job.info, job.limit);
                if (!c.rejection) {
                    starts = std::holds_alternative<protocol::Text>(job.prompt)
                                 ? std::vector<std::int64_t>{0, static_cast<std::int64_t>(c.ids.size())}
                                 : boundary_positions(job.prompt, c.ids, *job.codec);
                }
            }
        } catch (...) {  // bad_alloc: the reader's failure path, once run() may return
            end_count();
            throw;
        }
        if (!known || c.rejection) {
            end_count();
            protocol::FinalEvent f = command_final(job.id, protocol::FinishReason::error);
            if (!known) {
                f.error = protocol::FinalError{
                    .code = protocol::ErrorCode::unknown_entry, .message = "entry: no Cache Entry"};
            } else {
                if (has_stderr_error(c.rejection->code)) {
                    error_event(c.rejection->code, c.rejection->message, job.id);
                }
                f.error = protocol::FinalError{.code = c.rejection->code, .message = c.rejection->message};
            }
            emit(out, std::move(f));
            return;
        }
        {
            const std::lock_guard lock(queue_mutex);
            counting = false;
            if (stop && !failed) {
                emit(out, command_final(job.id, protocol::FinishReason::cancel));
            } else if (!stop) {
                checks.push_back(RenderCheck{
                    .id = std::move(job.id),
                    .entry = std::move(job.entry),
                    .ids = std::move(c.ids),
                    .starts = std::move(starts)});
            }
        }
        queue_cv.notify_all();
    }

    // Ends the reader's window in the same section that queues `r`, so request_stop() either finds it queued or the
    // reader finds `stop` set: one cancel final either way. After fail(), nothing.
    void queue_checked(Request r, Compiled c) {
        {
            const std::lock_guard lock(queue_mutex);
            counting = false;
            r.arrived = Clock::now();  // queue_ms starts after the checks
            if (stop && !failed) {
                emit(out, unstarted_final(r, protocol::FinishReason::cancel));
            } else if (!stop) {
                r.compiled = std::move(c);
                queue_request(std::move(r));
            }
        }
        queue_cv.notify_all();
    }

    void end_count() {
        {
            const std::lock_guard lock(queue_mutex);
            counting = false;
        }
        queue_cv.notify_all();
    }

    // run()'s end, on every path: no arrival check encodes with the Codec after it, which the caller may destroy.
    void revoke_codec() {
        std::unique_lock lock(queue_mutex);
        codec = nullptr;
        vocabulary.reset();
        commands = nullptr;
        arrival = nullptr;
        queue_cv.wait(lock, [this] { return !counting; });
    }

    // One line from the splitter; false once the engine stops reading.
    bool handle(const protocol::Line& line) {
        std::optional<ReaderJob> job;
        {
            const std::lock_guard lock(queue_mutex);
            if (stop) {
                return false;
            }
            if (line.truncated) {
                error_event(
                    protocol::ErrorCode::line_too_long,
                    "line over input.max_line_bytes (" + std::to_string(limits.max_line_bytes) + " bytes): skipped",
                    std::nullopt);
            } else {
                job = handle_locked(line.text);
            }
        }
        if (job) {
            std::visit([this](auto&& j) { answer(std::forward<decltype(j)>(j)); }, std::move(*job));
        }
        check_out();
        return true;
    }

    void read_input() {
        // Best effort (decision 9): the result is ignored, since a narrower cpuset may reject the list.
        if (!aux_cpus.empty() &&
            std::all_of(aux_cpus.begin(), aux_cpus.end(), [](int c) { return c >= 0 && c < CPU_SETSIZE; })) {
            const cpu_set_t set = dense::detail::cpu_set_from(aux_cpus, true);
            (void)pthread_setaffinity_np(pthread_self(), sizeof set, &set);
        }
        try {
            // Whatever is buffered, never waiting for a full chunk (sgetc waits for data or EOF), into LineSplitter:
            // a line over the cap is skipped to its newline without being kept.
            protocol::LineSplitter splitter(limits.max_line_bytes);
            std::vector<protocol::Line> lines;
            std::vector<char> chunk(std::size_t{64} << 10);
            std::streambuf& buf = *in.rdbuf();
            bool more = true;
            while (more && !stop) {
                if (std::char_traits<char>::eq_int_type(buf.sgetc(), std::char_traits<char>::eof())) {
                    if (auto last = splitter.finish()) {
                        lines.push_back(std::move(*last));
                    }
                    more = false;
                } else {
                    const std::streamsize n = buf.sgetn(
                        chunk.data(),
                        std::clamp<std::streamsize>(buf.in_avail(), 1, static_cast<std::streamsize>(chunk.size())));
                    splitter.push(std::string_view(chunk.data(), static_cast<std::size_t>(n)), lines);
                }
                for (const protocol::Line& line : lines) {
                    if (!handle(line)) {
                        more = false;
                        break;
                    }
                }
                lines.clear();
            }
        } catch (const std::exception& e) {  // bad_alloc on a huge line, random_device: the failure path, not terminate
            fail(4, protocol::ErrorCode::backend_error, std::string("stdin reader: ") + e.what());
        }
        {
            const std::lock_guard lock(queue_mutex);
            input_done = true;
        }
        queue_cv.notify_all();
    }
};

Running::Running(
    EngineState& state, Request r, Backend& b, const Codec& c, const ModelInfo& i, const grammar::Vocabulary& v) :
    request(std::move(r)), backend(b), codec(c), info(i), vocabulary(v), state_(state) {}

bool Running::cancelled() const { return state_.stop || cancel_asked(); }

bool Running::cancel_asked() const {
    if (state_.failed) {
        return true;
    }
    const std::lock_guard lock(state_.queue_mutex);
    const EngineState::RunningState* r = state_.find_running(request.id);
    return r != nullptr && r->cancel;
}

void Running::begin(
    CacheMatch* match,
    std::uint64_t admission,
    std::span<const std::int32_t> prompt,
    Clock::time_point lookup,
    Prefetch* arrival) {
    before_ = backend.counters();
    last_ = before_;
    (void)backend.take_segments();  // an earlier request's, left by a failure
    reached_ = true;
    if (state_.prompt_cache) {
        if (match) {  // after before_: the SSD reads' bytes are the request's
            state_.prompt_cache->load(*this, *match, prompt, Clock::now() + state_.beat, arrival);
        }
        const Clock::time_point restored = state_.prompt_cache->begin(*this, match, admission, prompt);
        if (match) {
            restore_ms = std::chrono::duration<double, std::milli>(restored - lookup).count();
        }
    } else {
        backend.reset(session);
    }
    if (match) {
        cached_tokens = match->cached_tokens;
        publish();
    }
}

namespace {

PhaseCounts& counts_of(Timings& t, Phase phase) {
    return phase == Phase::prefill ? t.prefill_counts : phase == Phase::decode ? t.decode_counts : t.score_counts;
}

void add_bytes(PhaseCounts& c, const Counters& since, const Counters& now) {
    c.ssd_demand_bytes += now.ssd_demand_bytes - since.ssd_demand_bytes;
    c.ssd_promotion_bytes += now.ssd_promotion_bytes - since.ssd_promotion_bytes;
    c.ssd_prefetch_bytes += now.ssd_prefetch_bytes - since.ssd_prefetch_bytes;
    c.ssd_fill_bytes += now.ssd_fill_bytes - since.ssd_fill_bytes;
    c.ssd_cache_bytes += now.ssd_cache_bytes - since.ssd_cache_bytes;
    add_drive_bytes(c.drives, drive_delta(now.drives, since.drives));
}

}  // namespace

void Running::charge(
    Phase phase,
    const perf::Totals& delta,
    const std::vector<perf::SegmentTimes>& segments,
    const Picks& own,
    const Counters& now) {
    perf::Totals& t = phase == Phase::prefill  ? timings.prefill
                      : phase == Phase::decode ? timings.decode
                                               : timings.score;
    t = t + delta;
    PhaseCounts& c = counts_of(timings, phase);
    c.routed_picks += own.routed_picks;
    c.hot_picks += own.hot_picks;
    c.host_picks += own.host_picks;
    c.offline_picks += own.offline_picks;
    add_bytes(c, last_, now);
    last_ = now;
    last_phase_ = phase;
    if (segments.empty()) {
        return;
    }
    const std::string_view name = phase == Phase::prefill ? "prefill" : phase == Phase::decode ? "decode" : "score";
    if (segments_.empty() || segments_.back().first != name) {
        segments_.emplace_back(name, std::vector<perf::SegmentTimes>{});
    }
    auto& records = segments_.back().second;
    records.insert(records.end(), segments.begin(), segments.end());
}

void Running::publish(std::vector<protocol::Event> events) {
    {
        const std::lock_guard lock(state_.queue_mutex);
        if (EngineState::RunningState* r = state_.find_running(request.id)) {
            r->prompt_tokens = prompt_tokens;
            r->completion_tokens = completion_tokens;
            r->positions = positions;
            r->cached_tokens = cached_tokens.value_or(0);
            r->timings = timings;
        }
        for (protocol::Event& e : events) {
            state_.emit(state_.out, std::move(e));
        }
    }
    if (!events.empty()) {
        state_.check_out();  // may call request_stop(), which takes queue_mutex
    }
}

void Running::final(
    protocol::FinishReason reason, std::optional<std::string> stop_text, std::optional<protocol::FinalError> error) {
    ended_ = true;
    if (state_.failed) {
        return;
    }
    // The Prompt Cache's save, before the event, whatever the finish reason (Backend calls: a DeviceError takes the
    // failure path).
    std::optional<PromptCache::End> saved;
    if (reached_ && state_.prompt_cache && request.kind == Kind::generate) {
        saved = state_.prompt_cache->end(*this);
    }
    Counters stats{};
    double own_stall_ms = 0;
    if (reached_) {
        const Counters now = backend.counters();  // one read: the remainder and stats agree exactly
        stats = now - before_;
        if (last_phase_) {
            add_bytes(counts_of(timings, *last_phase_), last_, now);
            last_ = now;
        }
        const Picks own = backend.session_picks(session);  // shared steps count every session's rows in the totals
        stats.routed_picks = own.routed_picks;
        stats.hot_picks = own.hot_picks;
        stats.host_picks = own.host_picks;
        stats.offline_picks = own.offline_picks;
        stats.skipped_picks = own.skipped_picks;
        stats.substituted_picks = own.substituted_picks;
        own_stall_ms = own.stall_ms;
    }
    protocol::FinalEvent f = final_event(
        request.id,
        reason,
        prompt_tokens,
        completion_tokens,
        state_.reported_seed(request.sampling.seed),
        state_.reproducible,
        timings,
        stats,
        own_stall_ms,
        cached_tokens.value_or(0));
    f.positions = positions;
    f.stop_text = std::move(stop_text);
    f.error = std::move(error);
    if (saved) {
        f.cache = saved->cache;
    }
    {
        const std::lock_guard lock(state_.queue_mutex);
        if (state_.failed) {  // fail() wrote this request's final
            return;
        }
        std::erase_if(state_.running, [&](const EngineState::RunningState& r) { return r.id == request.id; });
        state_.live.erase(request.id);
        state_.emit(state_.out, std::move(f));
    }
    if (quiet_) {
        state_.check_out();
        return;
    }
    if (state_.request_diag) {
        const double hot_share = stats.routed_picks > 0
                                     ? static_cast<double>(stats.hot_picks) / static_cast<double>(stats.routed_picks)
                                     : 0.0;
        if (positions) {
            diag(
                {{"positions", *positions},
                 {"score_rows_s", per_second(*positions, timings.score_ms)},
                 {"hot_share", hot_share}});
        } else {
            json body{
                {"prompt_tokens", prompt_tokens},
                {"completion_tokens", completion_tokens},
                {"prefill_skipped_rows", prefill_skipped_rows},
                {"prefill_tok_s", per_second(prompt_tokens - cached_tokens.value_or(0), timings.prefill_ms)},
                {"decode_tok_s", per_second(completion_tokens, timings.decode_ms)},
                {"hot_share", hot_share}};
            if (saved) {
                body["cache"] = std::move(saved->diag);
            }
            diag(std::move(body));
        }
    }
    for (const auto& [phase, records] : segments_) {
        if (state_.sync_segments) {
            diag({{"perf_layers", perf_layers(phase, records)}});
        }
        if (state_.layer_events) {
            diag({{"perf_events", perf_events(phase, records)}});
        }
    }
    if (state_.request_diag && state_.breakdown) {
        for (const auto& [phase, t] :
             {std::pair{"prefill", &timings.prefill},
              std::pair{"decode", &timings.decode},
              std::pair{"score", &timings.score}}) {
            if (t->steps > 0) {
                diag({{"perf_writes", perf_writes(phase, *t)}});
            }
        }
    }
    state_.check_out();
}

void Running::refuse(protocol::FinalError error) {
    quiet_ = true;
    Timings kept;
    kept.queue_ms = timings.queue_ms;
    kept.tokenize_ms = timings.tokenize_ms;
    kept.grammar_ms = timings.grammar_ms;
    timings = std::move(kept);
    final(protocol::FinishReason::error, std::nullopt, std::move(error));
}

void Running::reject(const std::string& message) {
    state_.error_event(protocol::ErrorCode::bad_request, message, request.id);
    final(
        protocol::FinishReason::error,
        std::nullopt,
        protocol::FinalError{.code = protocol::ErrorCode::bad_request, .message = message});
}

void Running::diag(json body) {
    state_.emit(state_.err, protocol::DiagEvent{.id = request.id, .body = std::move(body)});
}

std::int64_t Running::context_limit() const { return std::min(state_.context_length, info.max_context); }

bool Running::reproducible() const { return state_.reproducible; }

bool Running::breakdown_timed() const { return state_.breakdown; }

std::int64_t Running::sweep_tokens() const { return sweep_rows(info); }

std::int32_t Running::sessions() const { return state_.sessions; }

CacheTargets Running::cache_targets(std::span<const std::int32_t> ids, std::int64_t R) const {
    return state_.prompt_cache ? state_.prompt_cache->targets(*this, ids, R) : CacheTargets{};
}

void Running::warning(std::string_view code, std::string_view message) { state_.warning(code, message); }

namespace {

// A running request on the Step Thread.
struct Active {
    std::unique_ptr<Running> r;
    std::unique_ptr<Runner> runner{};
    std::uint64_t admission = 0;
    std::uint64_t since = 0;  // the step count at which its current feed became ready
};

// A generate's cache_break, after its restore and before its admission progress: against its reference Entry, only
// for a prompt the store keeps (min_tokens).
void report_break(EngineState& s, const Running& r, const CacheMatch& match, std::span<const std::int32_t> ids) {
    if (!s.prompt_cache || !match.reference) {
        return;
    }
    const prompt_cache::Store& store = *s.prompt_cache->store();
    if (!store.stores(static_cast<std::int32_t>(ids.size()))) {
        return;
    }
    std::optional<prompt_cache::EntryInfo> ref = store.entry(match.reference->entry);
    if (!ref) {
        return;
    }
    std::vector<prompt_cache::Segment> segments;
    std::optional<std::string_view> entry;
    if (const auto& cache = r.request.cache) {
        segments = segment_map(cache->segments, boundary_positions(r.request.prompt, ids, r.codec));
        if (cache->entry) {
            entry = *cache->entry;
        }
    }
    std::optional<protocol::CacheBreakEvent> e = detect_break(
        {.reference = ref->entry.tokens,
         .reference_segments = ref->entry.segments,
         .reference_prompt = ref->entry.prompt_tokens,
         .prompt = ids,
         .prompt_segments = segments,
         .match = match,
         .entry = entry,
         .codec = r.codec,
         .break_tokens = s.break_tokens});
    if (!e) {
        return;
    }
    e->id = r.request.id;
    if (s.dump) {
        DumpSide old_side{
            .ids = std::move(ref->entry.tokens),
            .marks = break_marks(ref->entry.segments, e->offset, ref->entry.prompt_tokens)};
        DumpSide new_side{.ids = {ids.begin(), ids.end()}, .marks = break_marks(segments, e->offset, std::nullopt)};
        if (std::optional<DumpNames> names =
                s.dump->dump(std::move(old_side), std::move(new_side), entry.value_or(""), "")) {
            e->dumps = protocol::Dumps{
                .old_dump = std::move(names->old_dump),
                .new_dump = std::move(names->new_dump),
                .diff = std::move(names->diff)};
        }
    }
    s.emit(s.err, std::move(*e));
}

const char* point_status_name(PromptCache::PointStatus st) {
    switch (st) {
        case PromptCache::PointStatus::saved: return "saved";
        case PromptCache::PointStatus::exists: return "exists";
        case PromptCache::PointStatus::out_of_reach: return "out_of_reach";
        case PromptCache::PointStatus::session_reused: return "session_reused";
        case PromptCache::PointStatus::dropped: return "dropped";
        case PromptCache::PointStatus::stale: return "stale";
    }
    return "?";
}

// One queued cache.check_render on the Step Thread at a boundary (006-CACHE/RENDER-CHECK/CHECK-ENGINE): the stale
// rule, the compare from H, on a mismatch the point at D and the -render dumps; its result.
json check_render(EngineState& s, Backend& backend, const Codec& codec, const RenderCheck& c) {
    PromptCache& cache = *s.prompt_cache;
    const std::optional<prompt_cache::EntryInfo> info = cache.store()->entry(c.entry);
    const PromptCache::LastTurn* last = info ? cache.last_turn(*info, c.id) : nullptr;
    if (!last) {
        return stale_answer(c.entry);
    }
    const prompt_cache::Entry& e = info->entry;
    const std::int64_t H = last->record.prompt_end;
    const RenderFacts f = compare_render(e.tokens, H, c.ids, c.starts);
    if (f.match) {
        return render_answer(c.entry, e.tokens, H, c.ids, f, "", std::nullopt, std::nullopt, codec);
    }
    const PromptCache::RenderPoint point = cache.render_point(*last, *info, f.D, backend);
    if (point.status == PromptCache::PointStatus::stale) {
        return stale_answer(c.entry);
    }
    std::optional<protocol::Dumps> dumps;
    if (s.dump) {
        DumpSide old_side{.ids = e.tokens, .marks = render_marks(e.segments, H, e.prompt_tokens, RenderSide::old_side)};
        DumpSide new_side{
            .ids = {e.tokens.begin(), e.tokens.begin() + H},
            .marks = render_marks(e.segments, H, e.prompt_tokens, RenderSide::new_side)};
        new_side.ids.insert(new_side.ids.end(), c.ids.begin(), c.ids.end());
        if (std::optional<DumpNames> names =
                s.dump->dump(std::move(old_side), std::move(new_side), c.entry, "-render")) {
            dumps = protocol::Dumps{
                .old_dump = std::move(names->old_dump),
                .new_dump = std::move(names->new_dump),
                .diff = std::move(names->diff)};
        }
    }
    return render_answer(c.entry, e.tokens, H, c.ids, f, point_status_name(point.status), point.point, dumps, codec);
}

// The check's final, unless fail() has written it (it holds queue_mutex throughout).
void answer_check(EngineState& s, const std::string& id, json result) {
    protocol::FinalEvent f = s.command_final(id, protocol::FinishReason::done);
    f.result = std::move(result);
    const std::lock_guard lock(s.queue_mutex);
    s.checking.reset();
    if (!s.failed) {
        s.emit(s.out, std::move(f));
    }
}

}  // namespace

// The request loop (002-ENGINE/BATCH/SCHEDULER spec § Request loop): at each step boundary, cancels, the save,
// admission; then one step chosen by StepChooser, then each request's results in admission order. Returns run()'s
// code; throws what the backend throws.
template <class Save>
int serve(
    EngineState& s,
    Backend& backend,
    const Codec& codec,
    const ModelInfo& info,
    const grammar::Vocabulary& vocabulary,
    const Save& save) {
    std::vector<Active> active;  // in admission order
    // Running: the sessions key, bounded by those the backend runs. The KV sets: also the device Tier's while the
    // Prompt Cache is on; an idle one keeps its chain until the choice reuses it.
    if (info.sessions < 1) {
        throw std::logic_error("the request loop: the backend serves no session");
    }
    const std::int32_t running = std::min(info.sessions, s.sessions);
    if (kv_sets(info) < info.sessions) {
        throw std::logic_error("the request loop: fewer KV sets than sessions");
    }
    const std::int32_t sets = s.prompt_cache ? running + s.prompt_cache->device_sessions() : running;
    std::vector<bool> used(static_cast<std::size_t>(sets));
    // Reproducible Mode at sessions > 1: every chunk at the shared size, so a request's calls stay a function of the
    // configuration (rule 6).
    StepChooser chooser({
        .chunk = s.chunk_tokens,
        .shared = s.shared_chunk_tokens,
        .always_shared = s.reproducible && s.sessions > 1,
        .sweep = info.sweep_tokens,
    });
    // prefill.layer_skip's tail, 0 with the key off: a chunk before it skips the source's FFN and the layers after
    // (docs/architecture.md § 3.1).
    const std::int64_t tail = info.layer_skip_tail;
    std::uint64_t steps = 0, admissions = 0;
    bool ended_on_backend = false;  // a request that reached the backend ended since the last save

    // One backend call carrying `who`'s rows: each gets its breakdown delta and segment records.
    const auto call = [&](const auto& f, std::span<Active* const> who, std::span<const Phase> phases) {
        const auto t0 = Clock::now();
        for (Active* a : who) {
            if (!a->r->first_call) {
                a->r->first_call = t0;
            }
        }
        std::vector<Picks> picks;  // each request's own, before the call
        picks.reserve(who.size());
        for (Active* a : who) {
            picks.push_back(backend.session_picks(a->r->session));
        }
        const perf::Totals before = backend.breakdown();
        f();
        const perf::Totals delta = backend.breakdown() - before;
        const std::vector<perf::SegmentTimes> segments = backend.take_segments();
        const Counters now = backend.counters();  // bytes: from each request's previous charged call
        for (std::size_t i = 0; i < who.size(); ++i) {
            const Picks after = backend.session_picks(who[i]->r->session);
            const Picks own{
                .routed_picks = after.routed_picks - picks[i].routed_picks,
                .hot_picks = after.hot_picks - picks[i].hot_picks,
                .host_picks = after.host_picks - picks[i].host_picks,
                .offline_picks = after.offline_picks - picks[i].offline_picks};
            who[i]->r->charge(phases[i], delta, segments, own, now);
        }
    };
    const auto end_prompt = [&](Active& a, bool completed) {
        Active* who[] = {&a};
        const Phase phases[] = {Phase::prefill};
        call([&] { backend.end_prompt(a.r->session, completed, a.r->prompt_tokens); }, who, phases);
        a.runner->prompt_ended(completed);
    };
    const auto finish = [&](Active& a, protocol::FinishReason reason) {
        a.r->final(reason);
        ended_on_backend = true;
    };

    for (;;) {
        // The boundary: cancels and request_stop(), the save, admission.
        // One read of `stop` per boundary: a request_stop() during the scan (from a final's backend call, or
        // another thread) then ends every running request at the next boundary, not part of them here.
        const bool stopping = s.stop;
        for (Active& a : active) {
            if (a.r->ended()) {
                ended_on_backend = true;
            } else if (stopping || a.r->cancel_asked()) {
                if (a.runner->prompt_open()) {
                    end_prompt(a, false);
                    if (s.failed) {
                        return s.fail_exit();
                    }
                }
                finish(a, protocol::FinishReason::cancel);
            }
        }
        std::erase_if(active, [&](const Active& a) {
            if (a.r->ended()) {
                used[static_cast<std::size_t>(a.r->session)] = false;
                if (s.prompt_cache) {
                    s.prompt_cache->idle(a.r->session);
                }
            }
            return a.r->ended();
        });
        if (s.failed) {
            return s.fail_exit();
        }
        if (ended_on_backend) {
            save();
            ended_on_backend = false;
        }
        s.check_out();
        for (;;) {
            std::optional<Request> next;
            std::optional<RenderCheck> check;
            std::shared_ptr<Prefetch> prefetch;  // its arrival reads, ended at its admission
            Timings timings;                     // its queue_ms, which fail() and the final both report
            {
                std::unique_lock lock(s.queue_mutex);
                if (active.empty()) {
                    s.queue_cv.wait(lock, [&] {
                        return !s.queue.empty() || !s.checks.empty() || s.input_done || s.stop || s.failed;
                    });
                }
                if (s.failed) {
                    return s.fail_code;  // queue_mutex held: fail() has finished
                }
                // A check runs before any Request read after it is admitted (request_stop() answered it at stop).
                if (!s.stop && !s.checks.empty()) {
                    check = std::move(s.checks.front());
                    s.checks.pop_front();
                    s.checking = check->id;
                } else if (s.stop || s.queue.empty() || active.size() >= static_cast<std::size_t>(running)) {
                    break;
                } else {
                    next = std::move(s.queue.front());
                    s.queue.pop_front();
                    prefetch = std::move(next->prefetch);
                    timings.queue_ms = ms_since(next->arrived);
                    s.running.push_back(EngineState::RunningState{
                        .id = next->id,
                        .seed = s.reported_seed(next->sampling.seed),
                        .positions = next->kind == Kind::score ? std::optional<std::int64_t>(0) : std::nullopt,
                        .timings = timings});
                }
            }
            if (check) {
                answer_check(s, check->id, check_render(s, backend, codec, *check));
                if (s.failed) {
                    return s.fail_exit();
                }
                continue;
            }
            Active a{
                .r = std::make_unique<Running>(s, std::move(*next), backend, codec, info, vocabulary),
                .admission = admissions++,
                .since = steps};
            a.r->timings.queue_ms = timings.queue_ms;
            const auto factory = std::find_if(
                runners.begin(), runners.end(), [&](const auto& e) { return e.first == a.r->request.kind; });
            a.runner = factory->second(*a.r);
            if (!a.runner->start()) {
                continue;  // rejected: its final is written, the slot stays free
            }
            if (a.r->cancelled()) {  // cancelled during its start checks: no backend call, the slot stays free
                a.r->final(protocol::FinishReason::cancel);
                if (s.failed) {
                    return s.fail_exit();
                }
                continue;
            }
            // The Session (rule 3: the FIFO's head takes a free one; the Prompt Cache picks which), then its restore.
            const auto t0 = Clock::now();
            std::optional<CacheMatch> match;
            std::int32_t slot = -1;
            if (!s.prompt_cache) {
                slot = lowest_free(used);
            } else if (a.r->request.kind == Kind::generate) {
                match = s.prompt_cache->admit(a.runner->prompt_ids(), a.r->request, backend);
                slot = match->session;
            } else {
                slot = s.prompt_cache->free_session();
            }
            a.r->session = slot;
            a.r->begin(match ? &*match : nullptr, a.admission, a.runner->prompt_ids(), t0, prefetch.get());
            prefetch.reset();
            if (s.failed) {
                return s.fail_exit();
            }
            if (match) {
                report_break(s, *a.r, *match, a.runner->prompt_ids());
            }
            a.runner->admitted(match ? &*match : nullptr);
            used[static_cast<std::size_t>(slot)] = true;
            active.push_back(std::move(a));
        }
        if (active.empty()) {
            const std::lock_guard lock(s.queue_mutex);
            if (s.stop || (s.queue.empty() && s.checks.empty() && s.input_done)) {
                break;
            }
            continue;
        }

        // One step.
        std::vector<Lane> lanes;
        std::vector<std::pair<Active*, Feed>> feeds;
        for (Active& a : active) {
            const std::optional<Feed> f = a.runner->feed();
            if (!f) {
                continue;
            }
            Lane l{.admission = a.admission};
            if (f->chunk) {
                l.chunk = static_cast<std::int64_t>(f->ids.size());
            } else {
                l.part = ReadyPart{.kind = f->kind, .rows = f->ids.size(), .since = a.since};
            }
            lanes.push_back(l);
            feeds.emplace_back(&a, *f);
        }
        const StepChoice choice = chooser.next(lanes);
        if (choice.empty()) {
            throw std::logic_error("the request loop: running requests but no step to take");
        }
        std::vector<Active*> who;
        std::vector<Phase> phases;
        if (choice.chunk) {
            // Named, not a structured binding: clang-analyzer's NullDereference false positive on its capture.
            const auto& feed = feeds[*choice.chunk];
            Active* const a = feed.first;
            const auto& f = feed.second;
            who.push_back(a);
            phases.push_back(Phase::prefill);
            const std::int64_t from = full_from(f.left, choice.rows, info.chunk_tokens, tail);
            call(
                [&] {
                    backend.prefill(
                        a->r->session,
                        f.ids.first(static_cast<std::size_t>(choice.rows)),
                        static_cast<std::size_t>(from));
                },
                who,
                phases);
            a->r->prefill_skipped_rows += from;
        } else {
            std::vector<Part> parts;
            for (const std::size_t i : choice.parts) {
                const auto& [a, f] = feeds[i];
                parts.push_back({.session = a->r->session, .kind = f.kind, .ids = f.ids, .logits = f.logits});
                who.push_back(a);
                phases.push_back(phase_of(f));
            }
            call([&] { backend.window(parts); }, who, phases);
        }
        ++steps;
        if (s.failed) {
            return s.fail_exit();
        }
        std::sort(who.begin(), who.end(), [](const Active* x, const Active* y) { return x->admission < y->admission; });
        for (Active* a : who) {
            a->since = steps;
            const auto f = std::find_if(feeds.begin(), feeds.end(), [&](const auto& e) { return e.first == a; });
            a->runner->fed(choice.chunk ? static_cast<std::size_t>(choice.rows) : f->second.ids.size());
        }
        // The Restore Points of the prompt calls just fed, read before any other call: at several KV sets only the
        // call's end has the full reach.
        if (s.prompt_cache) {
            for (Active* a : who) {
                const std::vector<PlannedPoint> points = a->runner->due_points(backend.point_reach(a->r->session));
                s.prompt_cache->after_call(*a->r, points);
            }
        }
        // A prompt all fed: the cancel check, then end_prompt; a cancelled one's final comes in admission order below.
        std::vector<Active*> cut;
        for (Active* a : who) {
            if (!a->runner->prompt_due()) {
                continue;
            }
            const bool cancel = a->r->cancelled();
            end_prompt(*a, !cancel);
            if (s.failed) {
                return s.fail_exit();
            }
            if (cancel) {
                cut.push_back(a);
            }
        }
        std::vector<SampleRow> rows;
        std::vector<Active*> sampled;
        for (Active* a : who) {
            if (const auto want = a->r->ended() ? std::nullopt : a->runner->sample()) {
                rows.push_back(
                    {.session = a->r->session,
                     .sampling = want->sampling,
                     .step = want->step,
                     .allowed = want->allowed});
                sampled.push_back(a);
            }
        }
        std::vector<std::int32_t> ids(rows.size());
        if (!rows.empty()) {
            const std::vector<Phase> decode(sampled.size(), Phase::decode);
            call([&] { backend.sample(rows, ids); }, sampled, decode);
            if (s.failed) {
                return s.fail_exit();
            }
        }
        for (Active* a : who) {
            if (a->r->ended()) {
                continue;
            }
            if (std::find(cut.begin(), cut.end(), a) != cut.end()) {
                finish(*a, protocol::FinishReason::cancel);
                continue;
            }
            const auto it = std::find(sampled.begin(), sampled.end(), a);
            a->runner->after_step(
                it == sampled.end() ? std::nullopt
                                    : std::optional<std::int32_t>(ids[static_cast<std::size_t>(it - sampled.begin())]));
            if (s.failed) {
                return s.fail_exit();
            }
        }
    }
    if (s.failed) {
        return s.fail_exit();
    }
    save();
    return s.failed ? s.fail_exit() : 0;
}

}  // namespace detail

using detail::Clock;

Engine::Engine(const Config& config, std::istream& in, std::ostream& out, std::ostream& err, Clock::time_point start) :
    state_(std::make_shared<detail::EngineState>(config, in, out, err, start)) {}

Engine::~Engine() {
    auto& s = *state_;
    s.stop = true;
    bool finished = false;
    {
        const std::lock_guard lock(s.queue_mutex);
        finished = s.input_done;
    }
    {
        const std::lock_guard lock(s.out_mutex);
        s.silent = true;
    }
    if (reader_.joinable()) {
        if (finished) {
            reader_.join();
        } else {
            reader_.detach();  // still blocked on input; it holds its own reference to the state
        }
    }
}

void Engine::start_input() {
    const std::lock_guard lock(state_->queue_mutex);
    if (state_->reader_started) {
        return;
    }
    state_->reader_started = true;
    reader_ = std::thread([s = state_] { s->read_input(); });
}

int Engine::run(Backend& backend, const Codec& codec) {
    start_input();
    auto& s = *state_;
    // Declared before revoke, so it runs after it (no arrival fetch or cache.stats in progress), on every path: the
    // SSD Tier closed (its reads cancelled and waited for) while the backend and its reader live.
    struct CloseSsd {
        detail::EngineState& s;
        explicit CloseSsd(detail::EngineState& state) : s(state) {}
        CloseSsd(const CloseSsd&) = delete;
        CloseSsd& operator=(const CloseSsd&) = delete;
        ~CloseSsd() {
            if (s.prompt_cache) {
                s.prompt_cache->close_ssd();
            }
        }
    } const close_ssd{s};
    struct Revoke {
        detail::EngineState& s;
        explicit Revoke(detail::EngineState& state) : s(state) {}
        Revoke(const Revoke&) = delete;
        Revoke& operator=(const Revoke&) = delete;
        ~Revoke() { s.revoke_codec(); }
    } const revoke{s};
    struct DropDump {  // declared after revoke, so it runs first: the writer drains while run()'s Codec lives
        detail::EngineState& s;
        explicit DropDump(detail::EngineState& state) : s(state) {}
        DropDump(const DropDump&) = delete;
        DropDump& operator=(const DropDump&) = delete;
        ~DropDump() { s.dump.reset(); }
    } const drop_dump{s};
    const auto save = [&] {
        if (s.writable && !s.failed && !backend.save_profile()) {
            s.warning("profile_save_failed", "save_profile() failed; the engine goes on");
        }
    };
    try {
        if (s.failed) {
            return s.fail_exit();
        }
        if (s.sync_segments) {
            s.warning(
                "perf_sync_segments",
                "perf.sync_segments: a Finish after every segment; decode is slower, for diagnosis only");
        }
        const ModelInfo info = backend.info();
        const std::int64_t context_length = std::min(s.context_length, info.max_context);
        const grammar::Vocabulary vocabulary = detail::make_vocabulary(codec, info);  // in startup_ms
        std::optional<json> prompt_cache_ready;
        if (const KvLayout layout = backend.kv_layout(); info.prompt_cache_host_bytes > 0 && layout.format != 0) {
            const prompt_cache::Key ns = detail::prompt_cache_ns(info.kv_identity, s.salt, layout.format);
            const std::int32_t running = std::max<std::int32_t>(1, std::min(info.sessions, s.sessions));
            const std::int32_t extra = std::max<std::int32_t>(0, kv_sets(info) - info.sessions);
            s.prompt_cache = std::make_unique<detail::PromptCache>(
                detail::PromptCache::Options{
                    .host_bytes = info.prompt_cache_host_bytes,
                    .ns = ns,
                    .retention = s.retention,
                    .sessions = running + extra,
                    .device_sessions = extra,
                    .warn = [&s](std::string_view code, std::string_view message) { s.warning(code, message); },
                    .cpus = s.aux_cpus},
                layout);
            s.dump = std::make_unique<CacheDump>(
                CacheDump::Options{
                    .dir = s.dump_dir,
                    .warn = [&s](std::string_view code, std::string_view message) { s.warning(code, message); },
                    .cpus = s.aux_cpus},
                codec);
            prompt_cache_ready = json{
                {"ns", ns.hex()},
                {"device", {{"sessions", extra}, {"bytes", info.prompt_cache_device_bytes}}},
                {"host", {{"bytes", info.prompt_cache_host_bytes}, {"source", info.prompt_cache_host_source}}}};
            if (!info.prompt_cache_ssd_dirs.empty()) {  // step prompt_cache: its failures are warnings
                std::unique_ptr<prompt_cache::ObjectReader> reads;
                if (reader::Reader* r = backend.reader()) {
                    std::vector<std::filesystem::path> paths;
                    for (const PromptCacheDir& d : info.prompt_cache_ssd_dirs) {
                        paths.push_back(d.path);
                    }
                    reads = std::make_unique<ReaderObjectReader>(*r, std::move(paths));
                } else {
                    reads = std::make_unique<DelayedPreadReader>(s.cache_read_ms, s.aux_cpus);
                }
                s.prompt_cache->open_ssd(
                    {.dirs = info.prompt_cache_ssd_dirs,
                     .persist = s.ssd_persist,
                     .fsync = s.ssd_fsync,
                     .write_bytes_per_s = static_cast<double>(s.ssd_write_mib_s) * 1048576.0},
                    std::move(reads));
                if (s.prompt_cache->ssd_open()) {
                    prompt_cache_ready->emplace("ssd", s.prompt_cache->ssd_ready());
                }
            }
            if (s.reproducible) {
                s.warning("prompt_cache_reproducible", "outputs are reproducible for a given Prompt Cache state");
            }
        }
        // The hand-off to the reader's count, as `ready` is written: a count before it is a bad_request, also during
        // Reproducible Mode's blocking load.
        const auto ready = [&] {
            {
                const std::lock_guard lock(s.queue_mutex);
                s.limits.context_length = context_length;
                s.codec = &codec;
                s.info = info;
                s.vocabulary = vocabulary;
                s.commands = s.prompt_cache.get();
                s.arrival = s.prompt_cache && s.prompt_cache->ssd_open() ? s.prompt_cache.get() : nullptr;
            }
            s.emit(
                s.err,
                protocol::ReadyEvent{
                    .protocol = protocol::version,
                    .startup_ms = detail::ms_since(s.start),
                    .kv_mib = info.kv_mib,
                    .cache_slots = info.cache_slots,
                    .vocab = info.vocab,
                    .sessions = std::min<std::int64_t>(s.sessions, info.sessions),
                    .context_length = context_length,
                    .prompt_cache = prompt_cache_ready});
        };
        if (s.reproducible) {
            backend.load_initial_experts(true);
            ready();
        } else {
            ready();
            backend.load_initial_experts(false);
        }
        const int code = serve(s, backend, codec, info, vocabulary, save);
        if (code == 0 && !s.failed && s.prompt_cache && s.prompt_cache->ssd_open()) {
            // The clean exit, after the running Requests' saves: the write-behind and queued writes, unthrottled.
            const prompt_cache::FlushResult f = s.prompt_cache->flush_ssd();
            s.emit(
                s.err,
                protocol::DiagEvent{
                    .body = {{"prompt_cache_flush", {{"objects", f.objects}, {"bytes", f.bytes}, {"ms", f.ms}}}}});
        }
        return code;
    } catch (const std::exception& e) {
        s.fail(4, protocol::ErrorCode::backend_error, e.what());
    } catch (...) {
        s.fail(4, protocol::ErrorCode::backend_error, "an unknown exception");
    }
    return s.fail_exit();
}

void Engine::request_stop() noexcept { state_->request_stop(); }

const prompt_cache::Store* Engine::prompt_cache() const {
    return state_->prompt_cache ? state_->prompt_cache->store().get() : nullptr;
}

prompt_cache::Store* Engine::prompt_cache() {
    return state_->prompt_cache ? state_->prompt_cache->store().get() : nullptr;
}

const detail::Resident* Engine::prompt_cache_chain(std::int32_t session) const {
    return state_->prompt_cache ? &state_->prompt_cache->resident(session) : nullptr;
}

std::optional<std::vector<std::pair<std::filesystem::path, std::uint64_t>>> Engine::prompt_cache_reads() const {
    const DelayedPreadReader* f = state_->prompt_cache ? state_->prompt_cache->fake_reads() : nullptr;
    if (f == nullptr) {
        return std::nullopt;
    }
    std::vector<std::pair<std::filesystem::path, std::uint64_t>> out;
    for (const auto& l : f->log()) {
        out.emplace_back(l.file, l.offset);
    }
    return out;
}

void Engine::fail(int exit_code, std::string_view code, std::string_view message) noexcept {
    protocol::ErrorCode c = protocol::parse_error_code(code);
    if (c == protocol::ErrorCode::unknown) {
        c = protocol::fatal_code(exit_code).value_or(protocol::ErrorCode::backend_error);
    }
    state_->fail(exit_code, c, message);
}

void Engine::arm_exit_deadline(std::chrono::milliseconds deadline) noexcept {
    state_->exit_deadline_ms = std::max<std::int64_t>(deadline.count(), 1);
}

void Engine::warning(std::string_view code, std::string_view message) { state_->warning(code, message); }

void Engine::cache_loaded(double ms, std::uint32_t experts, std::uint32_t failed) {
    state_->emit(state_->err, protocol::CacheLoadedEvent{.ms = ms, .experts = experts, .failed = failed});
}

void Engine::host_cache_loaded(const HostCacheLoadReport& r) {
    state_->emit(
        state_->err,
        protocol::HostCacheLoadedEvent{
            .ms = r.ms, .experts = r.experts, .bytes = static_cast<std::int64_t>(r.bytes), .failed = r.failed});
}

void Engine::memory_ledger(const json& fields) {
    state_->emit(state_->err, protocol::MemoryLedgerEvent{.body = fields});
}

void Engine::step_progress() {
    if (watchdog_ != nullptr) {
        watchdog_->progress();
    }
    auto& s = *state_;
    {
        const std::lock_guard lock(s.out_mutex);
        const Clock::time_point now = Clock::now();
        if (s.silent || now - s.last_out < s.beat) {
            return;
        }
        protocol::Event e =
            protocol::BusyEvent{.ms = std::chrono::duration<double, std::milli>(now - s.last_out).count()};
        s.write_locked(s.out, e);
    }
    s.check_out();
}

void Engine::diag(const json& fields) {
    protocol::DiagEvent d{.body = fields};
    if (const auto it = d.body.find("id"); it != d.body.end() && it->is_string()) {
        d.id = it->get<std::string>();
        d.body.erase(it);
    }
    state_->emit(state_->err, std::move(d));
}

}  // namespace ttiom::engine
