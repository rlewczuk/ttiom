// SPDX-License-Identifier: Apache-2.0

#include "ttiom/engine/engine.hpp"

#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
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
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

#include "dense/cpu_mask.hpp"
#include "engine/protocol.hpp"
#include "engine/request.hpp"
#include "ttiom/engine/codec.hpp"
#include "ttiom/engine/config.hpp"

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

// The perf_layers diag's object: per-layer medians over the phase's steps.
json perf_layers(std::string_view phase, const std::vector<perf::SegmentTimes>& records) {
    const auto over = [&](auto get) {
        std::vector<double> v;
        v.reserve(records.size());
        for (const perf::SegmentTimes& r : records) {
            v.push_back(get(r));
        }
        return median(std::move(v));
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

}  // namespace

// Everything the reader, the Step Thread and the fail()/request_stop() callers share. Lock order: queue_mutex
// before out_mutex; neither is held across a Backend or Codec call.
struct EngineState {
    EngineState(const Config& config, std::istream& in_, std::ostream& out_, std::ostream& err_, Clock::time_point t0) :
        limits{config.get_int("context_length")},
        reproducible(config.get_bool("reproducible")),
        writable(!config.placement().profile.read_only && !config.placement().profile.shipped_only),
        request_diag(config.get_string("log.level") != "warning"),
        breakdown(config.get_bool("perf.breakdown")),
        sync_segments(config.get_bool("perf.sync_segments")),
        layer_events(config.get_bool("perf.layer_events")),
        aux_cpus(config.get_cpus("threads.aux_cpus")),
        in(in_),
        out(out_),
        err(err_),
        start(t0) {}

    struct RunningState {  // the running request as fail() reports it: its counts and timings so far
        std::string id;
        std::uint64_t seed;
        std::int64_t prompt_tokens = 0, completion_tokens = 0;
        std::optional<std::int64_t> positions;  // a score request's
        Timings timings;
    };

    const Limits limits;
    const bool reproducible, writable, request_diag, breakdown, sync_segments, layer_events;
    const std::vector<int> aux_cpus;
    std::istream& in;
    std::ostream& out;
    std::ostream& err;
    const Clock::time_point start;

    std::mutex queue_mutex;  // guards the members down to out_mutex
    std::condition_variable queue_cv;
    std::deque<Request> queue;
    std::set<std::string, std::less<>> live;  // queued and running ids
    std::optional<RunningState> running;
    bool reader_started = false, input_done = false;

    std::mutex out_mutex;  // guards writes to out and err, and `silent`
    bool silent = false;   // fail() has written its last line, or the engine is gone

    std::atomic<bool> stop{false}, cancel_running{false}, failed{false}, out_bad{false};
    std::atomic<int> fail_code{0};

    double t() const { return std::chrono::duration<double>(Clock::now() - start).count(); }

    // One line, flushed; out_mutex held.
    void write_locked(std::ostream& s, json& j) {
        if (&s == &err) {
            j["t"] = t();
        }
        s << protocol::event_line(j);
        s.flush();
        if (&s == &out && !out.good()) {
            out_bad = true;
        }
    }

    // A caller seeing out_bad afterwards calls check_out() once it holds no lock.
    void emit(std::ostream& s, json j) {
        const std::lock_guard lock(out_mutex);
        if (!silent) {
            write_locked(s, j);
        }
    }

    void check_out() {
        if (out_bad && !stop) {
            request_stop();
        }
    }

    void error_event(std::string_view code, std::string_view message, const std::optional<std::string>& id) {
        json j{{"type", "error"}, {"code", code}, {"message", message}};
        if (id) {
            j["id"] = *id;
        }
        emit(err, std::move(j));
    }

    void warning(std::string_view code, std::string_view message) {
        emit(err, {{"type", "warning"}, {"code", code}, {"message", message}});
    }

    std::uint64_t reported_seed(std::uint64_t seed) const { return reproducible ? 0 : seed; }

    // The final of a request that never started; queue_mutex held.
    json unstarted_final(const Request& r, std::string_view reason) const {
        Timings timings;
        timings.queue_ms = ms_since(r.arrived);
        json f = protocol::final_event(r.id, reason, 0, 0, reported_seed(r.sampling.seed), reproducible, timings, {});
        if (r.kind == Kind::score) {
            f["positions"] = 0;
        }
        return f;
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
                    emit(out, unstarted_final(r, "cancel"));
                }
            } catch (...) {  // NOLINT(bugprone-empty-catch): the finals are lost, the queue still goes
            }
            for (const Request& r : queue) {
                live.erase(r.id);
            }
            queue.clear();
        }
        queue_cv.notify_all();
    }

    void fail(int exit_code, std::string_view code, std::string_view message) noexcept {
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
            queue.clear();
            live.clear();
            running.reset();
        }
        queue_cv.notify_all();
    }

    // The fail() code once fail() has written its last line: it holds queue_mutex throughout. queue_mutex not held.
    int fail_exit() {
        const std::lock_guard lock(queue_mutex);
        return fail_code;
    }

    // fail()'s finals and fatal; both mutexes held.
    void write_fail_locked(std::string_view code, std::string_view message) {
        const json error = protocol::error_object(code, message);
        if (running) {
            json f = protocol::final_event(
                running->id,
                "error",
                running->prompt_tokens,
                running->completion_tokens,
                running->seed,
                reproducible,
                running->timings,
                {});
            if (running->positions) {
                f["positions"] = *running->positions;
            }
            f["error"] = error;
            write_locked(out, f);
        }
        for (const Request& r : queue) {
            json f = unstarted_final(r, "error");
            f["error"] = error;
            write_locked(out, f);
        }
        json fatal{{"type", "fatal"}, {"code", code}, {"message", message}};
        write_locked(err, fatal);
        out.flush();
        err.flush();
    }

    // One stdin line; queue_mutex held.
    void handle_locked(const std::string& line) {
        auto parsed =
            protocol::parse(line, limits, [this](const std::string& id) { return live.contains(id); }, Clock::now());
        if (auto* r = std::get_if<protocol::Rejection>(&parsed)) {
            error_event(r->code, r->message, r->id);
            if (r->final && r->id) {
                json f = protocol::final_event(*r->id, "error", 0, 0, reported_seed(r->seed), reproducible, {}, {});
                f["error"] = protocol::error_object(r->code, r->message);
                emit(out, std::move(f));
            }
        } else if (auto* c = std::get_if<protocol::Cancel>(&parsed)) {
            const auto it = std::find_if(queue.begin(), queue.end(), [&](const Request& q) { return q.id == c->id; });
            if (it != queue.end()) {
                live.erase(it->id);
                emit(out, unstarted_final(*it, "cancel"));
                queue.erase(it);
            } else if (running && running->id == c->id) {
                cancel_running = true;
            } else {
                warning("unknown_cancel", "cancel of " + c->id + ": no queued or running request has it");
            }
        } else if (auto* q = std::get_if<Request>(&parsed)) {
            live.insert(q->id);
            queue.push_back(std::move(*q));
            queue_cv.notify_all();
        }
    }

    void read_input() {
        // Best effort (decision 9): the result is ignored, since a narrower cpuset may reject the list.
        if (!aux_cpus.empty() &&
            std::all_of(aux_cpus.begin(), aux_cpus.end(), [](int c) { return c >= 0 && c < CPU_SETSIZE; })) {
            const cpu_set_t set = dense::detail::cpu_set_from(aux_cpus, true);
            (void)pthread_setaffinity_np(pthread_self(), sizeof set, &set);
        }
        try {
            std::string line;
            while (!stop && std::getline(in, line)) {
                {
                    const std::lock_guard lock(queue_mutex);
                    if (stop) {
                        break;
                    }
                    handle_locked(line);
                }
                check_out();
            }
        } catch (const std::exception& e) {  // bad_alloc on a huge line, random_device: the failure path, not terminate
            fail(4, "backend_error", std::string("stdin reader: ") + e.what());
        }
        {
            const std::lock_guard lock(queue_mutex);
            input_done = true;
        }
        queue_cv.notify_all();
    }
};

Running::Running(EngineState& state, Request r, Backend& b, const Codec& c, const ModelInfo& i) :
    request(std::move(r)), backend(b), codec(c), info(i), state_(state), progress_([this] { return !cancelled(); }) {}

bool Running::cancelled() const { return state_.cancel_running || state_.stop || state_.failed; }

void Running::begin() {
    before_ = backend.counters();
    (void)backend.take_segments();  // an earlier request's, left by a failure
    reached_ = true;
    backend.reset();
}

void Running::publish() {
    const std::lock_guard lock(state_.queue_mutex);
    if (state_.running) {
        state_.running->prompt_tokens = prompt_tokens;
        state_.running->completion_tokens = completion_tokens;
        state_.running->positions = positions;
        state_.running->timings = timings;
    }
}

void Running::event(json j) {
    state_.emit(state_.out, std::move(j));
    state_.check_out();
}

void Running::final(std::string_view reason, const json& extra) {
    if (state_.failed) {
        return;
    }
    const Counters stats = reached_ ? protocol::operator-(backend.counters(), before_) : Counters{};
    json f = protocol::final_event(
        request.id,
        reason,
        prompt_tokens,
        completion_tokens,
        state_.reported_seed(request.sampling.seed),
        state_.reproducible,
        timings,
        stats);
    if (positions) {
        f["positions"] = *positions;
    }
    f.update(extra);
    {
        const std::lock_guard lock(state_.queue_mutex);
        if (state_.failed) {  // fail() wrote this request's final
            return;
        }
        state_.running.reset();
        state_.live.erase(request.id);
        state_.emit(state_.out, std::move(f));
    }
    if (state_.request_diag) {
        const double hot_share = stats.routed_picks > 0
                                     ? static_cast<double>(stats.hot_picks) / static_cast<double>(stats.routed_picks)
                                     : 0.0;
        if (positions) {
            state_.emit(
                state_.err,
                {{"type", "diag"},
                 {"id", request.id},
                 {"positions", *positions},
                 {"score_rows_s", protocol::per_second(*positions, timings.score_ms)},
                 {"hot_share", hot_share}});
        } else {
            state_.emit(
                state_.err,
                {{"type", "diag"},
                 {"id", request.id},
                 {"prompt_tokens", prompt_tokens},
                 {"completion_tokens", completion_tokens},
                 {"prefill_tok_s", protocol::per_second(prompt_tokens, timings.prefill_ms)},
                 {"decode_tok_s", protocol::per_second(completion_tokens, timings.decode_ms)},
                 {"hot_share", hot_share}});
        }
    }
    for (const auto& [phase, records] : segments_) {
        if (state_.sync_segments) {
            state_.emit(
                state_.err, {{"type", "diag"}, {"id", request.id}, {"perf_layers", perf_layers(phase, records)}});
        }
        if (state_.layer_events) {
            state_.emit(
                state_.err, {{"type", "diag"}, {"id", request.id}, {"perf_events", perf_events(phase, records)}});
        }
    }
    if (state_.request_diag && state_.breakdown) {
        for (const auto& [phase, t] :
             {std::pair{"prefill", &timings.prefill},
              std::pair{"decode", &timings.decode},
              std::pair{"score", &timings.score}}) {
            if (t->steps > 0) {
                state_.emit(
                    state_.err, {{"type", "diag"}, {"id", request.id}, {"perf_writes", perf_writes(phase, *t)}});
            }
        }
    }
    state_.check_out();
}

void Running::reject(const std::string& message) {
    state_.error_event("bad_request", message, request.id);
    final("error", {{"error", protocol::error_object("bad_request", message)}});
}

std::int64_t Running::context_limit() const { return std::min(state_.limits.context_length, info.max_context); }

bool Running::reproducible() const { return state_.reproducible; }

bool Running::breakdown_timed() const { return state_.breakdown; }

void Running::take_segments(std::string_view phase) {
    std::vector<perf::SegmentTimes> records = backend.take_segments();
    if (!records.empty()) {
        segments_.emplace_back(phase, std::move(records));
    }
}

void Running::warning(std::string_view code, std::string_view message) { state_.warning(code, message); }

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
        const auto ready = [&] {
            s.emit(
                s.err,
                {{"type", "ready"},
                 {"startup_ms", detail::ms_since(s.start)},
                 {"kv_mib", info.kv_mib},
                 {"cache_slots", info.cache_slots},
                 {"vocab", info.vocab}});
        };
        if (s.reproducible) {
            backend.load_initial_experts(true);
            ready();
        } else {
            ready();
            backend.load_initial_experts(false);
        }
        for (;;) {
            std::optional<detail::Running> running;
            {
                std::unique_lock lock(s.queue_mutex);
                s.queue_cv.wait(lock, [&] { return !s.queue.empty() || s.input_done || s.stop || s.failed; });
                if (s.failed) {
                    return s.fail_code;  // queue_mutex held: fail() has finished
                }
                if (s.stop || s.queue.empty()) {
                    break;
                }
                detail::Request r = std::move(s.queue.front());
                s.queue.pop_front();
                s.cancel_running = false;
                detail::Timings timings;
                timings.queue_ms = detail::ms_since(r.arrived);
                s.running = detail::EngineState::RunningState{
                    .id = r.id,
                    .seed = s.reported_seed(r.sampling.seed),
                    .positions = r.kind == detail::Kind::score ? std::optional<std::int64_t>(0) : std::nullopt,
                    .timings = timings};
                running.emplace(s, std::move(r), backend, codec, info);
                running->timings = timings;
            }
            const auto runner = std::find_if(detail::runners.begin(), detail::runners.end(), [&](const auto& e) {
                return e.first == running->request.kind;
            });
            runner->second(*running);
            if (s.failed) {
                return s.fail_exit();
            }
            if (running->reached_backend()) {
                save();
            }
            s.check_out();
        }
        if (s.failed) {
            return s.fail_exit();
        }
        save();
        return s.failed ? s.fail_exit() : 0;
    } catch (const std::exception& e) {
        s.fail(4, "backend_error", e.what());
    } catch (...) {
        s.fail(4, "backend_error", "an unknown exception");
    }
    return s.fail_exit();
}

void Engine::request_stop() noexcept { state_->request_stop(); }

void Engine::fail(int exit_code, std::string_view code, std::string_view message) noexcept {
    state_->fail(exit_code, code, message);
}

void Engine::warning(std::string_view code, std::string_view message) { state_->warning(code, message); }

void Engine::cache_loaded(double ms, std::uint32_t experts, std::uint32_t failed) {
    state_->emit(state_->err, {{"type", "cache_loaded"}, {"ms", ms}, {"experts", experts}, {"failed", failed}});
}

void Engine::diag(const json& fields) {
    json j = fields;
    j["type"] = "diag";
    state_->emit(state_->err, std::move(j));
}

}  // namespace ttiom::engine
