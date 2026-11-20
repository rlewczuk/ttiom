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
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

#include "dense/cpu_mask.hpp"
#include "engine/protocol.hpp"
#include "engine/request.hpp"
#include "engine/scheduler.hpp"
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
        sessions(static_cast<std::int32_t>(config.get_int("sessions"))),
        chunk_tokens(config.get_int("prefill.chunk_tokens")),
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

    struct RunningState {  // a running request as fail() reports it: its counts and timings so far
        std::string id;
        std::uint64_t seed;
        bool cancel = false;  // a cancel line named it
        std::int64_t prompt_tokens = 0, completion_tokens = 0;
        std::optional<std::int64_t> positions;  // a score request's
        Timings timings;
    };

    const Limits limits;
    const std::int32_t sessions;
    const std::int64_t chunk_tokens;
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
    std::vector<RunningState> running;        // in admission order
    bool reader_started = false, input_done = false;

    std::mutex out_mutex;  // guards writes to out and err, and `silent`
    bool silent = false;   // fail() has written its last line, or the engine is gone

    std::atomic<bool> stop{false}, failed{false}, out_bad{false};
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
    void write_fail_locked(std::string_view code, std::string_view message) {
        const json error = protocol::error_object(code, message);
        for (const RunningState& running : running) {
            json f = protocol::final_event(
                running.id,
                "error",
                running.prompt_tokens,
                running.completion_tokens,
                running.seed,
                reproducible,
                running.timings,
                {});
            if (running.positions) {
                f["positions"] = *running.positions;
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

    // queue_mutex held.
    RunningState* find_running(std::string_view id) {
        const auto it = std::find_if(running.begin(), running.end(), [&](const RunningState& r) { return r.id == id; });
        return it == running.end() ? nullptr : &*it;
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
            } else if (RunningState* r = find_running(c->id)) {
                r->cancel = true;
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

Running::Running(EngineState& state, Request r, Backend& b, const Codec& c, const ModelInfo& i, std::int32_t slot) :
    request(std::move(r)), backend(b), codec(c), info(i), session(slot), state_(state) {}

bool Running::cancelled() const {
    if (state_.stop || state_.failed) {
        return true;
    }
    const std::lock_guard lock(state_.queue_mutex);
    const EngineState::RunningState* r = state_.find_running(request.id);
    return r != nullptr && r->cancel;
}

void Running::begin() {
    before_ = backend.counters();
    (void)backend.take_segments();  // an earlier request's, left by a failure
    reached_ = true;
    backend.reset(session);
}

void Running::charge(Phase phase, const perf::Totals& delta, const std::vector<perf::SegmentTimes>& segments) {
    perf::Totals& t = phase == Phase::prefill  ? timings.prefill
                      : phase == Phase::decode ? timings.decode
                                               : timings.score;
    t = t + delta;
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

void Running::publish(std::vector<json> events) {
    {
        const std::lock_guard lock(state_.queue_mutex);
        if (EngineState::RunningState* r = state_.find_running(request.id)) {
            r->prompt_tokens = prompt_tokens;
            r->completion_tokens = completion_tokens;
            r->positions = positions;
            r->timings = timings;
        }
        for (json& e : events) {
            state_.emit(state_.out, std::move(e));
        }
    }
    if (!events.empty()) {
        state_.check_out();  // may call request_stop(), which takes queue_mutex
    }
}

void Running::final(std::string_view reason, const json& extra) {
    ended_ = true;
    if (state_.failed) {
        return;
    }
    Counters stats{};
    if (reached_) {
        stats = protocol::operator-(backend.counters(), before_);
        const Picks own = backend.session_picks(session);  // shared steps count every session's rows in the totals
        stats.routed_picks = own.routed_picks;
        stats.hot_picks = own.hot_picks;
    }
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
        std::erase_if(state_.running, [&](const EngineState::RunningState& r) { return r.id == request.id; });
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

std::int64_t Running::chunk_tokens() const { return state_.chunk_tokens; }

std::int32_t Running::sessions() const { return state_.sessions; }

void Running::warning(std::string_view code, std::string_view message) { state_.warning(code, message); }

namespace {

// A running request on the Step Thread.
struct Active {
    std::unique_ptr<Running> r;
    std::unique_ptr<Runner> runner{};
    std::uint64_t admission = 0;
    std::uint64_t since = 0;  // the step count at which its current feed became ready
};

}  // namespace

// The request loop (002-ENGINE/BATCH/SCHEDULER spec § Request loop): at each step boundary, cancels, the save,
// admission; then one step chosen by StepChooser, then each request's results in admission order. Returns run()'s
// code; throws what the backend throws.
template <class Save>
int serve(EngineState& s, Backend& backend, const Codec& codec, const ModelInfo& info, const Save& save) {
    std::vector<Active> active;  // in admission order
    // Slots: the sessions key, bounded by those the backend serves.
    if (info.sessions < 1) {
        throw std::logic_error("the request loop: the backend serves no session");
    }
    std::vector<bool> used(static_cast<std::size_t>(std::min(info.sessions, s.sessions)));
    StepChooser chooser;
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
        const perf::Totals before = backend.breakdown();
        f();
        const perf::Totals delta = backend.breakdown() - before;
        const std::vector<perf::SegmentTimes> segments = backend.take_segments();
        for (std::size_t i = 0; i < who.size(); ++i) {
            who[i]->r->charge(phases[i], delta, segments);
        }
    };
    const auto end_prompt = [&](Active& a, bool completed) {
        Active* who[] = {&a};
        const Phase phases[] = {Phase::prefill};
        call([&] { backend.end_prompt(a.r->session, completed, a.r->prompt_tokens); }, who, phases);
        a.runner->prompt_ended(completed);
    };
    const auto finish = [&](Active& a, std::string_view reason) {
        a.r->final(reason);
        ended_on_backend = true;
    };

    for (;;) {
        // The boundary: cancels and request_stop(), the save, admission.
        for (Active& a : active) {
            if (a.r->ended()) {
                ended_on_backend = true;
            } else if (a.r->cancelled()) {
                if (a.runner->prompt_open()) {
                    end_prompt(a, false);
                    if (s.failed) {
                        return s.fail_exit();
                    }
                }
                finish(a, "cancel");
            }
        }
        std::erase_if(active, [&](const Active& a) {
            if (a.r->ended()) {
                used[static_cast<std::size_t>(a.r->session)] = false;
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
            std::int32_t slot = -1;
            Timings timings;  // its queue_ms, which fail() and the final both report
            {
                std::unique_lock lock(s.queue_mutex);
                if (active.empty()) {
                    s.queue_cv.wait(lock, [&] { return !s.queue.empty() || s.input_done || s.stop || s.failed; });
                }
                if (s.failed) {
                    return s.fail_code;  // queue_mutex held: fail() has finished
                }
                if (s.stop || s.queue.empty() || active.size() >= used.size()) {
                    break;
                }
                slot = lowest_free(used);
                next = std::move(s.queue.front());
                s.queue.pop_front();
                timings.queue_ms = ms_since(next->arrived);
                s.running.push_back(EngineState::RunningState{
                    .id = next->id,
                    .seed = s.reported_seed(next->sampling.seed),
                    .positions = next->kind == Kind::score ? std::optional<std::int64_t>(0) : std::nullopt,
                    .timings = timings});
            }
            Active a{
                .r = std::make_unique<Running>(s, std::move(*next), backend, codec, info, slot),
                .admission = admissions++,
                .since = steps};
            a.r->timings.queue_ms = timings.queue_ms;
            const auto factory = std::find_if(
                runners.begin(), runners.end(), [&](const auto& e) { return e.first == a.r->request.kind; });
            a.runner = factory->second(*a.r);
            if (!a.runner->start()) {
                continue;  // rejected: its final is written, the slot stays free
            }
            a.r->begin();
            if (s.failed) {
                return s.fail_exit();
            }
            used[static_cast<std::size_t>(slot)] = true;
            active.push_back(std::move(a));
        }
        if (active.empty()) {
            const std::lock_guard lock(s.queue_mutex);
            if (s.stop || (s.queue.empty() && s.input_done)) {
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
            call([&] { backend.prefill(a->r->session, f.ids); }, who, phases);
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
            a->runner->fed();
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
                rows.push_back({.session = a->r->session, .sampling = want->first, .step = want->second});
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
                finish(*a, "cancel");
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
        return serve(s, backend, codec, info, save);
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

void Engine::memory_ledger(const json& fields) {
    json j = fields;
    j["type"] = "memory_ledger";
    state_->emit(state_->err, std::move(j));
}

void Engine::diag(const json& fields) {
    json j = fields;
    j["type"] = "diag";
    state_->emit(state_->err, std::move(j));
}

}  // namespace ttiom::engine
