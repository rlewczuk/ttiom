// SPDX-License-Identifier: Apache-2.0

#include "server/scheduler.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <map>
#include <mutex>
#include <optional>
#include <nlohmann/json.hpp>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

#include "server/http_error.hpp"

namespace ttiom::server {

namespace p = ttiom::protocol;
using Clock = std::chrono::steady_clock;

namespace {

// The disconnect poll of next() and count() (the Spec's bound is 250 ms).
constexpr ms disconnect_poll{100};
// The longest a render check's hold keeps the next generate waiting.
constexpr ms check_hold{1000};

ms seconds_to_ms(double s) { return ms(std::llround(s * 1000.0)); }

bool ending(const RequestEvent& e) {
    return std::holds_alternative<p::FinalEvent>(e) || std::holds_alternative<Failure>(e) ||
           std::holds_alternative<Disconnected>(e);
}

std::int64_t line_bytes(const std::string& line) {
    return static_cast<std::int64_t>(line.size()) - (!line.empty() && line.back() == '\n' ? 1 : 0);
}

}  // namespace

SchedulerOptions SchedulerOptions::from(const Config& c) {
    SchedulerOptions o;
    o.queue_max = c.get_int("queue.max");
    o.queue_timeout = seconds_to_ms(c.get_number("queue.timeout_s"));
    o.stream_keepalive = seconds_to_ms(c.get_number("stream.keepalive_s"));
    o.nonstream_keepalive = seconds_to_ms(c.get_number("nonstream.keepalive_s"));
    o.shutdown_grace = seconds_to_ms(c.get_number("server.shutdown_grace_s"));
    return o;
}

// Every field is guarded by the Scheduler's mutex, but `access`, which only the consumer's thread touches.
struct Handle::Entry {
    // parked: waiting for ready and its count; counting: its count sent; counted: waiting for a Session; sent: its
    // generate holds a Session; done: nothing more from the engine is used.
    // counting: a count line, or command()'s command, sent and waiting for its final (count_id, count_sink and
    // Impl::counts hold commands too).
    enum class Phase : std::uint8_t { parked, counting, counted, sent, done };

    bool outside = false;                 // count() and command(): outside the FIFO
    std::optional<p::Request> command{};  // command(): the line, its id set at each send
    std::string fixed_id;                 // a render check's: its generate's engine id, sent once
    bool stream = false;
    p::Generate request;  // count(): only the prompt
    DisconnectSignal* disconnect = nullptr;
    AccessRecord* access = nullptr;
    EngineObserver observer{};
    Clock::time_point arrival;
    std::uint64_t seq = 0;  // arrival order

    Phase phase = Phase::parked;
    std::string count_id, engine_id, next_id;  // next_id: the requeued generate's
    bool retried = false;                      // the one retry after an engine end is used
    bool render_check = false;                 // SubmitOptions::render_check
    bool check_due = false;                    // a hold was set; no check or decline yet
    bool cancel_sent = false;                  // the Scheduler sent the engine a cancel for engine_id
    bool closed = false;                       // an ending event is queued, or cancelled: nothing more is queued
    bool cancelled = false;                    // cancel() or a disconnect: next() returns Disconnected
    bool ended = false;                        // the consumer got its ending event
    bool output_started = false, headers_sent = false, counted_seen = false;
    int keepalives = 0;  // the last KeepaliveDue's n
    std::optional<std::int64_t> prompt_tokens;
    std::optional<double> queue_ms;
    std::deque<RequestEvent> events;
    std::condition_variable cv;

    bool waiting() const { return phase == Phase::parked || phase == Phase::counting || phase == Phase::counted; }
};

struct Scheduler::Impl {
    using Entry = Handle::Entry;
    using EntryPtr = std::shared_ptr<Entry>;

    SchedulerOptions o;
    Supervisor& sup;
    Log& log;

    mutable std::mutex mutex;
    std::deque<EntryPtr> fifo;     // waiting Requests, in arrival order (a requeued one by its arrival)
    std::vector<EntryPtr> counts;  // waiting count() and command() calls, in arrival order
    std::set<EntryPtr> running;    // sent generates without a final or EngineEnded
    // Render check holds: a finished bound generate's engine id → the hold's end. While any lives, no generate is
    // dispatched; counts and commands still are.
    std::map<std::string, Clock::time_point> holds;
    EngineState state = EngineState::starting;
    std::optional<EngineInfo> info;  // from the last ready
    bool shutting_down = false;
    std::uint64_t seq = 0;

    Impl(SchedulerOptions options, Supervisor& s, Log& l) : o(options), sup(s), log(l) {}

    Failure failure(Failure::Kind kind) const {
        Failure f;
        f.kind = kind;
        f.context_length = info ? info->context_length : 0;
        f.queue_max = o.queue_max;
        f.queue_timeout_s = static_cast<double>(o.queue_timeout.count()) / 1000.0;
        return f;
    }
    bool unavailable() const { return shutting_down || state == EngineState::failed || state == EngineState::stopped; }

    void push(Entry& e, RequestEvent event) {
        if (e.closed) {
            return;
        }
        e.closed = ending(event);
        e.events.push_back(std::move(event));
        e.cv.notify_all();
    }
    void remove_waiting(Entry& e) {
        const auto same = [&](const EntryPtr& x) { return x.get() == &e; };
        if (e.outside) {
            std::erase_if(counts, same);
        } else {
            std::erase_if(fifo, same);
        }
    }
    // A waiting Request's end with `f` (or another ending event).
    void end_waiting(Entry& e, RequestEvent event) {
        remove_waiting(e);
        e.phase = Entry::Phase::done;
        push(e, std::move(event));
    }

    void cancel(Entry& e) {
        if (e.ended || e.cancelled) {
            return;
        }
        e.cancelled = true;
        if (e.waiting()) {
            remove_waiting(e);
            e.phase = Entry::Phase::done;  // a pending count's final is ignored
        } else if (e.phase == Entry::Phase::sent && !e.cancel_sent) {
            e.cancel_sent = true;
            sup.cancel(e.engine_id);
        }
        e.closed = true;
        e.cv.notify_all();
        dispatch();
    }

    // The line pre-check; false: the entry failed. A generate over the limit only because of its grammar is sent
    // without it (the grammar is the server's, not the client's).
    bool line_fits(Entry& e, const EngineInfo& engine) {
        std::string line;
        std::optional<p::Generate> g;
        if (e.outside) {
            line = outside_line(e, e.fixed_id.empty() ? sup.new_id() : e.fixed_id);
        } else {
            g = e.request;
            g->id = sup.new_id();
            line = p::serialize(p::Request{*g});
        }
        std::int64_t bytes = line_bytes(line);
        if (bytes <= engine.max_line_bytes) {
            return true;
        }
        if (g && g->grammar) {
            g->grammar.reset();
            const std::int64_t without = line_bytes(p::serialize(p::Request{*g}));
            if (without <= engine.max_line_bytes) {
                e.request.grammar.reset();
                log.warning(
                    "grammar_fallback",
                    "the generate line is over the engine's limit with its grammar; it is sent without it",
                    {{"reason", "line_too_long"}, {"line_bytes", bytes}, {"max_line_bytes", engine.max_line_bytes}});
                return true;
            }
            bytes = without;
        }
        Failure f = failure(Failure::Kind::context_length_exceeded);
        f.line_bytes = bytes;
        f.max_line_bytes = engine.max_line_bytes;
        end_waiting(e, f);
        return false;
    }

    // Arrival checks for parked Requests, then generates while a Session is free and the head is counted.
    void dispatch() {
        if (state != EngineState::ready || !info) {
            return;
        }
        const EngineInfo engine = *info;
        std::erase_if(holds, [now = Clock::now()](const auto& h) { return h.second <= now; });
        std::vector<EntryPtr> parked;
        for (const auto& e : fifo) {
            if (e->phase == Entry::Phase::parked) {
                parked.push_back(e);
            }
        }
        for (const auto& e : counts) {
            if (e->phase == Entry::Phase::parked) {
                parked.push_back(e);
            }
        }
        std::sort(parked.begin(), parked.end(), [](const EntryPtr& a, const EntryPtr& b) { return a->seq < b->seq; });
        for (const auto& e : parked) {
            if (!line_fits(*e, engine)) {
                continue;
            }
            std::string id = e->fixed_id.empty() ? sup.new_id() : e->fixed_id;
            std::string line = outside_line(*e, id);
            e->count_id = id;
            if (!sup.send(std::move(id), std::move(line), count_sink(e))) {
                break;
            }
            e->phase = Entry::Phase::counting;
        }
        while (holds.empty() && !fifo.empty() && fifo.front()->phase == Entry::Phase::counted &&
               std::cmp_less(running.size(), engine.sessions)) {
            const EntryPtr e = fifo.front();
            std::string id = e->next_id.empty() ? sup.new_id() : e->next_id;
            p::Generate g = e->request;
            g.id = id;
            if (!sup.send(id, p::serialize(p::Request{g}), generate_sink(e, id))) {
                e->next_id = id;
                break;
            }
            fifo.pop_front();
            e->next_id.clear();
            e->engine_id = std::move(id);
            e->phase = Entry::Phase::sent;
            e->queue_ms = std::chrono::duration<double, std::milli>(Clock::now() - e->arrival).count();
            running.insert(e);
        }
    }

    EventSink count_sink(const EntryPtr& entry) {
        return [this, entry, id = entry->count_id](EngineEvent&& event) {
            const std::lock_guard lock(mutex);
            Entry& e = *entry;
            if (e.phase != Entry::Phase::counting || e.count_id != id) {
                return;  // removed meanwhile
            }
            if (const auto* f = std::get_if<p::FinalEvent>(&event)) {
                if (e.command) {
                    end_waiting(e, *f);  // as the engine sent it
                } else if (f->finish_reason == p::FinishReason::done) {
                    e.prompt_tokens = f->prompt_tokens;
                    if (e.outside) {
                        end_waiting(e, Counted{f->prompt_tokens, f->cached_tokens});
                    } else {
                        e.phase = Entry::Phase::counted;
                        push(e, Counted{f->prompt_tokens, f->cached_tokens});
                    }
                } else if (f->error && f->error->code == p::ErrorCode::context_length_exceeded) {
                    Failure x = failure(Failure::Kind::context_length_exceeded);
                    x.prompt_tokens = f->prompt_tokens;
                    end_waiting(e, x);
                } else {
                    end_waiting(e, *f);
                }
            } else if (std::holds_alternative<EngineEnded>(event)) {
                if (e.retried || !e.fixed_id.empty()) {  // a render check's Entry died with the engine
                    end_waiting(e, failure(Failure::Kind::engine_restarting));
                } else {
                    e.retried = true;
                    e.phase = Entry::Phase::parked;  // counted again after the next ready
                }
            }
            dispatch();
        };
    }

    // The line of a count (a generate's or count()'s) or a command, with `id`.
    static std::string outside_line(const Entry& e, std::string id) {
        if (!e.command) {
            return p::serialize(p::Request{p::Count{std::move(id), e.request.prompt}});
        }
        p::Request r = *e.command;
        std::visit([&](auto& x) { x.id = std::move(id); }, r);
        return p::serialize(r);
    }

    // A sent generate back into the FIFO by its arrival.
    void requeue(const EntryPtr& entry) {
        const auto at = std::find_if(fifo.begin(), fifo.end(), [&](const EntryPtr& x) { return x->seq > entry->seq; });
        fifo.insert(at, entry);
    }

    EventSink generate_sink(const EntryPtr& entry, std::string id) {
        return [this, entry, id = std::move(id)](EngineEvent&& event) {
            EngineObserver observer;
            if (!std::holds_alternative<p::TokenEvent>(event)) {
                const std::lock_guard lock(mutex);
                if (entry->phase == Entry::Phase::sent && entry->engine_id == id) {
                    observer = entry->observer;
                }
            }
            if (observer) {  // dropped or not: the cache record does not depend on the client
                observer(event);
            }
            on_generate_event(entry, id, std::move(event));
        };
    }

    void on_generate_event(const EntryPtr& entry, const std::string& id, EngineEvent&& event) {
        const std::lock_guard lock(mutex);
        Entry& e = *entry;
        if (e.phase != Entry::Phase::sent || e.engine_id != id) {
            return;
        }
        const bool dropped = e.cancel_sent || e.closed;
        if (const auto* f = std::get_if<p::FinalEvent>(&event)) {
            running.erase(entry);
            if (!dropped && f->error && f->error->code == p::ErrorCode::unsupported_grammar && e.request.grammar) {
                // Refused at arrival, before admission: the same prompt again without grammar, at its place by
                // arrival, with no new count and the engine-end retry budget untouched.
                e.request.grammar.reset();
                e.phase = Entry::Phase::counted;
                e.next_id = sup.new_id();
                log.warning(
                    "grammar_fallback",
                    f->error->message,
                    {{"id", e.engine_id}, {"new_id", e.next_id}, {"reason", "unsupported_grammar"}});
                requeue(entry);
                dispatch();
                return;
            }
            e.phase = Entry::Phase::done;
            if (!dropped && e.render_check && info && info->prompt_cache &&
                (f->finish_reason == p::FinishReason::stop || f->finish_reason == p::FinishReason::length)) {
                holds[id] = Clock::now() + check_hold;  // before dispatch(): the next generate waits for the check
                e.check_due = true;
            }
            if (!dropped) {
                if (f->finish_reason == p::FinishReason::cancel) {  // a cancel the server did not ask for
                    push(e, failure(Failure::Kind::engine_restarting));
                } else {
                    push(e, *f);
                }
            }
            dispatch();
        } else if (const auto* end = std::get_if<EngineEnded>(&event)) {
            running.erase(entry);
            if (dropped) {
                e.phase = Entry::Phase::done;
            } else if (!end->admitted && !e.retried) {
                e.retried = true;
                e.phase = Entry::Phase::counted;
                e.next_id = sup.new_id();
                log.warning(
                    "requeued",
                    "the engine ended before admitting the request; it is sent again",
                    {{"id", e.engine_id}, {"new_id", e.next_id}});
                requeue(entry);
            } else {
                e.phase = Entry::Phase::done;
                push(e, failure(Failure::Kind::engine_restarting));
            }
            dispatch();
        } else if (!dropped) {
            if (const auto* progress = std::get_if<p::ProgressEvent>(&event)) {
                push(e, *progress);
            } else if (const auto* token = std::get_if<p::TokenEvent>(&event)) {
                push(e, *token);
            }
        }
    }

    // Disconnect and queue timeout, for next(), count() and command(); the lock is released around gone().
    void check(std::unique_lock<std::mutex>& lock, Entry& e, Clock::time_point now) {
        if (!e.cancelled && e.disconnect != nullptr) {
            lock.unlock();
            const bool gone = e.disconnect->gone();
            lock.lock();
            if (gone) {
                cancel(e);
            }
        }
        if (!e.cancelled && e.waiting() && o.queue_timeout.count() > 0 && now >= e.arrival + o.queue_timeout) {
            end_waiting(e, failure(Failure::Kind::queue_timeout));
            dispatch();
        }
        if (const auto h = earliest_hold(); h && *h <= now) {
            dispatch();  // a hold ran out: no timer thread, the waiting Requests' own loops release it
        }
    }
    std::optional<Clock::time_point> earliest_hold() const {
        if (holds.empty()) {
            return std::nullopt;
        }
        return std::min_element(
                   holds.begin(), holds.end(), [](const auto& a, const auto& b) { return a.second < b.second; })
            ->second;
    }
    void release_hold(Entry& e) {
        e.check_due = false;
        if (holds.erase(e.engine_id) > 0) {
            dispatch();
        }
    }
    Clock::time_point wake_at(const Entry& e, Clock::time_point now, Clock::time_point due) const {
        Clock::time_point at = std::min(now + disconnect_poll, due);
        if (e.waiting() && o.queue_timeout.count() > 0) {
            at = std::min(at, e.arrival + o.queue_timeout);
        }
        if (const auto h = earliest_hold(); h && e.waiting()) {
            at = std::min(at, *h);
        }
        return at;
    }

    RequestEvent next(Entry& e) {
        std::unique_lock lock(mutex);
        if (e.ended) {
            throw std::logic_error("Handle::next after the Request ended");
        }
        const ms interval = e.stream ? o.stream_keepalive : o.nonstream_keepalive;
        for (;;) {
            const auto now = Clock::now();
            check(lock, e, now);
            if (e.access != nullptr) {
                if (e.queue_ms) {
                    e.access->queue_ms = e.queue_ms;
                }
                if (!e.engine_id.empty()) {
                    e.access->id = e.engine_id;
                }
            }
            if (e.cancelled) {
                e.ended = true;
                return Disconnected{};
            }
            const bool ending_pending = !e.events.empty() && ending(e.events.front());
            if (!e.headers_sent && !ending_pending && ((e.stream && e.counted_seen) || now >= e.arrival + interval)) {
                e.headers_sent = true;
                return HeadersDue{};
            }
            const bool keepalives = !e.stream || !e.output_started;
            const auto due = e.arrival + interval * (e.keepalives + 1);
            if (e.headers_sent && keepalives && now >= due) {
                e.keepalives = static_cast<int>((now - e.arrival) / interval);
                return KeepaliveDue{e.keepalives};
            }
            if (!e.events.empty()) {
                RequestEvent event = std::move(e.events.front());
                e.events.pop_front();
                if (std::holds_alternative<Counted>(event)) {
                    e.counted_seen = true;
                }
                e.ended = ending(event);
                return event;
            }
            const auto wake = (e.headers_sent && !keepalives) ? Clock::time_point::max() : due;
            e.cv.wait_until(lock, wake_at(e, now, wake));
        }
    }

    // count() and command(): sent when ready, waited for on the caller's thread. release: a render check's Request,
    // whose hold ends once the check is queued, so its line is sent before the generate the hold kept back.
    std::variant<Counted, Failure, p::FinalEvent, Disconnected> outside(
        const EntryPtr& entry, Entry* release = nullptr) {
        Entry& e = *entry;
        std::unique_lock lock(mutex);
        if (release != nullptr) {
            release->check_due = false;
            holds.erase(release->engine_id);
        }
        if (unavailable()) {
            dispatch();
            return failure(Failure::Kind::engine_restarting);
        }
        e.seq = ++seq;
        counts.push_back(entry);
        dispatch();
        for (;;) {
            const auto now = Clock::now();
            check(lock, e, now);
            if (e.cancelled) {
                return Disconnected{};
            }
            if (!e.events.empty()) {
                RequestEvent event = std::move(e.events.front());
                e.events.pop_front();
                if (auto* c = std::get_if<Counted>(&event)) {
                    return *c;
                }
                if (auto* f = std::get_if<Failure>(&event)) {
                    return *f;
                }
                if (auto* f = std::get_if<p::FinalEvent>(&event)) {
                    return std::move(*f);
                }
                continue;
            }
            e.cv.wait_until(lock, wake_at(e, now, Clock::time_point::max()));
        }
    }
};

// ---- Handle ----

Handle::Handle(std::shared_ptr<Entry> entry, Scheduler::Impl* scheduler) :
    entry_(std::move(entry)), scheduler_(scheduler) {}
Handle::Handle(Handle&& other) noexcept :
    entry_(std::move(other.entry_)), scheduler_(std::exchange(other.scheduler_, nullptr)) {}
Handle& Handle::operator=(Handle&& other) noexcept {
    if (this != &other) {
        decline_check();
        cancel();
        entry_ = std::move(other.entry_);
        scheduler_ = std::exchange(other.scheduler_, nullptr);
    }
    return *this;
}
Handle::~Handle() {
    decline_check();
    cancel();
}

RequestEvent Handle::next() { return scheduler_->next(*entry_); }

void Handle::output_started() {
    const std::lock_guard lock(scheduler_->mutex);
    entry_->output_started = true;
}

void Handle::cancel() {
    if (!entry_ || scheduler_ == nullptr) {
        return;
    }
    const std::lock_guard lock(scheduler_->mutex);
    scheduler_->cancel(*entry_);
}

std::optional<std::int64_t> Handle::prompt_tokens() const {
    const std::lock_guard lock(scheduler_->mutex);
    return entry_->prompt_tokens;
}

bool Handle::check_due() const {
    const std::lock_guard lock(scheduler_->mutex);
    return entry_->check_due;
}

std::variant<protocol::FinalEvent, Failure, Disconnected> Handle::check_render(protocol::CheckRender check) {
    auto e = std::make_shared<Entry>();
    e->outside = true;
    {
        const std::lock_guard lock(scheduler_->mutex);
        e->fixed_id = entry_->engine_id;
    }
    check.id = e->fixed_id;
    e->command = p::Request{std::move(check)};
    e->arrival = Clock::now();
    auto result = scheduler_->outside(e, entry_.get());
    {
        const std::lock_guard lock(scheduler_->mutex);
        scheduler_->remove_waiting(*e);
        e->phase = Entry::Phase::done;  // a late final is ignored
    }
    if (auto* f = std::get_if<p::FinalEvent>(&result)) {
        return std::move(*f);
    }
    if (auto* f = std::get_if<Failure>(&result)) {
        return *f;
    }
    return Disconnected{};
}

void Handle::decline_check() {
    if (!entry_ || scheduler_ == nullptr) {
        return;
    }
    const std::lock_guard lock(scheduler_->mutex);
    scheduler_->release_hold(*entry_);
}

// ---- Scheduler ----

Scheduler::Scheduler(SchedulerOptions options, Supervisor& supervisor, Log& log) :
    impl_(std::make_unique<Impl>(options, supervisor, log)) {}
Scheduler::~Scheduler() = default;

Handle Scheduler::submit(protocol::Generate request, const SubmitOptions& options) {
    auto e = std::make_shared<Handle::Entry>();
    e->stream = options.stream;
    e->request = std::move(request);
    e->request.id.clear();
    e->disconnect = options.disconnect;
    e->access = options.access;
    e->observer = options.observer;
    e->render_check = options.render_check;
    e->arrival = Clock::now();
    const std::lock_guard lock(impl_->mutex);
    e->seq = ++impl_->seq;
    if (impl_->unavailable()) {
        e->phase = Handle::Entry::Phase::done;
        impl_->push(*e, impl_->failure(Failure::Kind::engine_restarting));
    } else if (std::cmp_greater_equal(impl_->fifo.size(), impl_->o.queue_max)) {
        e->phase = Handle::Entry::Phase::done;
        impl_->push(*e, impl_->failure(Failure::Kind::queue_full));
    } else {
        impl_->fifo.push_back(e);
        impl_->dispatch();
    }
    return {std::move(e), impl_.get()};
}

std::variant<Counted, Failure, protocol::FinalEvent, Disconnected> Scheduler::count(
    protocol::Prompt prompt, DisconnectSignal* disconnect) {
    auto e = std::make_shared<Handle::Entry>();
    e->outside = true;
    e->request.prompt = std::move(prompt);
    e->disconnect = disconnect;
    e->arrival = Clock::now();
    auto result = impl_->outside(e);
    const std::lock_guard lock(impl_->mutex);
    impl_->remove_waiting(*e);
    e->phase = Handle::Entry::Phase::done;  // a late final is ignored
    return result;
}

std::variant<protocol::FinalEvent, Failure, Disconnected> Scheduler::command(
    protocol::Request command, DisconnectSignal* disconnect) {
    if (std::holds_alternative<p::Generate>(command) || std::holds_alternative<p::Score>(command) ||
        std::holds_alternative<p::Count>(command) || std::holds_alternative<p::Cancel>(command)) {
        throw std::invalid_argument("Scheduler::command: not a Prompt Cache command");
    }
    auto e = std::make_shared<Handle::Entry>();
    e->outside = true;
    e->command = std::move(command);
    e->disconnect = disconnect;
    e->arrival = Clock::now();
    auto result = impl_->outside(e);
    {
        const std::lock_guard lock(impl_->mutex);
        impl_->remove_waiting(*e);
        e->phase = Handle::Entry::Phase::done;  // a late final is ignored
    }
    if (auto* f = std::get_if<p::FinalEvent>(&result)) {
        return std::move(*f);
    }
    if (auto* f = std::get_if<Failure>(&result)) {
        return *f;
    }
    if (std::holds_alternative<Disconnected>(result)) {
        return Disconnected{};
    }
    throw std::logic_error("Scheduler::command: a command was counted");
}

void Scheduler::on_engine_state(EngineState state, const EngineInfo* info) {
    const std::lock_guard lock(impl_->mutex);
    impl_->state = state;
    if (state != EngineState::ready) {
        impl_->holds.clear();  // an old engine's holds mean nothing
    }
    if (state == EngineState::ready && info != nullptr) {
        impl_->info = *info;
    }
    impl_->dispatch();
}

void Scheduler::add_routes(Router& router) {
    router.add("GET", "/health", [this](const Request&, Response& response) {
        nlohmann::ordered_json body;
        int status = 503;
        {
            const std::lock_guard lock(impl_->mutex);
            const char* name = "starting";
            switch (impl_->state) {
                case EngineState::starting: name = "starting"; break;
                case EngineState::ready:
                    name = "ready";
                    status = 200;
                    break;
                case EngineState::restarting: name = "restarting"; break;
                case EngineState::failed:
                case EngineState::stopped: name = "failed"; break;
            }
            body["status"] = name;
            body["sessions"] = impl_->info ? impl_->info->sessions : 0;
            body["running"] = impl_->running.size();
            body["queued"] = impl_->fifo.size();
        }
        response.send(status, "application/json", body.dump());
    });
}

void Scheduler::begin_shutdown() {
    const std::lock_guard lock(impl_->mutex);
    impl_->shutting_down = true;
}

Scheduler::Active Scheduler::active() const {
    const std::lock_guard lock(impl_->mutex);
    return {impl_->running.size(), impl_->fifo.size() + impl_->counts.size()};
}

std::size_t Scheduler::fail_all() {
    const std::lock_guard lock(impl_->mutex);
    const Failure f = impl_->failure(Failure::Kind::engine_restarting);
    impl_->holds.clear();
    for (const auto& e : impl_->fifo) {
        e->phase = Handle::Entry::Phase::done;
        impl_->push(*e, f);
    }
    impl_->fifo.clear();
    for (const auto& e : impl_->counts) {
        e->phase = Handle::Entry::Phase::done;
        impl_->push(*e, f);
    }
    impl_->counts.clear();
    std::size_t cancelled = 0;
    for (const auto& e : impl_->running) {
        if (e->cancel_sent || e->closed) {
            continue;
        }
        e->cancel_sent = true;
        impl_->sup.cancel(e->engine_id);
        impl_->push(*e, f);
        ++cancelled;
    }
    return cancelled;
}

// ---- errors ----

ErrorReply error_for(const Failure& failure) {
    ErrorReply r;
    r.headers = {{"Retry-After", "10"}};
    switch (failure.kind) {
        case Failure::Kind::queue_full:
            r.status = 429;
            r.type = "requests";
            r.code = "rate_limit_exceeded";
            r.message =
                "The server's queue is full (queue.max " + std::to_string(failure.queue_max) + "); retry later.";
            break;
        case Failure::Kind::queue_timeout: {
            std::ostringstream t;
            t << failure.queue_timeout_s;
            r.status = 503;
            r.type = "server_error";
            r.code = "server_is_overloaded";
            r.message = "Waited longer than queue.timeout_s (" + t.str() + " s) in the server's queue; retry later.";
            break;
        }
        case Failure::Kind::engine_restarting:
            r.status = 503;
            r.type = "server_error";
            r.code = "engine_restarting";
            r.message = "The engine is restarting; retry later.";
            break;
        case Failure::Kind::context_length_exceeded:
            throw std::logic_error("error_for: context_length_exceeded is GENERATION's");
    }
    return r;
}

void send_error(Response& response, const ErrorReply& reply) {
    error_response(
        response,
        reply.status,
        reply.type,
        reply.code,
        reply.param ? std::optional<std::string_view>(*reply.param) : std::nullopt,
        reply.message,
        reply.headers);
}

}  // namespace ttiom::server
