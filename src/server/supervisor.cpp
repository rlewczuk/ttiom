// SPDX-License-Identifier: Apache-2.0

#include "server/supervisor.hpp"

#include <fcntl.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/eventfd.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <sstream>
#include <system_error>
#include <thread>
#include <utility>

#include "server/engine_child.hpp"
#include "ttiom/protocol/line_splitter.hpp"
#include "ttiom/protocol/request.hpp"

namespace ttiom::server {

namespace p = ttiom::protocol;
using nlohmann::ordered_json;
using Clock = std::chrono::steady_clock;

namespace {

constexpr std::size_t max_line_bytes = 1u << 20;        // both output pipes (spec § Pipes and input hygiene)
constexpr std::chrono::milliseconds stderr_settle{50};  // the stdout reader's wait for stderr before a final
constexpr std::size_t bad_text_bytes = 256;
constexpr std::int64_t default_step_timeout_ms = 120'000;

int make_eventfd() {
    const int fd = ::eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
    if (fd < 0) {
        throw std::system_error(errno, std::generic_category(), "eventfd");
    }
    return fd;
}
void signal_fd(int fd) {
    const std::uint64_t one = 1;
    (void)!::write(fd, &one, sizeof one);
}
void clear_fd(int fd) {
    std::uint64_t n = 0;
    (void)!::read(fd, &n, sizeof n);
}

int timeout_ms(Clock::time_point now, std::optional<Clock::time_point> deadline) {
    if (!deadline) {
        return -1;
    }
    if (*deadline <= now) {
        return 0;
    }
    return static_cast<int>(
        std::min<long long>(std::chrono::ceil<std::chrono::milliseconds>(*deadline - now).count(), 24LL * 3600 * 1000));
}

void earliest(std::optional<Clock::time_point>& d, Clock::time_point t) { d = d ? std::min(*d, t) : t; }

double ms_since(Clock::time_point from, Clock::time_point to) {
    return std::round(std::chrono::duration<double, std::milli>(to - from).count() * 10) / 10;
}

// Writes all of text to a non-blocking fd, waiting in poll with `abandon`; false on EPIPE or abandon.
bool write_all(int fd, std::string_view text, int abandon) {
    while (!text.empty()) {
        const ssize_t n = ::write(fd, text.data(), text.size());
        if (n >= 0) {
            text.remove_prefix(static_cast<std::size_t>(n));
            continue;
        }
        if (errno == EINTR) {
            continue;
        }
        if (errno != EAGAIN) {
            return false;
        }
        std::array<pollfd, 2> p{pollfd{fd, POLLOUT, 0}, pollfd{abandon, POLLIN, 0}};
        if (::poll(p.data(), p.size(), -1) < 0 && errno != EINTR) {
            return false;
        }
        if ((p[1].revents & POLLIN) != 0 || (p[0].revents & (POLLERR | POLLHUP)) != 0) {
            return false;
        }
    }
    return true;
}

bool courtesy(const p::FinalEvent& f, bool cancel_sent) {
    if (f.finish_reason == p::FinishReason::cancel) {
        return !cancel_sent;
    }
    if (f.finish_reason == p::FinishReason::error && f.error) {
        const auto c = f.error->code;
        return c == p::ErrorCode::startup_failed || c == p::ErrorCode::backend_error || c == p::ErrorCode::step_timeout;
    }
    return false;
}

}  // namespace

SupervisorOptions SupervisorOptions::from(const Config& c) {
    SupervisorOptions o;
    o.argv = c.get_strings("engine.command");
    if (const std::string file = c.get_string("engine.config"); !file.empty()) {
        o.argv.insert(o.argv.end(), {"--config", file});
    }
    for (const auto& s : c.get_strings("engine.set")) {
        o.argv.insert(o.argv.end(), {"--set", s});
    }
    o.reset_command = c.get_strings("engine.reset_command");
    const auto millis = [&](const char* key) { return ms(std::llround(c.get_number(key) * 1000)); };
    o.startup_timeout = millis("engine.startup_timeout_s");
    o.stop_timeout = millis("engine.stop_timeout_s");
    const std::string engine = c.get_string("log.engine");
    o.log_engine = engine == "all" ? EngineLog::all : engine == "off" ? EngineLog::off : EngineLog::warnings;
    o.traffic = c.get_string("log.traffic") == "all";
    return o;
}

// A pipe's bytes read and handled, so the stdout reader can wait for the stderr lines already written (a Request's
// cache_break before its final). Guarded by its own mutex: the read and its count are one step under it, so
// read + FIONREAD is every byte written so far.
struct ReadCount {
    std::mutex mutex;
    std::condition_variable cv;
    std::uint64_t read = 0, handled = 0;
    bool done = false;  // the reader has ended
};

// One engine process: its fds and pipe threads. The fields after the threads are guarded by Impl::mutex.
struct Child {
    pid_t pid = 0;
    int pidfd = -1, in = -1, out = -1, err = -1;
    int abandon = make_eventfd();  // stops the three threads after the drain
    std::thread out_thread, err_thread, in_thread;
    ReadCount err_count;

    std::deque<std::string> queue;
    std::condition_variable writer_cv;
    bool close_stdin = false, abandoned = false, out_eof = false, err_eof = false;
    std::optional<p::ConfigEvent> config;
    std::optional<p::ReadyEvent> ready;
    std::optional<std::int64_t> mismatch;  // the protocol of a config or ready that is not ours
    bool desync = false;
    Clock::time_point last_out{}, inflight_since{};

    Child() = default;
    Child(const Child&) = delete;
    Child& operator=(const Child&) = delete;
    ~Child() {
        for (int* fd : {&pidfd, &in, &out, &err, &abandon}) {
            child::close_fd(*fd);
        }
    }
};

struct Live {
    std::shared_ptr<EventSink> sink;
    bool admitted = false, cancel_sent = false;
    // A courtesy final came: the id ends as EngineEnded{false} with the process, after `restarting` (spec §
    // Interfaces).
    bool courtesy = false;
};

// The end of one child, as the control thread saw it.
struct End {
    bool persistent = false, reset = false, ready = false;
    Clock::time_point exit_at{}, ready_at{};
    std::chrono::system_clock::time_point exit_wall{};  // exit_at on the log's clock
};

struct Supervisor::Impl {
    SupervisorOptions o;
    Log& log;
    StateListener listener;
    std::string boot;
    std::atomic<std::uint64_t> counter{0};
    int wake = make_eventfd();  // the control thread's

    mutable std::mutex mutex;
    EngineState state = EngineState::starting;
    std::optional<EngineInfo> info;
    bool started = false, stopping = false;
    std::map<std::string, Live, std::less<>> live;
    Child* child = nullptr;  // the current one, owned by the control thread
    pid_t pid = 0;           // the current child until it is reaped
    std::thread control;
    std::mutex stop_mutex;

    Impl(SupervisorOptions options, Log& l, StateListener s) : o(std::move(options)), log(l), listener(std::move(s)) {
        const auto wall =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch());
        std::ostringstream hex;
        hex << std::hex << wall.count();
        boot = hex.str();
    }
    ~Impl() { child::close_fd(wake); }
    Impl(const Impl&) = delete;
    Impl& operator=(const Impl&) = delete;

    // ---- state ----

    void set_state(EngineState s, const EngineInfo* i = nullptr) {
        {
            const std::lock_guard lock(mutex);
            if (state == s) {
                return;
            }
            state = s;
        }
        if (listener) {
            listener(s, i);
        }
    }
    bool stop_requested() const {
        const std::lock_guard lock(mutex);
        return stopping;
    }

    // ---- logs ----

    // The one log line with engine text at any log.traffic: the protocol asks for bad lines to be logged
    // (docs/SERVER.md § Health and supervision, Desync), so it keeps their first bad_text_bytes.
    void bad_line(const char* stream, std::string_view text, std::string_view reason) {
        log.warning(
            "engine_bad_line",
            reason,
            {{"stream", stream}, {"text", std::string(text.substr(0, std::min(text.size(), bad_text_bytes)))}});
    }
    void traffic(const char* dir, std::string_view line) {
        if (o.traffic) {
            if (!line.empty() && line.back() == '\n') {
                line.remove_suffix(1);
            }
            log.always({{"type", "engine_traffic"}, {"dir", dir}, {"line", line}});
        }
    }
    void engine_event(ordered_json event) {
        const std::string type = event["type"].is_string() ? event["type"].get<std::string>() : "";
        if (o.log_engine == EngineLog::off ||
            (o.log_engine == EngineLog::warnings && type != "warning" && type != "error" && type != "fatal" &&
             type != "config" && type != "ready" && type != "cache_loaded")) {
            return;
        }
        const bool debug = type == "warning" && event.value("code", "") == "unknown_cancel";
        ordered_json line{{"type", "engine"}, {"event", std::move(event)}};
        if (debug) {
            log.write(Level::debug, std::move(line));
        } else {
            log.always(std::move(line));
        }
    }

    // ---- pipe threads ----

    template <typename Handle>
    void read_loop(Child& c, int fd, bool& eof, Handle handle, ReadCount* count = nullptr) {
        struct Done {
            ReadCount* count;
            ~Done() {
                if (count != nullptr) {
                    const std::lock_guard lock(count->mutex);
                    count->done = true;
                    count->cv.notify_all();
                }
            }
        } done{count};
        p::LineSplitter splitter(max_line_bytes);
        std::vector<p::Line> lines;
        std::vector<char> buf(65536);
        for (;;) {
            std::array<pollfd, 2> pf{pollfd{fd, POLLIN, 0}, pollfd{c.abandon, POLLIN, 0}};
            if (::poll(pf.data(), pf.size(), -1) < 0) {
                if (errno == EINTR) {
                    continue;
                }
                break;
            }
            if ((pf[1].revents & POLLIN) != 0) {
                return;
            }
            ssize_t n = 0;
            if (count != nullptr) {
                const std::lock_guard lock(count->mutex);
                n = ::read(fd, buf.data(), buf.size());
                count->read += n > 0 ? static_cast<std::uint64_t>(n) : 0;
            } else {
                n = ::read(fd, buf.data(), buf.size());
            }
            if (n < 0 && (errno == EINTR || errno == EAGAIN)) {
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
            for (const p::Line& line : lines) {
                handle(line);
            }
            if (count != nullptr) {  // a partial trailing line counts as handled once pushed into the splitter
                const std::lock_guard lock(count->mutex);
                count->handled = count->read;
                count->cv.notify_all();
            }
            if (n <= 0) {
                break;
            }
        }
        const std::lock_guard lock(mutex);
        eof = true;
        signal_fd(wake);
    }

    void on_stdout(Child& c, const p::Line& line) {
        bool desync = false;
        {
            const std::lock_guard lock(mutex);
            c.last_out = Clock::now();
            desync = c.desync;
        }
        traffic("out", line.text);
        // engine_unrouted lines carry no text: engine lines may hold token text, which is logged only by
        // engine_traffic above (log.traffic all).
        if (desync) {  // the engine's output is no longer trusted: its live ids end with the process
            log.write(Level::debug, {{"type", "engine_unrouted"}, {"cause", "desync"}});
            return;
        }
        if (line.truncated) {
            bad_line("stdout", line.text, "over " + std::to_string(max_line_bytes) + " bytes");
            return;
        }
        auto parsed = p::parse_event(line.text);
        if (const auto* bad = std::get_if<p::BadLine>(&parsed)) {
            bad_line("stdout", line.text, bad->message);
            return;
        }
        auto& event = std::get<p::Event>(parsed);
        if (auto* f = std::get_if<p::FinalEvent>(&event)) {
            settle_stderr(c);
            route_final(std::move(*f));
        } else if (auto* pr = std::get_if<p::ProgressEvent>(&event)) {
            const std::string id = pr->id;
            route(id, std::move(*pr), true);
        } else if (auto* t = std::get_if<p::TokenEvent>(&event)) {
            const std::string id = t->id;
            route(id, std::move(*t), false);
        } else {
            log.write(Level::debug, {{"type", "engine_unrouted"}, {"cause", "unrouted"}});
        }
    }

    // Lets the stderr reader handle every stderr byte already written, so an id's cache_break is routed before its
    // final: at most stderr_settle, and no wait when nothing is pending. One that comes later is engine_unknown_id.
    static void settle_stderr(Child& c) {
        ReadCount& k = c.err_count;
        std::unique_lock lock(k.mutex);
        int pending = 0;
        if (::ioctl(c.err, FIONREAD, &pending) < 0) {
            pending = 0;
        }
        const std::uint64_t target = k.read + static_cast<std::uint64_t>(std::max(pending, 0));
        k.cv.wait_for(lock, stderr_settle, [&] { return k.done || k.handled >= target; });
    }

    void route(const std::string& id, EngineEvent&& event, bool admit) {
        std::shared_ptr<EventSink> sink;
        {
            const std::lock_guard lock(mutex);
            const auto it = live.find(id);
            if (it != live.end()) {
                it->second.admitted = it->second.admitted || admit;
                sink = it->second.sink;
            }
        }
        if (!sink) {
            log.write(Level::debug, {{"type", "engine_unknown_id"}, {"id", id}});
            return;
        }
        (*sink)(std::move(event));
    }

    void route_final(p::FinalEvent&& f) {
        std::shared_ptr<EventSink> sink;
        {
            const std::lock_guard lock(mutex);
            const auto it = live.find(f.id);
            if (it == live.end() || it->second.courtesy) {
                log.write(Level::debug, {{"type", "engine_unknown_id"}, {"id", f.id}});
                return;
            }
            if (!it->second.admitted && courtesy(f, it->second.cancel_sent)) {
                it->second.courtesy = true;  // the engine is exiting: run_child ends the id after `restarting`
                return;
            }
            sink = std::move(it->second.sink);
            live.erase(it);
        }
        (*sink)(std::move(f));
    }

    void on_stderr(Child& c, const p::Line& line) {
        traffic("err", line.text);
        if (line.truncated) {
            bad_line("stderr", line.text, "over " + std::to_string(max_line_bytes) + " bytes");
            return;
        }
        // Text that is not JSON is a wrapper's or a runtime's message (device-run: lines), not a bad event line. Only
        // is_discarded is read here; parse_event below caps the depth of what is used.
        ordered_json object = ordered_json::parse(line.text, nullptr, false);
        if (object.is_discarded()) {
            if (o.log_engine != EngineLog::off) {
                log.always({{"type", "engine"}, {"text", line.text}});
            }
            return;
        }
        auto parsed = p::parse_event(line.text);
        if (const auto* bad = std::get_if<p::BadLine>(&parsed)) {
            bad_line("stderr", line.text, bad->message);
            return;
        }
        auto& event = std::get<p::Event>(parsed);
        if (auto* b = std::get_if<p::CacheBreakEvent>(&event)) {
            // Routed as progress is, and never an engine line: its before and after are prompt text.
            const std::string id = b->id;
            route(id, std::move(*b), false);
            return;
        }
        {
            const std::lock_guard lock(mutex);
            if (const auto* config = std::get_if<p::ConfigEvent>(&event)) {
                c.config = *config;
                if (config->protocol != p::version) {
                    c.mismatch = config->protocol;
                }
                signal_fd(wake);
            } else if (const auto* ready = std::get_if<p::ReadyEvent>(&event)) {
                if (ready->protocol != p::version) {
                    c.mismatch = ready->protocol;
                } else {
                    c.ready = *ready;
                }
                signal_fd(wake);
            } else if (const auto* error = std::get_if<p::ErrorEvent>(&event); error != nullptr && !error->id) {
                c.desync = true;
                signal_fd(wake);
            }
        }
        if (const auto* error = std::get_if<p::ErrorEvent>(&event); error != nullptr && !error->id) {
            log.warning("engine_desync", "an engine error without an id: " + error->message);
        }
        engine_event(std::move(object));
    }

    void write_loop(Child& c) {
        std::unique_lock lock(mutex);
        for (;;) {
            c.writer_cv.wait(lock, [&] { return c.abandoned || c.close_stdin || !c.queue.empty(); });
            if (c.abandoned) {
                return;
            }
            if (c.queue.empty()) {
                child::close_fd(c.in);
                return;
            }
            const std::string line = std::move(c.queue.front());
            c.queue.pop_front();
            lock.unlock();
            traffic("in", line);
            const bool ok = write_all(c.in, line, c.abandon);
            lock.lock();
            if (!ok) {  // the engine has gone: what is queued is ended with it
                c.queue.clear();
                return;
            }
        }
    }

    // ---- the control thread ----

    void run() {
        if (listener) {
            listener(EngineState::starting, nullptr);
        }
        int n = 0;  // unrequested ends since the engine was last ready for healthy_reset
        for (int attempt = 1;; ++attempt) {
            if (stop_requested()) {
                break;
            }
            const End end = run_child(attempt);
            if (end.persistent) {
                wait_for_stop();
                break;
            }
            const bool stop = stop_requested();
            const bool reset = end.reset && run_reset();
            if (stop) {
                break;
            }
            if (end.ready && end.exit_at - end.ready_at >= o.healthy_reset) {
                n = 0;
            }
            const auto delay = std::min<ms>(o.backoff_base * (1LL << std::min(n, 40)), o.backoff_cap);
            ++n;
            log.write(Level::info, {{"type", "restart"}, {"delay_ms", delay.count()}, {"reset", reset}});
            if (!sleep_until(end.exit_at + delay)) {
                break;
            }
        }
        set_state(EngineState::stopped);
    }

    // False when stop() came first.
    bool sleep_until(Clock::time_point t) {
        for (;;) {
            if (stop_requested()) {
                return false;
            }
            const auto now = Clock::now();
            if (now >= t) {
                return true;
            }
            pollfd pf{wake, POLLIN, 0};
            if (::poll(&pf, 1, timeout_ms(now, t)) > 0) {
                clear_fd(wake);
            }
        }
    }
    void wait_for_stop() {
        while (sleep_until(Clock::time_point::max())) {
        }
    }

    // A persistent error: state failed, the error logged once.
    void fail(const char* code, const std::string& message) {
        log.error(code, message);
        set_state(EngineState::failed);
    }

    // A system error before the engine ran (fds, fork, pidfd, threads): transient, retried after the backoff.
    End spawn_failed(const std::system_error& e) {
        log.warning("engine_spawn_failed", e.what());
        set_state(EngineState::restarting);
        End end;
        end.exit_at = Clock::now();
        end.exit_wall = std::chrono::system_clock::now();
        return end;
    }

    End run_child(int attempt) {
        End end;
        std::unique_ptr<Child> c;
        // The child's ends of its pipes, closed once spawn has given them to it (or on a throw).
        struct ChildEnds {
            int in = -1, out = -1, err = -1;
            ChildEnds() = default;
            ChildEnds(const ChildEnds&) = delete;
            ChildEnds& operator=(const ChildEnds&) = delete;
            ~ChildEnds() { close(); }
            void close() {
                for (int* fd : {&in, &out, &err}) {
                    child::close_fd(*fd);
                }
            }
        } ends;
        child::Spawned s;
        Clock::time_point forked;
        try {
            c = std::make_unique<Child>();
            const child::Pipe in = child::make_pipe();
            c->in = in.write;
            ends.in = in.read;
            const child::Pipe out = child::make_pipe();
            c->out = out.read;
            ends.out = out.write;
            const child::Pipe err = child::make_pipe();
            c->err = err.read;
            ends.err = err.write;
            if (::fcntl(c->out, F_SETPIPE_SZ, static_cast<int>(max_line_bytes)) < 0) {
                log.warning("engine_pipe_size", std::string("F_SETPIPE_SZ: ") + std::strerror(errno));
            }
            (void)::fcntl(c->in, F_SETFL, O_NONBLOCK);
            // The child's startup cannot begin before the fork, so engine_ready's ms, counted from here, covers
            // all of it; spawn() returns only after the exec, when the startup may already be under way.
            forked = Clock::now();
            s = child::spawn(o.argv, ends.in, ends.out, ends.err);
        } catch (const std::system_error& e) {
            return spawn_failed(e);
        }
        ends.close();  // the parent must not hold them: the child's exit is EOF on out and err
        if (s.exec_errno != 0) {
            fail(
                "engine_not_executable",
                "execvp " + (o.argv.empty() ? std::string() : o.argv[0]) + ": " + std::strerror(s.exec_errno));
            end.persistent = true;
            return end;
        }
        c->pid = s.pid;
        c->pidfd = s.pidfd;
        const auto spawned = Clock::now();  // the startup timeout counts from here, as from engine_start
        log.write(Level::info, {{"type", "engine_start"}, {"pid", s.pid}, {"argv", o.argv}, {"attempt", attempt}});
        Child& ch = *c;
        try {
            ch.out_thread = std::thread(
                [this, &ch] { read_loop(ch, ch.out, ch.out_eof, [&](const p::Line& l) { on_stdout(ch, l); }); });
            ch.err_thread = std::thread([this, &ch] {
                read_loop(ch, ch.err, ch.err_eof, [&](const p::Line& l) { on_stderr(ch, l); }, &ch.err_count);
            });
            ch.in_thread = std::thread([this, &ch] { write_loop(ch); });
        } catch (const std::system_error& e) {
            stop_threads(ch);
            (void)::kill(ch.pid, SIGKILL);  // nothing was sent to it yet; a reset follows the kill
            (void)::kill(-ch.pid, SIGKILL);
            (void)child::reap(ch.pidfd);
            ch.pidfd = -1;
            End failed = spawn_failed(e);
            failed.reset = true;
            return failed;
        }
        {
            const std::lock_guard lock(mutex);
            child = c.get();
            pid = c->pid;
            c->last_out = c->inflight_since = spawned;
        }

        const child::Status status = monitor(ch, forked, spawned, end);
        drain(ch, end.exit_at);
        std::map<std::string, Live, std::less<>> ended;
        {
            const std::lock_guard lock(mutex);
            ended.swap(live);
            child = nullptr;
        }
        // The line's t is after the drain; exit_t is the exit itself, which the backoff counts from.
        ordered_json exit{{"type", "engine_exit"}, {"pid", ch.pid}, {"exit_t", wall_seconds(end.exit_wall)}};
        if (status.signaled()) {
            exit["signal"] = child::signal_name(status.signal);
        } else {
            exit["exit"] = status.code;
        }
        exit["cause"] = cause_;
        exit["ended"] = ended.size();
        log.write(Level::info, std::move(exit));
        for (auto& [id, entry] : ended) {
            (*entry.sink)(EngineEnded{entry.admitted});
        }
        return end;
    }

    std::string cause_;  // of the current child's end; control thread only

    // Watches the child until it is reaped: its handshake, the kills and the stop sequence.
    child::Status monitor(Child& c, Clock::time_point forked, Clock::time_point spawned, End& end) {
        cause_.clear();
        std::optional<Clock::time_point> term_at, stop_at;
        bool killed = false;
        const auto kill = [&](int sig) {
            (void)::kill(-c.pid, sig);
            log.write(
                Level::info,
                {{"type", "engine_kill"}, {"pid", c.pid}, {"signal", child::signal_name(sig)}, {"cause", cause_}});
            if (sig == SIGKILL) {
                killed = true;
            } else {
                term_at = Clock::now();
            }
        };
        const auto fault = [&](const char* cause) {  // a transient failure decided here: kill
            cause_ = cause;
            if (!stop_at) {
                set_state(EngineState::restarting);
            }
            kill(SIGTERM);
        };
        for (;;) {
            std::optional<p::ReadyEvent> ready;
            std::optional<p::ConfigEvent> config;
            std::optional<std::int64_t> mismatch;
            bool desync = false, stop = false;
            std::size_t in_flight = 0;
            Clock::time_point busy_since;
            {
                const std::lock_guard lock(mutex);
                ready = c.ready;
                config = c.config;
                mismatch = c.mismatch;
                desync = c.desync;
                stop = stopping;
                in_flight = live.size();
                busy_since = std::max(c.last_out, c.inflight_since);
            }
            auto now = Clock::now();
            if (mismatch && cause_.empty()) {
                cause_ = "protocol_mismatch";
                end.persistent = true;
                fail(
                    "engine_protocol_mismatch",
                    "the engine speaks protocol " + std::to_string(*mismatch) + ", the server " +
                        std::to_string(p::version));
                kill(SIGTERM);
            }
            if (ready && !end.ready && cause_.empty() && !stop) {
                end.ready = true;
                end.ready_at = now;
                EngineInfo i;
                i.sessions = static_cast<int>(ready->sessions);
                i.context_length = static_cast<int>(ready->context_length);
                i.prompt_cache = ready->prompt_cache.has_value();
                i.step_timeout_ms =
                    config ? p::step_timeout_ms(*config).value_or(default_step_timeout_ms) : default_step_timeout_ms;
                i.max_line_bytes = config ? p::max_line_bytes(*config).value_or(p::default_max_line_bytes)
                                          : static_cast<std::int64_t>(p::default_max_line_bytes);
                {
                    const std::lock_guard lock(mutex);
                    info = i;
                }
                log.write(
                    Level::info,
                    {{"type", "engine_ready"},
                     {"pid", c.pid},
                     {"sessions", i.sessions},
                     {"context_length", i.context_length},
                     {"ms", ms_since(forked, now)}});
                set_state(EngineState::ready, &i);
            }
            if (desync && cause_.empty()) {
                fault("desync");
            }
            if (stop && !stop_at) {
                stop_at = now;
                if (cause_.empty()) {
                    cause_ = "stop";
                }
                const std::lock_guard lock(mutex);
                c.close_stdin = true;
                c.writer_cv.notify_all();
            }
            std::optional<Clock::time_point> next;
            if (cause_.empty() && !end.ready) {
                const auto at = spawned + o.startup_timeout;
                if (now >= at) {
                    fault("startup_timeout");
                } else {
                    earliest(next, at);
                }
            }
            if (cause_.empty() && end.ready && in_flight > 0) {
                std::int64_t step = default_step_timeout_ms;
                {
                    const std::lock_guard lock(mutex);
                    step = info ? info->step_timeout_ms : step;
                }
                const auto at = busy_since + ms(step) + o.liveness_margin;
                if (now >= at) {
                    fault("liveness");
                } else {
                    earliest(next, at);
                }
            }
            now = Clock::now();
            if (stop_at && !term_at) {
                if (now >= *stop_at + o.stop_timeout) {
                    kill(SIGTERM);
                } else {
                    earliest(next, *stop_at + o.stop_timeout);
                }
            }
            if (term_at && !killed) {
                if (now >= *term_at + o.stop_timeout) {
                    kill(SIGKILL);
                } else {
                    earliest(next, *term_at + o.stop_timeout);
                }
            }
            std::array<pollfd, 2> pf{pollfd{c.pidfd, POLLIN, 0}, pollfd{wake, POLLIN, 0}};
            if (::poll(pf.data(), pf.size(), timeout_ms(Clock::now(), next)) < 0 && errno != EINTR) {
                // Only ENOMEM is possible on these two fds: a moment's shortage, so wait a little and look again.
                log.warning("engine_poll", std::string("poll: ") + std::strerror(errno));
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
                continue;
            }
            if ((pf[1].revents & POLLIN) != 0) {
                clear_fd(wake);
            }
            if ((pf[0].revents & POLLIN) != 0) {
                break;
            }
        }
        const child::Status status = child::reap(c.pidfd);
        c.pidfd = -1;
        end.exit_at = Clock::now();
        end.exit_wall = std::chrono::system_clock::now();
        bool config_seen = false;
        {
            const std::lock_guard lock(mutex);
            config_seen = c.config.has_value();
            pid = 0;
        }
        if (stop_at) {
            end.reset = killed || (!status.signaled() && status.code >= 1 && status.code <= 127) ||
                        (status.signaled() && status.signal != SIGTERM);
            return status;
        }
        if (cause_.empty()) {
            cause_ = "crash";
        }
        if (!end.persistent && !status.signaled() && status.code == 2 && !end.ready) {
            end.persistent = true;
            fail("engine_bad_config", "the engine exited 2 (bad config) before ready");
        } else if (
            !end.persistent && !status.signaled() && !config_seen &&
            (status.code == 126 || status.code == 127 || status.code == 64)) {
            end.persistent = true;
            fail(
                "engine_not_executable",
                "the engine command exited " + std::to_string(status.code) + " before its config event");
        }
        if (!end.persistent) {
            set_state(EngineState::restarting);
            end.reset = term_at.has_value() || status.signaled() || status.code != 0;
        }
        return status;
    }

    // Reads both pipes to EOF for at most `drain` after the exit, then stops and joins the pipe threads.
    void drain(Child& c, Clock::time_point exit_at) {
        const auto deadline = exit_at + o.drain;
        for (;;) {
            {
                const std::lock_guard lock(mutex);
                if (c.out_eof && c.err_eof) {
                    break;
                }
            }
            const auto now = Clock::now();
            if (now >= deadline) {
                break;
            }
            pollfd pf{wake, POLLIN, 0};
            if (::poll(&pf, 1, timeout_ms(now, deadline)) > 0) {
                clear_fd(wake);
            }
        }
        stop_threads(c);
    }

    void stop_threads(Child& c) {
        {
            const std::lock_guard lock(mutex);
            c.abandoned = true;
            c.writer_cv.notify_all();
        }
        signal_fd(c.abandon);
        for (std::thread* t : {&c.out_thread, &c.err_thread, &c.in_thread}) {
            if (t->joinable()) {
                t->join();
            }
        }
    }

    // engine.reset_command; true when it ran.
    bool run_reset() {
        if (o.reset_command.empty()) {
            return false;
        }
        int devnull = ::open("/dev/null", O_RDONLY | O_CLOEXEC);
        child::Spawned s;
        try {
            s = child::spawn(o.reset_command, devnull, 2, 2);
        } catch (const std::system_error& e) {
            child::close_fd(devnull);
            log.warning("reset_failed", e.what());
            return true;
        }
        child::close_fd(devnull);
        if (s.exec_errno != 0) {
            log.warning("reset_failed", "execvp " + o.reset_command[0] + ": " + std::strerror(s.exec_errno));
            return true;
        }
        const bool exited = child::wait_exit(s.pidfd, o.reset_timeout);
        if (!exited) {
            (void)::kill(-s.pid, SIGKILL);
        }
        const child::Status status = child::reap(s.pidfd);
        if (!exited) {
            log.warning("reset_failed", "killed after " + std::to_string(o.reset_timeout.count()) + " ms");
        } else if (status.signaled() || status.code != 0) {
            log.warning(
                "reset_failed",
                status.signaled() ? "ended by " + child::signal_name(status.signal)
                                  : "exited " + std::to_string(status.code));
        }
        return true;
    }
};

Supervisor::Supervisor(SupervisorOptions options, Log& log, StateListener listener) :
    impl_(std::make_unique<Impl>(std::move(options), log, std::move(listener))) {
    // A write to an engine that has gone must be an EPIPE, not the server's death.
    (void)std::signal(SIGPIPE, SIG_IGN);
}

Supervisor::~Supervisor() { stop(); }

void Supervisor::start() {
    const std::lock_guard lock(impl_->mutex);
    if (impl_->started || impl_->stopping) {
        return;
    }
    impl_->started = true;
    impl_->control = std::thread([this] { impl_->run(); });
}

EngineState Supervisor::state() const {
    const std::lock_guard lock(impl_->mutex);
    return impl_->state;
}

std::optional<EngineInfo> Supervisor::info() const {
    const std::lock_guard lock(impl_->mutex);
    return impl_->info;
}

std::string Supervisor::new_id() { return impl_->boot + "-" + std::to_string(++impl_->counter); }

bool Supervisor::send(std::string id, std::string line, EventSink sink) {
    const std::lock_guard lock(impl_->mutex);
    Child* c = impl_->child;
    if (impl_->stopping || impl_->state != EngineState::ready || c == nullptr || impl_->live.contains(id)) {
        return false;
    }
    if (impl_->live.empty()) {
        c->inflight_since = Clock::now();
        signal_fd(impl_->wake);  // the liveness deadline starts
    }
    impl_->live.emplace(std::move(id), Live{std::make_shared<EventSink>(std::move(sink))});
    if (line.empty() || line.back() != '\n') {
        line += '\n';
    }
    c->queue.push_back(std::move(line));
    c->writer_cv.notify_all();
    return true;
}

void Supervisor::cancel(const std::string& id) {
    const std::lock_guard lock(impl_->mutex);
    const auto it = impl_->live.find(id);
    Child* c = impl_->child;
    if (it == impl_->live.end() || it->second.cancel_sent || it->second.courtesy || c == nullptr) {
        return;
    }
    it->second.cancel_sent = true;
    c->queue.push_back(p::serialize(p::Request{p::Cancel{id}}));
    c->writer_cv.notify_all();
}

std::size_t Supervisor::in_flight() const {
    const std::lock_guard lock(impl_->mutex);
    return impl_->live.size();
}

pid_t Supervisor::pid() const {
    const std::lock_guard lock(impl_->mutex);
    return impl_->pid;
}

void Supervisor::stop() {
    const std::lock_guard stop_lock(impl_->stop_mutex);
    {
        const std::lock_guard lock(impl_->mutex);
        impl_->stopping = true;
        if (!impl_->started) {
            impl_->state = EngineState::stopped;
            return;
        }
    }
    signal_fd(impl_->wake);
    if (impl_->control.joinable()) {
        impl_->control.join();
    }
}

}  // namespace ttiom::server
