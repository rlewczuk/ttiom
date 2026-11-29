// SPDX-License-Identifier: Apache-2.0

// ttiom::server::Supervisor over the fake engine (build/test/server/ttiom-fake-engine) and engine_wrapper.sh, one case
// per Acceptance Criterion of 003-SERVER/SUPERVISOR, named after its label. The test observes the listener, the sinks,
// the server log, /proc and marker files. Timing: lower bounds strictly (log times have ms resolution), upper bounds
// through slack() (TTIOM_TEST_TIMEOUT_FACTOR).

#include "server/supervisor.hpp"

#include <doctest/doctest.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <nlohmann/json.hpp>
#include <set>
#include <sstream>
#include <streambuf>
#include <string>
#include <thread>
#include <variant>
#include <vector>

#include "server/config.hpp"
#include "server/log.hpp"
#include "subprocess.hpp"
#include "temp_dir.hpp"
#include "test_client.hpp"
#include "ttiom/protocol/request.hpp"

using namespace std::chrono_literals;
using nlohmann::json;
using ttiom::server::EngineEnded;
using ttiom::server::EngineEvent;
using ttiom::server::EngineInfo;
using ttiom::server::EngineLog;
using ttiom::server::EngineState;
using ttiom::server::EventSink;
using ttiom::server::Level;
using ttiom::server::Log;
using ttiom::server::ms;
using ttiom::server::Supervisor;
using ttiom::server::SupervisorOptions;
using ttiom::test::TempDir;
using ttiom::test::server::slack;
using Clock = std::chrono::steady_clock;
namespace p = ttiom::protocol;

namespace {

const std::string wrapper = TTIOM_SOURCE_DIR "/test/server/engine_wrapper.sh";

std::string read_file(const std::string& path) {
    std::ifstream in(path);
    std::stringstream s;
    s << in.rdbuf();
    return s.str();
}
std::size_t lines_in(const std::string& path) {
    const std::string t = read_file(path);
    return static_cast<std::size_t>(std::count(t.begin(), t.end(), '\n'));
}

// The log's stream: appends under a lock, so the test may read it while the Supervisor's threads write.
class LogBuffer : public std::streambuf {
public:
    std::string text() const {
        const std::lock_guard lock(mutex_);
        return text_;
    }

protected:
    int overflow(int c) override {
        if (c != traits_type::eof()) {
            const std::lock_guard lock(mutex_);
            text_ += static_cast<char>(c);
        }
        return c;
    }
    std::streamsize xsputn(const char* s, std::streamsize n) override {
        const std::lock_guard lock(mutex_);
        text_.append(s, static_cast<std::size_t>(n));
        return n;
    }

private:
    mutable std::mutex mutex_;
    std::string text_;
};

struct Seen {
    EngineState state;
    std::optional<EngineInfo> info;
    Clock::time_point at;
};

struct Received {
    std::vector<EngineEvent> events;
    std::vector<Clock::time_point> at;
    bool done = false;
    std::size_t after_done = 0;  // events after the final or EngineEnded: must stay 0
};

// One Supervisor with its log, listener record and sinks.
class Harness {
public:
    explicit Harness(SupervisorOptions o, Level level = Level::info) :
        stream_(&buffer_), log_(stream_, level), sup_(std::move(o), log_, [this](EngineState s, const EngineInfo* i) {
            const std::lock_guard lock(mutex_);
            seen_.push_back({s, i != nullptr ? std::optional<EngineInfo>(*i) : std::nullopt, Clock::now()});
            cv_.notify_all();
        }) {}

    Supervisor& sup() { return sup_; }

    std::vector<Seen> seen() const {
        const std::lock_guard lock(mutex_);
        return seen_;
    }
    // Until the listener has seen `s` `n` times; REQUIREd within the timeout.
    void wait_state(EngineState s, std::size_t n = 1, std::chrono::duration<double> timeout = 5s) {
        std::unique_lock lock(mutex_);
        const bool ok = cv_.wait_for(lock, slack(timeout), [&] {
            return static_cast<std::size_t>(
                       std::count_if(seen_.begin(), seen_.end(), [&](const Seen& x) { return x.state == s; })) >= n;
        });
        REQUIRE_MESSAGE(ok, "state " << static_cast<int>(s) << " x" << n << " not seen");
    }
    bool saw(EngineState s) const {
        const auto v = seen();
        return std::any_of(v.begin(), v.end(), [&](const Seen& x) { return x.state == s; });
    }

    std::vector<json> logs(const std::string& type = "") const {
        std::vector<json> r;
        std::istringstream in(buffer_.text());
        for (std::string line; std::getline(in, line);) {
            json j = json::parse(line);
            if (type.empty() || j["type"] == type) {
                r.push_back(std::move(j));
            }
        }
        return r;
    }
    // Until `n` log lines of the type for which pred holds; REQUIREd within the timeout.
    std::vector<json> wait_logs(
        const std::string& type,
        std::size_t n = 1,
        std::chrono::duration<double> timeout = 5s,
        const std::function<bool(const json&)>& pred = {}) {
        const auto deadline = Clock::now() + slack(timeout);
        for (;;) {
            std::vector<json> r;
            for (json& j : logs(type)) {
                if (!pred || pred(j)) {
                    r.push_back(std::move(j));
                }
            }
            if (r.size() >= n) {
                return r;
            }
            REQUIRE_MESSAGE(Clock::now() < deadline, "log " << type << " x" << n << " not seen:\n" << buffer_.text());
            std::this_thread::sleep_for(5ms);
        }
    }
    std::string log_text() const { return buffer_.text(); }

    EventSink sink(const std::string& id) {
        return [this, id](EngineEvent&& e) {
            const std::lock_guard lock(mutex_);
            Received& r = received_[id];
            if (r.done) {
                ++r.after_done;
            }
            r.done = r.done || std::holds_alternative<p::FinalEvent>(e) || std::holds_alternative<EngineEnded>(e);
            r.events.push_back(std::move(e));
            r.at.push_back(Clock::now());
            cv_.notify_all();
        };
    }
    bool send(const std::string& id, const std::string& line) { return sup_.send(id, line, sink(id)); }
    Received received(const std::string& id) const {
        const std::lock_guard lock(mutex_);
        const auto it = received_.find(id);
        return it == received_.end() ? Received{} : it->second;
    }
    // Until the id's sink got n events (or its end, when n is 0); REQUIREd within the timeout.
    Received wait(const std::string& id, std::size_t n = 0, std::chrono::duration<double> timeout = 5s) {
        std::unique_lock lock(mutex_);
        const bool ok = cv_.wait_for(lock, slack(timeout), [&] {
            const Received& r = received_[id];
            return n == 0 ? r.done : r.events.size() >= n;
        });
        REQUIRE_MESSAGE(ok, "sink " << id << ": " << (n == 0 ? "no end" : "too few events"));
        return received_[id];
    }

private:
    LogBuffer buffer_;
    std::ostream stream_;
    Log log_;
    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::vector<Seen> seen_;
    std::map<std::string, Received> received_;
    Supervisor sup_;  // last: stopped and destroyed first
};

// Short durations for every case; a case sets what it tests.
SupervisorOptions options(const std::vector<std::string>& sets, std::vector<std::string> argv = {}) {
    SupervisorOptions o;
    o.argv = std::move(argv);
    o.argv.insert(o.argv.end(), {TTIOM_FAKE_ENGINE_BIN, "--fake-backend"});
    for (const auto& s : sets) {
        o.argv.insert(o.argv.end(), {"--set", s});
    }
    o.startup_timeout = 5000ms;
    o.stop_timeout = 200ms;
    o.backoff_base = 20ms;
    o.backoff_cap = 200ms;
    o.drain = 200ms;
    o.reset_timeout = 5000ms;
    return o;
}
std::string script(const json& s) { return "fake.script=" + s.dump(); }
std::vector<std::string> sh_wrapper(const std::vector<std::string>& args) {
    std::vector<std::string> a{"/bin/sh", wrapper};
    a.insert(a.end(), args.begin(), args.end());
    return a;
}
std::vector<std::string> marker_reset(const std::string& file) { return {"/bin/sh", "-c", "echo r >> " + file}; }

std::string generate(const std::string& id, const std::string& text, std::optional<std::int64_t> max_tokens = {}) {
    p::Generate g;
    g.id = id;
    g.prompt = p::Text{text};
    if (max_tokens) {
        g.max_tokens = max_tokens;
        g.ignore_eos = true;
    }
    return p::serialize(p::Request{g});
}
std::string count(const std::string& id) { return p::serialize(p::Request{p::Count{id, p::Text{"x"}}}); }

const p::FinalEvent* final_of(const Received& r) {
    return r.events.empty() ? nullptr : std::get_if<p::FinalEvent>(&r.events.back());
}
std::optional<bool> ended_of(const Received& r) {
    const auto* e = r.events.empty() ? nullptr : std::get_if<EngineEnded>(&r.events.back());
    return e != nullptr ? std::optional<bool>(e->admitted) : std::nullopt;
}
bool progressed(const Received& r) {
    return std::ranges::any_of(
        r.events, [](const EngineEvent& e) { return std::holds_alternative<p::ProgressEvent>(e); });
}

// The id's harness sink, which on EngineEnded first re-sends the Request as "<id>-requeued" (SCHEDULER's requeue once)
// and records whether send accepted it: 1, 0, or -1 when no EngineEnded came.
EventSink requeue_sink(Harness& h, const std::string& id, std::atomic<int>& resent) {
    return [&h, &resent, id, inner = h.sink(id)](EngineEvent&& e) {
        if (std::holds_alternative<EngineEnded>(e)) {
            const std::string again = id + "-requeued";
            resent = h.sup().send(again, generate(again, "beta"), h.sink(again)) ? 1 : 0;
        }
        inner(std::move(e));
    };
}

// The listener saw `restarting` no later than the id's last event (its EngineEnded or final).
void check_restarting_before(const Harness& h, const Received& r) {
    const auto seen = h.seen();
    const auto restarting =
        std::find_if(seen.begin(), seen.end(), [](const Seen& s) { return s.state == EngineState::restarting; });
    REQUIRE(restarting != seen.end());
    REQUIRE(!r.at.empty());
    CHECK(restarting->at <= r.at.back());
}

// Lowers RLIMIT_NOFILE so that exactly `extra` more fds can be opened: the holes below the highest open fd are filled
// with /dev/null first, as the kernel gives out the lowest free fd. restore() (or the destructor) undoes both.
class FdLimit {
public:
    explicit FdLimit(int extra) {
        REQUIRE(::getrlimit(RLIMIT_NOFILE, &old_) == 0);
        int top = 0;
        for (const auto& e : std::filesystem::directory_iterator("/proc/self/fd")) {
            top = std::max(top, std::stoi(e.path().filename().string()));
        }
        for (int fd = 0; fd <= top; ++fd) {
            if (::fcntl(fd, F_GETFD) < 0) {
                const int filler = ::open("/dev/null", O_RDONLY | O_CLOEXEC);
                REQUIRE(filler == fd);
                fillers_.push_back(filler);
            }
        }
        rlimit low = old_;
        low.rlim_cur = static_cast<rlim_t>(top) + 1 + static_cast<rlim_t>(extra);
        REQUIRE(::setrlimit(RLIMIT_NOFILE, &low) == 0);
    }
    ~FdLimit() { restore(); }
    FdLimit(const FdLimit&) = delete;
    FdLimit& operator=(const FdLimit&) = delete;
    void restore() {
        if (restored_) {
            return;
        }
        restored_ = true;
        (void)::setrlimit(RLIMIT_NOFILE, &old_);
        for (const int fd : fillers_) {
            ::close(fd);
        }
    }

private:
    rlimit old_{};
    std::vector<int> fillers_;
    bool restored_ = false;
};
std::size_t open_fds() {
    std::size_t n = 0;
    for ([[maybe_unused]] const auto& e : std::filesystem::directory_iterator("/proc/self/fd")) {
        ++n;
    }
    return n;
}

double t_of(const json& j) { return j["t"].get<double>(); }
double wall_now() { return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count(); }
double slack_s(double s) { return std::chrono::duration<double>(slack(std::chrono::duration<double>(s))).count(); }

// The transcript's request lines (type cancel, generate, …) of a fake run with fake.transcript.
std::vector<json> transcript_lines(const std::string& path) {
    std::vector<json> r;
    std::istringstream in(read_file(path));
    for (std::string line; std::getline(in, line);) {
        const json j = json::parse(line);
        if (j.contains("line")) {
            r.push_back(json::parse(j["line"].get<std::string>(), nullptr, false));
        }
    }
    return r;
}

}  // namespace

TEST_SUITE("supervisor") {
    TEST_CASE("Handshake") {
        TempDir dir;
        const std::string transcript = dir.path("t.jsonl");
        Harness h(options(
            {"sessions=2",
             "context_length=4096",
             "step_timeout_ms=777",
             "input.max_line_bytes=65536",
             "fake.transcript=" + transcript,
             script({{"startup", {{"ready_ms", 300}}}})}));
        CHECK(h.sup().state() == EngineState::starting);
        CHECK(!h.sup().info());
        h.sup().start();
        h.wait_logs("engine_start");
        CHECK(!h.send("early", generate("early", "hi")));
        h.wait_state(EngineState::ready);
        const auto seen = h.seen();
        REQUIRE(seen.size() == 2);
        CHECK(seen[0].state == EngineState::starting);
        CHECK(seen[1].state == EngineState::ready);
        REQUIRE(seen[1].info);
        const auto& seen_info = *seen[1].info;  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
        CHECK(seen_info.sessions == 2);
        CHECK(seen_info.context_length == 4096);
        const auto info_opt = h.sup().info();
        REQUIRE(info_opt);
        const auto& info = *info_opt;  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
        CHECK(info.sessions == 2);
        CHECK(info.context_length == 4096);
        CHECK(info.step_timeout_ms == 777);
        CHECK(info.max_line_bytes == 65536);
        CHECK(h.sup().pid() > 0);
        const auto start = h.logs("engine_start");
        REQUIRE(start.size() == 1);
        CHECK(start[0]["pid"] == h.sup().pid());
        CHECK(start[0]["attempt"] == 1);
        CHECK(start[0]["argv"][0] == TTIOM_FAKE_ENGINE_BIN);
        const auto ready = h.wait_logs("engine_ready");
        CHECK(ready[0]["sessions"] == 2);
        CHECK(ready[0]["context_length"] == 4096);
        // ms counts from before the fork, so it covers the fake's whole ready_ms at any load.
        CHECK(ready[0]["ms"].get<double>() >= 300);
        h.sup().stop();
        CHECK(transcript_lines(transcript).empty());  // the early send wrote nothing
        CHECK(h.received("early").events.empty());
    }

    TEST_CASE("Handshake: ready.prompt_cache") {
        for (const bool on : {false, true}) {
            CAPTURE(on);
            json startup = json::object();
            if (on) {
                startup["ready"] = {{"prompt_cache", {{"host_mib", 64}}}};
            }
            Harness h(options({script({{"startup", startup}})}));
            h.sup().start();
            h.wait_state(EngineState::ready);
            const auto info = h.sup().info();
            REQUIRE(info);
            CHECK(info->prompt_cache == on);  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
            h.sup().stop();
        }
    }

    TEST_CASE("Wrapper lines") {
        Harness h(options({}, sh_wrapper({"lines"})));
        h.sup().start();
        h.wait_state(EngineState::ready);
        h.sup().stop();
        const auto text = h.logs("engine");
        std::vector<std::string> device_run;
        for (const json& j : text) {
            if (j.contains("text")) {
                device_run.push_back(j["text"]);
            }
        }
        CHECK(
            device_run ==
            std::vector<std::string>{
                "device-run: wrapper line 1", "device-run: wrapper line 2", "device-run: wrapper line 3"});
        const auto bad = h.logs("warning");
        REQUIRE(bad.size() == 1);
        CHECK(bad[0]["code"] == "engine_bad_line");
        CHECK(bad[0]["stream"] == "stdout");
        CHECK(bad[0]["text"] == "wrapper text on stdout");
    }

    TEST_CASE("from(Config) argv") {
        const auto make = [](const std::vector<std::string>& sets) {
            ttiom::server::ConfigOptions co;
            co.server_dir = "/opt/ttiom-test/bin";
            ttiom::server::Config c(co);
            for (const auto& s : sets) {
                c.apply_set(s);
            }
            c.finish();
            return SupervisorOptions::from(c);
        };
        const SupervisorOptions d = make({});
        CHECK(d.argv == std::vector<std::string>{"/opt/ttiom-test/bin/ttiom"});
        CHECK(d.reset_command.empty());
        CHECK(d.startup_timeout == ms(600'000));
        CHECK(d.stop_timeout == ms(60'000));
        CHECK(d.log_engine == EngineLog::warnings);
        CHECK(!d.traffic);
        const SupervisorOptions o = make(
            {"engine.command=[\"/x/device-run\",\"--\",\"/x/ttiom\"]",
             "engine.config=/etc/engine.json",
             "engine.set=[\"a=1\",\"b=x y\"]",
             "engine.reset_command=[\"/x/reset\",\"-y\"]",
             "engine.startup_timeout_s=7.5",
             "engine.stop_timeout_s=3",
             "log.engine=all",
             "log.traffic=all"});
        CHECK(
            o.argv ==
            std::vector<std::string>{
                "/x/device-run", "--", "/x/ttiom", "--config", "/etc/engine.json", "--set", "a=1", "--set", "b=x y"});
        CHECK(o.reset_command == std::vector<std::string>{"/x/reset", "-y"});
        CHECK(o.startup_timeout == ms(7500));
        CHECK(o.stop_timeout == ms(3000));
        CHECK(o.log_engine == EngineLog::all);
        CHECK(o.traffic);
        CHECK(make({"log.engine=off", "log.traffic=http"}).log_engine == EngineLog::off);
        CHECK(!make({"log.traffic=http"}).traffic);
    }

    TEST_CASE("Child setup") {
        TempDir dir;
        const std::string status = dir.path("status");
        // A listening socket without SOCK_CLOEXEC: close_range must keep it from the engine.
        const int sock = ::socket(AF_INET, SOCK_STREAM, 0);
        REQUIRE(sock >= 0);
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        REQUIRE(::bind(sock, reinterpret_cast<sockaddr*>(&addr), sizeof addr) == 0);  // NOLINT: sockets API
        REQUIRE(::listen(sock, 1) == 0);
        const int high = ::fcntl(sock, F_DUPFD, 20);  // fds 0-3 are the child's own
        REQUIRE(high >= 20);
        Harness h(options({}, {TTIOM_EXEC_STATUS_BIN, status}));
        // The control thread inherits start()'s mask: the child must empty it.
        sigset_t usr1, old;
        sigemptyset(&usr1);
        sigaddset(&usr1, SIGUSR1);
        REQUIRE(::pthread_sigmask(SIG_BLOCK, &usr1, &old) == 0);
        h.sup().start();
        REQUIRE(::pthread_sigmask(SIG_SETMASK, &old, nullptr) == 0);
        h.wait_state(EngineState::ready);
        const pid_t pid = h.sup().pid();
        CHECK(::getpgid(pid) == pid);
        std::set<std::string> fds;
        for (const auto& e : std::filesystem::directory_iterator("/proc/" + std::to_string(pid) + "/fd")) {
            fds.insert(e.path().filename().string());
        }
        CHECK(fds == std::set<std::string>{"0", "1", "2"});
        std::map<std::string, std::string> fields;
        std::istringstream in(read_file(status));
        for (std::string line; std::getline(in, line);) {
            const auto colon = line.find(':');
            const auto value = line.find_first_not_of(" \t", colon + 1);
            if (colon != std::string::npos && value != std::string::npos) {
                fields[line.substr(0, colon)] = line.substr(value);
            }
        }
        CHECK(fields["SigBlk"] == "0000000000000000");
        const auto ignored = std::stoull(fields["SigIgn"], nullptr, 16);
        for (const int s : {SIGPIPE, SIGTERM, SIGINT}) {
            CAPTURE(s);
            CHECK((ignored & (1ULL << (s - 1))) == 0);
        }
        const int out = ::open(("/proc/" + std::to_string(pid) + "/fd/1").c_str(), O_WRONLY | O_NONBLOCK | O_CLOEXEC);
        REQUIRE(out >= 0);
        CHECK(::fcntl(out, F_GETPIPE_SZ) >= (1 << 20));
        ::close(out);
        h.sup().stop();
        ::close(high);
        ::close(sock);
    }

    TEST_CASE("Parent death") {
        ttiom::test::Subprocess parent({TTIOM_SUPERVISOR_PARENT_BIN, TTIOM_FAKE_ENGINE_BIN, "--fake-backend"});
        const auto line_opt = parent.wait_line(ttiom::test::Subprocess::Stream::out, {}, Clock::now() + slack(5s));
        REQUIRE(line_opt);
        const auto& line = *line_opt;  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
        const std::string proc = "/proc/" + line.text;
        REQUIRE(std::filesystem::exists(proc));
        parent.signal(SIGKILL);
        (void)parent.finish(Clock::now() + slack(2s));
        const auto deadline = Clock::now() + 2s;
        bool gone = false;
        while (!gone && Clock::now() < deadline) {
            const std::string stat = read_file(proc + "/stat");
            const auto paren = stat.rfind(')');
            gone = stat.empty() || (paren != std::string::npos && stat.substr(paren + 2, 1) == "Z");
            if (!gone) {
                std::this_thread::sleep_for(10ms);
            }
        }
        CHECK(gone);
    }

    TEST_CASE("Routing") {
        // a and b stream at once (two sessions); c, a 4 MiB line, is sent while both do.
        Harness h(options({"sessions=2", "fake.step_ms=5"}));
        h.sup().start();
        h.wait_state(EngineState::ready);
        // One attempt with fresh ids; returns the worst checked gap between a's (or b's) consecutive tokens.
        const auto attempt = [&](int k) {
            const std::string ka = "a" + std::to_string(k);
            const std::string kb = "b" + std::to_string(k);
            const std::string kc = "c" + std::to_string(k);
            const std::map<std::string, std::int64_t> streams = {{ka, 150}, {kb, 100}};
            for (const auto& [id, n] : streams) {
                REQUIRE(h.send(id, generate(id, "hi", n)));
            }
            h.wait(ka, 8);
            h.wait(kb, 8);
            const std::size_t big = 4u << 20;
            const std::string line = generate(kc, std::string(big, 'x'));
            const auto t0 = Clock::now();
            REQUIRE(h.send(kc, line));
            CHECK(Clock::now() - t0 < slack(50ms));  // send only enqueues
            std::map<std::string, std::size_t> before;
            for (const auto& [id, n] : streams) {
                before[id] = h.received(id).events.size();
            }
            const Received c = h.wait(kc);
            // c: one final, whole: ByteCodec counts one token per byte.
            REQUIRE(c.events.size() == 1);
            const auto* cf = final_of(c);
            REQUIRE(cf);
            CHECK(cf->id == kc);
            REQUIRE(cf->error);
            const auto& cf_error = *cf->error;  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
            CHECK(cf_error.code == p::ErrorCode::context_length_exceeded);
            CHECK(cf->prompt_tokens == static_cast<std::int64_t>(big));
            CHECK(c.after_done == 0);
            // The fake's order: progress, then the tokens whose texts run through its reply text, then one final.
            const std::string reply = "The quick brown fox jumps over the lazy dog. ";
            Clock::duration worst{};
            for (const auto& [id, n] : streams) {
                CAPTURE(id);
                const Received r = h.wait(id);
                CHECK(r.after_done == 0);
                REQUIRE(r.events.size() >= static_cast<std::size_t>(n) + 2);
                CHECK(std::holds_alternative<p::ProgressEvent>(r.events.front()));
                std::string text;
                for (std::size_t i = 0; i + 1 < r.events.size(); ++i) {
                    if (const auto* t = std::get_if<p::TokenEvent>(&r.events[i])) {
                        CHECK(t->id == id);
                        text += t->text;
                    } else {
                        const auto* pr = std::get_if<p::ProgressEvent>(&r.events[i]);
                        REQUIRE(pr);
                        CHECK(pr->id == id);
                        CHECK(text.empty());
                    }
                }
                REQUIRE(text.size() == static_cast<std::size_t>(n));
                for (std::size_t i = 0; i < text.size(); ++i) {
                    REQUIRE(text[i] == reply[i % reply.size()]);
                }
                const auto* f = final_of(r);
                REQUIRE(f);
                CHECK(f->id == id);
                CHECK(f->completion_tokens == n);
                CHECK(before[id] < r.events.size() - 10);  // tokens kept arriving after c was sent
                // The gaps the 4 MiB transfer could cause: from the one that spans the send (a pause that starts at
                // once falls in it) to the last that ends before c's final. The fake reads c's whole line before it
                // writes that final, so the transfer is over by then. The gap that spans c's final is the fake's own
                // pause (it handles c's line under its lock, ~0.5 s in a sanitizer build).
                for (std::size_t i = before[id]; i < r.at.size() && r.at[i] < c.at[0]; ++i) {
                    worst = std::max(worst, r.at[i] - r.at[i - 1]);
                }
            }
            // Both streamed at once: b's tokens came between a's first and last.
            const Received a = h.received(ka);
            const Received b = h.received(kb);
            CHECK(std::count_if(b.at.begin(), b.at.end(), [&](Clock::time_point t) {
                      return a.at.front() < t && t < a.at.back();
                  }) >= 50);
            CHECK(h.sup().in_flight() == 0);
            return worst;
        };
        // The 4 MiB transfer must not pause the tokens: best of 3 attempts. a and b go through the supervisor's one
        // reader and the one fake, so a CPU stall of either shows as one gap in a and b at once (318 ms seen at load
        // 83). A pause the transfer causes comes back on every send; a stall does not.
        std::string worsts;
        bool in_bound = false;
        for (int k = 0; k < 3 && !in_bound; ++k) {
            const Clock::duration worst = attempt(k);
            worsts +=
                std::to_string(std::chrono::duration_cast<std::chrono::microseconds>(worst).count() / 1000.0) + " ms ";
            in_bound = worst < slack(250ms);
        }
        CAPTURE(worsts);
        CHECK(in_bound);
    }

    TEST_CASE("Hygiene") {
        const std::string long_text = "0123456789";
        const std::int64_t repeat = std::int64_t{110} * 1024;  // 1.1 MiB, over the 1 MiB cap
        json actions = json::array();
        for (const char* stream : {"stdout", "stderr"}) {
            for (const std::string& text : {std::string("not json"), std::string("[1,2]"), std::string("{\"x\":1}")}) {
                actions.push_back({{"at", 1}, {"raw", {{"stream", stream}, {"text", text}}}});
            }
            actions.push_back({{"at", 1}, {"raw", {{"stream", stream}, {"text", long_text}, {"repeat", repeat}}}});
        }
        Harness h(options({script({{"rules", json::array({{{"actions", actions}}})}})}));
        h.sup().start();
        h.wait_state(EngineState::ready);
        REQUIRE(h.send("a", generate("a", "hi")));
        const Received a = h.wait("a");
        const auto* f = final_of(a);
        REQUIRE(f);
        CHECK(f->finish_reason == p::FinishReason::stop);
        // stderr has its own reader, so its lines may be logged after the stdout final.
        h.wait_logs("warning", 3, 5s, [](const json& j) { return j["stream"] == "stderr"; });
        h.wait_logs("engine", 1, 5s, [](const json& j) { return j.value("text", "") == "not json"; });
        const auto bad = h.logs("warning");
        std::map<std::string, int> per_stream;
        for (const json& w : bad) {
            CHECK(w["code"] == "engine_bad_line");
            CHECK(w["text"].get<std::string>().size() <= 256);
            ++per_stream[w["stream"]];
        }
        CHECK(per_stream["stdout"] == 4);  // not JSON, not an object, no type, over the cap
        CHECK(per_stream["stderr"] == 3);  // not an object, no type, over the cap; not JSON is engine text
        const auto engine = h.logs("engine");
        CHECK(std::count_if(engine.begin(), engine.end(), [](const json& j) {
                  return j.value("text", "") == "not json";
              }) == 1);
        CHECK(h.logs("engine_exit").empty());
        CHECK(h.sup().state() == EngineState::ready);
    }

    TEST_CASE("Crash, admitted or not") {
        TempDir dir;
        const std::string mark = dir.path("reset");
        SupervisorOptions o = options({"fake.step_ms=20"});
        o.reset_command = marker_reset(mark);
        Harness h(std::move(o));
        h.sup().start();
        h.wait_state(EngineState::ready);
        REQUIRE(h.send("a", generate("a", "hi", 1000)));
        h.wait("a", 2);  // progress and a token
        REQUIRE(h.send("b", generate("b", "hi")));
        REQUIRE(h.send("c", count("c")));
        h.wait("c");  // the fake answers c after queueing b
        ::kill(h.sup().pid(), SIGKILL);
        const Received a = h.wait("a");
        const Received b = h.wait("b");
        CHECK(ended_of(a) == std::optional<bool>(true));
        CHECK(ended_of(b) == std::optional<bool>(false));
        CHECK(a.after_done == 0);
        h.wait_state(EngineState::ready, 2);
        const auto seen = h.seen();
        const auto restarting =
            std::find_if(seen.begin(), seen.end(), [](const Seen& s) { return s.state == EngineState::restarting; });
        REQUIRE(restarting != seen.end());
        CHECK(restarting->at <= a.at.back());
        CHECK(restarting->at <= b.at.back());
        const auto exit = h.logs("engine_exit");
        REQUIRE(exit.size() == 1);
        CHECK(exit[0]["signal"] == "SIGKILL");
        CHECK(exit[0]["cause"] == "crash");
        CHECK(exit[0]["ended"] == 2);
        CHECK(lines_in(mark) == 1);
        CHECK(h.sup().state() == EngineState::ready);
    }

    TEST_CASE("Courtesy finals") {
        TempDir dir;
        const std::string mark = dir.path("reset");
        {
            const json rule = {
                {"when", {{"contains", "alpha"}}}, {"actions", json::array({{{"at", 3}, {"exit", {{"code", 4}}}}})}};
            SupervisorOptions o = options({"fake.step_ms=100", script({{"rules", json::array({rule})}})});
            Harness h(std::move(o));
            h.sup().start();
            h.wait_state(EngineState::ready);
            REQUIRE(h.send("a", generate("a", "alpha", 100)));
            h.wait("a", 1);
            std::atomic<int> resent{-1};
            REQUIRE(h.sup().send("b", generate("b", "beta"), requeue_sink(h, "b", resent)));
            REQUIRE(h.send("c", count("c")));
            h.wait("c");
            const Received a = h.wait("a");
            const Received b = h.wait("b");
            const auto* af = final_of(a);
            REQUIRE(af);
            REQUIRE(af->error);
            const auto& af_error = *af->error;  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
            CHECK(af_error.code == p::ErrorCode::backend_error);
            CHECK(ended_of(b) == std::optional<bool>(false));
            // Regression (Round 1 Review R1-1): b's EngineEnded came before `restarting`, and a requeue from its
            // sink went into the dying engine.
            check_restarting_before(h, b);
            CHECK(resent == 0);
            const auto exit = h.wait_logs("engine_exit");
            CHECK(exit[0]["exit"] == 4);
            CHECK(exit[0]["ended"] == 1);
        }
        {
            SupervisorOptions o = options({"fake.step_ms=20"});
            o.reset_command = marker_reset(mark);
            Harness h(std::move(o));
            h.sup().start();
            h.wait_state(EngineState::ready);
            REQUIRE(h.send("a", generate("a", "hi", 1000)));
            h.wait("a", 2);
            std::atomic<int> resent{-1};
            REQUIRE(h.sup().send("b", generate("b", "hi"), requeue_sink(h, "b", resent)));
            REQUIRE(h.send("c", count("c")));
            h.wait("c");
            ::kill(h.sup().pid(), SIGTERM);  // the fake cancels what it has: a SIGTERM-style final cancel
            const Received a = h.wait("a");
            const Received b = h.wait("b");
            const auto* af = final_of(a);
            REQUIRE(af);
            CHECK(af->finish_reason == p::FinishReason::cancel);
            CHECK(ended_of(b) == std::optional<bool>(false));
            check_restarting_before(h, b);  // regression R1-1, as above
            CHECK(resent == 0);
            const auto exit = h.wait_logs("engine_exit");
            CHECK(exit[0]["exit"] == 0);
            h.wait_state(EngineState::ready, 2);
            CHECK(lines_in(mark) == 0);  // an unrequested exit 0 skips the reset
        }
    }

    TEST_CASE("Exit 0 and resets") {
        TempDir dir;
        const std::string mark = dir.path("reset");
        const auto at_admission = [](const json& action) {
            json a = action;
            a["at"] = "admission";
            return json{{"rules", json::array({{{"actions", json::array({a})}}})}};
        };
        const json boots = {
            {"boots",
             json::array(
                 {at_admission({{"exit", {{"code", 0}}}}),
                  at_admission({{"exit", {{"code", 3}}}}),
                  at_admission({{"exit", {{"code", 4}}}}),
                  at_admission({{"exit", {{"code", 5}}}}),
                  at_admission({{"signal", "SIGSEGV"}}),
                  json::object()})}};
        SupervisorOptions o = options({script(boots), "fake.boot_file=" + dir.path("boot")});
        o.reset_command = marker_reset(mark);
        Harness h(std::move(o));
        h.sup().start();
        const std::vector<json> expected = {
            {{"exit", 0}}, {{"exit", 3}}, {{"exit", 4}}, {{"exit", 5}}, {{"signal", "SIGSEGV"}}};
        for (std::size_t i = 0; i < expected.size(); ++i) {
            CAPTURE(i);
            h.wait_logs("engine_ready", i + 1);
            const std::string id = "r" + std::to_string(i);
            REQUIRE(h.send(id, generate(id, "hi")));
            const auto exit = h.wait_logs("engine_exit", i + 1);
            for (const auto& [k, v] : expected[i].items()) {
                CHECK(exit[i][k] == v);
            }
            CHECK(exit[i]["cause"] == "crash");
            const auto restart = h.wait_logs("restart", i + 1);
            CHECK(restart[i]["reset"] == (i > 0));
            h.wait_logs("engine_start", i + 2);
            CHECK(lines_in(mark) == i);  // the reset runs before the respawn
        }
        CHECK(!h.saw(EngineState::failed));
    }

    TEST_CASE("Backoff") {
        TempDir dir;
        json boots = json::array();
        for (int i = 0; i < 5; ++i) {
            boots.push_back({{"startup", {{"exit", {{"code", 3}}}}}});
        }
        boots.push_back(json::object());
        SupervisorOptions o = options({script({{"boots", boots}}), "fake.boot_file=" + dir.path("boot")});
        o.backoff_base = 50ms;
        o.backoff_cap = 200ms;
        o.healthy_reset = 500ms;
        Harness h(std::move(o));
        h.sup().start();
        h.wait_logs("engine_ready", 1, 5s);
        std::this_thread::sleep_for(600ms);  // ready for longer than healthy_reset
        ::kill(h.sup().pid(), SIGKILL);
        const auto start = h.wait_logs("engine_start", 7);
        const auto exit = h.wait_logs("engine_exit", 6);
        const auto restart = h.wait_logs("restart", 6);
        const std::vector<int> delays = {50, 100, 200, 200, 200, 50};
        double min_cap_excess = 1e9;  // over the three cap gaps (i = 2, 3, 4)
        for (std::size_t i = 0; i < delays.size(); ++i) {
            CAPTURE(i);
            CHECK(restart[i]["delay_ms"] == delays[i]);
            // engine_exit's t is after the drain, which under load trails the exit by tens of ms; exit_t is
            // taken at the reap, at or before the instant the delay counts from. 2 ms: ms rounding of both ends.
            const double exit_t = exit[i]["exit_t"].get<double>();
            CHECK(exit_t <= t_of(exit[i]));
            const double gap = t_of(start[i + 1]) - exit_t;
            CHECK(gap >= delays[i] / 1000.0 - 0.002);
            // Between the reap and engine_start lie the control thread's wake-up from the delay's sleep and the
            // next spawn (pipes, fork, exec of the engine): unbounded under CPU or I/O starvation (120 ms over
            // seen at load 76). Same 0.5 s as Liveness; it still catches a delay counted from much later.
            CHECK(gap <= delays[i] / 1000.0 + slack_s(0.5));
            if (i >= 2 && i <= 4) {
                min_cap_excess = std::min(min_cap_excess, gap - delays[i] / 1000.0);
            }
        }
        // A doubled delay, or one counted after the drain and reset, overshoots every cap gap; load noise
        // must hit all three for a false failure.
        CHECK(min_cap_excess <= slack_s(0.1));
    }

    TEST_CASE("Startup timeout") {
        SupervisorOptions o = options({script({{"startup", {{"ready_ms", nullptr}, {"ignore_sigterm", true}}}})});
        o.startup_timeout = 300ms;
        Harness h(std::move(o));
        h.sup().start();
        const auto kills = h.wait_logs("engine_kill", 2);
        const auto start = h.logs("engine_start");
        CHECK(kills[0]["signal"] == "SIGTERM");
        CHECK(kills[0]["cause"] == "startup_timeout");
        CHECK(kills[1]["signal"] == "SIGKILL");
        const double term = t_of(kills[0]) - t_of(start[0]);
        CHECK(term >= 0.3 - 0.001);
        CHECK(term <= 0.3 + slack_s(0.1));
        const double kill = t_of(kills[1]) - t_of(kills[0]);
        CHECK(kill >= 0.2 - 0.001);
        CHECK(kill <= 0.2 + slack_s(0.1));
        const auto exit = h.wait_logs("engine_exit");
        CHECK(exit[0]["cause"] == "startup_timeout");
        CHECK(exit[0]["signal"] == "SIGKILL");
        h.wait_logs("engine_start", 2);
        CHECK(h.sup().state() == EngineState::restarting);
        CHECK(h.saw(EngineState::restarting));
        CHECK(!h.saw(EngineState::failed));
    }

    TEST_CASE("Liveness") {
        const auto make = [](const json& rule) {
            std::vector<std::string> sets = {"step_timeout_ms=1000"};
            if (!rule.is_null()) {
                sets.push_back(script({{"startup", {{"ignore_sigterm", true}}}, {"rules", json::array({rule})}}));
            }
            SupervisorOptions o = options(sets);
            o.liveness_margin = 200ms;
            o.traffic = true;
            return std::make_unique<Harness>(std::move(o));
        };
        auto hung = make({{"actions", json::array({{{"at", 2}, {"hang", {{"scope", "all"}}}}})}});
        auto idle = make(nullptr);
        auto slow = make({{"prompt_tokens", 6000}, {"progress", 6}, {"prefill_ms", 3000}});
        for (auto* h : {hung.get(), idle.get(), slow.get()}) {
            h->sup().start();
        }
        for (auto* h : {hung.get(), idle.get(), slow.get()}) {
            h->wait_state(EngineState::ready);
        }
        REQUIRE(hung->send("a", generate("a", "hi")));
        REQUIRE(slow->send("a", generate("a", "hi")));
        const auto t0 = Clock::now();
        const auto kill = hung->wait_logs("engine_kill", 1, 3s)[0];
        CHECK(kill["signal"] == "SIGTERM");
        CHECK(kill["cause"] == "liveness");
        double last_out = 0;
        for (const json& j : hung->logs("engine_traffic")) {
            if (j["dir"] == "out" && t_of(j) <= t_of(kill)) {
                last_out = t_of(j);
            }
        }
        CHECK(t_of(kill) - last_out >= 1.2 - 0.001);
        // The traffic line is logged after last_out is set, so only the control thread's wake-up delays the kill; under
        // load that delay has no fixed bound (164 ms seen at load 30).
        CHECK(t_of(kill) - last_out <= 1.2 + slack_s(0.5));
        CHECK(hung->wait_logs("engine_exit")[0]["cause"] == "liveness");
        CHECK(ended_of(hung->wait("a")) == std::optional<bool>(true));
        std::this_thread::sleep_until(t0 + 3s);
        CHECK(idle->logs("engine_kill").empty());
        CHECK(slow->logs("engine_kill").empty());
        CHECK(slow->received("a").events.size() >= 6);  // progress every 500 ms
        const Received done = slow->wait("a", 0, 3s);
        const auto* f = final_of(done);
        REQUIRE(f);
        CHECK(f->finish_reason == p::FinishReason::stop);
        CHECK(slow->logs("engine_exit").empty());
    }

    TEST_CASE("SIGTERM before SIGKILL") {
        TempDir dir;
        const std::string mark = dir.path("trapped");
        const json rule = {{"actions", json::array({{{"at", 1}, {"hang", {{"scope", "all"}}}}})}};
        SupervisorOptions o = options(
            {"step_timeout_ms=1000", script({{"startup", {{"ignore_sigterm", true}}}, {"rules", json::array({rule})}})},
            sh_wrapper({"trap", mark}));
        o.liveness_margin = 200ms;
        o.stop_timeout = 1000ms;
        Harness h(std::move(o));
        h.sup().start();
        h.wait_state(EngineState::ready);
        REQUIRE(h.send("a", generate("a", "hi")));
        const auto exit = h.wait_logs("engine_exit", 1, 4s)[0];
        CHECK(exit["cause"] == "liveness");
        CHECK(exit["exit"] == 3);
        CHECK(std::filesystem::exists(mark));
        const auto kills = h.logs("engine_kill");
        REQUIRE(kills.size() == 1);
        CHECK(kills[0]["signal"] == "SIGTERM");
        CHECK(ended_of(h.wait("a")) == std::optional<bool>(true));
    }

    TEST_CASE("Desync") {
        const json error_line = {{"type", "error"}, {"t", 1.5}, {"code", "bad_json"}, {"message", "lost sync"}};
        const json rule = {
            {"actions", json::array({{{"at", 3}, {"emit", {{"stream", "stderr"}, {"line", error_line}}}}})}};
        Harness h(options({"fake.step_ms=20", script({{"rules", json::array({rule})}})}), Level::debug);
        h.sup().start();
        h.wait_state(EngineState::ready);
        REQUIRE(h.send("a", generate("a", "hi", 1000)));
        const Received a = h.wait("a");
        // stdout and stderr have no common order: under load the admission progress can be read after the desync and
        // dropped, so admitted follows whether a progress reached the sink.
        REQUIRE(ended_of(a).has_value());
        CHECK(*ended_of(a) == progressed(a));
        CHECK(a.after_done == 0);
        const auto exit = h.wait_logs("engine_exit");
        CHECK(exit[0]["cause"] == "desync");
        CHECK(h.wait_logs("engine_kill")[0]["cause"] == "desync");
        h.wait_state(EngineState::ready, 2);
        // Lines after the desync are dropped without their text (it is engine_traffic's, with log.traffic all).
        for (const json& u : h.logs("engine_unrouted")) {
            CHECK_FALSE(u.contains("line"));
            CHECK(u["cause"] == "desync");
        }
    }

    TEST_CASE("Persistent errors") {
        TempDir dir;
        struct Case {
            const char* name;
            SupervisorOptions o;
            const char* code;
        };
        std::vector<Case> cases;
        cases.push_back(
            {"protocol 1", options({script({{"startup", {{"protocol", 1}}}})}), "engine_protocol_mismatch"});
        cases.push_back({"exit 2", options({script({{"startup", {{"exit", {{"code", 2}}}}}})}), "engine_bad_config"});
        SupervisorOptions missing = options({});
        missing.argv = {dir.path("no-such-engine")};
        cases.push_back({"missing executable", std::move(missing), "engine_not_executable"});
        cases.push_back({"wrapper 127", options({}, sh_wrapper({"exit", "127"})), "engine_not_executable"});
        std::vector<std::unique_ptr<Harness>> hs;
        for (std::size_t i = 0; i < cases.size(); ++i) {
            cases[i].o.reset_command = marker_reset(dir.path("reset" + std::to_string(i)));
            hs.push_back(std::make_unique<Harness>(std::move(cases[i].o)));
            hs.back()->sup().start();
        }
        for (auto& h : hs) {
            h->wait_state(EngineState::failed);
        }
        std::this_thread::sleep_for(1s);
        for (std::size_t i = 0; i < cases.size(); ++i) {
            CAPTURE(cases[i].name);
            Harness& h = *hs[i];
            CHECK(h.sup().state() == EngineState::failed);
            CHECK(!h.saw(EngineState::restarting));
            const auto errors = h.logs("error");
            REQUIRE(errors.size() == 1);
            CHECK(errors[0]["code"] == cases[i].code);
            CHECK(h.logs("engine_start").size() <= 1);
            CHECK(h.logs("restart").empty());
            CHECK(!std::filesystem::exists(dir.path("reset" + std::to_string(i))));
            h.sup().stop();
            CHECK(h.sup().state() == EngineState::stopped);
        }
    }

    TEST_CASE("Spawn errors are transient") {
        // Regression (Round 1 Review R1-2): EMFILE on the spawn path called std::terminate (Child's eventfd, the
        // pipes) or gave state failed (spawn's status pipe, as a fork or pidfd_open failure would). Each extra
        // count lets the fds before it open: 0 fails Child's eventfd, 3 the second pipe, 7 spawn's status pipe.
        TempDir dir;
        for (const int extra : {0, 3, 7}) {
            CAPTURE(extra);
            const std::string mark = dir.path("reset" + std::to_string(extra));
            SupervisorOptions o = options({});
            o.reset_command = marker_reset(mark);
            Harness h(std::move(o));
            const std::size_t fds_before = open_fds();
            {
                FdLimit limit(extra);
                h.sup().start();
                const auto failed =
                    h.wait_logs("warning", 2, 5s, [](const json& j) { return j["code"] == "engine_spawn_failed"; });
                limit.restore();
                CHECK(failed[0]["message"].get<std::string>().starts_with(extra == 0 ? "eventfd" : "pipe2"));
            }
            h.wait_state(EngineState::ready);
            CHECK(!h.saw(EngineState::failed));
            CHECK(h.saw(EngineState::restarting));
            CHECK(h.logs("error").empty());
            CHECK(h.logs("engine_start").size() == 1);
            CHECK(h.logs("restart").size() >= 2);
            h.sup().stop();
            CHECK(!std::filesystem::exists(mark));  // no engine ran: no reset
            CHECK(open_fds() == fds_before);        // nothing leaked
        }
    }

    TEST_CASE("Stop") {
        TempDir dir;
        {  // idle: stdin closed, exit 0
            const std::string mark = dir.path("reset-idle");
            SupervisorOptions o = options({});
            o.reset_command = marker_reset(mark);
            Harness h(std::move(o));
            h.sup().start();
            h.wait_state(EngineState::ready);
            h.sup().stop();
            CHECK(h.sup().state() == EngineState::stopped);
            CHECK(h.seen().back().state == EngineState::stopped);
            const auto exit = h.logs("engine_exit");
            REQUIRE(exit.size() == 1);
            CHECK(exit[0]["exit"] == 0);
            CHECK(exit[0]["cause"] == "stop");
            CHECK(h.logs("engine_kill").empty());
            CHECK(!std::filesystem::exists(mark));
            CHECK(!h.send("late", generate("late", "hi")));
            const auto t0 = Clock::now();
            h.sup().stop();
            CHECK(Clock::now() - t0 < slack(50ms));
        }
        {  // ignoring EOF: SIGTERM after stop_timeout, exit 0, no reset
            const std::string mark = dir.path("reset-eof");
            SupervisorOptions o = options({script({{"startup", {{"ignore_eof", true}}}})});
            o.reset_command = marker_reset(mark);
            Harness h(std::move(o));
            h.sup().start();
            h.wait_state(EngineState::ready);
            const double t0 = wall_now();
            h.sup().stop();
            const auto kills = h.logs("engine_kill");
            REQUIRE(kills.size() == 1);
            CHECK(kills[0]["signal"] == "SIGTERM");
            CHECK(t_of(kills[0]) - t0 >= 0.2 - 0.001);
            CHECK(t_of(kills[0]) - t0 <= 0.2 + slack_s(0.1));
            CHECK(h.logs("engine_exit")[0]["exit"] == 0);
            CHECK(!std::filesystem::exists(mark));
        }
        {  // ignoring EOF and SIGTERM, a Request hung: SIGKILL another stop_timeout later, then the reset
            const std::string mark = dir.path("reset-kill");
            const json rule = {{"actions", json::array({{{"at", "admission"}, {"hang", {{"scope", "all"}}}}})}};
            SupervisorOptions o = options({script(
                {{"startup", {{"ignore_eof", true}, {"ignore_sigterm", true}}}, {"rules", json::array({rule})}})});
            o.reset_command = marker_reset(mark);
            Harness h(std::move(o));
            h.sup().start();
            h.wait_state(EngineState::ready);
            REQUIRE(h.send("a", generate("a", "hi")));
            h.wait("a", 1);
            const double t0 = wall_now();
            h.sup().stop();
            const auto kills = h.logs("engine_kill");
            REQUIRE(kills.size() == 2);
            CHECK(kills[1]["signal"] == "SIGKILL");
            CHECK(t_of(kills[1]) - t_of(kills[0]) >= 0.2 - 0.001);
            CHECK(t_of(kills[1]) - t0 <= 0.4 + slack_s(0.1));
            CHECK(h.logs("engine_exit")[0]["signal"] == "SIGKILL");
            CHECK(lines_in(mark) == 1);
            CHECK(ended_of(h.received("a")) == std::optional<bool>(true));
            CHECK(!h.send("late", generate("late", "hi")));
            std::this_thread::sleep_for(100ms);
            CHECK(h.logs("engine_start").size() == 1);
            CHECK(h.sup().state() == EngineState::stopped);
        }
    }

    TEST_CASE("Cancel") {
        TempDir dir;
        const std::string transcript = dir.path("t.jsonl");
        Harness h(options({"fake.step_ms=20", "fake.transcript=" + transcript}));
        h.sup().start();
        h.wait_state(EngineState::ready);
        REQUIRE(h.send("a", generate("a", "hi", 1000)));
        h.wait("a", 2);
        h.sup().cancel("a");
        h.sup().cancel("a");
        const Received a = h.wait("a");
        const auto* af = final_of(a);
        REQUIRE(af);
        CHECK(af->finish_reason == p::FinishReason::cancel);
        h.sup().cancel("a");  // after its final
        REQUIRE(h.send("b", generate("b", "hi")));
        h.wait("b");
        h.sup().cancel("b");
        h.sup().cancel("never-sent");
        h.sup().stop();
        int cancels = 0;
        for (const json& j : transcript_lines(transcript)) {
            if (j["type"] == "cancel") {
                ++cancels;
                CHECK(j["id"] == "a");
            }
        }
        CHECK(cancels == 1);
    }

    TEST_CASE("Logs") {
        const json diag = {{"type", "diag"}, {"t", 1.0}, {"scripted", 1}};
        const json warning = {{"type", "warning"}, {"t", 1.0}, {"code", "promotion_failed"}, {"message", "w"}};
        const json unknown_cancel = {{"type", "warning"}, {"t", 1.0}, {"code", "unknown_cancel"}, {"message", "u"}};
        json actions = json::array();
        for (const json& line : {diag, warning, unknown_cancel}) {
            actions.push_back({{"at", 1}, {"emit", {{"stream", "stderr"}, {"line", line}}}});
        }
        const std::string s = script({{"rules", json::array({{{"actions", actions}}})}});
        struct Run {
            std::vector<json> engine, traffic;
            Received a;
            std::vector<json> sent;  // the fake's transcript
        };
        TempDir dir;
        const auto run = [&](EngineLog engine, Level level, bool traffic) {
            const std::string transcript = dir.path("t" + std::to_string(std::rand()));  // NOLINT: a name
            SupervisorOptions o = options({s, "fake.transcript=" + transcript});
            o.log_engine = engine;
            o.traffic = traffic;
            Harness h(std::move(o), level);
            h.sup().start();
            h.wait_state(EngineState::ready);
            REQUIRE(h.send("a", generate("a", "hi")));
            REQUIRE(h.send("c", count("c")));
            Run r;
            r.a = h.wait("a");
            h.wait("c");
            h.sup().stop();
            r.engine = h.logs("engine");
            r.traffic = h.logs("engine_traffic");
            r.sent = transcript_lines(transcript);
            return r;
        };
        const auto has = [](const std::vector<json>& lines, const json& event) {
            return std::count_if(
                lines.begin(), lines.end(), [&](const json& j) { return j.contains("event") && j["event"] == event; });
        };
        {
            const Run r = run(EngineLog::warnings, Level::info, false);
            CHECK(has(r.engine, diag) == 0);
            CHECK(has(r.engine, warning) == 1);
            CHECK(has(r.engine, unknown_cancel) == 0);
            CHECK(r.traffic.empty());
        }
        {
            const Run r = run(EngineLog::all, Level::debug, true);
            CHECK(has(r.engine, diag) == 1);
            CHECK(has(r.engine, warning) == 1);
            CHECK(has(r.engine, unknown_cancel) == 1);
            std::vector<json> in, out;
            std::size_t err = 0;
            for (const json& j : r.traffic) {
                if (j["dir"] == "in") {
                    in.push_back(json::parse(j["line"].get<std::string>()));
                } else if (j["dir"] == "out") {
                    out.push_back(json::parse(j["line"].get<std::string>()));
                } else {
                    CHECK(j["dir"] == "err");
                    ++err;
                }
            }
            CHECK(in == r.sent);
            CHECK(out.size() == r.a.events.size() + 1);  // a's events and c's final
            CHECK(err == r.engine.size());               // at log.engine all, every stderr line is logged too
        }
        {
            const Run r = run(EngineLog::off, Level::debug, false);
            CHECK(r.engine.empty());
            CHECK(r.traffic.empty());
        }
    }
}
