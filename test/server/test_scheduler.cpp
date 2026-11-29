// SPDX-License-Identifier: Apache-2.0

// ttiom::server::Scheduler on a real Supervisor over the fake engine, one case per Acceptance Criterion of
// 003-SERVER/SCHEDULER, named after its label: direct calls for the queue, and the test route POST /test/generate
// (scheduler_route.hpp) over a real socket for the header rule, keep-alives, disconnect and /health. What the engine
// got comes from the fake's transcript and the engine_traffic log. Timing: lower bounds strictly, upper bounds
// through slack() (TTIOM_TEST_TIMEOUT_FACTOR).

#include "server/scheduler.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

#include "http_fixture.hpp"
#include "scheduler_route.hpp"
#include "server/held_response.hpp"
#include "server/log.hpp"
#include "server/supervisor.hpp"
#include "temp_dir.hpp"
#include "test_client.hpp"
#include "ttiom/protocol/request.hpp"

using namespace std::chrono_literals;
using nlohmann::json;
using ttiom::server::Counted;
using ttiom::server::Disconnected;
using ttiom::server::EngineInfo;
using ttiom::server::EngineState;
using ttiom::server::error_for;
using ttiom::server::Failure;
using ttiom::server::Handle;
using ttiom::server::HeadersDue;
using ttiom::server::KeepaliveDue;
using ttiom::server::Level;
using ttiom::server::Log;
using ttiom::server::ms;
using ttiom::server::RequestEvent;
using ttiom::server::Scheduler;
using ttiom::server::SchedulerOptions;
using ttiom::server::Supervisor;
using ttiom::server::SupervisorOptions;
using ttiom::test::TempDir;
using ttiom::test::server::Clock;
using ttiom::test::server::event_name;
using ttiom::test::server::LockedBuf;
using ttiom::test::server::slack;
using ttiom::test::server::slack_s;
using ttiom::test::server::TestClient;
namespace p = ttiom::protocol;
namespace srv = ttiom::server;

namespace {

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
double slack_ms(double m) { return slack_s(m / 1000.0) * 1000.0; }

std::string read_file(const std::string& path) {
    std::ifstream in(path);
    std::stringstream s;
    s << in.rdbuf();
    return s.str();
}

SchedulerOptions fast(std::int64_t queue_max = 64) {
    SchedulerOptions o;
    o.queue_max = queue_max;
    o.stream_keepalive = 300ms;
    o.nonstream_keepalive = 300ms;
    o.shutdown_grace = 1000ms;
    return o;
}

// A Supervisor on the fake (transcript on, engine_traffic logged) with a Scheduler as its listener.
class Bench {
public:
    explicit Bench(const std::vector<std::string>& sets, SchedulerOptions so = fast()) :
        os_(&buf_),
        log_(os_, Level::info),
        sup_(supervisor_options(sets), log_, [this](EngineState s, const EngineInfo* i) {
            const auto at = Clock::now();  // before the Scheduler learns of s
            scheduler_->on_engine_state(s, i);
            const std::lock_guard lock(mutex_);
            states_.push_back(s);
            state_times_.push_back(at);
            cv_.notify_all();
        }) {
        scheduler_ = std::make_unique<Scheduler>(so, sup_, log_);
    }
    ~Bench() { sup_.stop(); }
    Bench(const Bench&) = delete;
    Bench& operator=(const Bench&) = delete;

    Supervisor& sup() { return sup_; }
    Scheduler& sched() { return *scheduler_; }
    void start() { sup_.start(); }
    void wait_state(EngineState s, std::size_t n = 1, std::chrono::duration<double> timeout = 5s) {
        std::unique_lock lock(mutex_);
        const bool ok = cv_.wait_for(lock, slack(timeout), [&] {
            return static_cast<std::size_t>(std::count(states_.begin(), states_.end(), s)) >= n;
        });
        REQUIRE_MESSAGE(ok, "state " << static_cast<int>(s) << " x" << n << " not seen");
    }
    // When the n-th s was seen, taken before the Scheduler got it; REQUIREs that it was seen.
    Clock::time_point state_at(EngineState s, std::size_t n = 1) {
        const std::lock_guard lock(mutex_);
        for (std::size_t i = 0; i < states_.size(); ++i) {
            if (states_[i] == s && --n == 0) {
                return state_times_[i];
            }
        }
        REQUIRE_MESSAGE(false, "state " << static_cast<int>(s) << " not seen");
        return {};
    }
    void ready() {
        start();
        wait_state(EngineState::ready);
    }

    std::vector<json> logs(const std::string& type) {
        std::vector<json> r;
        std::istringstream in(buf_.text());
        for (std::string line; std::getline(in, line);) {
            json j = json::parse(line);
            if (j["type"] == type) {
                r.push_back(std::move(j));
            }
        }
        return r;
    }
    // The request lines the engine got (engine_traffic in), parsed, in order.
    std::vector<json> engine_in() {
        std::vector<json> r;
        for (const json& j : logs("engine_traffic")) {
            if (j["dir"] == "in") {
                r.push_back(json::parse(j["line"].get<std::string>()));
            }
        }
        return r;
    }
    // The fake's transcript request lines: {t, boot, line (parsed)}.
    std::vector<json> transcript() {
        std::vector<json> r;
        std::istringstream in(read_file(dir_.path("t.jsonl")));
        for (std::string line; std::getline(in, line);) {
            json j = json::parse(line, nullptr, false);
            if (!j.is_discarded() && j.contains("line")) {
                j["req"] = json::parse(j["line"].get<std::string>(), nullptr, false);
                r.push_back(std::move(j));
            }
        }
        return r;
    }
    std::vector<json> sent(const std::string& type, const std::string& text = "") {
        std::vector<json> r;
        for (json& j : transcript()) {
            const json& q = j["req"];
            if (q.is_object() && q.value("type", "") == type &&
                (text.empty() || q.value("text", "").find(text) != std::string::npos)) {
                r.push_back(std::move(j));
            }
        }
        return r;
    }
    // Until pred() holds; REQUIREd within the timeout.
    static void until(
        const std::function<bool()>& pred, std::chrono::duration<double> timeout, const std::string& what) {
        const auto deadline = Clock::now() + slack(timeout);
        while (!pred()) {
            REQUIRE_MESSAGE(Clock::now() < deadline, what);
            std::this_thread::sleep_for(2ms);
        }
    }
    void wait_sent(const std::string& type, const std::string& text, std::size_t n = 1) {
        until(
            [&] { return sent(type, text).size() >= n; },
            5s,
            "the engine did not get " + type + " " + text + " x" + std::to_string(n));
    }
    std::string boot_file() { return dir_.path("boot"); }
    std::string log_text() { return buf_.text(); }

private:
    SupervisorOptions supervisor_options(const std::vector<std::string>& sets) {
        SupervisorOptions o;
        o.argv = {TTIOM_FAKE_ENGINE_BIN, "--fake-backend", "--set", "fake.transcript=" + dir_.path("t.jsonl")};
        for (const auto& s : sets) {
            o.argv.insert(o.argv.end(), {"--set", s == "BOOT" ? "fake.boot_file=" + dir_.path("boot") : s});
        }
        o.startup_timeout = 5000ms;
        o.stop_timeout = 200ms;
        o.backoff_base = 20ms;
        o.backoff_cap = 200ms;
        o.drain = 200ms;
        o.reset_timeout = 5000ms;
        o.traffic = true;
        return o;
    }

    TempDir dir_;
    LockedBuf buf_;
    std::ostream os_;
    Log log_;
    std::mutex mutex_;
    std::condition_variable cv_;
    std::vector<EngineState> states_;
    std::vector<Clock::time_point> state_times_;  // parallel to states_
    std::unique_ptr<Scheduler> scheduler_;
    Supervisor sup_;  // after the Scheduler: stopped by ~Bench, destroyed first
};

std::string script(const json& s) { return "fake.script=" + s.dump(); }

p::Generate gen(const std::string& text) {
    p::Generate g;
    g.prompt = p::Text{text};
    return g;
}

struct Got {
    RequestEvent event;
    double ms = 0;  // since submit
    Clock::time_point at;
    const char* name() const { return event_name(event); }
};

// One Handle's consumer thread, recording every event with its time.
class Consumer {
public:
    Consumer(Scheduler& s, const std::string& text, bool stream = false) : Consumer(s, gen(text), nullptr, stream) {}
    Consumer(Scheduler& s, p::Generate g, srv::AccessRecord* access, bool stream = false) :
        start_(Clock::now()), handle_(s.submit(std::move(g), {stream, nullptr, access})) {
        thread_ = std::thread([this] {
            for (;;) {
                RequestEvent e = handle_.next();
                const bool end = std::holds_alternative<p::FinalEvent>(e) || std::holds_alternative<Failure>(e) ||
                                 std::holds_alternative<Disconnected>(e);
                const std::lock_guard lock(mutex_);
                got_.push_back({std::move(e), ms_since(start_), Clock::now()});
                done_ = end;
                cv_.notify_all();
                if (end) {
                    return;
                }
            }
        });
    }
    ~Consumer() {
        handle_.cancel();
        thread_.join();
    }
    Consumer(const Consumer&) = delete;
    Consumer& operator=(const Consumer&) = delete;

    std::vector<Got> got() {
        const std::lock_guard lock(mutex_);
        return got_;
    }
    std::vector<Got> wait(std::chrono::duration<double> timeout = 5s) {
        std::unique_lock lock(mutex_);
        REQUIRE_MESSAGE(cv_.wait_for(lock, slack(timeout), [&] { return done_; }), "no ending event");
        return got_;
    }
    bool done() {
        const std::lock_guard lock(mutex_);
        return done_;
    }
    const Got& last() {
        const std::lock_guard lock(mutex_);
        return got_.back();
    }
    Clock::time_point start() const { return start_; }

private:
    Clock::time_point start_;
    Handle handle_;
    std::mutex mutex_;
    std::condition_variable cv_;
    std::vector<Got> got_;
    bool done_ = false;
    std::thread thread_;
};

std::vector<std::string> names(const std::vector<Got>& g) {
    std::vector<std::string> r;
    r.reserve(g.size());
    for (const auto& x : g) {
        r.emplace_back(x.name());
    }
    return r;
}
// Whether g has an event named name. A Request's last event can't stand for "it got there": the keep-alives
// follow on their own grid from arrival.
bool has(const std::vector<Got>& g, const char* name) {
    return std::any_of(g.begin(), g.end(), [&](const Got& x) { return std::string(x.name()) == name; });
}
const Failure* failure_of(const Got& g) { return std::get_if<Failure>(&g.event); }
const p::FinalEvent* final_of(const Got& g) { return std::get_if<p::FinalEvent>(&g.event); }

void check_error(const Failure& f, int status, const std::string& code) {
    const auto r = error_for(f);
    CHECK(r.status == status);
    CHECK(r.code == code);
    REQUIRE(r.headers.size() == 1);
    CHECK(r.headers[0].first == "Retry-After");
    CHECK(r.headers[0].second == "10");
    CHECK(!r.message.empty());
}

// A Fixture serving the scheduler's routes and the test route.
// command_result: as add_scheduler_test_route's.
std::unique_ptr<ttiom::test::server::Fixture> serve(
    Scheduler& s, std::vector<std::string> keys = {}, std::atomic<int>* command_result = nullptr) {
    auto settings = ttiom::test::server::test_settings();
    settings.keys = std::move(keys);
    settings.send_timeout = std::chrono::duration<double>(2);
    return std::make_unique<ttiom::test::server::Fixture>(settings, [&s, command_result](srv::Router& r) {
        s.add_routes(r);
        ttiom::test::server::add_scheduler_test_route(r, s, command_result);
    });
}
std::string post(const json& body) {
    const std::string b = body.dump();
    return "POST /test/generate HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: " +
           std::to_string(b.size()) + "\r\n\r\n" + b;
}
const std::string get_health = "GET /health HTTP/1.1\r\nHost: x\r\n\r\n";

// The SSE data lines of a streaming test-route response, with the client's arrival time of each chunk.
struct Line {
    json j;
    double client_ms;
};
std::vector<Line> sse_lines(const ttiom::test::server::ClientResponse& r, Clock::time_point t0) {
    std::vector<Line> out;
    for (const auto& c : r.chunks) {
        std::istringstream in(c.data);
        for (std::string l; std::getline(in, l);) {
            if (l.rfind("data: ", 0) == 0) {
                out.push_back({json::parse(l.substr(6)), std::chrono::duration<double, std::milli>(c.at - t0).count()});
            }
        }
    }
    return out;
}

// Best of kTimingTries for the checks that compare event times with the 300 ms keep-alive grid. At 1-minute load
// 78-97 (16 cores; 005-SSD-STREAMING/SCHEDULER-WALLCLOCK-AT-LOAD-90) the fake's count or start, the generate or the
// client's read came hundreds of ms late, so the header rule took its other branch, more keep-alives came or a
// chunk was read 758 ms late. A late Scheduler is late on every attempt; a stalled thread rarely twice.
constexpr int kTimingTries = 3;

std::string loadavg() {
    std::ifstream in("/proc/loadavg");
    std::string one, five, fifteen;
    in >> one >> five >> fifteen;
    return one + " " + five + " " + fifteen;
}

// An attempt CHECKs its load-independent facts itself and returns its timing facts that failed as misses.
using Misses = std::vector<std::string>;
void miss(Misses& m, bool ok, const std::string& what) {
    if (!ok) {
        m.push_back(what);
    }
}

// Runs attempt() until it returns no misses, kTimingTries times at most, with a MESSAGE naming each missed attempt,
// its misses and the load; the last attempt's misses fail.
template <typename Attempt>
void best_of(const std::string& what, Attempt attempt) {
    for (int i = 1;; ++i) {
        const Misses m = attempt();
        std::string text;
        for (const auto& x : m) {
            text += (text.empty() ? "" : "; ") + x;
        }
        if (m.empty() || i == kTimingTries) {
            CHECK_MESSAGE(m.empty(), what << ": attempt " << i << " missed: " << text);
            return;
        }
        MESSAGE(what << ": attempt " << i << " of " << kTimingTries << " missed (" << text << "), load " << loadavg());
    }
}
std::string str(double x) { return std::to_string(x); }

// The render check's Bench (006-CACHE/RENDER-CHECK/CHECK-RECORD): sessions 1, A ("alpha") prefills for 300 ms, a
// cache.check_render answers match; prompt_cache: ready.prompt_cache is sent. extra: rules tried first.
std::vector<std::string> check_sets(bool prompt_cache = true, const json& extra = json::array()) {
    json rules = extra;
    rules.push_back({{"when", {{"contains", "alpha"}}}, {"prefill_ms", 300}});
    rules.push_back(
        {{"type", "cache.check_render"},
         {"final",
          {{"finish_reason", "done"}, {"error", nullptr}, {"result", {{"entry", "e"}, {"result", "match"}}}}}});
    json startup = json::object();
    if (prompt_cache) {
        startup["ready"] = {{"prompt_cache", json::object()}};
    }
    return {"sessions=1", script({{"startup", startup}, {"rules", rules}})};
}
srv::SubmitOptions bound() {
    srv::SubmitOptions o;
    o.render_check = true;
    return o;
}
// The Request's events on this thread up to its ending one, which is returned.
RequestEvent drive(Handle& h) {
    for (;;) {
        RequestEvent e = h.next();
        if (std::holds_alternative<p::FinalEvent>(e) || std::holds_alternative<Failure>(e) ||
            std::holds_alternative<Disconnected>(e)) {
            return e;
        }
    }
}
// The transcript index of the first line of `type` whose text holds `text` (any line with text ""); -1: none.
long line_index(Bench& b, const std::string& type, const std::string& text = "") {
    const auto t = b.transcript();
    for (std::size_t i = 0; i < t.size(); ++i) {
        const json& q = t[i]["req"];
        if (q.is_object() && q.value("type", "") == type &&
            (text.empty() || q.value("text", "").find(text) != std::string::npos)) {
            return static_cast<long>(i);
        }
    }
    return -1;
}
p::CheckRender check_line() { return {"", "e", p::Text{"next turn"}}; }

}  // namespace

TEST_SUITE("scheduler") {
    TEST_CASE("Errors") {
        Failure full{Failure::Kind::queue_full};
        full.queue_max = 2;
        check_error(full, 429, "rate_limit_exceeded");
        CHECK(error_for(full).type == "requests");
        CHECK(error_for(full).message == "The server's queue is full (queue.max 2); retry later.");
        Failure timeout{Failure::Kind::queue_timeout};
        timeout.queue_timeout_s = 0.3;
        check_error(timeout, 503, "server_is_overloaded");
        CHECK(
            error_for(timeout).message ==
            "Waited longer than queue.timeout_s (0.3 s) in the server's queue; retry later.");
        check_error(Failure{Failure::Kind::engine_restarting}, 503, "engine_restarting");
        CHECK(error_for(Failure{Failure::Kind::engine_restarting}).type == "server_error");
        CHECK_THROWS_AS(error_for(Failure{Failure::Kind::context_length_exceeded}), std::logic_error);
    }

    TEST_CASE("Dispatch ≤ sessions, FIFO") {
        Bench b({"sessions=2", script({{"rules", {{{"prefill_ms", 100}}}}})});
        b.ready();
        std::vector<std::unique_ptr<Consumer>> c;
        c.reserve(6);
        for (int i = 0; i < 6; ++i) {
            c.push_back(std::make_unique<Consumer>(b.sched(), "req" + std::to_string(i)));
        }
        for (auto& x : c) {
            const auto g = x->wait();
            REQUIRE(final_of(g.back()) != nullptr);
            CHECK(names(g).front() == "counted");
        }
        // The engine's stdin and stdout in order: at most 2 generates without a final, sent in submission order.
        std::set<std::string> generates, open;
        std::size_t most = 0;
        std::vector<std::string> order;
        for (const json& j : b.logs("engine_traffic")) {
            const json l = json::parse(j["line"].get<std::string>(), nullptr, false);
            if (!l.is_object()) {
                continue;
            }
            if (j["dir"] == "in" && l["type"] == "generate") {
                generates.insert(l["id"]);
                open.insert(l["id"]);
                order.push_back(l["text"]);
                most = std::max(most, open.size());
            } else if (j["dir"] == "out" && l["type"] == "final") {
                open.erase(l["id"].get<std::string>());
            }
        }
        CHECK(most == 2);
        CHECK(order == std::vector<std::string>{"req0", "req1", "req2", "req3", "req4", "req5"});
    }

    TEST_CASE("Queue full") {
        Bench b(
            {"sessions=1", script({{"rules", {{{"when", {{"contains", "long"}}}, {"prefill_ms", 3000}}}}})}, fast(2));
        b.ready();
        Consumer a(b.sched(), "long A");
        Bench::until([&] { return b.sched().active().running == 1; }, 5s, "A not sent");
        Consumer w1(b.sched(), "wait 1"), w2(b.sched(), "wait 2");
        Consumer d(b.sched(), "over D");
        const auto g = d.wait();
        REQUIRE(g.size() == 1);
        const Failure* f = failure_of(g[0]);
        REQUIRE(f != nullptr);
        CHECK(f->kind == Failure::Kind::queue_full);
        // Rejected in submit(), so before A's 3 s prefill freed the slot (not a time: g[0].ms counts the Consumer
        // thread's start and wake, 110 ms at load ~90).
        CHECK(!a.done());
        CHECK(b.sched().active().queued == 2);
        const auto r = error_for(*f);
        CHECK(r.status == 429);
        CHECK(r.code == "rate_limit_exceeded");
        CHECK(r.headers == srv::Headers{{"Retry-After", "10"}});
        CHECK(b.sent("count", "over").empty());
        CHECK(b.sent("generate", "over").empty());
        CHECK(!w1.done());
    }

    TEST_CASE("Queue timeout") {
        SchedulerOptions o = fast();
        o.queue_timeout = 300ms;
        Bench b({"sessions=1", script({{"rules", {{{"when", {{"contains", "long"}}}, {"prefill_ms", 600}}}}})}, o);
        b.ready();
        Consumer a(b.sched(), "long A");
        Consumer w(b.sched(), "behind");
        const auto g = w.wait();
        const Failure* f = failure_of(g.back());
        REQUIRE(f != nullptr);
        CHECK(f->kind == Failure::Kind::queue_timeout);
        CHECK(g.back().ms >= 300);
        CHECK(g.back().ms < 300 + slack_ms(100));
        const auto r = error_for(*f);
        CHECK(r.status == 503);
        CHECK(r.code == "server_is_overloaded");
        CHECK(r.headers == srv::Headers{{"Retry-After", "10"}});
        const auto ga = a.wait();
        REQUIRE(final_of(ga.back()) != nullptr);  // sent before 300 ms: it runs past them
        CHECK(ga.back().ms >= 600);
        CHECK(b.sent("generate", "behind").empty());
    }

    TEST_CASE("Arrival checks") {
        Bench b(
            {"sessions=2",
             "context_length=4096",
             "input.max_line_bytes=4096",
             script({{"rules", {{{"type", "count"}, {"when", {{"contains", "big"}}}, {"prompt_tokens", 9000}}}}})});
        b.ready();
        Consumer longer(b.sched(), std::string(5000, 'x'));
        const auto gl = longer.wait();
        REQUIRE(gl.size() == 1);
        const Failure* fl = failure_of(gl[0]);
        REQUIRE(fl != nullptr);
        CHECK(fl->kind == Failure::Kind::context_length_exceeded);
        CHECK(!fl->prompt_tokens);
        CHECK(fl->line_bytes > 5000);
        CHECK(fl->max_line_bytes == 4096);
        CHECK(fl->context_length == 4096);
        CHECK(b.transcript().empty());  // no engine line at all

        Consumer big(b.sched(), "a big one");
        const auto gb = big.wait();
        REQUIRE(gb.size() == 1);
        const Failure* fb = failure_of(gb[0]);
        REQUIRE(fb != nullptr);
        CHECK(fb->kind == Failure::Kind::context_length_exceeded);
        CHECK(fb->prompt_tokens == 9000);
        CHECK(fb->context_length == 4096);
        CHECK(b.sent("count", "big").size() == 1);
        CHECK(b.sent("generate", "big").empty());

        Consumer ok(b.sched(), "fine");
        const auto go = ok.wait();
        REQUIRE(go.size() >= 2);
        const auto* counted = std::get_if<Counted>(&go[0].event);
        REQUIRE(counted != nullptr);
        REQUIRE(final_of(go.back()) != nullptr);
        CHECK(counted->prompt_tokens == final_of(go.back())->prompt_tokens);
        // The count's final came back before the generate went out.
        const auto traffic = b.logs("engine_traffic");
        std::optional<std::size_t> count_final, generate_sent;
        std::string count_id;
        for (std::size_t i = 0; i < traffic.size(); ++i) {
            const json l = json::parse(traffic[i]["line"].get<std::string>(), nullptr, false);
            if (!l.is_object()) {
                continue;
            }
            if (traffic[i]["dir"] == "in" && l["type"] == "count" && l["text"] == "fine") {
                count_id = l["id"];
            } else if (traffic[i]["dir"] == "out" && l["type"] == "final" && l["id"] == count_id) {
                count_final = i;
            } else if (traffic[i]["dir"] == "in" && l["type"] == "generate" && l["text"] == "fine") {
                generate_sent = i;
            }
        }
        REQUIRE(count_final);
        REQUIRE(generate_sent);
        CHECK(*count_final < *generate_sent);  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
    }

    TEST_CASE("Parking") {
        Bench b({"sessions=1", script({{"startup", {{"ready_ms", 400}}}})});
        auto fixture = serve(b.sched());
        b.start();
        b.wait_state(EngineState::starting);
        {
            TestClient c(fixture->port());
            c.send(get_health);
            const auto r = c.read_response();
            CHECK(r.status == 503);
            CHECK(ttiom::test::server::body_json(r)["status"] == "starting");
        }
        std::vector<std::unique_ptr<Consumer>> c;
        c.reserve(3);
        for (int i = 0; i < 3; ++i) {
            c.push_back(std::make_unique<Consumer>(b.sched(), "park" + std::to_string(i), true));
        }
        std::vector<std::string> counts;
        for (auto& x : c) {
            const auto g = x->wait();
            REQUIRE(final_of(g.back()) != nullptr);
            // Before ready only the due keep-alive events (the headers and keep-alive 1 at 300 ms).
            std::size_t i = 0;
            for (; i < g.size() && std::string(g[i].name()) != "counted"; ++i) {
                CHECK((g[i].name() == std::string("headers") || g[i].name() == std::string("keepalive")));
                CHECK(g[i].ms >= 300);
            }
            REQUIRE(i < g.size());
            // Ordered against the ready the Scheduler got, not ready_ms: that counts from the fake's start,
            // before the submits, so a loaded test thread shrinks the submit-relative gap below it.
            CHECK(g[i].at >= b.state_at(EngineState::ready));
        }
        for (const json& j : b.sent("count")) {
            counts.push_back(j["req"]["text"]);
        }
        CHECK(counts == std::vector<std::string>{"park0", "park1", "park2"});
        std::vector<std::string> generates;
        for (const json& j : b.sent("generate")) {
            generates.push_back(j["req"]["text"]);
        }
        CHECK(generates == std::vector<std::string>{"park0", "park1", "park2"});
        TestClient h(fixture->port());
        h.send(get_health);
        const auto r = h.read_response();
        CHECK(r.status == 200);
        CHECK(ttiom::test::server::body_json(r)["status"] == "ready");
    }

    TEST_CASE("Requeue once") {
        SUBCASE("killed before progress once, after progress, and a waiting Request") {
            // Boot 0: A hangs the step at its admission, so B is sent but never admitted and C waits (sessions 2).
            const json hang{
                {"when", {{"contains", "hold"}}}, {"actions", {{{"at", "admission"}, {"hang", {{"scope", "step"}}}}}}};
            Bench b({"sessions=2", "BOOT", script({{"boots", {{{"rules", {hang}}}, json::object()}}})});
            b.ready();
            // B and C only after A's progress: the fake writes it and freezes the step in one stretch, so B can't
            // be admitted alongside A.
            Consumer a(b.sched(), "hold A");
            Bench::until([&] { return has(a.got(), "progress"); }, 5s, "A not admitted");
            Consumer bb(b.sched(), "beta B");
            Consumer c(b.sched(), "gamma C");
            b.wait_sent("generate", "beta");
            ::kill(b.sup().pid(), SIGKILL);
            const auto ga = a.wait();
            const Failure* fa = failure_of(ga.back());
            REQUIRE(fa != nullptr);
            CHECK(fa->kind == Failure::Kind::engine_restarting);
            const auto gb = bb.wait();
            REQUIRE(final_of(gb.back()) != nullptr);
            const auto gc = c.wait();
            REQUIRE(final_of(gc.back()) != nullptr);
            const auto beta = b.sent("generate", "beta");
            REQUIRE(beta.size() == 2);
            CHECK(beta[0]["boot"] == 0);
            CHECK(beta[1]["boot"] == 1);
            CHECK(beta[0]["req"]["id"] != beta[1]["req"]["id"]);
            std::vector<json> requeued;
            for (const json& j : b.logs("warning")) {
                if (j["code"] == "requeued") {
                    requeued.push_back(j);
                }
            }
            REQUIRE(requeued.size() == 1);
            CHECK(requeued[0]["id"] == beta[0]["req"]["id"]);
            CHECK(requeued[0]["new_id"] == beta[1]["req"]["id"]);
            // Requeued at the head: B before C after the restart.
            const auto gamma = b.sent("generate", "gamma");
            REQUIRE(gamma.size() == 1);
            CHECK(gamma[0]["boot"] == 1);
            CHECK(gamma[0]["t"].get<double>() >= beta[1]["t"].get<double>());
            check_error(*fa, 503, "engine_restarting");
        }
        SUBCASE("killed before progress twice") {
            const json hang{
                {"when", {{"contains", "hold"}}}, {"actions", {{{"at", "admission"}, {"hang", {{"scope", "step"}}}}}}};
            const json hang_b1{
                {"when", {{"contains", "b1"}}}, {"actions", {{{"at", "admission"}, {"hang", {{"scope", "step"}}}}}}};
            Bench b(
                {"sessions=3",
                 "BOOT",
                 script({{"boots", {{{"rules", {hang}}}, {{"rules", {hang_b1}}}, json::object()}}})});
            b.ready();
            // b1 and b2 only after A's progress, as above: neither is admitted in boot 0.
            Consumer a(b.sched(), "hold A");
            Bench::until([&] { return has(a.got(), "progress"); }, 5s, "A not admitted");
            Consumer b1(b.sched(), "b1"), b2(b.sched(), "b2");
            b.wait_sent("generate", "b2");
            CHECK(!has(b1.got(), "progress"));
            ::kill(b.sup().pid(), SIGKILL);
            b.wait_sent("generate", "b2", 2);
            Bench::until([&] { return has(b1.got(), "progress"); }, 5s, "B1 not admitted");
            ::kill(b.sup().pid(), SIGKILL);
            for (Consumer* x : {&a, &b1, &b2}) {
                const auto g = x->wait();
                const Failure* f = failure_of(g.back());
                REQUIRE(f != nullptr);
                CHECK(f->kind == Failure::Kind::engine_restarting);
            }
            // b2 was killed before its progress both times.
            CHECK(!has(b2.got(), "progress"));
            CHECK(b.sent("generate", "b2").size() == 2);
        }
    }

    TEST_CASE("Grammar fallback") {
        // The fake refuses fb's grammar, and answers fb without one with the scripted tokens.
        const json refuse{{"when", {{"contains", "fb"}}}, {"refuse_grammar", {{"message", "m"}}}};
        const json reply{{"when", {{"contains", "fb"}, {"grammar", false}}}, {"tokens", {"x", "y"}}};
        const json long_a{{"when", {{"contains", "long"}}}, {"prefill_ms", 300}};
        const auto with_grammar = [](const std::string& text) {
            p::Generate g = gen(text);
            g.grammar = "root ::= \"x\"\n";
            return g;
        };
        // Exactly two generates of F with equal prompts, the first with grammar; one count; one warning.
        const auto check_fallback = [](Bench& b) {
            const auto fb = b.sent("generate", "fb");
            REQUIRE(fb.size() == 2);
            CHECK(fb[0]["req"].contains("grammar"));
            CHECK(!fb[1]["req"].contains("grammar"));
            CHECK(fb[0]["req"]["text"] == fb[1]["req"]["text"]);
            CHECK(fb[0]["req"]["id"] != fb[1]["req"]["id"]);
            CHECK(b.sent("count", "fb").size() == 1);
            std::vector<json> w;
            for (const json& j : b.logs("warning")) {
                if (j["code"] == "grammar_fallback") {
                    w.push_back(j);
                }
            }
            REQUIRE(w.size() == 1);
            CHECK(w[0]["id"] == fb[0]["req"]["id"]);
            CHECK(w[0]["new_id"] == fb[1]["req"]["id"]);
            CHECK(w[0]["reason"] == "unsupported_grammar");
            CHECK(w[0]["message"] == "m");
            return fb;
        };
        SUBCASE("re-sent without grammar, no new count, the scripted reply") {
            Bench b({script({{"rules", {refuse, reply}}})});
            b.ready();
            srv::AccessRecord rec;
            Consumer f(b.sched(), with_grammar("fb 1"), &rec);
            const auto g = f.wait();
            const p::FinalEvent* fin = final_of(g.back());
            REQUIRE(fin != nullptr);
            CHECK(fin->finish_reason == p::FinishReason::stop);
            const auto n = names(g);
            CHECK(std::count(n.begin(), n.end(), "counted") == 1);
            check_fallback(b);
            CHECK(rec.queue_ms.has_value());
        }
        SUBCASE("queue.max 1 with the queue full: queue_ms from the first arrival") {
            Bench b({"sessions=1", script({{"rules", {long_a, refuse, reply}}})}, fast(1));
            b.ready();
            Consumer a(b.sched(), "long A");
            Bench::until([&] { return b.sched().active().running == 1; }, 5s, "A not sent");
            srv::AccessRecord rec;
            Consumer f(b.sched(), with_grammar("fb F"), &rec);
            Consumer over(b.sched(), "over X");
            const auto go = over.wait(1s);
            const Failure* full = failure_of(go.back());
            REQUIRE(full != nullptr);
            CHECK(full->kind == Failure::Kind::queue_full);
            REQUIRE(final_of(a.wait().back()) != nullptr);
            const auto g = f.wait();
            REQUIRE(final_of(g.back()) != nullptr);
            CHECK(final_of(g.back())->finish_reason == p::FinishReason::stop);
            check_fallback(b);
            REQUIRE(rec.queue_ms.has_value());
            // F arrived just after A's 300 ms prefill began: measured from the first arrival, not the re-send.
            CHECK(*rec.queue_ms >= 250);  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
        }
        SUBCASE("a second Request waiting: the fallback keeps its place ahead of it") {
            Bench b({"sessions=1", script({{"rules", {long_a, refuse, reply}}})}, fast(2));
            b.ready();
            Consumer a(b.sched(), "long A");
            Bench::until([&] { return b.sched().active().running == 1; }, 5s, "A not sent");
            Consumer f(b.sched(), with_grammar("fb F"), nullptr);
            b.wait_sent("count", "fb");
            Consumer bb(b.sched(), "beta B");
            REQUIRE(final_of(f.wait().back()) != nullptr);
            REQUIRE(final_of(bb.wait().back()) != nullptr);
            const auto fb = check_fallback(b);
            const auto beta = b.sent("generate", "beta");
            REQUIRE(beta.size() == 1);
            CHECK(fb[1]["t"].get<double>() <= beta[0]["t"].get<double>());
            // In the engine's stdin order too.
            std::vector<std::string> order;
            for (const json& l : b.engine_in()) {
                if (l.value("type", "") == "generate") {
                    order.push_back(l["text"]);
                }
            }
            CHECK(order == std::vector<std::string>{"long A", "fb F", "fb F", "beta B"});
        }
    }

    TEST_CASE("Unrequested cancel") {
        Bench b({script({{"rules", {{{"tokens", {"a", "b"}}, {"final", {{"finish_reason", "cancel"}}}}}}})});
        b.ready();
        Consumer c(b.sched(), "x");
        const auto g = c.wait();
        const Failure* f = failure_of(g.back());
        REQUIRE(f != nullptr);
        CHECK(f->kind == Failure::Kind::engine_restarting);
        const auto n = names(g);
        CHECK(std::find(n.begin(), n.end(), "progress") != n.end());
    }

    TEST_CASE("Disconnect") {
        Bench b({"sessions=1", script({{"rules", {{{"when", {{"contains", "long"}}}, {"prefill_ms", 1000}}}}})});
        auto fixture = serve(b.sched());
        b.ready();
        {  // waiting: removed, never sent
            Consumer a(b.sched(), "long A");
            Bench::until([&] { return b.sched().active().running == 1; }, 5s, "A not sent");
            auto c = std::make_unique<TestClient>(fixture->port());
            c->send(post({{"prompt", "gone W"}}));
            Bench::until([&] { return b.sched().active().queued == 1; }, 5s, "W not queued");
            const auto closed = Clock::now();
            c->close();
            Bench::until([&] { return b.sched().active().queued == 0; }, 1s, "W not removed");
            CHECK(ms_since(closed) < slack_ms(300));
            a.wait();
            CHECK(b.sent("generate", "gone").empty());
        }
        {  // sent: one cancel; the next waiting Request only after its final
            auto c = std::make_unique<TestClient>(fixture->port());
            c->send(post({{"prompt", "long S"}}));
            b.wait_sent("generate", "long S");
            Consumer next(b.sched(), "next N");
            const auto closed = Clock::now();
            c->close();
            Bench::until([&] { return !b.sent("cancel").empty(); }, 1s, "no cancel");
            CHECK(ms_since(closed) < slack_ms(300));
            const auto g = next.wait();
            REQUIRE(final_of(g.back()) != nullptr);
            CHECK(b.sent("cancel").size() == 1);
            const std::string sid = b.sent("generate", "long S")[0]["req"]["id"];
            std::optional<std::size_t> final_at, next_at;
            const auto traffic = b.logs("engine_traffic");
            for (std::size_t i = 0; i < traffic.size(); ++i) {
                const json l = json::parse(traffic[i]["line"].get<std::string>(), nullptr, false);
                if (traffic[i]["dir"] == "out" && l.is_object() && l["type"] == "final" && l["id"] == sid) {
                    final_at = i;
                } else if (
                    traffic[i]["dir"] == "in" && l.is_object() && l["type"] == "generate" && l["text"] == "next N") {
                    next_at = i;
                }
            }
            REQUIRE(final_at);
            REQUIRE(next_at);
            CHECK(*final_at < *next_at);  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
        }
    }

    TEST_CASE("Header rule, streaming") {
        SUBCASE("passing, keep-alives until the output") {
            const json tokens = json::array(
                {{{"text", "a"}, {"ms", 1000}}, {{"text", "b"}, {"ms", 300}}, {{"text", "c"}, {"ms", 300}}});
            Bench b({script({{"rules", {{{"tokens", tokens}}}}})});
            auto fixture = serve(b.sched());
            b.ready();
            best_of("passing", [&] {
                Misses m;
                TestClient c(fixture->port());
                const auto t0 = Clock::now();
                c.send(post({{"prompt", "s"}, {"stream", true}}));
                const auto r = c.read_response();
                REQUIRE(r.status == 200);
                const auto lines = sse_lines(r, t0);
                REQUIRE(lines.size() >= 3);
                // Headers at the count, not by the keep-alive timer: a count later than 300 ms takes the other branch.
                miss(
                    m,
                    lines[0].j["event"] == "counted" && lines[1].j["event"] == "headers",
                    "first " + lines[0].j["event"].dump() + " " + lines[1].j["event"].dump());
                for (const auto& l : lines) {
                    if (l.j["event"] == "headers") {
                        miss(m, l.j["ms"].get<double>() < slack_ms(100), "headers ms " + l.j["ms"].dump());
                        miss(m, l.client_ms < slack_ms(100), "headers client_ms " + str(l.client_ms));
                    }
                }
                std::size_t ka = 0;
                bool output = false;
                for (const auto& l : lines) {
                    if (l.j["event"] == "token") {
                        output = true;
                    }
                    if (l.j["event"] == "keepalive") {
                        CHECK(!output);
                        ++ka;
                        const int n = l.j["n"];
                        const double due = 300.0 * n;
                        miss(
                            m,
                            n == static_cast<int>(ka),
                            "keepalive " + std::to_string(ka) + " n " + std::to_string(n));
                        CHECK(l.client_ms >= due);
                        CHECK(l.j["ms"].get<double>() >= due);
                        miss(m, l.j["ms"].get<double>() < due + slack_ms(100), "keepalive ms " + l.j["ms"].dump());
                    }
                }
                // A generate started late lets the token at +1000 ms pass the 4th grid point.
                miss(m, ka == 3, "keepalives " + std::to_string(ka));
                CHECK(lines.back().j["event"] == "final");
                return m;
            });
        }
        SUBCASE("parked: headers at the first keep-alive, then a too-long count in-stream") {
            // A fresh Bench per attempt: the case needs a starting engine. Late only adds keep-alives (the fake's
            // start + ready_ms 500 + the count ran past 900 ms at load ~90), so their number is k >= 1.
            best_of("parked", [&] {
                Misses m;
                Bench b(
                    {"context_length=4096",
                     script(
                         {{"startup", {{"ready_ms", 500}}},
                          {"rules",
                           {{{"type", "count"}, {"when", {{"contains", "big"}}}, {"prompt_tokens", 9000}}}}})});
                auto fixture = serve(b.sched());
                b.start();
                TestClient c(fixture->port());
                const auto t0 = Clock::now();
                c.send(post({{"prompt", "big"}, {"stream", true}}));
                const auto r = c.read_response();
                REQUIRE(r.status == 200);
                const auto lines = sse_lines(r, t0);
                REQUIRE(lines.size() >= 3);
                CHECK(lines[0].j["event"] == "headers");
                CHECK(lines[0].client_ms >= 300);
                miss(m, lines[0].j["ms"].get<double>() < 300 + slack_ms(100), "headers ms " + lines[0].j["ms"].dump());
                for (std::size_t i = 1; i + 1 < lines.size(); ++i) {
                    CHECK(lines[i].j["event"] == "keepalive");
                    miss(
                        m,
                        lines[i].j["n"] == static_cast<int>(i),
                        "keepalive " + std::to_string(i) + " " + lines[i].j.dump());
                }
                const Line& f = lines.back();
                CHECK(f.j["event"] == "failure");
                CHECK(f.j["kind"] == "context_length_exceeded");
                CHECK(f.j["prompt_tokens"] == 9000);
                // Counted once the engine was ready, so after it.
                const auto f_at = t0 + std::chrono::duration_cast<Clock::duration>(
                                           std::chrono::duration<double, std::milli>(f.client_ms));
                CHECK(f_at >= b.state_at(EngineState::ready));
                return m;
            });
        }
    }

    TEST_CASE("Header rule, non-streaming") {
        const json kill100{
            {"when", {{"contains", "die early"}}},
            {"tokens", {{{"text", "a"}, {"ms", 100}}}},
            {"actions", {{{"at", 1}, {"signal", "SIGKILL"}}}}};
        const json kill1000{
            {"when", {{"contains", "die late"}}},
            {"tokens", {{{"text", "a"}, {"ms", 1000}}}},
            {"actions", {{{"at", 1}, {"signal", "SIGKILL"}}}}};
        Bench b({script({{"rules", {kill1000, {{"when", {{"contains", "slow"}}}, {"prefill_ms", 1000}}}}})});
        auto fixture = serve(b.sched());
        b.ready();
        best_of("slow", [&] {
            Misses m;
            TestClient c(fixture->port());
            const auto t0 = Clock::now();
            c.send(post({{"prompt", "slow"}}));
            const auto r = c.read_response();
            CHECK(r.status == 200);
            CHECK(r.header("transfer-encoding") == "chunked");
            REQUIRE(r.complete);  // so the next attempt finds the Session free
            REQUIRE(!r.chunks.empty());
            miss(m, r.chunks.size() == 4, "chunks " + std::to_string(r.chunks.size()));
            for (std::size_t i = 0; i + 1 < r.chunks.size(); ++i) {
                CHECK(r.chunks[i].data == "\n");
                const double due = 300.0 * static_cast<double>(i + 1);
                const double at = std::chrono::duration<double, std::milli>(r.chunks[i].at - t0).count();
                CHECK(at >= due);
                miss(m, at < due + slack_ms(100), "chunk " + std::to_string(i) + " at " + str(at));
            }
            CHECK(json::parse(r.body)["final"] == "stop");
            return m;
        });
        {
            TestClient c(fixture->port());
            c.send(post({{"prompt", "die late"}}));
            const auto r = c.read_response();
            CHECK(r.status == 200);
            CHECK(!r.complete);
            CHECK(r.closed);
        }
        b.wait_state(EngineState::ready, 2);
        // Quick and die early: the outcome must beat the header deadline at any load (the 100 ms prefill, count and
        // round trips raced 300 ms at load ~90), so the deadline is the production 60 s; both end at their outcome,
        // so it costs no time.
        SchedulerOptions o = fast();
        o.nonstream_keepalive = 60'000ms;
        Bench d({script({{"rules", {kill100, {{"when", {{"contains", "quick"}}}, {"prefill_ms", 100}}}}})}, o);
        auto fixture_d = serve(d.sched());
        d.ready();
        {
            TestClient c(fixture_d->port());
            c.send(post({{"prompt", "quick"}}));
            const auto r = c.read_response();
            CHECK(r.status == 200);
            CHECK(r.header("content-length"));
            CHECK(!r.header("transfer-encoding"));
            CHECK(ttiom::test::server::body_json(r)["final"] == "stop");
        }
        {
            TestClient c(fixture_d->port());
            c.send(post({{"prompt", "die early"}}));
            const auto r = c.read_response();
            CHECK(r.status == 503);
            CHECK(ttiom::test::server::error_code(r) == "engine_restarting");
            CHECK(r.header("retry-after") == "10");
        }
    }

    TEST_CASE("Health") {
        const json slow{{"when", {{"contains", "slow"}}}, {"prefill_ms", 2000}};
        Bench b({"sessions=2", "BOOT", script({{"boots", {{{"rules", {slow}}}, {{"startup", {{"ready_ms", 300}}}}}}})});
        auto fixture = serve(b.sched(), {"sk-test"});
        b.ready();
        Consumer s1(b.sched(), "slow 1"), s2(b.sched(), "slow 2"), s3(b.sched(), "slow 3");
        Bench::until(
            [&] { return b.sched().active().running == 2 && b.sched().active().queued == 1; },
            5s,
            "not 2 running and 1 queued");
        const auto health = [&] {
            TestClient c(fixture->port());
            c.send(get_health);
            return c.read_response();
        };
        {
            const auto r = health();
            CHECK(r.status == 200);
            CHECK(
                ttiom::test::server::body_json(r) ==
                json{{"status", "ready"}, {"sessions", 2}, {"running", 2}, {"queued", 1}});
        }
        ::kill(b.sup().pid(), SIGKILL);
        b.wait_state(EngineState::restarting);
        {
            const auto r = health();
            CHECK(r.status == 503);
            CHECK(ttiom::test::server::body_json(r)["status"] == "restarting");
        }
        b.wait_state(EngineState::ready, 2);
        const auto r = health();
        CHECK(r.status == 200);
        CHECK(ttiom::test::server::body_json(r)["status"] == "ready");
    }

    TEST_CASE("count()") {
        Bench b(
            {"context_length=4096",
             "input.max_line_bytes=4096",
             "BOOT",
             script(
                 {{"boots",
                   {{{"rules",
                      {{{"type", "count"}, {"when", {{"contains", "big"}}}, {"prompt_tokens", 9000}},
                       {{"type", "count"}, {"when", {{"contains", "crash"}}}, {"delay_ms", 2000}}}}},
                    json::object()}}})});
        b.ready();
        const auto ok = b.sched().count(p::Text{"hello"}, nullptr);
        REQUIRE(std::holds_alternative<Counted>(ok));
        CHECK(std::get<Counted>(ok).prompt_tokens > 0);
        const auto big = b.sched().count(p::Text{"big"}, nullptr);
        REQUIRE(std::holds_alternative<Failure>(big));
        CHECK(std::get<Failure>(big).kind == Failure::Kind::context_length_exceeded);
        CHECK(std::get<Failure>(big).prompt_tokens == 9000);
        const auto line = b.sched().count(p::Text{std::string(5000, 'y')}, nullptr);
        REQUIRE(std::holds_alternative<Failure>(line));
        CHECK(!std::get<Failure>(line).prompt_tokens);
        // Across a restart: the lost count is sent again after the next ready.
        std::thread killer([&] {
            b.wait_sent("count", "crash");
            ::kill(b.sup().pid(), SIGKILL);
        });
        const auto across = b.sched().count(p::Text{"crash"}, nullptr);
        killer.join();
        REQUIRE(std::holds_alternative<Counted>(across));
        CHECK(b.sent("count", "crash").size() == 2);
    }

    TEST_CASE("command()") {
        const auto final_of_command = [](const std::variant<p::FinalEvent, Failure, Disconnected>& x) {
            REQUIRE(std::holds_alternative<p::FinalEvent>(x));
            return std::get<p::FinalEvent>(x);
        };
        SUBCASE("answered while a generate runs at sessions 1 and the queue is full; at queue.max 0; as sent") {
            const json rules = {
                {{"when", {{"contains", "long"}}}, {"prefill_ms", 1500}},
                {{"type", "cache.get"},
                 {"when", {{"index", 0}}},
                 {"final",
                  {{"finish_reason", "done"}, {"error", nullptr}, {"result", {{"entry", "e"}, {"parent", nullptr}}}}}},
                {{"type", "cache.delete"}, {"error", {{"code", "bad_request"}, {"message", "scripted"}}}}};
            Bench b({"sessions=1", "input.max_line_bytes=4096", script({{"rules", rules}})}, fast(1));
            b.ready();
            Consumer a(b.sched(), "long A");
            Bench::until([&] { return b.sched().active().running == 1; }, 5s, "A not sent");
            Consumer w(b.sched(), "wait W");
            Consumer full(b.sched(), "full F");
            REQUIRE(failure_of(full.wait().back()) != nullptr);
            CHECK(failure_of(full.wait().back())->kind == Failure::Kind::queue_full);

            const auto t0 = Clock::now();
            const p::FinalEvent got = final_of_command(b.sched().command(p::CacheGet{"", "e"}, nullptr));
            CHECK(ms_since(t0) < slack_ms(1000));
            CHECK(!a.done());
            CHECK(got.finish_reason == p::FinishReason::done);
            CHECK(got.result == json{{"entry", "e"}, {"parent", nullptr}});
            const auto sent = b.sent("cache.get");
            REQUIRE(sent.size() == 1);
            CHECK(sent[0]["req"]["entry"] == "e");
            CHECK(sent[0]["req"]["id"] == got.id);  // the scheduler's id

            // Error finals as the engine sent them: the fake's unknown_entry, a scripted one.
            const p::FinalEvent unknown = final_of_command(b.sched().command(p::CacheGet{"", "e"}, nullptr));
            CHECK(unknown.finish_reason == p::FinishReason::error);
            REQUIRE(unknown.error);
            CHECK(unknown.error->code == p::ErrorCode::unknown_entry);  // NOLINT(bugprone-unchecked-optional-access)
            const p::FinalEvent scripted = final_of_command(b.sched().command(p::CacheDelete{"", "e"}, nullptr));
            REQUIRE(scripted.error);
            CHECK(scripted.error->code == p::ErrorCode::bad_request);  // NOLINT(bugprone-unchecked-optional-access)
            CHECK(scripted.error->message == "scripted");              // NOLINT(bugprone-unchecked-optional-access)

            // A line over input.max_line_bytes fails like a count's.
            const auto big = b.sched().command(p::CheckRender{"", "e", p::Text{std::string(5000, 'y')}}, nullptr);
            REQUIRE(std::holds_alternative<Failure>(big));
            CHECK(std::get<Failure>(big).kind == Failure::Kind::context_length_exceeded);
            CHECK(std::get<Failure>(big).line_bytes > 4096);
            CHECK(b.sent("cache.check_render").empty());

            for (const p::Request& r :
                 {p::Request{p::Generate{}}, p::Request{p::Score{}}, p::Request{p::Count{}}, p::Request{p::Cancel{}}}) {
                CHECK_THROWS_AS(b.sched().command(r, nullptr), std::invalid_argument);
            }
            a.wait();
            w.wait();

            Bench z({}, fast(0));
            z.ready();
            CHECK(final_of_command(z.sched().command(p::CacheStats{}, nullptr)).finish_reason == p::FinishReason::done);
        }
        SUBCASE("parked before ready") {
            Bench b({script({{"startup", {{"ready_ms", 400}}}})});
            b.start();
            b.wait_state(EngineState::starting);
            const p::FinalEvent got = final_of_command(b.sched().command(p::CacheStats{}, nullptr));
            CHECK(got.finish_reason == p::FinishReason::done);
            const auto sent = b.sent("cache.stats");
            REQUIRE(sent.size() == 1);
            CHECK(sent[0]["t"].get<double>() > 0.3);  // the fake's clock: only after its ready
        }
        SUBCASE("sent once more after an engine end, then Failure{engine_restarting}") {
            Bench b({script({{"rules", {{{"type", "cache.stats"}, {"delay_ms", 3000}}}}})});
            b.ready();
            std::thread killer([&] {
                b.wait_sent("cache.stats", "");
                ::kill(b.sup().pid(), SIGKILL);
                b.wait_sent("cache.stats", "", 2);
                ::kill(b.sup().pid(), SIGKILL);
            });
            const auto t0 = Clock::now();
            const auto x = b.sched().command(p::CacheStats{}, nullptr);
            killer.join();
            REQUIRE(std::holds_alternative<Failure>(x));
            CHECK(std::get<Failure>(x).kind == Failure::Kind::engine_restarting);
            CHECK(ms_since(t0) < slack_ms(3000));
            const auto sent = b.sent("cache.stats");
            REQUIRE(sent.size() == 2);
            CHECK(sent[0]["req"]["id"] != sent[1]["req"]["id"]);
        }
        SUBCASE("Failure{queue_timeout} past queue.timeout_s while sent") {
            SchedulerOptions o = fast();
            o.queue_timeout = 300ms;
            Bench b({script({{"rules", {{{"type", "cache.stats"}, {"delay_ms", 1000}}}}})}, o);
            b.ready();
            const auto t0 = Clock::now();
            const auto x = b.sched().command(p::CacheStats{}, nullptr);
            REQUIRE(std::holds_alternative<Failure>(x));
            CHECK(std::get<Failure>(x).kind == Failure::Kind::queue_timeout);
            CHECK(ms_since(t0) >= 300);
            CHECK(ms_since(t0) < 300 + slack_ms(100));
            CHECK(b.sent("cache.stats").size() == 1);
            CHECK(b.sched().active().queued == 0);
        }
        SUBCASE("Disconnected on a disconnect, its late final dropped; Failure at shutdown") {
            Bench b({script({{"rules", {{{"type", "cache.get"}, {"delay_ms", 3000}}}}})});
            std::atomic<int> result{-1};
            auto fixture = serve(b.sched(), {}, &result);
            b.ready();
            auto c = std::make_unique<TestClient>(fixture->port());
            const std::string body = json{{"entry", "e"}}.dump();
            c->send(
                "POST /test/command HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: " +
                std::to_string(body.size()) + "\r\n\r\n" + body);
            b.wait_sent("cache.get", "");
            CHECK(b.sched().active().queued == 1);
            const auto closed = Clock::now();
            c->close();
            Bench::until([&] { return b.sched().active().queued == 0; }, 1s, "the command not removed");
            CHECK(ms_since(closed) < slack_ms(300));
            Bench::until([&] { return result != -1; }, 1s, "the route's command() did not return");
            CHECK(result == 2);  // Disconnected
            const std::string late_id = b.sent("cache.get").at(0)["req"]["id"];

            std::thread late([&] {
                Bench::until([&] { return b.sched().active().queued == 1; }, 5s, "the command not waiting");
                CHECK(b.sched().fail_all() == 0);
            });
            const auto x = b.sched().command(p::CacheGet{"", "f"}, nullptr);
            late.join();
            REQUIRE(std::holds_alternative<Failure>(x));
            CHECK(std::get<Failure>(x).kind == Failure::Kind::engine_restarting);
            b.sched().begin_shutdown();
            const auto after = b.sched().command(p::CacheStats{}, nullptr);
            REQUIRE(std::holds_alternative<Failure>(after));
            CHECK(std::get<Failure>(after).kind == Failure::Kind::engine_restarting);

            // The disconnected command's final comes after its delay_ms and changes nothing.
            Bench::until(
                [&] {
                    for (const json& j : b.logs("engine_traffic")) {
                        const json l = json::parse(j["line"].get<std::string>(), nullptr, false);
                        if (j["dir"] == "out" && l.is_object() && l["type"] == "final" && l["id"] == late_id) {
                            return true;
                        }
                    }
                    return false;
                },
                5s,
                "the late final not seen");
            CHECK(result == 2);
            CHECK(b.sched().active().queued == 0);
            CHECK(b.sched().active().running == 0);
        }
    }

    TEST_CASE("render check: the hold, its release and the check") {
        SUBCASE("the check line comes before the queued B's generate, with A's engine id") {
            Bench b(check_sets());
            b.ready();
            Handle a = b.sched().submit(gen("alpha"), bound());
            Bench::until([&] { return b.sched().active().running == 1; }, 5s, "A not sent");
            Consumer c(b.sched(), "bravo");
            const RequestEvent end = drive(a);
            REQUIRE(std::holds_alternative<p::FinalEvent>(end));
            const std::string a_id = std::get<p::FinalEvent>(end).id;
            CHECK(a.check_due());
            std::this_thread::sleep_for(50ms);
            CHECK(b.sent("generate", "bravo").empty());  // held
            const auto x = a.check_render(check_line());
            REQUIRE(std::holds_alternative<p::FinalEvent>(x));
            const auto& f = std::get<p::FinalEvent>(x);
            CHECK(f.id == a_id);
            CHECK(f.finish_reason == p::FinishReason::done);
            CHECK(f.result == json{{"entry", "e"}, {"result", "match"}});
            REQUIRE(final_of(c.wait().back()) != nullptr);
            const auto checks = b.sent("cache.check_render");
            REQUIRE(checks.size() == 1);
            CHECK(checks[0]["req"]["id"] == a_id);
            CHECK(checks[0]["req"]["entry"] == "e");
            const long check_at = line_index(b, "cache.check_render");
            const long b_at = line_index(b, "generate", "bravo");
            REQUIRE(check_at >= 0);
            CHECK(check_at < b_at);
        }
        SUBCASE("no check and no decline: B goes after 1 s") {
            Bench b(check_sets());
            b.ready();
            Handle a = b.sched().submit(gen("alpha"), bound());
            Bench::until([&] { return b.sched().active().running == 1; }, 5s, "A not sent");
            Consumer c(b.sched(), "bravo");
            REQUIRE(std::holds_alternative<p::FinalEvent>(drive(a)));
            const auto t0 = Clock::now();  // just after the hold was set, on the pipe thread
            b.wait_sent("generate", "bravo");
            const double waited = ms_since(t0);
            CHECK(waited >= 950);  // t0 is taken a little after the hold's start
            CHECK(waited <= slack_ms(1200));
            REQUIRE(final_of(c.wait().back()) != nullptr);
            // A late check is still sent.
            CHECK(std::holds_alternative<p::FinalEvent>(a.check_render(check_line())));
            CHECK(b.sent("cache.check_render").size() == 1);
        }
        SUBCASE("decline_check and ~Handle release B at once") {
            for (const bool destroy : {false, true}) {
                CAPTURE(destroy);
                Bench b(check_sets());
                b.ready();
                auto a = std::make_unique<Handle>(b.sched().submit(gen("alpha"), bound()));
                Bench::until([&] { return b.sched().active().running == 1; }, 5s, "A not sent");
                Consumer c(b.sched(), "bravo");
                REQUIRE(std::holds_alternative<p::FinalEvent>(drive(*a)));
                std::this_thread::sleep_for(50ms);
                CHECK(b.sent("generate", "bravo").empty());
                const auto t0 = Clock::now();
                if (destroy) {
                    a.reset();
                } else {
                    a->decline_check();
                }
                b.wait_sent("generate", "bravo");
                CHECK(ms_since(t0) < slack_ms(200));
                REQUIRE(final_of(c.wait().back()) != nullptr);
                CHECK(b.sent("cache.check_render").empty());
            }
        }
        SUBCASE("no hold without the flag, without ready.prompt_cache, or on an error or cancelled final") {
            for (const char* how : {"unflagged", "engine off", "error", "cancel"}) {
                CAPTURE(how);
                const std::string h = how;
                const json extra = h == "error" ? json::array(
                                                      {{{"when", {{"contains", "alpha"}}},
                                                        {"prefill_ms", 300},
                                                        {"final",
                                                         {{"finish_reason", "error"},
                                                          {"error", {{"code", "bad_request"}, {"message", "x"}}}}}}})
                                                : json::array();
                Bench b(check_sets(h != "engine off", extra));
                b.ready();
                Handle a = b.sched().submit(gen("alpha"), h == "unflagged" ? srv::SubmitOptions{} : bound());
                Bench::until([&] { return b.sched().active().running == 1; }, 5s, "A not sent");
                Consumer c(b.sched(), "bravo");
                if (h == "cancel") {
                    a.cancel();
                    CHECK(std::holds_alternative<Disconnected>(a.next()));
                } else {
                    drive(a);
                }
                const auto t0 = Clock::now();
                b.wait_sent("generate", "bravo");
                CHECK(ms_since(t0) < slack_ms(500));
                CHECK(!a.check_due());
                REQUIRE(final_of(c.wait().back()) != nullptr);
            }
        }
        SUBCASE("a count is not held") {
            Bench b(check_sets());
            b.ready();
            Handle a = b.sched().submit(gen("alpha"), bound());
            REQUIRE(std::holds_alternative<p::FinalEvent>(drive(a)));
            const auto t0 = Clock::now();
            CHECK(std::holds_alternative<Counted>(b.sched().count(p::Text{"count me"}, nullptr)));
            CHECK(ms_since(t0) < slack_ms(300));
            a.decline_check();
        }
        SUBCASE("a check is not resent after an engine end") {
            const json extra = json::array({{{"type", "cache.check_render"}, {"delay_ms", 3000}}});
            Bench b(check_sets(true, extra));
            b.ready();
            Handle a = b.sched().submit(gen("alpha"), bound());
            REQUIRE(std::holds_alternative<p::FinalEvent>(drive(a)));
            std::thread killer([&] {
                b.wait_sent("cache.check_render", "");
                ::kill(b.sup().pid(), SIGKILL);
            });
            const auto x = a.check_render(check_line());
            killer.join();
            REQUIRE(std::holds_alternative<Failure>(x));
            CHECK(std::get<Failure>(x).kind == Failure::Kind::engine_restarting);
            b.wait_state(EngineState::ready, 2);
            std::this_thread::sleep_for(100ms);
            CHECK(b.sent("cache.check_render").size() == 1);
        }
    }

    TEST_CASE("Shutdown hooks") {
        Bench b({"sessions=1", script({{"rules", {{{"when", {{"contains", "long"}}}, {"prefill_ms", 3000}}}}})});
        b.ready();
        Consumer a(b.sched(), "long A");
        Bench::until([&] { return b.sched().active().running == 1; }, 5s, "A not sent");
        Consumer w(b.sched(), "wait W");
        Bench::until([&] { return b.sched().active().queued == 1; }, 5s, "W not queued");
        b.sched().begin_shutdown();
        Consumer late(b.sched(), "late");
        const auto gl = late.wait();
        REQUIRE(gl.size() == 1);
        REQUIRE(failure_of(gl[0]) != nullptr);
        CHECK(failure_of(gl[0])->kind == Failure::Kind::engine_restarting);
        CHECK(std::holds_alternative<Failure>(b.sched().count(p::Text{"c"}, nullptr)));
        CHECK(b.sched().fail_all() == 1);
        for (Consumer* x : {&a, &w}) {
            const auto g = x->wait();
            REQUIRE(failure_of(g.back()) != nullptr);
            CHECK(failure_of(g.back())->kind == Failure::Kind::engine_restarting);
        }
        Bench::until([&] { return b.sent("cancel").size() == 1; }, 5s, "no cancel");
    }
}
