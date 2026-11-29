// SPDX-License-Identifier: Apache-2.0

// build/ttiom as a process against 002-ENGINE/ENGINE/PROCESS's Spec: the command line, exit codes, signals, EOF,
// a closed stdout and the step watchdog, each through a subprocess (test/support/subprocess.hpp); then Watchdog and
// TimedBackend in-process. Expected codes and orders come from the Spec's tables. Suite startup: the startup failures
// before the device on $TTIOM_MODEL_DIR: a manifest without the Coded Pack (on a copy), a cap below the ledger.

#include <doctest/doctest.h>

#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <map>
#include <mutex>
#include <nlohmann/json.hpp>
#include <optional>
#include <regex>
#include <sstream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "support/engine_harness.hpp"
#include "support/thread_masks.hpp"
#include "subprocess.hpp"
#include "ttiom/engine/backend.hpp"
#include "ttiom/engine/codec.hpp"
#include "ttiom/engine/fake_backend.hpp"
#include "ttiom/engine/watchdog.hpp"
#include "ttiom/hostcache/host_cache.hpp"
#include "ttiom/protocol/event.hpp"

using namespace std::chrono_literals;
using nlohmann::json;
using ttiom::engine::Backend;
using ttiom::engine::TimedBackend;
using ttiom::engine::Watchdog;
using ttiom::test::Subprocess;
using Clock = Subprocess::Clock;

namespace {

// ---- Subprocess scenarios: all started at once on first use (each start costs ~0.3 s, most of it a sleep) ----

struct Outcome {
    Subprocess::Finished f;
    std::vector<json> out, err;  // every line parsed
    Clock::time_point event{};   // the scenario's own instant: the signal, the close, the last line before the hang
    std::string parse_error;     // a line that is not JSON
    std::string strict_error;    // a JSON line that is not a strict protocol line
};

// A JSON object, else `o.parse_error` is set; a strict protocol line of `stream`, else `o.strict_error` is set
// (--print-config's config on stdout is checked without a stream).
json parse_line(const std::string& text, ttiom::protocol::Stream stream, Outcome& o) {
    json j = json::parse(text, nullptr, false);
    if (j.is_discarded() || !j.is_object()) {
        o.parse_error = "not a JSON object: " + text;
        return j;
    }
    const bool printed_config = stream == ttiom::protocol::Stream::out && j.value("type", "") == "config";
    if (auto problem =
            ttiom::test::engine::strict_problem(text, printed_config ? std::nullopt : std::optional(stream))) {
        o.strict_error = std::move(*problem);
    }
    return j;
}

Outcome collect(Subprocess& p, Clock::time_point deadline) {
    Outcome o;
    o.f = p.finish(deadline);
    for (const auto& l : o.f.out) {
        o.out.push_back(parse_line(l.text, ttiom::protocol::Stream::out, o));
    }
    for (const auto& l : o.f.err) {
        o.err.push_back(parse_line(l.text, ttiom::protocol::Stream::err, o));
    }
    return o;
}

std::string generate(const std::string& id, int max_tokens, bool ignore_eos = false) {
    json r{{"type", "generate"}, {"id", id}, {"text", "hi"}, {"max_tokens", max_tokens}, {"temperature", 0}};
    if (ignore_eos) {
        r["ignore_eos"] = true;
    }
    return r.dump() + "\n";
}

bool is_type(const std::string& text, std::string_view type) {
    const json j = json::parse(text, nullptr, false);
    return j.is_object() && j.value("type", "") == type;
}

std::vector<std::string> ttiom(std::vector<std::string> args) {
    args.insert(args.begin(), TTIOM_BIN);
    return args;
}

using Scenario = std::function<Outcome()>;

// Runs the argv; writes `input` and closes stdin when `close` is set.
Scenario plain(std::vector<std::string> args, std::string input = "", bool close = true) {
    return [args = std::move(args), input = std::move(input), close] {
        Subprocess p(ttiom(args));
        const auto deadline = Clock::now() + Subprocess::default_timeout();
        if (!input.empty()) {
            p.write(input);
        }
        if (close) {
            p.close_stdin();
        }
        return collect(p, deadline);
    };
}

// ---- Bounds shared by the timed cases ----
// Most bounds sit on the engine's own figures (the fatal's "no progress for N ms", events' t), which a late read
// cannot change; a bound on the test's clock starts at the last line read, as a late read only shortens it. The
// slack is for ~30 subprocesses and their reader threads at once on a machine loaded far above its 16 cores.

// The hang scenarios' step_timeout_ms (hang, hang_sessions, deadline).
constexpr std::int64_t hang_timeout_ms = 1000;
constexpr double hang_timeout_s = hang_timeout_ms / 1000.0;
constexpr double watchdog_period_s = 0.1;  // Watchdog: min(timeout / 10, 100 ms)
// The figures below: 60 runs of the suite at 1-minute load 22-171, cpu some avg10 65-99, io full avg60 0.0.
// The watchdog thread's own late wakeup: a fatal's N may be over the timeout by its period plus this. Measured: N
// 1,000-1,101 ms at a 1,000 ms timeout (hang, hang_sessions), 3,000-3,098 ms at 3,000 ms (join_stall).
constexpr double wakeup_slack_s = 1.0;
// From the read of a watchdog fatal (then _Exit) to the reap on the test's clock. Measured: up to 0.037 s.
constexpr double exit_slack_s = 1.0;
// The stop cases (sigterm, stdout_closed): "within 2 s" of the event, plus the test clock's load slack, over 2x the
// worst overrun recorded (event -> exit 3.76 s at load 86-96). Measured: up to 1.0 s, of it 0.05 s to the cancel
// final (one step) and up to 0.95 s of the exit-0 path (profile save, destructors, reap).
constexpr double stop_promise_s = 2.0;
constexpr double stop_bound_s = stop_promise_s + 4.0;
// The stop cases' request: 1000 tokens at 50 ms a step, >= 50 s without the stop, which is what the cases prove.
constexpr int stop_tokens = 1000;
constexpr std::int64_t stop_step_ms = 50;
static_assert(stop_bound_s * 4 < stop_tokens * stop_step_ms / 1000.0);

// One long request; `act` after its first token, stamped as the event.
Scenario after_first_token(std::function<void(Subprocess&)> act) {
    return [act = std::move(act)] {
        Subprocess p(ttiom({"--fake-backend", "--set", "fake.step_ms=" + std::to_string(stop_step_ms)}));
        const auto deadline = Clock::now() + Subprocess::default_timeout();
        p.write(generate("long", stop_tokens, true));
        Clock::time_point event{};
        if (p.wait_line(Subprocess::Stream::out, [](const std::string& l) { return is_type(l, "token"); }, deadline)) {
            act(p);
            event = Clock::now();
        }
        Outcome o = collect(p, deadline);
        o.event = event;
        return o;
    };
}

// Requests written at once; the watchdog fires in the hung step.
Outcome hang_scenario(const std::vector<std::string>& sets, const std::string& input) {
    std::vector<std::string> args{"--fake-backend", "--set", "step_timeout_ms=" + std::to_string(hang_timeout_ms)};
    for (const std::string& s : sets) {
        args.insert(args.end(), {"--set", s});
    }
    Subprocess p(ttiom(args));
    const auto deadline = Clock::now() + Subprocess::default_timeout();
    p.write(input);
    Outcome o = collect(p, deadline);
    // The last line of either stream before the failure path's first line.
    for (std::size_t i = 0; i < o.out.size(); ++i) {
        if (o.out[i].value("finish_reason", "") == "error") {
            break;
        }
        o.event = std::max(o.event, o.f.out[i].at);
    }
    for (std::size_t i = 0; i < o.err.size(); ++i) {
        if (o.err[i].value("type", "") != "fatal") {
            o.event = std::max(o.event, o.f.err[i].at);
        }
    }
    return o;
}

// The fill-join scenarios: step 0's fake joined reads land `marks` times, `every_ms` apart, each a progress mark;
// then, with `stall`, the step blocks. Their step_timeout_ms is 3,000, not the hang scenarios' 1,000: the fake's step
// thread is not pinned, and at load 36-55 it got no mark out for 1.0-1.06 s (no progress for 1016, 1041 and 1064 ms,
// the watchdog on time), which a 1,000 ms timeout over 200-600 ms marks did not survive (exit 5).
constexpr std::int64_t join_timeout_ms = 3000;
constexpr double join_timeout_s = join_timeout_ms / 1000.0;
constexpr double join_beat_s = join_timeout_s / 2;  // engine.cpp's beat: step_timeout_ms / 2 (under 10 s)

struct Join {
    std::int64_t marks;
    std::int64_t every_ms;
    bool stall;
    [[nodiscard]] constexpr double every_s() const { return static_cast<double>(every_ms) / 1000.0; }
    [[nodiscard]] constexpr double marks_s() const { return static_cast<double>(marks) * every_s(); }
};
// 25 marks 200 ms apart: a 5 s step under the 3 s timeout; a mark may come 2.8 s late.
constexpr Join join_long{.marks = 25, .every_ms = 200, .stall = false};
// 4 marks 800 ms apart (3.2 s, longer than the timeout), then the step blocks: the watchdog fires one timeout after
// the last mark. A mark may come 2.2 s late.
constexpr Join join_stalled{.marks = 4, .every_ms = 800, .stall = true};
static_assert(join_long.marks * join_long.every_ms > join_timeout_ms);
static_assert(join_stalled.marks * join_stalled.every_ms > join_timeout_ms);

// One 4-token request whose step 0 joins fake fill reads as `j` says; `close`: stdin closes after it. The event is
// the write.
Outcome join_scenario(const Join& j, bool close) {
    std::vector<std::string> args{
        "--fake-backend",
        "--set",
        "step_timeout_ms=" + std::to_string(join_timeout_ms),
        "--set",
        "fake.join_at_step=0",
        "--set",
        "fake.join_marks=" + std::to_string(j.marks),
        "--set",
        "fake.join_every_ms=" + std::to_string(j.every_ms),
        "--set",
        std::string("fake.join_stall=") + (j.stall ? "true" : "false")};
    Subprocess p(ttiom(args));
    const auto deadline = Clock::now() + Subprocess::default_timeout();
    p.write(generate("a", 4));
    const auto written = Clock::now();
    if (close) {
        p.close_stdin();
    }
    Outcome o = collect(p, deadline);
    o.event = written;
    return o;
}

// A hangs in its first step (step_timeout_ms 1000); once its admission's progress shows, in one write, 240 queued
// requests and a cancel of each, while stdout is no longer read: the reader blocks on the full pipe holding
// queue_mutex, the watchdog's fail() waits for it, and only the exit deadline ends the process. The event is the
// write. (Written before A's admission, the flood would block the reader before any step, and nothing would fail.)
Outcome deadline_scenario() {
    Subprocess p(ttiom(
        {"--fake-backend",
         "--set",
         "step_timeout_ms=" + std::to_string(hang_timeout_ms),
         "--set",
         "fake.hang_at_step=0"}));
    const auto deadline = Clock::now() + Subprocess::default_timeout();
    p.write(generate("a", 8));
    (void)p.wait_line(Subprocess::Stream::out, [](const std::string& l) { return is_type(l, "progress"); }, deadline);
    p.hold_stdout();
    std::string input;
    for (int k = 0; k < 240; ++k) {
        input += generate("q" + std::to_string(k), 8);
    }
    for (int k = 0; k < 240; ++k) {
        input += json{{"type", "cancel"}, {"id", "q" + std::to_string(k)}}.dump() + "\n";
    }
    p.write(input);
    const auto written = Clock::now();
    Outcome o = collect(p, deadline);
    o.event = written;
    return o;
}

std::string temp_dir() {
    const char* tmp = std::getenv("TMPDIR");  // NOLINT(concurrency-mt-unsafe): nothing sets it meanwhile
    std::string templ = std::string(tmp != nullptr && *tmp != '\0' ? tmp : "/tmp") + "/ttiom-process-XXXXXX";
    if (mkdtemp(templ.data()) == nullptr) {
        throw std::runtime_error("mkdtemp " + templ);
    }
    return templ;
}

Outcome exit3_scenario() {
    const std::string dir = temp_dir();
    Outcome o = plain({"--model-dir", dir}, "", false)();
    std::filesystem::remove(dir);
    return o;
}

Outcome calibrate_exit3_scenario() {
    const std::string dir = temp_dir();
    Outcome o = plain({"--calibrate-reader", "--model-dir", dir})();
    std::filesystem::remove(dir);
    return o;
}

// --calibrate-reader with the test's environment less TTIOM_MODEL_DIR: no model_dir at all.
Outcome calibrate_no_model_dir_scenario() {
    std::vector<std::string> env;
    for (char** e = ::environ; *e != nullptr; ++e) {
        if (!std::string_view(*e).starts_with("TTIOM_MODEL_DIR=")) {
            env.emplace_back(*e);
        }
    }
    Subprocess p(ttiom({"--calibrate-reader"}), env);
    const auto deadline = Clock::now() + Subprocess::default_timeout();
    p.close_stdin();
    return collect(p, deadline);
}

// hang_sessions' steps before the hung one.
constexpr std::int64_t hang_sessions_step_ms = 10;
constexpr std::int64_t hang_sessions_at_step = 20;

// a and b written at once; the fake throws in step 3. The cancel of an unknown id after b is a marker: the reader
// handles lines in order, so its unknown_cancel warning before the fatal shows b was queued before the failure.
// Without it, b may rightly get nothing (ENGINE-JSONL.md § Lifecycle: after a failure the lines read get nothing):
// a reader preempted between a and b at load 44 let the step thread reach step 3 first.
constexpr std::int64_t throw_step_ms = 20;  // the reader's margin: 3 steps, 60 ms, to queue b and read the marker
Outcome throw_scenario() {
    return plain(
        {"--fake-backend", "--set", "fake.step_ms=" + std::to_string(throw_step_ms), "--set", "fake.throw_at_step=3"},
        generate("a", 8) + generate("b", 8) + json{{"type", "cancel"}, {"id", "none"}}.dump() + "\n",
        false)();
}

// Every scenario, started at once; the hang first, being the longest.
std::map<std::string, std::shared_future<Outcome>>& runs() {
    static std::map<std::string, std::shared_future<Outcome>> futures = [] {
        const std::vector<std::pair<std::string, Scenario>> scenarios = {
            {"hang",
             [] {
                 return hang_scenario({"fake.hang_at_step=3"}, generate("a", 8) + generate("b", 8) + generate("c", 8));
             }},
            // 8 two-token prompts share step 0; at 10 ms a step all 8 decode in step 20's shared window.
            {"hang_sessions",
             [] {
                 std::string input;
                 for (int k = 0; k < 8; ++k) {
                     input += generate("s" + std::to_string(k), 1000, true);
                 }
                 return hang_scenario(
                     {"sessions=8",
                      "fake.step_ms=" + std::to_string(hang_sessions_step_ms),
                      "fake.hang_at_step=" + std::to_string(hang_sessions_at_step)},
                     input);
             }},
            {"join", [] { return join_scenario(join_long, true); }},
            {"join_stall", [] { return join_scenario(join_stalled, false); }},
            {"deadline", deadline_scenario},
            {"sigterm", after_first_token([](Subprocess& p) { p.signal(SIGTERM); })},
            {"stdout_closed", after_first_token([](Subprocess& p) { p.close_stdout(); })},
            {"eof", plain({"--fake-backend"}, generate("a", 4) + generate("b", 4))},
            {"throw", throw_scenario},
            {"warn", plain({"--fake-backend", "--set", "fake.warn_at_step=1"}, generate("a", 4))},
            {"unknown_key", plain({"--fake-backend", "--set", "no.such_key=1"})},
            {"wrong_type", plain({"--fake-backend", "--set", "context_length=\"x\""})},
            {"out_of_range", plain({"--fake-backend", "--set", "context_length=131073"})},
            {"skip_inactive", plain({"--fake-backend", "--set", "moe.skip.mass_budget=0.2"}, generate("a", 4))},
            {"skip_out_of_range", plain({"--fake-backend", "--set", "moe.skip.threshold=1.5"})},
            {"bogus", plain({"--fake-backend", "--bogus"})},
            {"set_without_eq", plain({"--fake-backend", "--set", "context_length"})},
            {"config_without_value", plain({"--fake-backend", "--config"})},
            {"print_config", plain({"--fake-backend", "--print-config"})},
            {"version", plain({"--version"})},
            {"help", plain({"--help"})},
            {"exit3", exit3_scenario},
            {"calibrate_exit3", calibrate_exit3_scenario},
            {"calibrate_no_model_dir", calibrate_no_model_dir_scenario},
            {"calibrate_seconds_zero", plain({"--calibrate-reader", "--calibrate-seconds", "0"})},
            {"calibrate_seconds_alone", plain({"--calibrate-seconds", "5"})},
        };
        std::map<std::string, std::shared_future<Outcome>> f;
        for (const auto& [name, run] : scenarios) {
            f[name] = std::async(std::launch::async, run).share();
        }
        return f;
    }();
    return futures;
}

const Outcome& run(const std::string& name) {
    const Outcome& o = runs().at(name).get();
    MESSAGE(name << ": " << o.f.seconds << " s spawn to exit");
    REQUIRE_MESSAGE(o.parse_error.empty(), o.parse_error);
    CHECK_MESSAGE(o.strict_error.empty(), o.strict_error);
    REQUIRE_FALSE(o.f.killed);
    return o;
}

std::vector<json> of_type(const std::vector<json>& lines, std::string_view type) {
    std::vector<json> r;
    for (const auto& j : lines) {
        if (j.value("type", "") == type) {
            r.push_back(j);
        }
    }
    return r;
}

double seconds(Clock::duration d) { return std::chrono::duration<double>(d).count(); }

// The watchdog fatal's N ("<call> made no progress for N ms", app/main.cpp), in seconds, checked against the
// timeout: at least the timeout, at most its period and the watchdog thread's late wakeup over it.
double check_fatal_idle(const json& fatal, double timeout_s) {
    const std::string message = fatal.value("message", "");
    std::smatch m;
    REQUIRE_MESSAGE(std::regex_search(message, m, std::regex("made no progress for ([0-9]+) ms")), message);
    const double idle_s = std::stod(m[1].str()) / 1000.0;
    CHECK_MESSAGE(idle_s >= timeout_s, message);
    CHECK_MESSAGE(idle_s <= timeout_s + watchdog_period_s + wakeup_slack_s, message);
    return idle_s;
}

// The engine clock's span from ready to the fatal (load only lengthens it).
double ready_to_fatal(const Outcome& o, const json& fatal) {
    const auto ready = of_type(o.err, "ready");
    REQUIRE(ready.size() == 1);
    return fatal.value("t", 0.0) - ready[0].value("t", 0.0);
}

// A hang scenario's timing: the watchdog fires one timeout into the hung step (the fatal's N), after the steps before
// it (`before_s`, on the engine clock), and the process exits promptly after the fatal. Not bounded on the test's
// clock from the last line before the hang: that span also holds the scheduling of ~30 processes at once (4.0 and
// 4.4 s at load 89-97, with the watchdog on time).
void check_hang_timing(const std::string& name, const Outcome& o, double before_s) {
    const json& fatal = o.err.back();
    const double idle_s = check_fatal_idle(fatal, hang_timeout_s);
    const double to_fatal = ready_to_fatal(o, fatal);
    CHECK(to_fatal >= before_s + hang_timeout_s);
    const double from_fatal = seconds(o.f.exited - o.f.err.back().at);
    CHECK(from_fatal <= exit_slack_s);
    MESSAGE(
        name << ": no progress for " << idle_s << " s, " << to_fatal << " s ready to fatal, fatal read "
             << seconds(o.f.err.back().at - o.event) << " s after the last event before the hang, exit " << from_fatal
             << " s after");
}

void check_bad_config(const std::string& name, const std::string& named) {
    const Outcome& o = run(name);
    CHECK(o.f.exit_code == 2);
    CHECK(o.out.empty());
    REQUIRE(o.err.size() == 1);
    CHECK(o.err[0].value("type", "") == "fatal");
    CHECK(o.err[0].value("code", "") == "bad_config");
    CHECK_MESSAGE(o.err[0].value("message", "").find(named) != std::string::npos, o.err[0].dump());
}

// ---- In-process: Watchdog and TimedBackend ----

struct Fired {
    std::mutex mutex;
    std::vector<std::pair<std::string, std::int64_t>> calls;

    Watchdog::OnTimeout callback() {
        return [this](std::string_view call, std::int64_t ms) {
            const std::lock_guard lock(mutex);
            calls.emplace_back(std::string(call), ms);
        };
    }
    std::size_t count() {
        const std::lock_guard lock(mutex);
        return calls.size();
    }
};

struct NoNotices final : ttiom::engine::Notices {
    void warning(std::string_view, std::string_view) override {}
    void cache_loaded(double, std::uint32_t, std::uint32_t) override {}
    void host_cache_loaded(const ttiom::HostCacheLoadReport&) override {}
    void diag(const nlohmann::json&) override {}
    void memory_ledger(const nlohmann::json&) override {}
};

// A Backend whose calls each sleep `sleep` (or throw when `throws`).
class SleepyBackend final : public Backend {
public:
    std::chrono::milliseconds sleep{0};
    bool throws = false;

    using Backend::prefill;
    using Backend::reset;
    using Backend::sample;
    using Backend::window;
    ttiom::engine::ModelInfo info() const override { return {259, 0, 1, 1024, 0, 0, 1, 2048}; }
    const ttiom::engine::Codec& codec() const override { return codec_; }
    void load_initial_experts(bool) override { act(); }
    void reset(std::int32_t) override { act(); }
    std::int64_t position(std::int32_t) const override { return 0; }
    void prefill(std::int32_t, std::span<const std::int32_t>, std::size_t) override { act(); }
    void end_prompt(std::int32_t, bool, std::int64_t) override { act(); }
    void window(std::span<const ttiom::engine::Part>) override { act(); }
    void sample(std::span<const ttiom::engine::SampleRow>, std::span<std::int32_t> out) override {
        act();
        std::fill(out.begin(), out.end(), 3);
    }
    ttiom::engine::Counters counters() const override { return {}; }
    ttiom::engine::Picks session_picks(std::int32_t) const override { return {}; }
    bool save_profile() override {
        act();
        return true;
    }

private:
    void act() const {
        std::this_thread::sleep_for(sleep);
        if (throws) {
            throw std::runtime_error("sleepy");
        }
    }
    ttiom::engine::ByteCodec codec_;
};

const std::vector<std::int32_t> one_token{3};

// $TTIOM_MODEL_DIR's manifest without the Coded Pack, and symlinks to the other files it lists: nothing unlisted
// (usage-profile.learned, the journal) is linked, so the engine cannot write into the real Model Directory.
struct NoCodedPackCopy {
    std::filesystem::path dir;
    NoCodedPackCopy() {
        const char* model = std::getenv("TTIOM_MODEL_DIR");  // NOLINT(concurrency-mt-unsafe): read only
        REQUIRE(model != nullptr);
        const std::filesystem::path source(model);
        const char* tmp = std::getenv("TMPDIR");  // NOLINT(concurrency-mt-unsafe): read only
        std::string templ = std::string(tmp != nullptr && *tmp != '\0' ? tmp : "/tmp") + "/ttiom-nocoded-XXXXXX";
        REQUIRE(mkdtemp(templ.data()) != nullptr);
        dir = templ;
        std::ifstream in(source / "manifest.json");
        REQUIRE(in.good());
        nlohmann::json manifest = nlohmann::json::parse(in);
        nlohmann::json files = nlohmann::json::array();
        bool had_coded = false;
        for (const auto& f : manifest.at("files")) {
            const std::string name = f.at("name");
            if (name == "coded-pack.gguf") {
                had_coded = true;
                continue;
            }
            std::filesystem::create_symlink(source / name, dir / name);
            files.push_back(f);
        }
        CHECK(had_coded);  // else the case would not test a Coded Pack removed from the manifest
        manifest["files"] = files;
        std::ofstream(dir / "manifest.json") << manifest.dump();
    }
    ~NoCodedPackCopy() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);  // the symlinks only, never their targets
    }
};

// The deadline of the startup cases on the real Model Directory: steps model_dir and reader O_DIRECT-read ~49 MiB of
// its pack headers, which wait behind other jobs' disk I/O (20 s killed one at io full avg10 59; < 1 s quiet).
Clock::duration startup_deadline() { return 3 * Subprocess::default_timeout(); }

// Removes a test's temp directory tree on scope exit.
struct Remove {
    std::filesystem::path path;
    explicit Remove(std::filesystem::path p) : path(std::move(p)) {}
    Remove(const Remove&) = delete;
    Remove& operator=(const Remove&) = delete;
    ~Remove() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

}  // namespace

TEST_SUITE("process") {
    // The first case: its time is the subprocess scenarios' launch plus the hang (doctest runs cases in file order).
    TEST_CASE("hang: the watchdog fails the running and queued requests, then exit 5") {
        const Outcome& o = run("hang");
        CHECK(o.f.exit_code == 5);
        const auto finals = of_type(o.out, "final");
        REQUIRE(finals.size() == 3);
        for (std::size_t i = 0; i < 3; ++i) {
            CHECK(finals[i].value("id", "") == std::string(1, static_cast<char>('a' + i)));  // running, then queued
            CHECK(finals[i].value("finish_reason", "") == "error");
        }
        CHECK(o.out.back() == finals.back());  // nothing follows on stdout
        REQUIRE(!o.err.empty());
        CHECK(of_type(o.err, "fatal").size() == 1);
        CHECK(o.err.back().value("type", "") == "fatal");  // nothing follows on stderr
        CHECK(o.err.back().value("code", "") == "step_timeout");
        CHECK_MESSAGE(o.err.back().value("message", "").find("window") != std::string::npos, o.err.back().dump());
        CHECK(o.f.out.back().at <= o.f.err.back().at);
        check_hang_timing("hang", o, 0.0);
    }

    TEST_CASE("hang at sessions=8: the watchdog fails the 8 running requests in a shared step, then exit 5") {
        const Outcome& o = run("hang_sessions");
        CHECK(o.f.exit_code == 5);
        const auto finals = of_type(o.out, "final");
        REQUIRE(finals.size() == 8);
        for (std::size_t i = 0; i < 8; ++i) {
            CHECK(finals[i].value("id", "") == "s" + std::to_string(i));  // admission order
            CHECK(finals[i].value("finish_reason", "") == "error");
            CHECK(finals[i].value("completion_tokens", 0) >= 1);  // all 8 were decoding
        }
        CHECK(o.out.back() == finals.back());
        REQUIRE(!o.err.empty());
        CHECK(of_type(o.err, "fatal").size() == 1);
        CHECK(o.err.back().value("type", "") == "fatal");
        CHECK(o.err.back().value("code", "") == "step_timeout");
        check_hang_timing(
            "hang_sessions", o, static_cast<double>(hang_sessions_at_step * hang_sessions_step_ms) / 1000.0);
    }

    TEST_CASE("fill joins: a step that keeps landing joined reads outlives step_timeout_ms; busy keeps stdout alive") {
        const Outcome& o = run("join");
        CHECK(o.f.exit_code == 0);
        CHECK(of_type(o.err, "fatal").empty());
        const auto finals = of_type(o.out, "final");
        REQUIRE(finals.size() == 1);
        CHECK(finals[0].value("finish_reason", "") == "length");
        CHECK(finals[0].value("completion_tokens", 0) == 4);
        CHECK(seconds(o.f.exited - o.event) >= join_long.marks_s());  // the joins alone
        // Engine side (a late read cannot change ms): each busy line ends a silence of at least the beat
        // (step_timeout_ms / 2) and, by the Liveness guarantee, under the beat plus step_timeout_ms. Not under
        // step_timeout_ms alone: a late wakeup of the backend's thread under load delays a mark, and the silence from
        // the admission's progress also holds the step's start (a busy line with ms 1,037 at a 500 ms beat, load 55).
        const auto busy = of_type(o.out, "busy");
        // On time one line every 8 marks (1.6 s), 3 in the step; 2 need the first by 3.5 s, 1.9 s of mark delay.
        CHECK(busy.size() >= 2);
        for (const json& b : busy) {
            CHECK_MESSAGE(b.value("ms", 0.0) >= join_beat_s * 1000.0, b.dump());
            CHECK_MESSAGE(b.value("ms", 0.0) < (join_beat_s + join_timeout_s) * 1000.0, b.dump());
        }
        // Read side: the busy lines reach the driver while the step runs, not at its end. The walk starts at the
        // first stdout line, as the process's startup is in no guarantee and has no upper limit under load. The bound
        // is the beat plus one mark period (on time) plus 2.0 s for a late mark and the reader's own delay on a loaded
        // machine (a mark 1.06 s late at load 36; a busy line read 1.365 s after the line before it at load 80); it
        // stays under the >= 5.0 s the step would be silent without busy.
        constexpr double gap_bound = join_beat_s + join_long.every_s() + 2.0;
        static_assert(gap_bound < join_long.marks_s());
        double max_gap = 0;
        double max_late = 0;  // read gap - ms over the busy lines: the delivery delay
        bool token = false;
        for (std::size_t i = 1; i < o.out.size() && !token; ++i) {
            const double gap = seconds(o.f.out[i].at - o.f.out[i - 1].at);
            CHECK_MESSAGE(gap < gap_bound, o.f.out[i].text);
            max_gap = std::max(max_gap, gap);
            if (o.out[i].value("type", "") == "busy") {
                max_late = std::max(max_late, gap - o.out[i].value("ms", 0.0) / 1000.0);
            }
            token = o.out[i].value("type", "") == "token";
        }
        CHECK(token);
        MESSAGE(
            "join: " << busy.size() << " busy, max read gap " << max_gap << " s, max read gap - ms " << max_late
                     << " s");
    }

    TEST_CASE(
        "fill joins: a join that stops landing ends with step_timeout one step_timeout_ms after its last mark, exit "
        "5") {
        const Outcome& o = run("join_stall");
        CHECK(o.f.exit_code == 5);
        const auto finals = of_type(o.out, "final");
        REQUIRE(finals.size() == 1);
        CHECK(finals[0].value("finish_reason", "") == "error");
        CHECK(finals[0]["error"].value("code", "") == "step_timeout");
        REQUIRE(!o.err.empty());
        const json& fatal = o.err.back();
        CHECK(fatal.value("type", "") == "fatal");
        CHECK(fatal.value("code", "") == "step_timeout");
        // Engine side, as under load the marks no longer all cross the beat (a busy line per mark would need a
        // period over the 1.5 s beat, under 2x headroom against the timeout). Ends one timeout after its last mark:
        // the fatal's N, the watchdog's idle since the last mark.
        const double idle_s = check_fatal_idle(fatal, join_timeout_s);
        // The marks kept the call alive past the timeout: without them resetting the watchdog, the fatal would come
        // one timeout after the step's start.
        const double to_fatal = ready_to_fatal(o, fatal);
        CHECK(to_fatal >= join_stalled.marks_s() + join_timeout_s);
        // The marks show on stdout: the 3rd mark comes at >= 2.4 s, past the beat, so at least one busy line.
        CHECK(!of_type(o.out, "busy").empty());
        // The lower bound on the write: the marks and the timeout; load only lengthens it. The exit follows the
        // fatal promptly (_Exit after the fail; a late read of the fatal only shortens the span).
        const double from_write = seconds(o.f.exited - o.event);
        const double from_fatal = seconds(o.f.exited - o.f.err.back().at);
        MESSAGE(
            "join_stall: exit " << from_write << " s after the write, " << from_fatal << " s after the fatal's read, "
                                << idle_s << " s idle, " << to_fatal << " s ready to fatal");
        CHECK(from_write >= join_stalled.marks_s() + join_timeout_s);
        CHECK(from_fatal <= exit_slack_s);
    }

    TEST_CASE("exit deadline: a fail() blocked behind a full stdout pipe still exits 5, 5-10 s after the last line") {
        const Outcome& o = run("deadline");
        CHECK(o.f.exit_code == 5);
        const double s = seconds(o.f.exited - o.event);
        MESSAGE("deadline: exit " << s << " s after the write");
        CHECK(s >= 5.0);
        CHECK(s <= 10.0);
    }

    TEST_CASE("throw: final error for running and queued requests, fatal backend_error, exit 4") {
        // Conclusive when the marker's unknown_cancel comes before the fatal (b was queued before the failure); up to
        // 3 attempts, the first from the shared launch, at least one conclusive.
        std::optional<Outcome> again;
        bool conclusive = false;
        for (int attempt = 0; attempt < 3 && !conclusive; ++attempt) {
            if (attempt > 0) {
                again = throw_scenario();
                REQUIRE_MESSAGE(again->parse_error.empty(), again->parse_error);
                REQUIRE_FALSE(again->f.killed);
            }
            const Outcome& o = attempt == 0 ? run("throw") : *again;
            CHECK(o.f.exit_code == 4);
            REQUIRE(!o.err.empty());
            CHECK(o.err.back().value("type", "") == "fatal");
            CHECK(o.err.back().value("code", "") == "backend_error");
            conclusive = std::any_of(o.err.begin(), o.err.end(), [](const json& e) {
                return e.value("type", "") == "warning" && e.value("code", "") == "unknown_cancel";
            });
            const auto finals = of_type(o.out, "final");
            MESSAGE("throw attempt " << attempt << ": " << finals.size() << " finals, marker seen " << conclusive);
            if (!conclusive) {
                continue;
            }
            CHECK_MESSAGE(o.strict_error.empty(), o.strict_error);
            REQUIRE(finals.size() == 2);
            CHECK(finals[0].value("id", "") == "a");
            CHECK(finals[1].value("id", "") == "b");
            for (const auto& f : finals) {
                CHECK(f.value("finish_reason", "") == "error");
            }
        }
        CHECK(conclusive);
    }

    TEST_CASE("warn: a promotion_failed warning, the request ends normally, exit 0 on EOF") {
        const Outcome& o = run("warn");
        CHECK(o.f.exit_code == 0);
        const auto warnings = of_type(o.err, "warning");
        REQUIRE(warnings.size() == 1);
        CHECK(warnings[0].value("code", "") == "promotion_failed");
        const auto finals = of_type(o.out, "final");
        REQUIRE(finals.size() == 1);
        const std::string reason = finals[0].value("finish_reason", "");
        CHECK((reason == "stop" || reason == "length"));
    }

    TEST_CASE("skip_inactive: once at startup for a rule key set while candidates is off; none at the defaults") {
        const Outcome& o = run("skip_inactive");
        CHECK(o.f.exit_code == 0);
        const auto warnings = of_type(o.err, "warning");
        REQUIRE(warnings.size() == 1);
        CHECK(warnings[0].value("code", "") == "skip_inactive");
        CHECK(warnings[0].value("message", "").find("moe.skip.mass_budget") != std::string::npos);
        CHECK(of_type(o.out, "final").size() == 1);
        CHECK(of_type(run("eof").err, "warning").empty());
    }

    TEST_CASE("EOF: both requests finish, then exit 0; the config event is the first stderr line") {
        const Outcome& o = run("eof");
        CHECK(o.f.exit_code == 0);
        const auto finals = of_type(o.out, "final");
        REQUIRE(finals.size() == 2);
        for (const auto& f : finals) {
            CHECK(f.value("finish_reason", "") != "cancel");
            CHECK(f.value("finish_reason", "") != "error");
        }
        REQUIRE(!o.err.empty());
        CHECK(o.err[0].value("type", "") == "config");
        CHECK(of_type(o.err, "fatal").empty());
    }

    TEST_CASE("thread masks: after a request, only the main thread has threads.step_cpu; pc_sweeper is on aux_cpus") {
        // The fake's Prompt Cache is on (4 GiB "auto"), so its Store's sweeper runs: started on the Step Thread, it
        // would inherit threads.step_cpu (006-CACHE/ENGINE-STARTUP-MASKS-LEDGER). engine_startup checks the rest.
        Subprocess p({TTIOM_BIN, "--fake-backend"});
        const auto deadline = Clock::now() + Subprocess::default_timeout();
        const auto config_line =
            p.wait_line(Subprocess::Stream::err, [](const std::string& l) { return is_type(l, "config"); }, deadline);
        REQUIRE(config_line.has_value());
        const json config = json::parse(config_line->text).at("config");  // NOLINT(bugprone-unchecked-optional-access)
        p.write(generate("a", 4));
        REQUIRE(p.wait_line(
                     Subprocess::Stream::out, [](const std::string& l) { return is_type(l, "final"); }, deadline)
                    .has_value());
        const int step_cpu = config.at("threads.step_cpu").get<int>();
        std::vector<int> aux = ::ttiom::host::parse_cpu_list(config.at("threads.aux_cpus").get<std::string>());
        std::sort(aux.begin(), aux.end());
        int sweepers = 0;
        for (const auto& m : ::ttiom::test::engine::thread_masks(p.pid())) {
            INFO("thread ", m.tid, " (", m.name, ")");
            if (m.tid != p.pid()) {
                CHECK(std::find(m.cpus.begin(), m.cpus.end(), step_cpu) == m.cpus.end());
            }
            if (m.name == "pc_sweeper") {
                ++sweepers;
                CHECK(std::includes(aux.begin(), aux.end(), m.cpus.begin(), m.cpus.end()));
            }
        }
        CHECK(sweepers == 1);
        p.close_stdin();
        CHECK(p.finish(deadline).exit_code == 0);
    }

    TEST_CASE("thread masks with the SSD Tier: only the main thread has threads.step_cpu; its threads on aux_cpus") {
        // Engine::run opens the SSD Tier on the Step Thread: its writer and the fake's read thread would inherit
        // threads.step_cpu (006-CACHE/SSD-THREADS-STEP-CPU).
        std::string tmpl = (std::filesystem::temp_directory_path() / "ttiom-process-ssd-XXXXXX").string();
        REQUIRE(mkdtemp(tmpl.data()) != nullptr);
        const Remove tmp(tmpl);
        Subprocess p(
            {TTIOM_BIN,
             "--fake-backend",
             "--set",
             "prompt_cache.ssd.dirs=" + json::array({{{"path", (tmp.path / "pc").string()}, {"max_gib", 1}}}).dump()});
        const auto deadline = Clock::now() + Subprocess::default_timeout();
        const auto config_line =
            p.wait_line(Subprocess::Stream::err, [](const std::string& l) { return is_type(l, "config"); }, deadline);
        REQUIRE(config_line.has_value());
        const json config = json::parse(config_line->text).at("config");  // NOLINT(bugprone-unchecked-optional-access)
        const auto ready_line =
            p.wait_line(Subprocess::Stream::err, [](const std::string& l) { return is_type(l, "ready"); }, deadline);
        REQUIRE(ready_line.has_value());
        // NOLINTNEXTLINE(bugprone-unchecked-optional-access)
        REQUIRE(json::parse(ready_line->text).at("prompt_cache").contains("ssd"));  // else the dir was unusable
        p.write(generate("a", 4));
        REQUIRE(p.wait_line(
                     Subprocess::Stream::out, [](const std::string& l) { return is_type(l, "final"); }, deadline)
                    .has_value());
        const int step_cpu = config.at("threads.step_cpu").get<int>();
        std::vector<int> aux = ::ttiom::host::parse_cpu_list(config.at("threads.aux_cpus").get<std::string>());
        std::sort(aux.begin(), aux.end());
        std::map<std::string, int> named;
        for (const auto& m : ::ttiom::test::engine::thread_masks(p.pid())) {
            INFO("thread ", m.tid, " (", m.name, ")");
            if (m.tid != p.pid()) {
                CHECK(std::find(m.cpus.begin(), m.cpus.end(), step_cpu) == m.cpus.end());
            }
            if (m.name == "pc_ssd_writer" || m.name == "pc_fake_reads" || m.name == "pc_sweeper") {
                ++named[m.name];
                CHECK(std::includes(aux.begin(), aux.end(), m.cpus.begin(), m.cpus.end()));
            }
        }
        CHECK(named == std::map<std::string, int>{{"pc_fake_reads", 1}, {"pc_ssd_writer", 1}, {"pc_sweeper", 1}});
        p.close_stdin();
        CHECK(p.finish(deadline).exit_code == 0);
    }

    TEST_CASE("SIGTERM after the first token: final cancel, exit 0 within 2 s, no fatal") {
        const Outcome& o = run("sigterm");
        REQUIRE(o.event != Clock::time_point{});
        CHECK(o.f.exit_code == 0);
        const auto finals = of_type(o.out, "final");
        REQUIRE(finals.size() == 1);
        CHECK(finals[0].value("finish_reason", "") == "cancel");
        CHECK(of_type(o.err, "fatal").empty());
        // "Within 2 s": the signal to the reap under stop_bound_s, far under the >= 50 s the request runs without the
        // stop. Logged split at the cancel final's read: the stop itself (one step), then the exit-0 path.
        Clock::time_point final_read{};
        for (std::size_t i = 0; i < o.out.size(); ++i) {
            if (o.out[i].value("type", "") == "final") {
                final_read = o.f.out[i].at;
            }
        }
        const double to_exit = seconds(o.f.exited - o.event);
        MESSAGE(
            "sigterm: cancel final read " << seconds(final_read - o.event) << " s after the signal, exit "
                                          << seconds(o.f.exited - final_read) << " s after, "
                                          << finals[0].value("completion_tokens", 0) << " tokens");
        CHECK(to_exit <= stop_bound_s);
    }

    TEST_CASE("stdout closed after the first token: exit 0 within 2 s, no fatal") {
        const Outcome& o = run("stdout_closed");
        REQUIRE(o.event != Clock::time_point{});
        CHECK(o.f.exit_code == 0);
        CHECK(of_type(o.err, "fatal").empty());
        // "Within 2 s" as in the SIGTERM case: the close to the reap under stop_bound_s.
        const double to_exit = seconds(o.f.exited - o.event);
        MESSAGE("stdout_closed: exit " << to_exit << " s after the close");
        CHECK(to_exit <= stop_bound_s);
    }

    TEST_CASE("bad config: exit 2 with one fatal bad_config naming the key or option") {
        check_bad_config("unknown_key", "no.such_key");
        check_bad_config("wrong_type", "context_length");
        check_bad_config("out_of_range", "context_length");
        check_bad_config("skip_out_of_range", "moe.skip.threshold");
        check_bad_config("bogus", "--bogus");
        check_bad_config("set_without_eq", "--set");
        check_bad_config("config_without_value", "--config");
    }

    TEST_CASE("--print-config: one config event on stdout, nothing on stderr, exit 0") {
        const Outcome& o = run("print_config");
        CHECK(o.f.exit_code == 0);
        CHECK(o.err.empty());
        REQUIRE(o.out.size() == 1);
        CHECK(o.out[0].value("type", "") == "config");
        CHECK(o.out[0].at("config").contains("fake.salt"));
        CHECK(o.out[0].at("config").at("input.max_line_bytes") == 8388608);
    }

    TEST_CASE("--version and --help: exit 0, plain text") {
        const auto& v = runs().at("version").get();
        CHECK(v.f.exit_code == 0);
        REQUIRE(v.f.out.size() == 1);
        CHECK(std::regex_match(v.f.out[0].text, std::regex(R"(ttiom \S+ \(\S+, tt-metal \S+\))")));
        const auto& h = runs().at("help").get();
        CHECK(h.f.exit_code == 0);
        std::string text;
        for (const auto& l : h.f.out) {
            text += l.text + "\n";
        }
        CHECK(text.find("--fake-backend") != std::string::npos);
        CHECK(text.find("--calibrate-reader") != std::string::npos);
        CHECK(text.find("--calibrate-seconds") != std::string::npos);
        CHECK(text.find("docs/engine.md") != std::string::npos);
    }

    TEST_CASE("docs/engine.md lists every key of the config event") {
        const Outcome& o = run("print_config");
        REQUIRE(o.out.size() == 1);
        std::ifstream f(TTIOM_SOURCE_DIR "/docs/engine.md");
        REQUIRE(f.good());
        std::stringstream doc;
        doc << f.rdbuf();
        for (const auto& item : o.out[0].at("config").items()) {
            CHECK_MESSAGE(doc.str().find("`" + item.key() + "`") != std::string::npos, item.key());
        }
    }

    TEST_CASE("exit 3: an empty Model Directory without --fake-backend, after the config event") {
        const Outcome& o = run("exit3");
        CHECK(o.f.exit_code == 3);
        CHECK(o.out.empty());
        REQUIRE(o.err.size() == 2);
        CHECK(o.err[0].value("type", "") == "config");
        CHECK(o.err[1].value("type", "") == "fatal");
        CHECK(o.err[1].value("code", "") == "startup_failed");
    }

    TEST_CASE("--calibrate-reader: no model_dir or a bad --calibrate-seconds exits 2; an empty directory exits 3") {
        check_bad_config("calibrate_no_model_dir", "model_dir");
        check_bad_config("calibrate_seconds_zero", "--calibrate-seconds");
        check_bad_config("calibrate_seconds_alone", "--calibrate-seconds");
        const Outcome& o = run("calibrate_exit3");
        CHECK(o.f.exit_code == 3);
        CHECK(o.out.empty());
        REQUIRE(o.err.size() == 1);  // no config event: the mode serves nothing
        CHECK(o.err[0].value("type", "") == "fatal");
        CHECK(o.err[0].value("code", "") == "startup_failed");
        CHECK(o.err[0].value("message", "").starts_with("model_dir: "));
    }

    TEST_CASE("watchdog: steps under the timeout never fire") {
        // Under load a 10 ms sleep can wake 200 ms late; the watchdog then fires rightly (the call outlasted the
        // timeout). So every call is timed from outside: an attempt whose longest call stayed under the timeout is
        // conclusive and must not fire; up to 5 attempts, at least one conclusive.
        std::string longest_ms;  // of each inconclusive attempt
        bool conclusive = false;
        for (int attempt = 0; attempt < 5 && !conclusive; ++attempt) {
            Fired fired;
            SleepyBackend inner;
            inner.sleep = 10ms;
            auto longest = std::chrono::steady_clock::duration::zero();
            {
                Watchdog wd(50ms, fired.callback());
                TimedBackend timed(inner, wd);
                const auto measured = [&](auto&& call) {
                    const auto t0 = std::chrono::steady_clock::now();
                    call();
                    longest = std::max(longest, std::chrono::steady_clock::now() - t0);
                };
                for (int i = 0; i < 6; ++i) {  // 18 calls, 180 ms timed in all: the clock restarts per call
                    measured([&] { timed.reset(); });
                    measured([&] { timed.window(one_token, {}); });
                    measured([&] { (void)timed.sample({}, 0); });
                }
                std::this_thread::sleep_for(60ms);  // idle after the last step: nothing is timed
            }
            conclusive = longest < 50ms;
            if (conclusive) {
                CHECK(fired.count() == 0);
            } else {
                longest_ms +=
                    std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(longest).count()) + " ";
            }
        }
        CAPTURE(longest_ms);
        CHECK(conclusive);
    }

    TEST_CASE("watchdog: a step past the timeout fires once with its call and time") {
        Fired fired;
        SleepyBackend inner;
        inner.sleep = 150ms;
        {
            Watchdog wd(50ms, fired.callback());
            TimedBackend timed(inner, wd);
            timed.window(one_token, {});
            timed.window(one_token, {});  // a second long step: the watchdog has stopped
        }
        REQUIRE(fired.count() == 1);
        CHECK(fired.calls[0].first == "window");
        CHECK(fired.calls[0].second >= 50);
        CHECK(fired.calls[0].second < 150);
    }

    TEST_CASE("watchdog: Progress marks keep a long prefill alive") {
        // Each 30 ms chunk is its own timed call under a 100 ms timeout; under load a chunk's sleep can wake > 70 ms
        // late and the watchdog then fires rightly. So the gaps are timed from outside, in the caller's Progress: each
        // gap (reset, every chunk, end_prompt) holds whole timed calls, so a gap under the timeout proves its calls
        // were. An attempt with every gap under it is conclusive and must not fire; up to 5, at least one conclusive.
        std::string longest_ms;  // of each inconclusive attempt
        bool conclusive = false;
        for (int attempt = 0; attempt < 5 && !conclusive; ++attempt) {
            Fired fired;
            NoNotices notices;
            const auto config = ttiom::test::engine::fake_config({"fake.step_ms=30", "prefill.chunk_tokens=32"});
            ttiom::engine::FakeBackend fake(config, notices);
            const std::vector<std::int32_t> prompt(std::size_t{6} * 32, 3);
            auto longest = std::chrono::steady_clock::duration::zero();
            {
                Watchdog wd(100ms, fired.callback());
                TimedBackend timed(fake, wd);
                const auto start = std::chrono::steady_clock::now();
                auto last = start;
                const auto gap = [&] {
                    const auto now = std::chrono::steady_clock::now();
                    longest = std::max(longest, now - last);
                    last = now;
                };
                timed.reset();
                gap();
                int progress_calls = 0;
                CHECK(timed.prefill(prompt, [&] {
                    gap();
                    return ++progress_calls > 0;
                }));
                gap();
                CHECK(progress_calls == 6);                                // the caller's Progress runs at each chunk
                CHECK(std::chrono::steady_clock::now() - start >= 180ms);  // longer than the timeout, in 6 chunks
            }
            CHECK(fake.record().prefills.at(0).chunks == 6);
            conclusive = longest < 100ms;
            if (conclusive) {
                CHECK(fired.count() == 0);
            } else {
                longest_ms +=
                    std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(longest).count()) + " ";
            }
        }
        if (!longest_ms.empty()) {
            MESSAGE("Progress marks: inconclusive attempts, longest gap (ms): " << longest_ms);
        }
        CHECK(conclusive);
    }

    TEST_CASE("watchdog: untimed calls never fire") {
        Fired fired;
        SleepyBackend inner;
        inner.sleep = 150ms;
        {
            Watchdog wd(50ms, fired.callback());
            TimedBackend timed(inner, wd);
            timed.load_initial_experts(true);
            CHECK(timed.save_profile());
            (void)timed.info();
            (void)timed.counters();
        }
        CHECK(fired.count() == 0);
    }

    TEST_CASE("watchdog: an exception inside a timed call ends the step") {
        Fired fired;
        SleepyBackend inner;
        inner.throws = true;
        {
            Watchdog wd(50ms, fired.callback());
            TimedBackend timed(inner, wd);
            CHECK_THROWS_AS(timed.prefill(one_token, {}), std::runtime_error);
            std::this_thread::sleep_for(150ms);
        }
        CHECK(fired.count() == 0);
    }
}

// build/ttiom on symlinks to $TTIOM_MODEL_DIR's files without the Coded Pack (host_engine_startup): ModelDir::open
// refuses its manifest, so it fails at step model_dir, before the device opens. With memory.cap_mib=1024 on
// the real directory it fails at step memory, also before the device.
TEST_SUITE("startup") {
    TEST_CASE(
        "build/ttiom: a Model Directory without the Coded Pack is startup_failed at step model_dir, exit 3, naming "
        "the file") {
        const NoCodedPackCopy copy;
        Subprocess p(
            {TTIOM_BIN,
             "--model-dir",
             copy.dir.string(),
             "--set",
             "memory.lock_host_variants=false",
             "--set",
             "placement.profile.read_only=true"});
        p.close_stdin();
        const Subprocess::Finished f = p.finish(Clock::now() + Subprocess::default_timeout());
        CHECK_FALSE(f.killed);
        CHECK(f.exit_code == 3);
        CHECK(f.out.empty());
        REQUIRE(f.err.size() == 2);
        for (const auto& l : f.err) {
            ttiom::test::engine::check_strict(l.text, ttiom::protocol::Stream::err);
        }
        CHECK(json::parse(f.err[0].text)["type"] == "config");
        const auto fatal = json::parse(f.err[1].text);
        CHECK(fatal["type"] == "fatal");
        CHECK(fatal["code"] == "startup_failed");
        const std::string message = fatal.value("message", "");
        CAPTURE(message);
        CHECK(message.rfind("model_dir: ", 0) == 0);
        // The refusal of every fixed file missing from the manifest: it names the manifest's path and the file.
        CHECK(message.find((copy.dir / "manifest.json").string()) != std::string::npos);
        CHECK(message.find("no entry for coded-pack.gguf") != std::string::npos);
    }

    TEST_CASE("build/ttiom: memory.cap_mib=1024 writes memory_ledger, then startup_failed at step memory, exit 3") {
        const char* model = std::getenv("TTIOM_MODEL_DIR");  // NOLINT(concurrency-mt-unsafe): read only
        REQUIRE(model != nullptr);
        Subprocess p(
            {TTIOM_BIN,
             "--model-dir",
             model,
             "--set",
             "memory.cap_mib=1024",
             "--set",
             "memory.lock_host_variants=false",
             "--set",
             "placement.profile.read_only=true",
             // The built-in "auto": the hardware table's row (8,192 rows) would keep a sweep store at any cap.
             "--set",
             "prefill.sweep_tokens=auto"});
        p.close_stdin();
        const Subprocess::Finished f = p.finish(Clock::now() + startup_deadline());
        CHECK_FALSE(f.killed);
        CHECK(f.exit_code == 3);
        CHECK(f.out.empty());
        // The reader's diag (step reader, before memory), then nothing between the ledger and the fatal: the device
        // never opened.
        REQUIRE(f.err.size() == 4);
        for (const auto& l : f.err) {
            ttiom::test::engine::check_strict(l.text, ttiom::protocol::Stream::err);
        }
        CHECK(json::parse(f.err[0].text)["type"] == "config");
        CHECK(json::parse(f.err[1].text)["type"] == "diag");
        const json ledger = json::parse(f.err[2].text);
        CHECK(ledger["type"] == "memory_ledger");
        CHECK(ledger["cap"] == 1073741824);
        CHECK(ledger["cap_source"] == "set");
        std::map<std::string, std::uint64_t> entries;
        for (const json& e : ledger.at("entries")) {
            entries[e.at("name")] = e.at("bytes");
        }
        // ledger_inputs on the real Coded Pack and the default config.
        CHECK(entries.size() == 14);
        CHECK(entries["prefill_sweep"] == 0);  // "auto" fails at its first split, without the sweep
        CHECK(ledger["sweep_tokens"] == 2048);
        CHECK(entries["promotion_staging"] == 16'711'680);
        CHECK(entries["host_cache_metadata"] == 983'040);
        CHECK(entries["session_state"] == 31'796'208);
        CHECK(ledger.at("host_cache").at("classes").empty());
        const json fatal = json::parse(f.err[3].text);
        CHECK(fatal["type"] == "fatal");
        CHECK(fatal["code"] == "startup_failed");
        const std::string message = fatal.value("message", "");
        CAPTURE(message);
        CHECK(message.starts_with("memory: cap 1073741824 B (set): "));
    }

    // 005-SSD-STREAMING/HOST-TIER/REPLICAS/COPIES: the mini Model Directory stops at step model_dir (its shape is not
    // the model's), so the case reads the real directory, read-only, and stops at step reader before the device.
    // With prefill.layer_skip on too: its open step (the layout check) runs after model_dir and passes on the model's
    // layout, before the reader and the device (005-SSD-STREAMING/LAYER-SKIP).
    TEST_CASE("build/ttiom: a missing reader.replica_dirs directory is startup_failed at step reader, exit 3") {
        const char* model = std::getenv("TTIOM_MODEL_DIR");  // NOLINT(concurrency-mt-unsafe): read only
        REQUIRE(model != nullptr);
        const std::string missing =
            (std::filesystem::temp_directory_path() / ("ttiom-no-replica-" + std::to_string(::getpid()))).string();
        for (const bool layer_skip : {false, true}) {
            CAPTURE(layer_skip);
            Subprocess p(
                {TTIOM_BIN,
                 "--model-dir",
                 model,
                 "--set",
                 "reader.replica_dirs=[\"" + missing + "\"]",
                 "--set",
                 "memory.lock_host_variants=false",
                 "--set",
                 "placement.profile.read_only=true",
                 "--set",
                 std::string("prefill.layer_skip=") + (layer_skip ? "true" : "false")});
            p.close_stdin();
            const Subprocess::Finished f = p.finish(Clock::now() + startup_deadline());
            CHECK_FALSE(f.killed);
            CHECK(f.exit_code == 3);
            CHECK(f.out.empty());
            REQUIRE(f.err.size() == 2);  // no reader diag: the check runs before the Reader
            for (const auto& l : f.err) {
                ttiom::test::engine::check_strict(l.text, ttiom::protocol::Stream::err);
            }
            CHECK(json::parse(f.err[0].text)["type"] == "config");
            CHECK(json::parse(f.err[0].text)["config"]["prefill.layer_skip"] == layer_skip);
            const json fatal = json::parse(f.err[1].text);
            CHECK(fatal["type"] == "fatal");
            CHECK(fatal["code"] == "startup_failed");
            const std::string message = fatal.value("message", "");
            CAPTURE(message);
            CHECK(message.starts_with("reader: replica " + missing + ": cannot open the directory: "));
        }
    }

    TEST_CASE(
        "--calibrate-reader: a missing reader.replica_dirs directory is startup_failed before any sweep, exit 3") {
        const char* model = std::getenv("TTIOM_MODEL_DIR");  // NOLINT(concurrency-mt-unsafe): read only
        REQUIRE(model != nullptr);
        const std::string missing =
            (std::filesystem::temp_directory_path() / ("ttiom-no-replica-" + std::to_string(::getpid()))).string();
        Subprocess p(
            {TTIOM_BIN,
             "--calibrate-reader",
             "--model-dir",
             model,
             "--set",
             "reader.replica_dirs=[\"" + missing + "\"]"});
        p.close_stdin();
        const Subprocess::Finished f = p.finish(Clock::now() + startup_deadline());
        CHECK_FALSE(f.killed);
        CHECK(f.exit_code == 3);
        CHECK(f.out.empty());
        REQUIRE(f.err.size() == 1);  // no calibrate diag: no sweep point ran
        ttiom::test::engine::check_strict(f.err[0].text, ttiom::protocol::Stream::err);
        const json fatal = json::parse(f.err[0].text);
        CHECK(fatal["type"] == "fatal");
        CHECK(fatal["code"] == "startup_failed");
        const std::string message = fatal.value("message", "");
        CAPTURE(message);
        CHECK(message.starts_with("reader: replica " + missing + ": cannot open the directory: "));
    }

    // SSD-READS: SIGTERM after a Request's end flushes the SSD Tier's write-behind; a restarted engine restores to its
    // end-of-generation Restore Point.
    TEST_CASE("SIGTERM within 1 s of a final: the prompt_cache_flush diag, the point on disk, a restart restores it") {
        namespace fs = std::filesystem;
        std::string tmpl = (fs::temp_directory_path() / "ttiom-process-ssd-XXXXXX").string();
        REQUIRE(mkdtemp(tmpl.data()) != nullptr);
        const Remove tmp(tmpl);
        const fs::path dir = tmp.path / "pc";
        std::vector<std::int32_t> prompt(3000);
        for (std::size_t k = 0; k < prompt.size(); ++k) {
            prompt[k] = 3 + 'a' + static_cast<std::int32_t>((k * 7) % 26);
        }
        const std::vector<std::string> args{
            "--fake-backend",
            "--set",
            "fake.eos_after=-1",
            "--set",
            "prompt_cache.ssd.dirs=" + json::array({{{"path", dir.string()}, {"max_gib", 1}}}).dump()};
        const auto gen = [](const std::string& id, const std::vector<std::int32_t>& tokens) {
            return json{{"type", "generate"}, {"id", id}, {"tokens", tokens}, {"max_tokens", 8}, {"temperature", 0}}
                       .dump() +
                   "\n";
        };
        std::vector<std::int32_t> follow = prompt;
        {
            Subprocess p({TTIOM_BIN, args[0], args[1], args[2], args[3], args[4]});
            const auto deadline = Clock::now() + Subprocess::default_timeout();
            p.write(gen("a", prompt));
            REQUIRE(p.wait_line(
                Subprocess::Stream::out, [](const std::string& l) { return is_type(l, "final"); }, deadline));
            p.signal(SIGTERM);
            const Outcome o = collect(p, deadline);
            CHECK(o.f.exit_code == 0);
            CHECK(o.strict_error.empty());
            for (const json& t : of_type(o.out, "token")) {
                follow.push_back(t.at("token").get<std::int32_t>());
            }
            std::int64_t flushed = -1;
            for (const json& e : of_type(o.err, "diag")) {
                if (e.contains("prompt_cache_flush")) {
                    flushed = e.at("prompt_cache_flush").at("objects").get<std::int64_t>();
                }
            }
            CHECK(flushed > 0);
        }
        std::int64_t end_point = 0;
        for (const auto& e : fs::recursive_directory_iterator(dir)) {
            if (e.path().extension() == ".pt") {
                const std::string name = e.path().stem().string();  // <key>-<position>-<bytes>
                const std::size_t a = name.find('-'), b = name.find('-', a + 1);
                end_point = std::max<std::int64_t>(end_point, std::stoll(name.substr(a + 1, b - a - 1)));
            }
        }
        CHECK(end_point > 3000);  // the end-of-generation point
        follow.insert(follow.end(), {100, 101, 102});
        Subprocess p({TTIOM_BIN, args[0], args[1], args[2], args[3], args[4]});
        const auto deadline = Clock::now() + Subprocess::default_timeout();
        p.write(gen("f", follow));
        p.close_stdin();
        const Outcome o = collect(p, deadline);
        CHECK(o.f.exit_code == 0);
        const auto finals = of_type(o.out, "final");
        REQUIRE(finals.size() == 1);
        CHECK(finals[0].at("cached_tokens") == end_point);
    }
}
