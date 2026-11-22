// SPDX-License-Identifier: Apache-2.0

// build/ttiom, the JSONL engine (docs/engine.md): the command line, the startup order, signals, the step
// watchdog and the exit codes (002-ENGINE/ENGINE/PROCESS spec).

#include <pthread.h>
#include <sched.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <optional>
#include <stdexcept>
#include <streambuf>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "dense/cpu_mask.hpp"
#include "engine/build_info.hpp"
#include "engine/foreign_output.hpp"
#include "reader/calibration.hpp"
#include "ttiom/reader/replicas.hpp"
#include "ttiom/dense/device.hpp"
#include "ttiom/engine/backend.hpp"
#include "ttiom/engine/config.hpp"
#include "ttiom/engine/engine.hpp"
#include "ttiom/engine/watchdog.hpp"
#include "ttiom/loader/model_dir.hpp"
#include "ttiom/protocol/event.hpp"

namespace {

using ttiom::engine::Config;
using ttiom::engine::ConfigError;
using ttiom::engine::Engine;
using ttiom::engine::TimedBackend;
using ttiom::engine::Watchdog;
using Clock = Engine::Clock;

// A command-line syntax error: exit 2, bad_config; what() names the option.
class BadCommandLine : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

struct Args {
    bool help = false, version = false, print_config = false, fake = false, calibrate = false;
    std::optional<double> calibrate_seconds;
    std::optional<std::string> config_file;
    struct Setting {
        bool model_dir;  // --model-dir DIR, else --set KEY=VALUE
        std::string value;
    };
    std::vector<Setting> settings;  // in command-line order
};

Args parse_args(int argc, char** argv) {
    Args a;
    const std::vector<std::string_view> args(argv + 1, argv + argc);
    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string_view opt = args[i];
        const auto value = [&]() -> std::string {
            if (i + 1 >= args.size()) {
                throw BadCommandLine(std::string(opt) + ": needs a value");
            }
            return std::string(args[++i]);
        };
        if (opt == "--help") {
            a.help = true;
        } else if (opt == "--version") {
            a.version = true;
        } else if (opt == "--print-config") {
            a.print_config = true;
        } else if (opt == "--fake-backend") {
            a.fake = true;
        } else if (opt == "--calibrate-reader") {
            a.calibrate = true;
        } else if (opt == "--calibrate-seconds") {
            const std::string v = value();
            double s = 0;
            const auto [end, ec] = std::from_chars(v.data(), v.data() + v.size(), s);
            if (ec != std::errc{} || end != v.data() + v.size() || !std::isfinite(s) || s <= 0) {
                throw BadCommandLine("--calibrate-seconds " + v + ": takes a number of seconds > 0");
            }
            a.calibrate_seconds = s;
        } else if (opt == "--config") {
            if (a.config_file) {
                throw BadCommandLine("--config: given twice");
            }
            a.config_file = value();
        } else if (opt == "--model-dir") {
            a.settings.push_back({true, value()});
        } else if (opt == "--set") {
            std::string kv = value();
            if (kv.find('=') == std::string::npos) {
                throw BadCommandLine("--set " + kv + ": takes KEY=VALUE");
            }
            a.settings.push_back({false, std::move(kv)});
        } else if (opt.starts_with("-")) {
            throw BadCommandLine(std::string(opt) + ": unknown option (see --help)");
        } else {
            throw BadCommandLine(std::string(opt) + ": unexpected argument (see --help)");
        }
    }
    if (a.calibrate_seconds && !a.calibrate) {
        throw BadCommandLine("--calibrate-seconds: only with --calibrate-reader");
    }
    if (a.calibrate && a.fake) {
        throw BadCommandLine("--calibrate-reader: not with --fake-backend (it has no Model Directory)");
    }
    return a;
}

// CONFIG's call order: the file, then --model-dir and --set in command-line order, then finish().
Config build_config(const Args& a) {
    ttiom::engine::ConfigOptions options;
    options.fake = a.fake;
    Config c(options);
    if (a.config_file) {
        c.load_file(*a.config_file);
    }
    for (const auto& s : a.settings) {
        if (s.model_dir) {
            c.apply_model_dir(s.value);
        } else {
            c.apply_set(s.value);
        }
    }
    c.finish();
    return c;
}

double seconds_since(Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); }

// The engine's stderr: std::cerr until serve() redirects fd 2 (ForeignOutput), then the protocol's own stream.
// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables): set once, on the main thread
std::ostream* protocol_err = &std::cerr;

// A fatal event written by main itself (no Engine exists, or it failed to start); returns the exit code.
int fatal(Clock::time_point start, int exit_code, std::string_view code, std::string_view message) {
    *protocol_err << ttiom::protocol::serialize(ttiom::protocol::FatalEvent{
                         .t = seconds_since(start),
                         .code = ttiom::protocol::parse_error_code(code),
                         .message = std::string(message)})
                  << std::flush;
    return exit_code;
}

int bad_config(Clock::time_point start, std::string_view message) { return fatal(start, 2, "bad_config", message); }

void print_help() {
    std::cout
        << "Usage: ttiom [--model-dir DIR] [--config FILE] [--set KEY=VALUE]... [--print-config]\n"
           "             [--fake-backend] [--version] [--help]\n"
           "       ttiom --calibrate-reader [--calibrate-seconds S] [--model-dir DIR] [--config FILE] [--set ...]\n"
           "\n"
           "The ttiom engine: generate and score requests as JSON lines on stdin, tokens and results on\n"
           "stdout, events on stderr.\n"
           "\n"
           "  --model-dir DIR    the Model Directory (default: $TTIOM_MODEL_DIR)\n"
           "  --config FILE      a JSON object of config keys (prefixes as nested objects)\n"
           "  --set KEY=VALUE    one config key; VALUE is JSON, else a string; applied in order\n"
           "  --print-config     write the config event to stdout and exit\n"
           "  --fake-backend     FakeBackend and ByteCodec: no device, no Model Directory\n"
           "  --calibrate-reader sweep each drive holding a pack, write .ttiom-reader-calibration.json, exit\n"
           "  --calibrate-seconds S  seconds per sweep point (default 5)\n"
           "  --version          the version and build commits\n"
           "  --help             this text\n"
           "\n"
           "Protocol and exit codes: docs/ENGINE-JSONL.md; config keys: docs/engine.md.\n";
}

std::string version_line() {
    const auto b = ttiom::engine::detail::build_info();
    return "ttiom " + std::string(b.version) + " (" + std::string(b.ttiom_commit) + (b.ttiom_dirty ? "-dirty" : "") +
           ", tt-metal " + std::string(b.tt_metal_commit) + ")";
}

void print_version() { std::cout << version_line() << "\n"; }

// --calibrate-reader (docs/engine.md § Reader calibration): no device, no config event; stderr gets one diag per
// sweep point, stdout one JSON line per drive. Returns the exit code.
int calibrate_reader(const Config& cfg, double seconds, Clock::time_point start) {
    namespace cal = ttiom::reader::calibration;
    std::optional<ttiom::ModelDir> dir;
    try {
        dir.emplace(ttiom::ModelDir::open(cfg.get_string("model_dir")));
    } catch (const std::exception& e) {
        return fatal(start, 3, "startup_failed", std::string("model_dir: ") + e.what());
    }
    // The Replicas' check first: a failure sweeps nothing (docs/engine.md § Reader calibration).
    std::optional<ttiom::reader::Replicas> replicas;
    try {
        replicas.emplace(ttiom::reader::Replicas::open(*dir, cfg.get_paths("reader.replica_dirs")));
    } catch (const std::exception& e) {
        return fatal(start, 3, "startup_failed", std::string("reader: ") + e.what());
    }
    try {
        const auto diag = [&](nlohmann::json fields) {
            std::cerr << ttiom::protocol::serialize(
                             ttiom::protocol::DiagEvent{.t = seconds_since(start), .body = std::move(fields)})
                      << std::flush;
        };
        const auto runs =
            cal::run(replicas->files(), seconds, version_line(), [&](const std::string& disk, const cal::Point& p) {
                diag(
                    {{"calibrate",
                      {{"disk", disk},
                       {"bytes", p.bytes},
                       {"depth", p.depth},
                       {"rate_bps", p.rate_bps},
                       {"p50_ms", p.p50_ms},
                       {"p99_ms", p.p99_ms}}}});
            });
        for (const auto& r : runs) {
            if (!r.entry) {
                diag({{"calibrate", {{"disk", r.disk}, {"skipped", "no device/model or device/serial in sysfs"}}}});
                continue;
            }
            const nlohmann::json entry = cal::to_json(*r.entry);
            nlohmann::json files = nlohmann::json::array();
            for (const auto& f : r.files) {
                files.push_back(f.string());
            }
            const nlohmann::json line{
                {"disk", r.disk},
                {"model", r.entry->model},
                {"serial", r.entry->serial},
                {"depth", r.entry->depth},
                {"rate_bps", r.entry->rate_bps},
                {"latency_ms", entry.at("latency_ms")},
                {"files", std::move(files)}};
            std::cout << line.dump() << "\n" << std::flush;
        }
    } catch (const std::exception& e) {
        return fatal(start, 3, "startup_failed", e.what());
    }
    return 0;
}

// A protocol stream over an fd with write(2): EINTR is retried; after the first other failure (EPIPE included)
// everything is dropped and sync fails, so the engine's flush of stdout sets the stream bad and it stops as on
// SIGTERM.
class FdOutBuf final : public std::streambuf {
public:
    explicit FdOutBuf(int fd) : fd_(fd) { setp(buffer_.data(), buffer_.data() + buffer_.size()); }

protected:
    int_type overflow(int_type c) override {
        if (drain() != 0) {
            return traits_type::eof();
        }
        if (!traits_type::eq_int_type(c, traits_type::eof())) {
            *pptr() = traits_type::to_char_type(c);
            pbump(1);
        }
        return traits_type::not_eof(c);
    }
    int sync() override { return drain(); }

private:
    int drain() {
        const char* p = pbase();
        const char* end = pptr();
        while (!failed_ && p < end) {
            const ssize_t n = ::write(fd_, p, static_cast<std::size_t>(end - p));
            if (n < 0 && errno == EINTR) {
                continue;
            }
            if (n <= 0) {
                failed_ = true;
                break;
            }
            p += n;
        }
        setp(buffer_.data(), buffer_.data() + buffer_.size());
        return failed_ ? -1 : 0;
    }

    int fd_;
    std::array<char, 65536> buffer_{};
    bool failed_ = false;
};

// stdin over fd 0 with read(2), never stdio: the stdin reader the engine detaches at exit may still be blocked in
// it, and exit() takes the lock of every stdio FILE (with std::cin over stdin's FILE, exit 0 after SIGTERM hung).
class FdInBuf final : public std::streambuf {
protected:
    int_type underflow() override {
        for (;;) {
            const ssize_t n = ::read(0, buffer_.data(), buffer_.size());
            if (n < 0 && errno == EINTR) {
                continue;
            }
            if (n <= 0) {
                return traits_type::eof();
            }
            setg(buffer_.data(), buffer_.data(), buffer_.data() + n);
            return traits_type::to_int_type(buffer_[0]);
        }
    }

private:
    std::array<char, 65536> buffer_{};
};

// Best effort, as REQUESTS' stdin reader (its decision 9).
void set_own_mask(const std::vector<int>& cpus) {
    if (cpus.empty()) {
        return;
    }
    try {
        const cpu_set_t set = ttiom::dense::detail::cpu_set_from(cpus, true);
        (void)pthread_setaffinity_np(pthread_self(), sizeof set, &set);
    } catch (const std::exception&) {  // NOLINT(bugprone-empty-catch): best effort; the mask stays inherited
    }
}

// The signal thread (sigwait on SIGTERM and SIGINT). It lives until the process exits: it is never joined, so a
// signal forwarded late never targets a dead thread.
class SignalThread {
public:
    void start(const std::vector<int>& cpus) {
        thread_ = std::thread([this, cpus] {
            set_own_mask(cpus);
            sigset_t set;
            sigemptyset(&set);
            sigaddset(&set, SIGTERM);
            sigaddset(&set, SIGINT);
            for (;;) {
                int sig = 0;
                if (sigwait(&set, &sig) == 0) {
                    on_signal();
                }
            }
        });
        handle_ = thread_.native_handle();
        thread_.detach();
    }
    pthread_t handle() const { return handle_; }

    void attach(Engine& e) {
        const std::lock_guard lock(mutex_);
        engine_ = &e;
        if (pending_) {
            e.request_stop();  // a signal during startup: run cancels what is queued and returns 0
        }
    }
    void detach() {
        const std::lock_guard lock(mutex_);
        engine_ = nullptr;
    }

private:
    void on_signal() {
        const std::lock_guard lock(mutex_);
        if (pending_) {
            return;  // a second signal does nothing more
        }
        pending_ = true;
        if (engine_ != nullptr) {
            engine_->request_stop();
        }
    }

    std::mutex mutex_;
    Engine* engine_ = nullptr;
    bool pending_ = false;
    std::thread thread_;
    pthread_t handle_{};
};

// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables): read by the signal handler
std::atomic<pthread_t> signal_thread{};

// Threads started before main (Tracy's) do not block SIGTERM and SIGINT, so the kernel may give them a
// process-directed one: forward it to the signal thread, which blocks them and takes it in sigwait.
extern "C" void forward_signal(int sig) { (void)pthread_kill(signal_thread.load(), sig); }

// Other code's text on fds 1 and 2 (DEVICE spec § Foreign output). Its lines go to the Engine's diag while one
// exists, else straight to the protocol's stderr as diag lines: tt-metal writes at exit too, from static
// destructors, after the Engine is gone.
struct ForeignLines {
    std::mutex mutex;  // engine: set and cleared under it, so the reader never uses a destroyed Engine
    Engine* engine = nullptr;
    std::atomic<int> err_fd{-1};
    Clock::time_point start;

    void line(const nlohmann::json& fields) {
        {
            const std::lock_guard lock(mutex);
            if (engine != nullptr) {
                engine->diag(fields);
                return;
            }
        }
        const int fd = err_fd.load();
        if (fd < 0) {
            return;  // before the protocol stream exists: nothing foreign runs then
        }
        ttiom::engine::write_diag_line(fd, fields, seconds_since(start));
    }
    void set_engine(Engine* e) {
        const std::lock_guard lock(mutex);
        engine = e;
    }
};

// The protocol's streams over fd 0 and the protocol fds of stdout and stderr. Leaked, never function-local statics:
// exit() destroys those while threads that outlive serve() may still call into them (the stdin reader
// Engine::~Engine detaches, in sgetc()/underflow(); late writers through protocol_err). ~streambuf and ~ostream
// neither flush nor close, so nothing is lost. Held by a global so LeakSanitizer does not count them as leaks.
struct ProtocolStreams {
    explicit ProtocolStreams(const ttiom::engine::ForeignOutput& foreign) :
        out_buf(foreign.protocol_fd(0)), err_buf(foreign.protocol_fd(1)) {}
    FdOutBuf out_buf;
    std::ostream out{&out_buf};
    FdOutBuf err_buf;
    std::ostream err{&err_buf};
    FdInBuf in_buf;
    std::istream in{&in_buf};
};

// NOLINTBEGIN(cppcoreguidelines-avoid-non-const-global-variables,cppcoreguidelines-owning-memory): live until the
// process exits, so the at-exit drain and the threads that outlive serve() find them
ForeignLines* foreign_lines = nullptr;
ttiom::engine::ForeignOutput* foreign_output = nullptr;
ProtocolStreams* protocol_streams = nullptr;
// NOLINTEND(cppcoreguidelines-avoid-non-const-global-variables,cppcoreguidelines-owning-memory)

// Registered before the device is first used, so it runs after tt-metal's static destructors: their text too
// reaches stderr as diag lines.
extern "C" void drain_foreign_output() { foreign_output->drain(); }

// The startup order (spec § Startup and threads, steps 1-6); returns 0 or never returns.
int serve(const Config& cfg, Clock::time_point start) {
    // The foreign output's reader starts here, so step 2 moves it onto threads.aux_cpus.
    foreign_lines = new ForeignLines;  // NOLINT(cppcoreguidelines-owning-memory): see above
    foreign_lines->start = start;
    // NOLINTNEXTLINE(cppcoreguidelines-owning-memory): see above
    foreign_output = new ttiom::engine::ForeignOutput(
        {{1, "stdout"}, {2, "stderr"}}, [](const nlohmann::json& fields) { foreign_lines->line(fields); });
    ttiom::engine::ForeignOutput& foreign = *foreign_output;
    std::atexit(drain_foreign_output);
    protocol_streams = new ProtocolStreams(foreign);  // NOLINT(cppcoreguidelines-owning-memory): see above
    std::ostream& out = protocol_streams->out;
    std::ostream& err = protocol_streams->err;
    protocol_err = &err;
    foreign_lines->err_fd.store(foreign.protocol_fd(1));
    cfg.write_config_event(err, seconds_since(start));
    static std::atomic<Engine*> engine_slot{nullptr};  // for the watchdog's thread

    // Step 2: only the threads the libraries started at load exist here (Tracy's).
    const std::vector<int> aux = cfg.get_cpus("threads.aux_cpus");
    try {
        ttiom::dense::move_other_threads(aux);
    } catch (const std::exception& e) {  // std::invalid_argument, std::system_error
        return bad_config(start, std::string("threads.aux_cpus: ") + e.what());
    }
    try {
        const std::vector<int> step{static_cast<int>(cfg.get_int("threads.step_cpu"))};
        const cpu_set_t set = ttiom::dense::detail::cpu_set_from(step, false);
        if (sched_setaffinity(0, sizeof set, &set) != 0) {
            throw std::system_error(errno, std::generic_category(), "sched_setaffinity");
        }
    } catch (const std::exception& e) {
        return bad_config(start, std::string("threads.step_cpu: ") + e.what());
    }

    // Step 3: every thread started from here inherits the blocked mask.
    sigset_t stop_signals;
    sigemptyset(&stop_signals);
    sigaddset(&stop_signals, SIGTERM);
    sigaddset(&stop_signals, SIGINT);
    pthread_sigmask(SIG_BLOCK, &stop_signals, nullptr);
    (void)std::signal(SIGPIPE, SIG_IGN);
    // NOLINTNEXTLINE(cppcoreguidelines-owning-memory): lives until the process exits, like its thread
    auto* signals = new SignalThread;
    signals->start(aux);
    signal_thread.store(signals->handle());
    struct sigaction forward{};
    forward.sa_handler = forward_signal;
    sigemptyset(&forward.sa_mask);
    sigaction(SIGTERM, &forward, nullptr);
    sigaction(SIGINT, &forward, nullptr);

    Watchdog watchdog(
        std::chrono::milliseconds(cfg.get_int("step_timeout_ms")),
        [](std::string_view call, std::int64_t ms) {
            if (Engine* e = engine_slot.load()) {
                e->fail(5, "step_timeout", std::string(call) + " made no progress for " + std::to_string(ms) + " ms");
            }
            std::_Exit(5);
        },
        aux);

    // Step 4. stdin is protocol_streams->in, never destroyed: the stdin reader the engine detaches at exit may
    // still be in it.
    auto engine = std::make_unique<Engine>(cfg, protocol_streams->in, out, err, start);
    if (const std::vector<std::string> keys = ttiom::engine::inactive_skip_keys(cfg); !keys.empty()) {
        std::string list;
        for (const std::string& k : keys) {
            list += (list.empty() ? "" : ", ") + k;
        }
        engine->warning("skip_inactive", list + " set while moe.skip.candidates is off: no expert is skipped");
    }
    engine->arm_exit_deadline(std::chrono::seconds(5));  // exits 3-5 end within 5 s of the failure
    engine->attach_watchdog(watchdog);                   // a backend's step_progress() restarts its clock
    engine_slot.store(engine.get());
    foreign_lines->set_engine(engine.get());
    signals->attach(*engine);
    engine->start_input();

    // Step 5.
    std::unique_ptr<ttiom::engine::Backend> backend;
    try {
        backend = cfg.fake() ? ttiom::engine::make_fake_backend(cfg, *engine)
                             : ttiom::engine::make_device_backend(cfg, *engine);
    } catch (const std::exception& e) {
        foreign.drain();  // tt-metal's text from the failing step first
        engine->fail(3, "startup_failed", e.what());
        std::_Exit(3);
    } catch (...) {
        foreign.drain();
        engine->fail(3, "startup_failed", "an unknown exception");
        std::_Exit(3);
    }

    // Step 6. Codes 3-5 never run destructors (spec § Watchdog).
    int rc = 0;
    {
        TimedBackend timed(*backend, watchdog);
        rc = engine->run(timed, backend->codec());
    }
    if (rc != 0) {
        std::_Exit(rc);
    }
    signals->detach();
    backend.reset();  // its threads (FakeBackend's loader) and its close diags call the engine's Notices
    foreign_lines->set_engine(nullptr);
    engine_slot.store(nullptr);
    engine.reset();
    return 0;  // drain_foreign_output at exit
}

// The command line and the config (exit 2), then serve.
int run(int argc, char** argv, Clock::time_point start) {
    std::optional<Config> cfg;
    bool print_config = false;
    std::optional<double> calibrate;
    try {
        const Args args = parse_args(argc, argv);
        if (args.help) {
            print_help();
            return 0;
        }
        if (args.version) {
            print_version();
            return 0;
        }
        print_config = args.print_config;
        if (args.calibrate) {
            calibrate = args.calibrate_seconds.value_or(5.0);
        }
        cfg.emplace(build_config(args));
    } catch (const BadCommandLine& e) {
        return bad_config(start, e.what());
    } catch (const ConfigError& e) {
        // what() starts with the key; a --config file that is not one JSON object has none.
        return bad_config(start, e.key().empty() ? "--config" + std::string(e.what()) : e.what());
    }
    if (calibrate) {
        return calibrate_reader(*cfg, *calibrate, start);
    }
    if (print_config) {
        cfg->write_config_event(std::cout, seconds_since(start));
        return 0;
    }
    return serve(*cfg, start);
}

}  // namespace

int main(int argc, char** argv) {
    const Clock::time_point start = Clock::now();
    try {
        return run(argc, argv, start);
    } catch (const std::exception& e) {  // before the engine serves (a thread that cannot start, a bad_alloc)
        std::_Exit(fatal(start, 3, "startup_failed", e.what()));
    } catch (...) {
        std::_Exit(fatal(start, 3, "startup_failed", "an unknown exception"));
    }
}
