// SPDX-License-Identifier: Apache-2.0

// segment_profile (docs/PERF.md § Decode segments): runs the decode Traced Segments of the 40-layer stack (Config{} or
// the options' sessions and context; zero MoE hook, the real or the zero Engram hook), one Session decoding alone at a
// chosen slot and position, under tt-metal's device profiler and writes a run directory for
// python -m ttiom.perf.segment_report. It records what the profiler measures and does no timing analysis of its own.
// Its own main: it strips the runner's options, sets the profiler's environment and runs itself again (tt-metal reads
// TT_METAL_PROFILER_DIR in static initializers), then doctest runs the one case, so dense::device() and its
// close-at-run-end listener work as in every DENSE binary.

#define DOCTEST_CONFIG_IMPLEMENT
#include <doctest/doctest.h>

#include <fcntl.h>
#include <spawn.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <numeric>
#include <optional>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>
#include <tools/profiler/op_profiler_serialize.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/experimental/profiler.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/profiler_optional_metadata.hpp>
#include <ttnn/operations/trace.hpp>

#include "dense/layer_table.hpp"
#include "dense/model_args.hpp"
#include "dense/testing.hpp"
#include "dense/trace.hpp"
#include "golden.hpp"
#include "model_stack.hpp"
#include "test_times.hpp"
#include "ttiom/dense/layer_stack.hpp"
#include "ttiom/loader/model_dir.hpp"

extern char** environ;  // NOLINT(readability-redundant-declaration): posix_spawn's envp

namespace {

namespace dense = ttiom::test::dense;
using ttiom::dense::SegmentId;
using json = nlohmann::json;
using clock_type = std::chrono::steady_clock;

enum class RunMode : std::uint8_t { replay, step, both };

struct Options {
    RunMode mode = RunMode::both;
    int replays = 5, steps = 8, warmup = 3;
    std::string segments = "layers=0,2,20";
    bool profiler = true, tracy = false, list = false;
    std::optional<std::filesystem::path> out;
    int program_support =
        20000;  // TT_METAL_PROFILER_PROGRAM_SUPPORT_COUNT: programs per core between reads (a step: 13,143)
    int sessions = 1, slot = 0, position = 0;  // the measured Session: its slot and its first Decode position
    std::int64_t context = ttiom::dense::Config{}.context_length;
    bool zero_engram = false;
};

Options options;
std::vector<std::string> args_seen;  // the runner's options as given, for config.json

int to_int(const std::string& option, const std::string& value, int min = 1) {
    std::size_t used = 0;
    int n = 0;
    try {
        n = std::stoi(value, &used);
    } catch (const std::exception&) {
        used = 0;
    }
    if (used != value.size() || n < min) {
        throw std::invalid_argument(
            option + " needs " + (min == 0 ? "a non-negative" : "a positive") + " integer, not '" + value + "'");
    }
    return n;
}

// Takes the runner's options out of `args`; what is left goes to doctest.
std::vector<std::string> parse_options(const std::vector<std::string>& args) {
    std::vector<std::string> rest;
    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string& a = args[i];
        const auto value = [&]() -> std::string {
            if (i + 1 >= args.size()) {
                throw std::invalid_argument(a + " needs a value");
            }
            args_seen.push_back(a + " " + args[i + 1]);
            return args[++i];
        };
        if (a == "--mode") {
            const std::string v = value();
            if (v == "replay") {
                options.mode = RunMode::replay;
            } else if (v == "step") {
                options.mode = RunMode::step;
            } else if (v == "both") {
                options.mode = RunMode::both;
            } else {
                throw std::invalid_argument("--mode is replay, step or both, not '" + v + "'");
            }
        } else if (a == "--replays") {
            options.replays = to_int(a, value());
        } else if (a == "--steps") {
            options.steps = to_int(a, value());
        } else if (a == "--warmup") {
            options.warmup = to_int(a, value());
        } else if (a == "--segments") {
            options.segments = value();
        } else if (a == "--profiler") {
            const std::string v = value();
            if (v != "on" && v != "off") {
                throw std::invalid_argument("--profiler is on or off, not '" + v + "'");
            }
            options.profiler = v == "on";
        } else if (a == "--program-support") {
            options.program_support = to_int(a, value());
        } else if (a == "--sessions") {
            options.sessions = to_int(a, value());
        } else if (a == "--context") {
            options.context = to_int(a, value());
        } else if (a == "--slot") {
            options.slot = to_int(a, value(), 0);
        } else if (a == "--position") {
            options.position = to_int(a, value(), 0);
        } else if (a == "--engram") {
            const std::string v = value();
            if (v != "real" && v != "zero") {
                throw std::invalid_argument("--engram is real or zero, not '" + v + "'");
            }
            options.zero_engram = v == "zero";
        } else if (a == "--out") {
            options.out = value();
        } else if (a == "--tracy") {
            options.tracy = true;
            args_seen.push_back(a);
        } else if (a == "--list") {
            options.list = true;
            args_seen.push_back(a);
        } else {
            rest.push_back(a);
        }
    }
    return rest;
}

// --segments: "all"; "layers=0,2,20" (A_L and B_L of those layers, then H); or a list of A_<L>, B_<L>, H, A_*, B_*.
// In segment_order(), each once.
std::vector<SegmentId> parse_segments(std::string_view text) {
    const auto layer_of = [&](std::string_view s) {
        int L = -1;
        try {
            std::size_t used = 0;
            L = std::stoi(std::string(s), &used);
            if (used != s.size()) {
                L = -1;
            }
        } catch (const std::exception&) {
            L = -1;
        }
        if (L < 0 || L >= ttiom::dense::kLayers) {
            throw std::invalid_argument(
                "--segments: '" + std::string(s) + "' is not a layer in 0.." +
                std::to_string(ttiom::dense::kLayers - 1));
        }
        return L;
    };
    const auto split = [](std::string_view s) {
        std::vector<std::string_view> parts;
        while (true) {
            const auto comma = s.find(',');
            parts.push_back(s.substr(0, comma));
            if (comma == std::string_view::npos) {
                return parts;
            }
            s.remove_prefix(comma + 1);
        }
    };
    std::set<std::pair<int, int>> chosen;  // (layer, kind): segment_order()'s order
    const auto add = [&](SegmentId id) { chosen.emplace(id.layer, static_cast<int>(id.kind)); };
    if (text == "all") {
        for (const SegmentId id : ttiom::dense::segment_order()) {
            add(id);
        }
    } else if (text.starts_with("layers=")) {
        for (const std::string_view s : split(text.substr(7))) {
            const int L = layer_of(s);
            add({.kind = SegmentId::Kind::A, .layer = L});
            add({.kind = SegmentId::Kind::B, .layer = L});
        }
        add({.kind = SegmentId::Kind::H, .layer = ttiom::dense::kLayers});
    } else {
        for (const std::string_view s : split(text)) {
            if (s == "H") {
                add({.kind = SegmentId::Kind::H, .layer = ttiom::dense::kLayers});
            } else if (s.size() > 2 && (s[0] == 'A' || s[0] == 'B') && s[1] == '_') {
                const auto kind = s[0] == 'A' ? SegmentId::Kind::A : SegmentId::Kind::B;
                if (s.substr(2) == "*") {
                    for (int L = 0; L < ttiom::dense::kLayers; ++L) {
                        add({.kind = kind, .layer = L});
                    }
                } else {
                    add({.kind = kind, .layer = layer_of(s.substr(2))});
                }
            } else {
                throw std::invalid_argument(
                    "--segments: '" + std::string(s) + "' is none of A_<layer>, B_<layer>, H, A_*, B_*, all, layers=…");
            }
        }
    }
    std::vector<SegmentId> out;
    out.reserve(chosen.size());
    for (const auto& [L, kind] : chosen) {
        out.push_back({.kind = static_cast<SegmentId::Kind>(kind), .layer = L});
    }
    return out;
}

// ratio1 / ratio2 / window, then +kv_src, +idx_src and +engram; "head" for H.
std::string layer_kind(const ttiom::dense::LayerTable& table, SegmentId id) {
    if (id.kind == SegmentId::Kind::H) {
        return "head";
    }
    const ttiom::dense::LayerInfo& info = table[id.layer];
    std::string kind = info.compress_ratio == 0 ? "window" : "ratio" + std::to_string(info.compress_ratio);
    if (info.owns_kv) {
        kind += "+kv_src";
    }
    if (info.computes_topk) {
        kind += "+idx_src";
    }
    const auto& engram = table.args().engram_layer_ids;
    if (std::find(engram.begin(), engram.end(), id.layer) != engram.end()) {
        kind += "+engram";
    }
    return kind;
}

ttiom::dense::Config stack_config() { return {.context_length = options.context, .sessions = options.sessions}; }

// The Decode positions a run takes from --position: the warm-ups, the steps and the replays' base step.
std::int64_t decode_positions() {
    const int n_steps = options.mode == RunMode::replay ? 0 : options.steps;
    const int n_replays = options.mode == RunMode::step ? 0 : options.replays;
    return options.warmup + n_steps + (n_replays > 0 ? 1 : 0);
}

void check_session_options() {
    if (options.sessions > ttiom::dense::kMaxSessions) {
        throw std::invalid_argument("--sessions is at most " + std::to_string(ttiom::dense::kMaxSessions));
    }
    if (options.slot >= options.sessions) {
        throw std::invalid_argument(
            "--slot " + std::to_string(options.slot) + " is not below --sessions " + std::to_string(options.sessions));
    }
    if (options.sessions > 1 && !options.zero_engram) {
        throw std::invalid_argument("--sessions over 1 needs --engram zero (the real Engram takes no per-row steps)");
    }
    if (options.position + decode_positions() > options.context) {
        throw std::invalid_argument(
            "--position " + std::to_string(options.position) + " + " + std::to_string(decode_positions()) +
            " Decode positions exceed --context " + std::to_string(options.context));
    }
}

ttiom::dense::LayerTable layer_table(const ttiom::ModelDir& dir) {
    const auto args =
        ttiom::dense::ModelArgs::parse(dir.device_pack().metadata().get<std::string>("ttiom-pack.config.inference"));
    const ttiom::dense::Config config = stack_config();
    return ttiom::dense::LayerTable::build(args, config.context_length, config.chunk_tokens);
}

std::string command_output(const std::string& command) {
    std::string out;
    if (FILE* pipe = ::popen(command.c_str(), "r")) {  // NOLINT(cert-env33-c): fixed commands, no user input
        std::array<char, 256> buffer{};
        while (std::fgets(buffer.data(), buffer.size(), pipe) != nullptr) {
            out += buffer.data();
        }
        ::pclose(pipe);
    }
    while (!out.empty() && (out.back() == '\n' || out.back() == ' ')) {
        out.pop_back();
    }
    return out;
}

std::string ttiom_commit() {
    const std::string git = "git -C '" TTIOM_SOURCE_DIR "' ";
    std::string commit = command_output(git + "rev-parse HEAD 2>/dev/null");
    if (!command_output(git + "status --porcelain --untracked-files=no 2>/dev/null").empty()) {
        commit += "-dirty";
    }
    return commit;
}

// The profiler's environment: set (on) or unset (off), before the first tt-metal call.
json set_profiler_env(const std::filesystem::path& out) {
    const std::vector<std::pair<std::string, std::string>> vars = {
        {"TT_METAL_DEVICE_PROFILER", "1"},
        {"TT_METAL_PROFILER_TRACE_TRACKING", "1"},
        {"TT_METAL_PROFILER_CPP_POST_PROCESS", "1"},
        // Each read appends its programs to cpp_device_perf_report.csv and to GetLatestProgramsPerfData(); without it
        // a read only collects, and the report is written once when the device closes.
        {"TT_METAL_PROFILER_MID_RUN_DUMP", "1"},
        {"TT_METAL_PROFILER_PROGRAM_SUPPORT_COUNT", std::to_string(options.program_support)},
        {"TT_METAL_PROFILER_DIR", (out / "profiler").string()},
        // The device zones are in the report; pushed to Tracy as well they would only grow the capture.
        {"TT_METAL_PROFILER_DISABLE_PUSH_TO_TRACY", "1"},
        // profile_log_device.csv, every marker of every core: 22.7 GB for the default selection. The report comes
        // from the C++ post-processing, which this does not turn off.
        {"TT_METAL_PROFILER_DISABLE_DUMP_TO_FILES", "1"},
        {"TTNN_OP_PROFILER", "1"},  // op names (the report's OP NAME) and, under Tracy, the ops' attributes
        // One full op message per call, so each call's attributes are its own: a cached message names only the op's
        // hash, which leaves the shapes out.
        {"TT_METAL_PROFILER_NO_CACHE_OP_INFO", "1"},
    };
    json env = json::object();
    for (const auto& [name, value] : vars) {
        if (options.profiler) {
            ::setenv(name.c_str(), value.c_str(), 1);
            env[name] = value;
        } else {
            ::unsetenv(name.c_str());
        }
    }
    for (const char* name : {"TRACY_PORT", "TRACY_SYMBOL_OFFLINE_RESOLVE"}) {
        if (const char* v = std::getenv(name)) {
            env[name] = v;
        }
    }
    return env;
}

// tracy-capture on $TRACY_PORT into <out>/run.tracy, its output in <out>/tracy-capture.log; it ends after this
// process exits (the summarizer waits for it). It keeps no descriptor of ours, so no lock outlives the runner.
pid_t spawn_tracy_capture(const std::filesystem::path& out) {
    const char* bin = std::getenv("TRACY_BIN_DIR");
    const char* port = std::getenv("TRACY_PORT");
    if (bin == nullptr || port == nullptr) {
        throw std::runtime_error("--tracy needs TRACY_BIN_DIR (machine.env) and TRACY_PORT (set at process start)");
    }
    const std::string exe = (std::filesystem::path(bin) / "tracy-capture").string();
    const std::string file = (out / "run.tracy").string(), log = (out / "tracy-capture.log").string();
    std::vector<std::string> argv_s = {exe, "-o", file, "-f", "-p", port};
    std::vector<char*> argv;
    argv.reserve(argv_s.size() + 1);
    for (std::string& s : argv_s) {
        argv.push_back(s.data());
    }
    argv.push_back(nullptr);
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_addopen(&actions, 0, "/dev/null", O_RDONLY, 0);
    posix_spawn_file_actions_addopen(&actions, 1, log.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    posix_spawn_file_actions_adddup2(&actions, 1, 2);
    posix_spawn_file_actions_addclosefrom_np(&actions, 3);
    pid_t pid = 0;
    const int rc = posix_spawn(&pid, exe.c_str(), &actions, nullptr, argv.data(), environ);
    posix_spawn_file_actions_destroy(&actions);
    if (rc != 0) {
        throw std::runtime_error("cannot start " + exe + ": " + std::strerror(rc));
    }
    return pid;
}

// This process's Tracy client already listens on TRACY_PORT: its socket must not outlive the exec, or tracy-capture
// connects to it instead of the new process's client.
void close_sockets_on_exec() {
    for (const auto& entry : std::filesystem::directory_iterator("/proc/self/fd")) {
        const int fd = std::stoi(entry.path().filename().string());
        struct stat st{};
        if (fd > 2 && ::fstat(fd, &st) == 0 && S_ISSOCK(st.st_mode)) {
            ::fcntl(fd, F_SETFD, ::fcntl(fd, F_GETFD) | FD_CLOEXEC);
        }
    }
}

struct Run {
    std::filesystem::path out;
    json config;
    pid_t tracy_pid = 0;
};

Run run_setup;

// The zero MoE hook, reading the profiler after every second B_L that runs eagerly (open's warm-ups), so open's
// thousands of eager programs never fill the profiler's buffers; never inside a capture, and never in a replay, which
// calls no hook.
class ReadingMoeHook : public dense::ZeroMoeHook {
public:
    void prepare(const ttiom::dense::Context& ctx) override {
        device_ = &ctx.device;
        ZeroMoeHook::prepare(ctx);
    }
    void hot(const ttiom::dense::MoeDeviceInput& in) override {
        ZeroMoeHook::hot(in);
        if (reading && in.layer % 2 == 1 && !device_->mesh_command_queue(0).trace_id().has_value()) {
            tt::tt_metal::ReadMeshDeviceProfilerResults(
                *device_,
                tt::tt_metal::ProfilerReadState::NORMAL,
                ProfilerOptionalMetadata(tt::tt_metal::op_profiler::runtime_id_to_opname_.export_map()));
        }
    }
    bool reading = false;

private:
    ttnn::MeshDevice* device_ = nullptr;
};

std::size_t report_rows(const std::filesystem::path& out) {
    std::ifstream in(out / "profiler" / ".logs" / "cpp_device_perf_report.csv");
    std::size_t lines = 0;
    for (std::string line; std::getline(in, line);) {
        ++lines;
    }
    return lines == 0 ? 0 : lines - 1;  // the header
}

// One read of the profiler: the report's rows it appended, the (trace, session) pairs of its traced programs and the
// count of its untraced ones.
json read_profiler(ttnn::MeshDevice& device, const std::filesystem::path& out, std::size_t& rows_before) {
    if (!options.profiler) {
        return {{"rows", nullptr}, {"sessions", json::array()}, {"untraced", 0}};
    }
    tt::tt_metal::ReadMeshDeviceProfilerResults(
        device,
        tt::tt_metal::ProfilerReadState::NORMAL,
        ProfilerOptionalMetadata(tt::tt_metal::op_profiler::runtime_id_to_opname_.export_map()));
    std::set<std::pair<std::uint64_t, std::uint64_t>> sessions;
    std::size_t untraced = 0;
    for (const auto& [chip, programs] : tt::tt_metal::experimental::GetLatestProgramsPerfData()) {
        for (const auto& p : programs) {
            const auto& uid = p.program_execution_uid;
            if (uid.trace_id == tt::tt_metal::experimental::INVALID_NUM_PROGRAM_EXECUTION_UID) {
                ++untraced;
            } else {
                sessions.emplace(uid.trace_id, uid.trace_id_counter);
            }
        }
    }
    const std::size_t rows_after = report_rows(out);
    json j = {{"rows", {rows_before, rows_after}}, {"sessions", sessions}, {"untraced", untraced}};
    rows_before = rows_after;
    return j;
}

double ms_since(clock_type::time_point start) {
    return std::chrono::duration<double, std::milli>(clock_type::now() - start).count();
}

void write_json(const std::filesystem::path& path, const json& j) { std::ofstream(path) << j.dump(1) << "\n"; }

int list_segments() {
    const ttiom::dense::LayerTable table = layer_table(dense::model_dir());
    for (const SegmentId id : parse_segments(options.segments)) {
        std::cout << ttiom::dense::name(id) << "\t" << layer_kind(table, id) << "\n";
    }
    return 0;
}

}  // namespace

// Its failures are exceptions, not doctest assertions: doctest's implementation is in this file, where clang-analyzer
// follows the assertion macros into false leaks.
TEST_CASE("segment_profile") {
    const Run& r = run_setup;
    const ttiom::ModelDir& dir = dense::model_dir();
    const std::vector<SegmentId> selected = parse_segments(options.segments);
    const int n_steps = options.mode == RunMode::replay ? 0 : options.steps;
    const int n_replays = options.mode == RunMode::step ? 0 : options.replays;
    const std::int64_t first = options.position, n_positions = decode_positions();
    // l1-inject's prompt ids, cyclically: no score or replay depends on the token values.
    std::vector<std::int32_t> tokens(static_cast<std::size_t>(first + n_positions));
    {
        const dense::Golden g = dense::Golden::open("l1-inject");
        for (std::size_t i = 0; i < tokens.size(); ++i) {
            tokens[i] = g.tokens()[i % static_cast<std::size_t>(g.n_tokens())];
        }
    }
    json config = r.config;
    config["load_start"] = dense::machine_state();
    config["decode_positions"] = {first, first + n_positions - 1};
    write_json(r.out / "config.json", config);

    const auto open_start = clock_type::now();
    auto hook = std::make_unique<ReadingMoeHook>();
    ReadingMoeHook& reading_hook = *hook;
    reading_hook.reading = options.profiler;
    dense::ModelStack model(dir, std::move(hook), stack_config(), options.zero_engram);
    reading_hook.reading = false;
    ttiom::dense::LayerStack& stack = *model.stack;
    ttnn::MeshDevice& device = stack.device();
    auto& queue = device.mesh_command_queue(0);
    const double open_ms = ms_since(open_start);
    const auto& ids = ttiom::dense::testing::trace_ids(stack);
    if (ids.size() != std::size_t{ttiom::dense::kSegments}) {
        throw std::runtime_error("the stack holds " + std::to_string(ids.size()) + " traces, not 81");
    }
    const ttiom::dense::LayerTable& table = ttiom::dense::testing::layer_table(stack);

    json segments = json::array();
    const auto order = ttiom::dense::segment_order();
    for (std::size_t i = 0; i < order.size(); ++i) {
        const SegmentId id = order[i];
        const bool is_selected = std::any_of(
            selected.begin(), selected.end(), [&](SegmentId s) { return s.kind == id.kind && s.layer == id.layer; });
        segments.push_back(
            {{"name", ttiom::dense::name(id)},
             {"class",
              id.kind == SegmentId::Kind::A   ? "A"
              : id.kind == SegmentId::Kind::B ? "B"
                                              : "H"},
             {"layer", id.layer},
             {"layer_kind", layer_kind(table, id)},
             {"trace_id", *ids[i]},
             {"selected", is_selected}});
    }

    std::size_t rows = 0;
    json phases = json::array();
    {
        json p = read_profiler(device, r.out, rows);
        p["name"] = "open";
        p["mode"] = "warmup";
        p["wall_ms"] = open_ms;
        phases.push_back(p);
    }
    // Rows [p, p + n) of the measured Session in one step: per-row fields at --sessions over 1, else v1's step.
    const auto run_rows = [&](ttiom::dense::Mode mode, std::int64_t p, int n) {
        const std::vector<std::int32_t> row_sessions(static_cast<std::size_t>(n), options.slot);
        std::vector<std::int64_t> row_positions(static_cast<std::size_t>(n));
        std::iota(row_positions.begin(), row_positions.end(), p);
        const std::vector<ttiom::dense::Mode> row_modes(static_cast<std::size_t>(n), mode);
        ttiom::dense::Step step{
            mode,
            std::span<const std::int32_t>(tokens).subspan(static_cast<std::size_t>(p), static_cast<std::size_t>(n)),
            p,
            ttiom::dense::Logits::None};
        if (options.sessions > 1) {
            step.sessions = row_sessions;
            step.positions = row_positions;
            step.modes = row_modes;
        }
        stack.run(step);
        tt::tt_metal::distributed::Finish(queue);
    };
    // The Session's first --position tokens in chunks, as alone (§ 8.2.5 rule 5: a tail of ≤ 32 rows is one
    // short-prompt part), the profiler read after each chunk and every second eager B_L.
    std::int64_t pos = 0;
    reading_hook.reading = options.profiler;
    for (int k = 0; pos < first; ++k) {
        const auto start = clock_type::now();
        const int n = static_cast<int>(std::min<std::int64_t>(stack_config().chunk_tokens, first - pos));
        run_rows(ttiom::dense::Mode::Prefill, pos, n);
        json p = read_profiler(device, r.out, rows);
        p["name"] = "prefill chunk " + std::to_string(k);
        p["mode"] = "warmup";
        p["position"] = pos;
        p["wall_ms"] = ms_since(start);
        phases.push_back(p);
        pos += n;
    }
    reading_hook.reading = false;
    const auto decode = [&](std::int64_t p) { run_rows(ttiom::dense::Mode::Decode, p, 1); };
    for (int k = 0; k < options.warmup; ++k) {
        decode(pos++);
        json p = read_profiler(device, r.out, rows);
        p["name"] = "warmup step " + std::to_string(k);
        p["mode"] = "warmup";
        phases.push_back(p);
    }
    for (int k = 0; k < n_steps; ++k) {
        const auto start = clock_type::now();
        decode(pos++);
        const double wall = ms_since(start);
        json p = read_profiler(device, r.out, rows);
        p["name"] = "step " + std::to_string(k);
        p["mode"] = "step";
        p["step"] = k;
        p["position"] = pos - 1;
        p["wall_ms"] = wall;
        phases.push_back(p);
    }
    if (n_replays > 0) {
        decode(pos++);  // the state every replay starts from, as dense_stack_full's bandwidth case
        json p = read_profiler(device, r.out, rows);
        p["name"] = "replay base step";
        p["mode"] = "warmup";
        phases.push_back(p);
        for (const SegmentId id : selected) {
            const std::size_t i =
                std::distance(order.begin(), std::find_if(order.begin(), order.end(), [&](SegmentId s) {
                                  return s.kind == id.kind && s.layer == id.layer;
                              }));
            std::vector<double> walls;
            for (int k = 0; k < n_replays; ++k) {
                const auto start = clock_type::now();
                ttnn::operations::trace::execute_trace(&device, ids[i], ttnn::QueueId{0}, false);
                tt::tt_metal::distributed::Finish(queue);
                walls.push_back(ms_since(start));
            }
            json q = read_profiler(device, r.out, rows);
            q["name"] = "replay " + ttiom::dense::name(id);
            q["mode"] = "replay";
            q["segment"] = ttiom::dense::name(id);
            q["wall_ms"] = walls;
            phases.push_back(q);
        }
    }
    config["load_end"] = dense::machine_state();
    write_json(r.out / "config.json", config);
    write_json(r.out / "segments.json", {{"segments", segments}, {"phases", phases}});
    std::cout << "segment_profile: " << r.out.string() << " (" << rows << " profiled programs)\n";
}

int main(int argc, char** argv) {
    std::vector<std::string> args(argv + 1, argv + argc);
    if (const char* extra = std::getenv("TTIOM_SEGMENT_PROFILE_ARGS")) {
        std::istringstream words(extra);
        args.insert(args.end(), std::istream_iterator<std::string>(words), std::istream_iterator<std::string>());
    }
    std::vector<std::string> rest;
    try {
        rest = parse_options(args);
        parse_segments(options.segments);
        check_session_options();
        if (options.list) {
            return list_segments();
        }
        if (std::string_view(TTIOM_BUILD_TYPE) != "RelWithDebInfo") {
            std::cerr << "segment_profile: a " << TTIOM_BUILD_TYPE
                      << " build; configure from the default preset (RelWithDebInfo) to measure\n";
            return 2;
        }
        options.tracy = options.tracy && options.profiler;  // --profiler off: the walls alone, nothing else running
        Run& r = run_setup;
        if (options.out) {
            r.out = *options.out;
        } else {
            const char* tmp = std::getenv("TTIOM_TMP_DIR");
            if (tmp == nullptr || *tmp == '\0') {
                throw std::runtime_error("no --out and no TTIOM_TMP_DIR (machine.env)");
            }
            const std::time_t now = std::time(nullptr);
            std::array<char, 32> stamp{};
            std::strftime(stamp.data(), stamp.size(), "%Y%m%d-%H%M%S", std::localtime(&now));
            r.out = std::filesystem::path(tmp) / "segment-profile" / stamp.data();
        }
        std::filesystem::create_directories(r.out);
        r.config = {
            {"ttiom_commit", ttiom_commit()},
            {"tt_metal_version", command_output("dpkg-query -W -f '${Version}' tt-metalium 2>/dev/null")},
            {"build_type", TTIOM_BUILD_TYPE},
            {"args", args_seen},
            {"mode",
             options.mode == RunMode::replay ? "replay"
             : options.mode == RunMode::step ? "step"
                                             : "both"},
            {"replays", options.replays},
            {"steps", options.steps},
            {"warmup", options.warmup},
            {"segments", options.segments},
            {"sessions", options.sessions},
            {"context_length", options.context},
            {"slot", options.slot},
            {"position", options.position},
            {"engram", options.zero_engram ? "zero" : "real"},
            {"profiler", options.profiler},
            {"tracy", options.tracy},
            {"env", set_profiler_env(r.out)},
        };
        if (std::getenv("TTIOM_SEGMENT_PROFILE_REEXEC") == nullptr) {
            // tt-metal reads TT_METAL_PROFILER_DIR in static initializers, before main: run again with the environment
            // set from the start, every option on the command line and the run directory fixed.
            ::setenv("TTIOM_SEGMENT_PROFILE_REEXEC", "1", 1);
            ::unsetenv("TTIOM_SEGMENT_PROFILE_ARGS");
            std::vector<std::string> again = args;
            again.insert(again.end(), {"--out", r.out.string()});
            std::vector<char*> argv2 = {argv[0]};
            for (std::string& s : again) {
                argv2.push_back(s.data());
            }
            argv2.push_back(nullptr);
            close_sockets_on_exec();
            ::execv("/proc/self/exe", argv2.data());
            throw std::runtime_error(std::string("cannot run again: ") + std::strerror(errno));
        }
        if (options.tracy) {
            r.tracy_pid = spawn_tracy_capture(r.out);
            r.config["tracy_capture_pid"] = r.tracy_pid;
        }
    } catch (const std::exception& e) {
        std::cerr << "segment_profile: " << e.what() << "\n";
        return 2;
    }
    std::vector<char*> doctest_argv = {argv[0]};
    for (std::string& s : rest) {
        doctest_argv.push_back(s.data());
    }
    doctest::Context context(static_cast<int>(doctest_argv.size()), doctest_argv.data());
    return context.run();
}
