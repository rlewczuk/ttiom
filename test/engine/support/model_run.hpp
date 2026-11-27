// SPDX-License-Identifier: Apache-2.0

// The model entries' harness (002-ENGINE/ENGINE/DEVICE; reused by MODEL and LONG-CONTEXT): one build/ttiom on the
// real Model Directory through Subprocess, with the protocol rules every run must keep checked here.

#pragma once

#include <doctest/doctest.h>
#include <stdlib.h>  // mkdtemp
#include <sys/types.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <nlohmann/json.hpp>
#include <set>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "strict.hpp"
#include "subprocess.hpp"
#include "test_paths.hpp"
#include "ttiom/host/thread_pool.hpp"
#include "ttiom/protocol/event.hpp"

namespace ttiom::test::engine {

// $TTIOM_MODEL_DIR; std::exit(77) (ctest's skip) without its manifest.json.
inline std::filesystem::path model_dir_or_skip() {
    const std::filesystem::path dir = ttiom::test::require_path("TTIOM_MODEL_DIR");
    if (!std::filesystem::exists(dir / "manifest.json")) {
        std::cerr << "skipped: no " << (dir / "manifest.json").string() << '\n';
        std::exit(77);  // NOLINT(concurrency-mt-unsafe): before any thread
    }
    return dir;
}

// A directory under TMPDIR for one run's files (the learned profile); removed by remove() on a pass.
struct RunDir {
    std::filesystem::path path;
    RunDir() {
        std::string tmpl = (std::filesystem::temp_directory_path() / "ttiom-engine-model-XXXXXX").string();
        if (mkdtemp(tmpl.data()) == nullptr) {
            throw std::system_error(errno, std::generic_category(), "mkdtemp");
        }
        path = tmpl;
    }
    void remove() const { std::filesystem::remove_all(path); }
};

struct EngineRun {
    int exit_code = 0;
    bool killed = false;
    double seconds = 0;
    std::vector<nlohmann::json> out, err;               // every line, parsed, in order
    std::vector<Subprocess::Clock::time_point> out_at;  // when the parent read each out line
    std::vector<std::string> strict_problems;           // lines that fail the strict parse_event (strict.hpp)

    std::vector<nlohmann::json> of(std::string_view type, bool on_err = true) const {
        std::vector<nlohmann::json> r;
        for (const auto& j : on_err ? err : out) {
            if (j.value("type", "") == type) {
                r.push_back(j);
            }
        }
        return r;
    }
    // The concatenated token texts of one request.
    std::string text(std::string_view id) const {
        std::string s;
        for (const auto& j : out) {
            if (j.value("type", "") == "token" && j.value("id", "") == id) {
                s += j.value("text", "");
            }
        }
        return s;
    }
    nlohmann::json final_of(std::string_view id) const {
        for (const auto& j : out) {
            if (j.value("type", "") == "final" && j.value("id", "") == id) {
                return j;
            }
        }
        return {};
    }
};

struct RunHooks {
    // After the spawn, before the requests are written (LONG-CONTEXT waits for cache_loaded here).
    std::function<void(Subprocess&)> before_requests{};
    // After the last request's final, before stdin closes: the child still runs (thread masks).
    std::function<void(Subprocess&)> after_finals{};
};

// The warnings a model run may give: CACHE's two and reader_uncalibrated (a Model Directory never swept by
// ttiom --calibrate-reader).
inline bool allowed_warning(std::string_view code) {
    return code == "promotion_failed" || code == "reader_cpus_ignored" || code == "reader_uncalibrated";
}

inline nlohmann::json parse_line(const std::string& text, const char* stream) {
    const nlohmann::json j = nlohmann::json::parse(text, nullptr, false);
    const bool ok = j.is_object() && j.contains("type") && j["type"].is_string();
    CHECK_MESSAGE(ok, stream << " line is not a JSON object with a type: " << text);
    return ok ? j : nlohmann::json::object();
}

// The model runs' miss-path setting (HOST-TIER § Tests and runs), which run_engine puts before the test's args: a
// 16 GiB cap and no Host Cache fill, so every non-Hot expert starts Offline.
inline const std::vector<std::string> kSmallCapNoFill{"--set", "memory.cap_mib=16384", "--set", "moe.host_fill=false"};
// The built-in defaults the model runs were written against, before the hardware table and the tiered default
// (005-SSD-STREAMING/FINAL-BENCH; docs/engine.md § Hardware defaults): run_engine puts them first, so a test's own
// --set of any of them wins.
inline const std::vector<std::string> kPreTableDefaults{
    "--set",
    "host.form=iq2_xs",
    "--set",
    "prefill.chunk_tokens=2048",
    "--set",
    "prefill.sweep_tokens=auto",
    "--set",
    "prefill.layer_skip=false",
    "--set",
    "placement.policy=strata"};
// Appended to a run's args by a test that keeps the default cap and fill (later --sets win), with the reason at its
// registration.
inline const std::vector<std::string> kDefaultCapAndFill{"--set", "memory.cap_mib=auto", "--set", "moe.host_fill=true"};

// Spawns TTIOM_BIN with placement.profile.learned in `dir`, kPreTableDefaults, kSmallCapNoFill, then args; runs
// hooks.before_requests, writes every request at once, waits for each request's final, then closes stdin and waits for
// the exit; kills the child at `timeout`. Checks every line is a JSON object with a type and every warning is allowed.
inline EngineRun run_engine(
    const std::vector<std::string>& args,
    const std::vector<nlohmann::json>& requests,
    const RunDir& dir,
    std::chrono::seconds timeout,
    const RunHooks& hooks = {}) {
    std::vector<std::string> argv{TTIOM_BIN, "--set", "placement.profile.learned=" + (dir.path / "learned").string()};
    argv.insert(argv.end(), kPreTableDefaults.begin(), kPreTableDefaults.end());
    argv.insert(argv.end(), kSmallCapNoFill.begin(), kSmallCapNoFill.end());
    argv.insert(argv.end(), args.begin(), args.end());
    const auto deadline = Subprocess::Clock::now() + timeout;
    Subprocess p(argv);
    if (hooks.before_requests) {
        hooks.before_requests(p);
    }
    std::string input;
    for (const auto& r : requests) {
        input += r.dump() + "\n";
    }
    CHECK(p.write(input));
    EngineRun run;
    bool all_finals = true;
    for (const auto& r : requests) {
        const std::string id = r.at("id");
        const auto line = p.wait_line(
            Subprocess::Stream::out,
            [&](const std::string& t) {
                const auto j = nlohmann::json::parse(t, nullptr, false);
                return j.is_object() && j.value("type", "") == "final" && j.value("id", "") == id;
            },
            deadline);
        CHECK_MESSAGE(line.has_value(), "no final for " << id);
        all_finals = all_finals && line.has_value();
    }
    if (all_finals && hooks.after_finals) {
        hooks.after_finals(p);
    }
    p.close_stdin();
    const Subprocess::Finished f = p.finish(deadline);
    run.exit_code = f.exit_code;
    run.killed = f.killed;
    run.seconds = f.seconds;
    {  // kept with the run's directory when the case fails
        std::ofstream o(dir.path / "stdout.jsonl"), e(dir.path / "stderr.jsonl");
        for (const auto& l : f.out) {
            o << l.text << '\n';
        }
        for (const auto& l : f.err) {
            e << l.text << '\n';
        }
        MESSAGE("the run's lines: ", dir.path.string());
    }
    for (const auto& l : f.out) {
        run.out.push_back(parse_line(l.text, "stdout"));
        run.out_at.push_back(l.at);
        if (auto problem = strict_problem(l.text, ttiom::protocol::Stream::out)) {
            run.strict_problems.push_back(std::move(*problem));
        }
    }
    for (const auto& l : f.err) {
        run.err.push_back(parse_line(l.text, "stderr"));
        if (auto problem = strict_problem(l.text, ttiom::protocol::Stream::err)) {
            run.strict_problems.push_back(std::move(*problem));
        }
    }
    for (const auto& w : run.of("warning")) {
        CHECK_MESSAGE(allowed_warning(w.value("code", "")), "warning " << w.dump());
    }
    CHECK_FALSE(run.killed);
    return run;
}

struct ThreadMask {
    pid_t tid;
    std::string name;
    std::vector<int> cpus;  // ascending
};

// Cpus_allowed_list of every thread of pid.
inline std::vector<ThreadMask> thread_masks(pid_t pid) {
    std::vector<ThreadMask> r;
    const std::filesystem::path task = "/proc/" + std::to_string(pid) + "/task";
    std::error_code ec;
    for (const auto& e : std::filesystem::directory_iterator(task, ec)) {
        std::ifstream f(e.path() / "status");
        ThreadMask m{.tid = static_cast<pid_t>(std::stol(e.path().filename().string())), .name = {}, .cpus = {}};
        std::string line;
        while (std::getline(f, line)) {
            if (line.starts_with("Name:")) {
                m.name = line.substr(line.find_first_not_of(" \t", 5));
            } else if (line.starts_with("Cpus_allowed_list:")) {
                m.cpus = ttiom::host::parse_cpu_list(line.substr(18));
                std::sort(m.cpus.begin(), m.cpus.end());
            }
        }
        if (!m.cpus.empty()) {  // a thread that exited while listed has no status
            r.push_back(m);
        }
    }
    return r;
}

// No file under dir has an mtime after t0.
inline void check_unchanged_since(const std::filesystem::path& dir, std::filesystem::file_time_type t0) {
    for (const auto& e : std::filesystem::recursive_directory_iterator(dir)) {
        std::error_code ec;
        const auto t = std::filesystem::last_write_time(e.path(), ec);
        CHECK_MESSAGE((ec || t <= t0), e.path().string() << " changed during the run");
    }
}

// Removes the RunDir (and so its learned profile) on every path, pass or fail (MODEL Decision 3), after copying
// the run's lines to $TMPDIR/ttiom-engine-model-<name>-lines/, which the next run of the case replaces.
class KeptRunDir {
public:
    explicit KeptRunDir(const std::string& name) :
        lines_(std::filesystem::temp_directory_path() / ("ttiom-engine-model-" + name + "-lines")) {}
    ~KeptRunDir() {
        std::error_code ec;
        std::filesystem::remove_all(lines_, ec);
        std::filesystem::create_directories(lines_, ec);
        for (const char* f : {"stdout.jsonl", "stderr.jsonl"}) {
            std::filesystem::copy_file(dir.path / f, lines_ / f, ec);
        }
        std::filesystem::remove_all(dir.path, ec);
    }
    KeptRunDir(const KeptRunDir&) = delete;
    KeptRunDir& operator=(const KeptRunDir&) = delete;

    const RunDir dir;

private:
    std::filesystem::path lines_;
};

inline std::vector<std::int32_t> token_ids(const EngineRun& r, const std::string& id) {
    std::vector<std::int32_t> ids;
    for (const auto& j : r.of("token", false)) {
        if (j.value("id", "") == id) {
            ids.push_back(j.at("token").get<std::int32_t>());
        }
    }
    return ids;
}

}  // namespace ttiom::test::engine
