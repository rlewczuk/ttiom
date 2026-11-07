// SPDX-License-Identifier: Apache-2.0

// build/ttiom on the real Model Directory (002-ENGINE/ENGINE/DEVICE acceptance.md, Model items): opt-in model
// entries, one build/ttiom at a time, run under scripts/device-run --device --ram.

#include <doctest/doctest.h>
#include <sys/types.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <iterator>
#include <nlohmann/json.hpp>
#include <set>
#include <string>
#include <vector>

#include "support/model_run.hpp"
#include "ttiom/host/thread_pool.hpp"

using nlohmann::json;
using namespace ttiom::test::engine;

namespace {

constexpr auto kRunTimeout = std::chrono::seconds(1200);  // within the entries' 1350 s

const char* const kPrompt =
    "<｜begin▁of▁sentence｜><｜User｜>What is the capital of France? Answer in one word.<｜Assistant｜></think>";

json greedy(const std::string& id, int max_tokens) {
    return {{"type", "generate"}, {"id", id}, {"text", kPrompt}, {"max_tokens", max_tokens}, {"temperature", 0}};
}

std::size_t index_of(const EngineRun& r, const std::string& type) {
    for (std::size_t i = 0; i < r.err.size(); ++i) {
        if (r.err[i].value("type", "") == type) {
            return i;
        }
    }
    return r.err.size();
}

void check_no_failure(const EngineRun& r) {
    CHECK(r.of("startup_failed").empty());
    CHECK(r.of("error").empty());
    CHECK(r.of("fatal").empty());
    for (const auto& j : r.err) {
        CHECK_MESSAGE(j.value("code", "") != "startup_failed", j.dump());
    }
}

std::vector<int> cpus_of(const json& config, const char* key) {
    std::vector<int> c = ttiom::host::parse_cpu_list(config.at(key).get<std::string>());
    std::sort(c.begin(), c.end());
    return c;
}

bool within(const std::vector<int>& a, const std::vector<int>& set) {
    return std::includes(set.begin(), set.end(), a.begin(), a.end());
}

bool meets(const std::vector<int>& a, const std::vector<int>& b) {
    std::vector<int> both;
    std::set_intersection(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(both));
    return !both.empty();
}

// acceptance.md's thread masks, against the config event's own values.
void check_masks(pid_t pid, const json& config) {
    const int step_cpu = config.at("threads.step_cpu").get<int>();
    const std::vector<int> host = cpus_of(config, "host.cpus");
    const std::vector<int> io = cpus_of(config, "cache.io_cpus");
    const std::vector<int> aux = cpus_of(config, "threads.aux_cpus");
    const std::vector<ThreadMask> masks = thread_masks(pid);
    std::vector<int> pool;
    for (const ThreadMask& m : masks) {
        INFO("thread ", m.tid, " (", m.name, ")");
        const bool has_step = std::find(m.cpus.begin(), m.cpus.end(), step_cpu) != m.cpus.end();
        if (m.tid == pid) {
            CHECK(m.cpus == std::vector<int>{step_cpu});
            continue;
        }
        CHECK_FALSE(has_step);
        if (meets(m.cpus, host)) {
            CHECK(m.cpus.size() == 1);
            pool.push_back(m.cpus.front());
            continue;
        }
        CHECK((within(m.cpus, io) || within(m.cpus, aux)));
    }
    std::sort(pool.begin(), pool.end());
    CHECK(pool.size() == 14);
    CHECK(pool == host);  // distinct, together host.cpus
}

// The config event, the child's first stderr line, read while it runs.
json config_of(Subprocess& p) {
    const auto line = p.wait_line(
        Subprocess::Stream::err,
        [](const std::string& t) {
            const json j = json::parse(t, nullptr, false);
            return j.is_object() && j.value("type", "") == "config";
        },
        Subprocess::Clock::now() + std::chrono::seconds(5));
    REQUIRE(line.has_value());
    return json::parse(line->text).at("config");  // NOLINT(bugprone-unchecked-optional-access): REQUIREd
}

std::vector<std::string> close_order(const EngineRun& r) {
    std::vector<std::string> names;
    for (const auto& j : r.of("diag")) {
        if (j.contains("close")) {
            names.push_back(j.at("close").get<std::string>());
        }
    }
    return names;
}

}  // namespace

// Run (test/engine/CMakeLists.txt has its time and bytes): TTIOM_TEST_WRITES=$PWD/build/engine-model-writes.tsv \
//   scripts/device-run --device --ram --timeout 1500 -- ctest --preset model -R '^engine_startup$'
TEST_CASE("startup") {
    const std::filesystem::path model = model_dir_or_skip();
    const auto t0 = std::filesystem::file_time_type::clock::now();
    const RunDir dir;
    bool masks = false;
    const EngineRun r = run_engine(
        {"--model-dir", model.string(), "--set", "log.level=debug"},
        {greedy("s1", 4)},
        dir,
        kRunTimeout,
        {.after_finals = [&](Subprocess& p) {
            const json config = config_of(p);
            // acceptance's literal masks: the main thread exactly {0}, the pool together {2..15}. They hold
            // through the default config on this machine, which check_masks then compares against.
            CHECK(config.at("threads.step_cpu") == 0);
            CHECK(config.at("host.cpus") == "2-15");
            check_masks(p.pid(), config);
            masks = true;
        }});
    CHECK(masks);
    CHECK(r.exit_code == 0);
    check_no_failure(r);
    const std::size_t ready = index_of(r, "ready"), loaded = index_of(r, "cache_loaded");
    REQUIRE(ready < r.err.size());
    REQUIRE(loaded < r.err.size());
    CHECK(ready < loaded);
    const json& rd = r.err[ready];
    CHECK(rd.at("startup_ms").get<double>() > 0);
    CHECK(r.err[loaded].at("ms").get<double>() > 0);
    CHECK(rd.at("cache_slots").get<std::uint64_t>() > 0);
    CHECK(rd.at("vocab").get<int>() == 129280);
    const json f = r.final_of("s1");
    REQUIRE(f.is_object());
    CHECK(f.at("completion_tokens").get<int>() >= 1);
    CHECK(f.at("finish_reason") != "error");
    CHECK(close_order(r) == std::vector<std::string>{"layer_stack", "moe", "engram", "device"});
    bool dram = false;
    for (const auto& j : r.of("diag")) {
        if (j.contains("dram_after_open")) {
            dram = true;
            CHECK(j.at("dram_before_close") == j.at("dram_after_open"));
        }
    }
    CHECK(dram);
    check_unchanged_since(model, t0);
    MESSAGE("engine_startup: ", r.seconds, " s");
    dir.remove();
}

// Run (test/engine/CMakeLists.txt has its time and bytes): TTIOM_TEST_WRITES=$PWD/build/engine-model-writes.tsv \
//   scripts/device-run --device --ram --timeout 1500 -- ctest --preset model -R '^engine_smoke$'
TEST_CASE("smoke") {
    const std::filesystem::path model = model_dir_or_skip();
    const auto t0 = std::filesystem::file_time_type::clock::now();
    for (const bool all_cpu : {false, true}) {
        CAPTURE(all_cpu);
        const RunDir dir;
        std::vector<std::string> args{"--model-dir", model.string()};
        if (all_cpu) {
            args.insert(args.end(), {"--set", "cache.budget_mib=0"});
        }
        const EngineRun r = run_engine(args, {greedy("p", 16)}, dir, kRunTimeout);
        CHECK(r.exit_code == 0);
        check_no_failure(r);
        const auto ready = r.of("ready");
        REQUIRE(ready.size() == 1);
        const json f = r.final_of("p");
        REQUIRE(f.is_object());
        const std::string text = r.text("p");
        MESSAGE("all_cpu ", all_cpu, ": \"", text, "\" in ", r.seconds, " s");
        CHECK(text.find("Paris") != std::string::npos);
        const std::string reason = f.at("finish_reason");
        CHECK((reason == "stop" || reason == "length"));
        if (all_cpu) {
            CHECK(ready[0].at("cache_slots").get<std::uint64_t>() == 0);
            CHECK(f.at("stats").at("hot_picks").get<std::uint64_t>() == 0);
        } else {
            CHECK(ready[0].at("cache_slots").get<std::uint64_t>() > 0);
        }
        dir.remove();
    }
    check_unchanged_since(model, t0);
}
