// SPDX-License-Identifier: Apache-2.0

// A Session's KV saved through Backend's KV I/O and restored into another Session, on the full model through
// TimedBackend(DeviceBackend) as app/main.cpp builds it (006-CACHE/KV-IO acceptance § Full-model round trip), in
// Reproducible Mode. A real prompt of 5,000 ids (the speed prompt's first) as calls [0, 2,048), [2,048, R),
// [R, 5,000), then 16 greedy ids and a 16-id score window; read_rows and read_point after the call ending at R, then
// in the target Session, after an unrelated 3,000-id prompt (one Session: Session 0 itself; four: Session 2),
// write_rows, restore and the same calls after R. The 16 ids and the score logits bitwise against the uninterrupted
// Session's, at R = 4,096 and 4,095 (a test case each, so each process opens the model once for one R). Before the
// restore, a few preconditions on the target: they throw, and the bitwise continuation shows they did no device work.
// Run: see the entries' registration (test/engine/CMakeLists.txt).

#include <doctest/doctest.h>
#include <sched.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <nlohmann/json.hpp>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "dense/cpu_mask.hpp"
#include "ttiom/dense/device.hpp"
#include "ttiom/engine/backend.hpp"
#include "ttiom/engine/config.hpp"
#include "ttiom/engine/watchdog.hpp"

using ttiom::engine::Backend;
using ttiom::engine::KvLayout;
using ttiom::engine::Part;
using ttiom::engine::PartKind;
using ttiom::engine::SampleRow;
using Clock = std::chrono::steady_clock;
using Ids = std::vector<std::int32_t>;
using Bytes = std::vector<std::byte>;

namespace {

constexpr std::int64_t kChunk = 2'048;  // the built-in prefill.chunk_tokens
constexpr std::int64_t kPrompt = 5'000;
constexpr int kGreedy = 16;
constexpr std::size_t kScore = 16;
constexpr std::size_t kVocab = 129'280;

// python/src/ttiom/eval/data/speed-prompt.ids.json: BOS, then 8,191 ids of the speed prompt.
Ids speed_prompt() {
    const std::filesystem::path path =
        std::filesystem::path(TTIOM_SOURCE_DIR) / "python/src/ttiom/eval/data/speed-prompt.ids.json";
    const nlohmann::json j = nlohmann::json::parse(std::ifstream(path));
    Ids ids = j.at("ids").get<Ids>();
    if (ids.size() != 8'192) {
        throw std::runtime_error(path.string() + ": " + std::to_string(ids.size()) + " ids, not 8,192");
    }
    return ids;
}

std::string first_line(const char* path) {
    std::ifstream f(path);
    std::string line;
    std::getline(f, line);
    return line;
}

// The 1-minute load and the I/O pressure's `full` line.
std::string machine_state() {
    std::istringstream load(first_line("/proc/loadavg"));
    std::string one;
    load >> one;
    std::ifstream io("/proc/pressure/io");
    std::string line, full = "?";
    while (std::getline(io, line)) {
        if (line.starts_with("full")) {
            full = line;
        }
    }
    return "load " + one + ", io " + full;
}

double seconds_since(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

struct NullNotices final : ttiom::engine::Notices {
    void warning(std::string_view, std::string_view) override {}
    void cache_loaded(double, std::uint32_t, std::uint32_t) override {}
    void host_cache_loaded(const ttiom::HostCacheLoadReport&) override {}
    void diag(const nlohmann::json&) override {}
    void memory_ledger(const nlohmann::json&) override {}
};

// The machine's topology and TTIOM_MODEL_DIR, as build/ttiom without a config file; exit 77 without the model. The cap
// is 128 GiB (the 16c-128 row), not "auto" (MemAvailable - 8 GiB): at "auto" the four-Session run held 165 GB RSS on
// the 186 GB machine and was killed with another Worker's build (2026-11-28). At 64 GiB (3,360 Host Cache experts) the
// Offline Experts' reads made the four-Session run exceed its 1,350 s timeout (2026-11-28, load 38 at start).
ttiom::engine::Config model_config(int sessions) {
    const char* dir = std::getenv("TTIOM_MODEL_DIR");
    if (dir == nullptr || !std::filesystem::exists(std::filesystem::path(dir) / "manifest.json")) {
        std::cerr << "skipped: no TTIOM_MODEL_DIR with a manifest.json\n";
        std::exit(77);
    }
    ttiom::engine::Config c(ttiom::engine::ConfigOptions{});
    c.apply_set("reproducible=true");
    c.apply_set("context_length=16384");
    c.apply_set("sessions=" + std::to_string(sessions));
    c.apply_set("memory.cap_mib=131072");
    c.finish();
    return c;
}

// app/main.cpp's step 2: the other threads on threads.aux_cpus, this one (the Step Thread) on threads.step_cpu.
void pin_step_thread(const ttiom::engine::Config& c) {
    ttiom::dense::move_other_threads(c.get_cpus("threads.aux_cpus"));
    const std::vector<int> step{static_cast<int>(c.get_int("threads.step_cpu"))};
    const cpu_set_t set = ttiom::dense::detail::cpu_set_from(step, false);
    if (sched_setaffinity(0, sizeof set, &set) != 0) {
        throw std::system_error(errno, std::generic_category(), "sched_setaffinity");
    }
}

// What a Session produces after its prompt: 16 greedy ids, then the score logits of 16 more ids.
struct Generated {
    Ids ids;
    std::vector<float> logits;
};

class Driver {
public:
    Driver(Backend& b, const Ids& prompt) : b_(b), prompt_(prompt) {}

    // Prompt rows [from, to) of s as one prefill call.
    void call(std::int32_t s, std::int64_t from, std::int64_t to) {
        b_.prefill(
            s, std::span(prompt_).subspan(static_cast<std::size_t>(from), static_cast<std::size_t>(to - from)), 0);
    }

    // The rest of the prompt from `from` (a call each), end_prompt, 16 greedy ids (each decoded) and the score window.
    Generated finish(std::int32_t s, std::int64_t from) {
        const auto t0 = Clock::now();
        call(s, from, kPrompt);
        b_.end_prompt(s, true, kPrompt);
        Generated g;
        for (int i = 0; i < kGreedy; ++i) {
            const SampleRow row{.session = s, .sampling = {.temperature = 0}, .step = static_cast<std::uint64_t>(i)};
            std::int32_t id = 0;
            b_.sample(std::span(&row, 1), std::span(&id, 1));
            g.ids.push_back(id);
            const Part p{.session = s, .kind = PartKind::decode, .ids = std::span(&g.ids.back(), 1)};
            b_.window(std::span(&p, 1));
        }
        g.logits.resize(kScore * kVocab);
        const Part p{
            .session = s,
            .kind = PartKind::score,
            .ids = std::span(prompt_).subspan(static_cast<std::size_t>(kPrompt), kScore),
            .logits = g.logits};
        b_.window(std::span(&p, 1));
        std::cout << "kv_roundtrip: Session " << s << " from " << from << " to the score window: " << seconds_since(t0)
                  << " s\n";
        return g;
    }

    // Unrelated rows in s: speed prompt ids [5,000, 8,000) from position 0, in chunks, as a whole prompt.
    void unrelated(std::int32_t s) {
        b_.reset(s);
        const Ids other(prompt_.begin() + 5'000, prompt_.begin() + 8'000);
        for (std::size_t at = 0; at < other.size(); at += kChunk) {
            const std::size_t n = std::min<std::size_t>(kChunk, other.size() - at);
            b_.prefill(s, std::span(other).subspan(at, n), 0);
        }
        b_.end_prompt(s, true, static_cast<std::int64_t>(other.size()));
    }

private:
    Backend& b_;
    const Ids& prompt_;
};

bool bitwise(const Generated& a, const Generated& b) {
    return a.ids == b.ids && a.logits.size() == b.logits.size() &&
           std::equal(a.logits.begin(), a.logits.end(), b.logits.begin(), [](float x, float y) {
               return std::bit_cast<std::uint32_t>(x) == std::bit_cast<std::uint32_t>(y);
           });
}

// The Epic's § Byte layout, from its literals.
void check_layout(const KvLayout& l) {
    CHECK(l.format == 1);
    REQUIRE(l.sources.size() == 4);
    const int layers[] = {2, 8, 14, 20}, ratios[] = {2, 2, 2, 1};
    for (std::size_t i = 0; i < 4; ++i) {
        CHECK(l.sources[i].layer == layers[i]);
        CHECK(l.sources[i].ratio == ratios[i]);
        CHECK(l.sources[i].kv_row_bytes == 1'024);
        CHECK(l.sources[i].key_row_bytes == 256);
    }
    CHECK(l.ring_layers == 40);
    CHECK(l.ring_positions == 127);
    CHECK(l.ring_row_bytes == 1'024);
    CHECK(l.state_bytes == 4'096);
}

// Session 0 uninterrupted, then Session `to` restored from it, at R.
void round_trip(int sessions, std::int32_t to, std::int64_t R) {
    const auto t_all = Clock::now();
    std::cout << std::unitbuf;  // each line out at once, so a timeout's log shows the phase reached
    std::cout << "kv_roundtrip: sessions " << sessions << ", R " << R << ", at start: " << machine_state() << "\n";
    const Ids prompt = speed_prompt();
    const ttiom::engine::Config config = model_config(sessions);
    pin_step_thread(config);
    NullNotices notices;
    const auto t_open = Clock::now();
    const std::unique_ptr<Backend> backend = ttiom::engine::make_device_backend(config, notices);
    backend->load_initial_experts(true);
    std::cout << "kv_roundtrip: open and initial load " << seconds_since(t_open) << " s\n";
    ttiom::engine::Watchdog watchdog(std::chrono::seconds(600), [](std::string_view call, std::int64_t ms) {
        std::cerr << "kv_roundtrip: " << call << " made no progress for " << ms << " ms\n";
        std::abort();
    });
    ttiom::engine::TimedBackend timed(*backend, watchdog);
    const KvLayout layout = timed.kv_layout();
    check_layout(layout);
    Driver d(timed, prompt);

    const auto t_r = Clock::now();
    timed.reset(0);
    d.call(0, 0, kChunk);
    d.call(0, kChunk, R);
    CHECK(timed.point_reach(0) == backend->point_reach(0));
    Bytes rows(ttiom::engine::rows_bytes(layout, 0, R)), point(ttiom::engine::point_bytes(layout, R));
    const auto t_read = Clock::now();
    timed.read_rows(0, 0, R, rows);
    timed.read_point(0, R, point);
    std::cout << "kv_roundtrip: read Session 0 at R " << R << ": " << rows.size() << " + " << point.size() << " B, "
              << seconds_since(t_read) * 1e3 << " ms\n";
    const Ids tail(prompt.begin() + R - 3, prompt.begin() + R);
    const Generated ref = d.finish(0, R);

    d.unrelated(to);
    // Preconditions on the target before its restore (the continuation below shows they did no device work).
    CHECK(timed.point_reach(to) == backend->point_reach(to));
    CHECK(timed.point_reach(to) > 2);
    Bytes small(ttiom::engine::point_bytes(layout, 2)), odd(ttiom::engine::point_bytes(layout, 2'999));
    CHECK_THROWS_AS(timed.read_point(to, 2, small), std::invalid_argument);    // below point_reach
    CHECK_THROWS_AS(timed.read_point(to, 2'999, odd), std::invalid_argument);  // odd, not position 3,000
    const auto t_write = Clock::now();
    timed.write_rows(to, 0, R, rows);
    CHECK_THROWS_AS(d.call(to, 3'000, 3'001), std::logic_error);  // written, not restored
    Bytes two(ttiom::engine::rows_bytes(layout, 0, 2));
    CHECK_THROWS_AS(timed.read_rows(to, 0, 2, two), std::logic_error);
    timed.restore(to, R, tail, point);
    std::cout << "kv_roundtrip: write_rows + restore into Session " << to << " at R " << R << ": "
              << seconds_since(t_write) * 1e3 << " ms\n";
    CHECK(timed.position(to) == R);
    const Generated up = d.finish(to, R);
    const bool same = bitwise(up, ref);
    std::cout << "kv_roundtrip: Session 0 -> " << to << " at R " << R << ": " << (same ? "bitwise" : "DIFFERENT")
              << " (" << seconds_since(t_r) << " s)\n";
    CHECK(same);
    std::cout << "kv_roundtrip: sessions " << sessions << ", total " << seconds_since(t_all)
              << " s, at end: " << machine_state() << "\n";
}

}  // namespace

TEST_CASE("kv_roundtrip_one_4096") { round_trip(1, 0, 4'096); }

TEST_CASE("kv_roundtrip_one_4095") { round_trip(1, 0, 4'095); }

TEST_CASE("kv_roundtrip_four_4096") { round_trip(4, 2, 4'096); }

TEST_CASE("kv_roundtrip_four_4095") { round_trip(4, 2, 4'095); }
