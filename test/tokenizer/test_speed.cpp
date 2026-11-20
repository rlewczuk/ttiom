// SPDX-License-Identifier: Apache-2.0

// Encode speed on one thread, and the stack the corpus needs (suite speed).
// The limits hold only where timing_enforced() says so; elsewhere the times are
// only printed. A 64 KiB single-character run must scale linearly at any load
// (its time against 16 encodes of its 1/16 prefix), and encode in 0.1 s on a
// quiet machine (AGENTS.md: 1-minute load under the physical cores, io full
// avg60 under 5).

#include <doctest/doctest.h>
#include <pthread.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "cases.hpp"
#include "ttiom/tokenizer.hpp"

namespace {

using ttiom::test::tokenizer::cases;
using ttiom::test::tokenizer::ista_tokenizer;
using ttiom::test::tokenizer::timing_enforced;

template <class F>
double seconds(F&& f) {
    const auto t0 = std::chrono::steady_clock::now();
    f();
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// The best of up to `tries` timings of f, stopping at the first within `limit`
// (only once when timing is not enforced); sets `timings` to the count. A quiet
// machine times each case ~4x under its limit, but one timing on a loaded one
// (parallel jobs sharing SMT cores, L3 and clocks) can be ~4x slower; a real
// regression is over the limit in every timing.
template <class F>
double best_seconds(F&& f, double limit, int& timings, int tries = 5) {
    double best = seconds(f);
    timings = 1;
    while (timing_enforced() && best > limit && timings < tries) {
        best = std::min(best, seconds(f));
        ++timings;
    }
    return best;
}

bool is_run(const std::string& name) { return name.starts_with("run/"); }

// A run's time over 16 encodes of its 1/16 prefix: 1.0-1.4 for the tokenizer at
// any load, ~16 for a quadratic encode.
constexpr std::size_t kParts = 16;
constexpr double kMaxRatio = 4.0;
constexpr double kRunLimit = 0.1;  // seconds, on a quiet machine

struct RunTiming {
    double full = std::numeric_limits<double>::infinity();    // best time of one encode of the run
    double linear = std::numeric_limits<double>::infinity();  // best time of kParts encodes of its prefix
    int timings = 0;                                          // pairs timed
    double ratio() const { return full / linear; }
};

// Times interleaved pairs (the run, then kParts x its prefix), so both timings of
// a pair see the same load, up to `tries` pairs, stopping at the first where the
// ratio is within kMaxRatio and, when `check_limit`, the run within kRunLimit.
// `encode` takes a std::string_view.
template <class Encode>
RunTiming time_run(Encode&& encode, std::string_view text, bool check_limit, int tries) {
    REQUIRE(!text.empty());
    REQUIRE(text.size() % kParts == 0);  // with one repeated byte, the prefix is valid UTF-8
    REQUIRE(text.find_first_not_of(text.front()) == std::string_view::npos);
    const std::string_view prefix = text.substr(0, text.size() / kParts);
    RunTiming r;
    do {
        r.full = std::min(r.full, seconds([&] { encode(text); }));
        r.linear = std::min(r.linear, seconds([&] {
                                for (std::size_t i = 0; i < kParts; ++i) {
                                    encode(prefix);
                                }
                            }));
        ++r.timings;
    } while (r.timings < tries && (r.ratio() > kMaxRatio || (check_limit && r.full > kRunLimit)));
    return r;
}

// The 1-minute load, io full avg60 and physical cores; a value it cannot read is
// negative (cores: std::thread::hardware_concurrency()).
struct MachineState {
    double load1 = -1;
    double io_full60 = -1;
    std::size_t cores = 0;

    // Unreadable values count as quiet, so the limit stays enforced.
    bool quiet() const { return load1 < static_cast<double>(cores) && io_full60 < 5; }
};

MachineState machine_state() {
    MachineState m;
    if (std::ifstream loadavg("/proc/loadavg"); !(loadavg >> m.load1)) {
        m.load1 = -1;
    }
    std::ifstream pressure("/proc/pressure/io");
    for (std::string line; std::getline(pressure, line);) {
        if (const auto at = line.find("avg60="); line.starts_with("full") && at != std::string::npos) {
            std::istringstream(line.substr(at + 6)) >> m.io_full60;
        }
    }
    std::set<std::string> cores;
    std::error_code ec;
    for (const auto& e : std::filesystem::directory_iterator("/sys/devices/system/cpu", ec)) {
        const std::string name = e.path().filename().string();
        if (name.size() > 3 && name.starts_with("cpu") &&
            name.find_first_not_of("0123456789", 3) == std::string::npos) {
            std::string list;
            if (std::ifstream(e.path() / "topology" / "core_cpus_list") >> list) {
                cores.insert(list);
            }
        }
    }
    m.cores = cores.empty() ? std::max(1U, std::thread::hardware_concurrency()) : cores.size();
    return m;
}

// Stand-in encoders on one repeated byte for the guard's own test: O(n^2) and O(n)
// work into a sink the compiler cannot drop.
volatile unsigned g_sink = 0;

void quadratic_encode(std::string_view text) {
    const std::size_t n = text.size();
    unsigned acc = 0;
    for (std::size_t i = 0; i < n * n / 4096; ++i) {
        acc = acc * 31 + static_cast<unsigned char>(text[i % n]);
    }
    g_sink = acc;
}

void linear_encode(std::string_view text) {
    unsigned acc = 0;
    for (std::size_t i = 0; i < text.size() * 16; ++i) {
        acc = acc * 31 + static_cast<unsigned char>(text[i % text.size()]);
    }
    g_sink = acc;
}

}  // namespace

TEST_SUITE("speed") {
    TEST_CASE("speed: the corpus repeated to 131,072 tokens encodes in 1 s") {
        const auto& t = ista_tokenizer().tokenizer;
        std::string text;
        std::size_t tokens = 0;
        while (tokens < 140'000) {  // HF's count per case; joining cases changes it slightly
            for (const auto& c : cases().encode) {
                if (!is_run(c.name)) {
                    text += c.text;
                    tokens += c.ids.size();
                }
            }
        }
        std::vector<ttiom::TokenId> ids;
        int timings = 0;
        const double s = best_seconds([&] { ids = t.encode(text); }, 1.0, timings);
        MESSAGE(ids.size() << " tokens from " << text.size() << " bytes in " << s << " s (best of " << timings << ")");
        CHECK(ids.size() >= 131'072);
        if (timing_enforced()) {
            CHECK(s <= 1.0);
        }
    }

    TEST_CASE("speed: the run guard catches a quadratic encode") {
        const std::string text(std::size_t{64} * 1024, ' ');
        const RunTiming q = time_run(quadratic_encode, text, false, 5);
        const RunTiming l = time_run(linear_encode, text, false, 5);
        MESSAGE(
            "quadratic: ratio " << q.ratio() << " (" << q.full << " / " << q.linear << " s, " << q.timings
                                << " pairs); linear: ratio " << l.ratio() << " (" << l.full << " / " << l.linear
                                << " s, " << l.timings << " pairs)");
        CHECK(q.full > 0);
        CHECK(q.ratio() > kMaxRatio);
        CHECK(l.ratio() <= kMaxRatio);
    }

    // The 0.1 s holds on a quiet machine; the linear scaling at any load.
    TEST_CASE("speed: each 64 KiB single-character run encodes in 0.1 s") {
        const auto& t = ista_tokenizer().tokenizer;
        const MachineState m = machine_state();
        const bool check_limit = timing_enforced() && m.quiet();
        int runs = 0;
        for (const auto& c : cases().encode) {
            if (!is_run(c.name)) {
                continue;
            }
            ++runs;
            CHECK(t.encode(c.text) == c.ids);
            const RunTiming r = time_run(
                [&](std::string_view s) { return t.encode(s); }, c.text, check_limit, timing_enforced() ? 5 : 1);
            MESSAGE(
                c.name << ": " << c.ids.size() << " tokens in " << r.full << " s, " << kParts << " x 1/" << kParts
                       << " in " << r.linear << " s, ratio " << r.ratio() << " (best of " << r.timings
                       << "); 1-min load " << m.load1 << ", io full avg60 " << m.io_full60 << ", " << m.cores
                       << " cores; " << kRunLimit << " s limit "
                       << std::string(check_limit ? "checked" : "not checked"));
            if (timing_enforced()) {
                CHECK(r.ratio() <= kMaxRatio);
            }
            if (check_limit) {
                CHECK(r.full <= kRunLimit);
            }
        }
        CHECK(runs == 4);
    }

    TEST_CASE("speed: every case encodes on a 256 KiB stack") {
        const auto& t = ista_tokenizer().tokenizer;
        struct Job {
            const ttiom::Tokenizer* t;
            std::size_t mismatches = 0;
        } job{&t};
        pthread_attr_t attr;
        REQUIRE(pthread_attr_init(&attr) == 0);
        REQUIRE(pthread_attr_setstacksize(&attr, std::size_t{256} * 1024) == 0);
        pthread_t thread;
        const auto run = [](void* arg) -> void* {
            auto* j = static_cast<Job*>(arg);
            for (const auto& c : cases().encode) {
                j->mismatches += j->t->encode(c.text) == c.ids ? 0 : 1;
            }
            return nullptr;
        };
        REQUIRE(pthread_create(&thread, &attr, run, &job) == 0);
        REQUIRE(pthread_join(thread, nullptr) == 0);
        pthread_attr_destroy(&attr);
        CHECK(job.mismatches == 0);
    }
}
