// SPDX-License-Identifier: Apache-2.0

// engram_bench (PATH spec § engram_bench): Engram lookup latency while a 40-layer stack at Config{} runs the steps,
// with a warm page cache and again after POSIX_FADV_DONTNEED on the Engram File. Measures only (Exclusions: no
// latency target): prints a table, CHECKs only that every step's timings() covers its tokens.
// Sequence (Decision 7): l1-inject's prompt ids, 8 Prefill chunks of 2,048 ([0, 16,384)), then 256 Decode steps at
// 16,384 .. 16,639 on the next prompt ids (teacher forced). Pass 0 warms (page cache, kernels; not reported).

#include <doctest/doctest.h>

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <memory>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include "device_fixture.hpp"
#include "golden.hpp"
#include "stack_hooks.hpp"
#include "test_paths.hpp"
#include "ttiom/dense/layer_stack.hpp"
#include "ttiom/engram/engram.hpp"
#include "ttiom/engram/lookup.hpp"
#include "ttiom/loader/model_dir.hpp"

namespace dense = ttiom::test::dense;
namespace engram = ttiom::engram;
using ttiom::dense::Logits;
using ttiom::dense::Mode;
using ttiom::dense::Step;

namespace {

constexpr std::int64_t kChunks = 8, kChunk = 2048, kDecode = 256, kPrefill = kChunks * kChunk;

// $TTIOM_MODEL_DIR, or exit 77 (ctest's skip) while it holds no manifest.json.
const ttiom::ModelDir& model_dir() {
    static const ttiom::ModelDir dir = [] {
        const auto path = ttiom::test::require_path("TTIOM_MODEL_DIR");
        if (!std::filesystem::exists(path / "manifest.json")) {
            std::cerr << "skipped: no " << (path / "manifest.json").string() << "\n";
            std::exit(77);
        }
        return ttiom::ModelDir::open(path);
    }();
    return dir;
}

std::string machine_state() {
    std::string load, io;
    std::ifstream("/proc/loadavg") >> load;
    std::ifstream pressure("/proc/pressure/io");
    for (std::string line; std::getline(pressure, line);) {
        if (line.starts_with("full")) {
            const auto at = line.find("avg60=");
            io = line.substr(at + 6, line.find(' ', at) - at - 6);
        }
    }
    return std::format("1-min load {}, io full avg60 {}", load, io);
}

// Nearest rank.
double percentile(std::vector<double> v, double p) {
    std::sort(v.begin(), v.end());
    const auto rank = static_cast<std::size_t>(std::ceil(p * static_cast<double>(v.size())));
    return v[std::max<std::size_t>(rank, 1) - 1];
}

struct Samples {
    std::vector<double> lookup, read1, read14, wait1, wait14, step;
    double unique = 0;
    void add(const engram::Timings& t, double step_ms) {
        lookup.push_back(t.hash_ms + std::max(t.read_ms[0], t.read_ms[1]));  // Decision 4: begin → both layers' rows
        read1.push_back(t.read_ms[0]);
        read14.push_back(t.read_ms[1]);
        wait1.push_back(t.wait_ms[0]);
        wait14.push_back(t.wait_ms[1]);
        step.push_back(step_ms);
        unique += static_cast<double>(t.unique_rows);
    }
};

void print_row(const std::string& what, const Samples& s) {
    const auto pp = [](const std::vector<double>& v) {
        return std::format("{:9.3f} {:9.3f}", percentile(v, 0.5), percentile(v, 0.99));
    };
    std::cout << std::format(
        "{:<13} {:>5} | {} | {} | {} | {} | {} | {} | {:9.0f}\n",
        what,
        s.lookup.size(),
        pp(s.lookup),
        pp(s.read1),
        pp(s.read14),
        pp(s.wait1),
        pp(s.wait14),
        pp(s.step),
        s.unique / static_cast<double>(s.lookup.size()));
}

}  // namespace

TEST_SUITE("engram_bench") {
    TEST_CASE("ENGRAM bench: lookup latency") {
        const ttiom::ModelDir& dir = model_dir();
        std::vector<std::int32_t> tokens;
        {
            const dense::Golden g = dense::Golden::open("l1-inject");
            REQUIRE(g.n_tokens() >= kPrefill + kDecode);
            tokens.assign(g.tokens().begin(), g.tokens().begin() + kPrefill + kDecode);
        }
        const std::string start_state = machine_state();
        const auto start_time = std::chrono::system_clock::now();
        dense::ZeroMoeHook moe;
        engram::EngramStage stage(dir.engram(), engram::Config{});
        std::unique_ptr<ttiom::dense::LayerStack> stack =
            ttiom::dense::LayerStack::open(dense::device(), dir, ttiom::dense::Config{}, moe, &stage);

        const auto span = std::span<const std::int32_t>(tokens);
        std::vector<Step> steps;
        for (std::int64_t p = 0; p < kPrefill; p += kChunk) {
            steps.push_back({Mode::Prefill, span.subspan(static_cast<std::size_t>(p), kChunk), p, Logits::None});
        }
        for (std::int64_t p = kPrefill; p < kPrefill + kDecode; ++p) {
            steps.push_back({Mode::Decode, span.subspan(static_cast<std::size_t>(p), 1), p, Logits::None});
        }

        const auto pass = [&](Samples& chunk, Samples& decode) {
            stack->reset();
            for (const Step& step : steps) {
                const auto t0 = std::chrono::steady_clock::now();
                stack->run(step);
                const double ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                const engram::Timings& t = stage.timings();
                REQUIRE(t.rows == 48 * step.tokens.size());
                (step.mode == Mode::Decode ? decode : chunk).add(t, ms);
            }
        };
        Samples warm_chunk, warm_decode, cold_chunk, cold_decode;
        {
            Samples c, d;
            pass(c, d);  // pass 0: page cache and kernels warm
        }
        pass(warm_chunk, warm_decode);
        {
            const int fd = ::open(dir.engram().path().c_str(), O_RDONLY | O_CLOEXEC);
            REQUIRE(fd >= 0);
            REQUIRE(::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED) == 0);
            ::close(fd);
        }
        pass(cold_chunk, cold_decode);
        stack.reset();

        const std::time_t now = std::chrono::system_clock::to_time_t(start_time);
        char date[32];
        std::strftime(date, sizeof date, "%Y-%m-%d %H:%M", std::localtime(&now));
        std::cout << std::format(
            "engram_bench {}, nproc {}, Config{{}} (decode_readers 4, batch_readers 16, no pinning)\n  at start: {}\n  "
            "at end:   {}\n",
            date,
            std::thread::hardware_concurrency(),
            start_state,
            machine_state());
        std::cout << "ms, p50 p99 per step; lookup = hash + max(read L1, read L14); unique = mean distinct rows read\n";
        std::cout << std::format(
            "{:<13} {:>5} | {:^19} | {:^19} | {:^19} | {:^19} | {:^19} | {:^19} | {:>9}\n",
            "pass, step",
            "steps",
            "lookup",
            "read L1",
            "read L14",
            "wait L1",
            "wait L14",
            "stack step",
            "unique");
        print_row("warm decode", warm_decode);
        print_row("warm chunk", warm_chunk);
        print_row("cold decode", cold_decode);
        print_row("cold chunk", cold_chunk);
    }
}
