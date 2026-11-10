// SPDX-License-Identifier: Apache-2.0

// hostexp_bench: ColdExpertFfn::run() on the ISTA weights of layers 0, 17, 23 and 25,
// for decode (1 row, 6 experts) and batches of R rows per expert over 64 experts.
// Prints a Markdown table: ms per run(), rows/s and GB/s of expert weights read
// (the 3 slices of each distinct picked expert), per core set and kernel set, and
// optionally the DRAM read ceiling of the same core set. Built, not registered in
// ctest; run it under `scripts/device-run --device --ram` (timing-sensitive). How to
// run and read it: docs/PERF.md § Host kernels.
//
//   hostexp_bench [--cpus LIST]... [--seconds S] [--kernels ggml|own|both] [--stream]
//   hostexp_bench --idle-us N [--spin-us N] [--cpus LIST]... [--seconds S]
//
// Without --cpus: the core sets 0-15 (16 threads) and 2-15 (ARCH § 2's default).
// --kernels: the vec_dot path's kernels (experts with < 8 rows): ggml's AVX2 vec_dots,
// ttiom's AVX-512 rows, or both in turn per case (default). --stream: each worker reads
// its share of a 2 GiB buffer with 512-bit loads, best of 5, printed as GB/s.
// TTIOM_ISTA_DIR names the shards.

#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "host/kernels.hpp"
#include "synthetic.hpp"
#include "ttiom/host/cold_expert_ffn.hpp"
#include "ttiom/loader/ista.hpp"

using ttiom::host::ColdExpertFfn;
using ttiom::host::ColdPick;
using ttiom::host::ThreadPool;
using ttiom::host::ThreadPoolOptions;

namespace {

constexpr int hidden = 5120;
constexpr int layers[] = {0, 17, 23, 25};

struct Case {
    std::string name;
    int n_rows;
    std::vector<ColdPick> picks;
    int experts;
};

Case decode_case() {
    Case c{"decode", 1, {}, 6};
    for (int i = 0; i < 6; ++i) {
        c.picks.push_back({0, 17 + 61 * i, 0.25F});
    }
    return c;
}

// 64 experts (every 6th), each with exactly rows_per_expert rows; picks laid out
// expert-minor so each row's (at most) 6 picks are distinct experts.
Case batch_case(int rows_per_expert) {
    const int n_picks = 64 * rows_per_expert;
    Case c{"R=" + std::to_string(rows_per_expert), (n_picks + 5) / 6, {}, 64};
    for (int p = 0; p < n_picks; ++p) {
        c.picks.push_back({p / 6, 6 * (p % 64), 0.25F});
    }
    return c;
}

std::uint64_t layer_bytes(const ttiom::IstaGguf& g, int layer) {
    std::uint64_t b = 0;
    for (const auto m : {ttiom::Matrix::gate, ttiom::Matrix::up, ttiom::Matrix::down}) {
        b += g.experts(layer, m).slice_size;
    }
    return b;
}

// The 1-minute load and /proc/pressure/io's full avg60.
std::string machine_load() {
    std::ifstream loadavg("/proc/loadavg");
    std::string load = "?";
    loadavg >> load;
    std::ifstream pressure("/proc/pressure/io");
    std::string line;
    std::string io = "?";
    while (std::getline(pressure, line)) {
        if (line.rfind("full ", 0) == 0) {
            const auto at = line.find("avg60=");
            if (at != std::string::npos) {
                io = line.substr(at + 6, line.find(' ', at) - at - 6);
            }
        }
    }
    return "load " + load + ", io full avg60 " + io;
}

__attribute__((target("avx512f"))) std::uint64_t read_512(const std::byte* p, std::size_t bytes) {
    __m512i a0 = _mm512_setzero_si512();
    __m512i a1 = _mm512_setzero_si512();
    __m512i a2 = _mm512_setzero_si512();
    __m512i a3 = _mm512_setzero_si512();
    for (std::size_t i = 0; i + 256 <= bytes; i += 256) {
        a0 = _mm512_xor_si512(a0, _mm512_load_si512(p + i));
        a1 = _mm512_xor_si512(a1, _mm512_load_si512(p + i + 64));
        a2 = _mm512_xor_si512(a2, _mm512_load_si512(p + i + 128));
        a3 = _mm512_xor_si512(a3, _mm512_load_si512(p + i + 192));
    }
    const __m512i a = _mm512_xor_si512(_mm512_xor_si512(a0, a1), _mm512_xor_si512(a2, a3));
    return static_cast<std::uint64_t>(_mm512_reduce_add_epi64(a));
}

// The DRAM read ceiling of the pool's cores: a 2 GiB buffer (8x this CPU's 64 MiB L3),
// each worker's task reading one contiguous share, best of 5. (2 MiB chunks over the
// pool gave the same 44.5 GB/s on CPUs 2-15.)
double stream_gbps(ThreadPool& pool) {
    constexpr std::size_t bytes = std::size_t{2} << 30;
    const auto n = static_cast<std::size_t>(pool.size());
    const std::size_t share = bytes / n / 256 * 256;
    auto* buf = static_cast<std::byte*>(std::aligned_alloc(64, bytes));
    if (buf == nullptr) {
        std::fprintf(stderr, "hostexp_bench: no memory for the stream buffer\n");
        std::exit(1);
    }
    pool.run(n, [&](std::size_t task, int) { std::memset(buf + task * share, 1, share); });
    std::vector<std::uint64_t> sink(n);
    double best = 0;
    for (int pass = 0; pass < 5; ++pass) {
        const auto start = std::chrono::steady_clock::now();
        pool.run(n, [&](std::size_t task, int worker) {
            sink[static_cast<std::size_t>(worker)] += read_512(buf + task * share, share);
        });
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        best = std::max(best, static_cast<double>(share * n) / s / 1e9);
    }
    std::uint64_t total = 0;
    for (const auto v : sink) {
        total += v;
    }
    std::free(buf);
    return total == 42 ? best + 1e-12 : best;  // total is used, so the loads are kept
}

}  // namespace

namespace {

// The decode case as the engine runs it: start, idle_us of sleep on the caller (A_L), then the wait.
// Per run: wake = the first task's claim − the start call, cpu = the last task's end − the start call (the trace's
// cpu_ms), seen = the wait's return − the last task's end. Medians over the runs.
int wake_mode(
    const ttiom::IstaGguf& gguf,
    const std::vector<std::string>& core_sets,
    int idle_us,
    int spin_us,
    double seconds,
    std::vector<float>& x,
    std::vector<float>& y) {
    const Case c = decode_case();
    const auto ms = [](auto d) { return std::chrono::duration<double, std::milli>(d).count(); };
    const auto median = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v.empty() ? 0.0 : v[v.size() / 2];
    };
    std::printf("idle %d us, spin_us %d\n\n", idle_us, spin_us);
    std::printf("| core set | threads | runs | wake ms | cpu ms | seen ms |\n|---|---|---|---|---|---|\n");
    for (const auto& set : core_sets) {
        ThreadPoolOptions options{ttiom::host::parse_cpu_list(set)};
        if (spin_us >= 0) {
            options.spin_us = spin_us;
        }
        ThreadPool pool(options);
        ColdExpertFfn ffn(gguf, pool, c.n_rows);
        for (const int l : layers) {
            ffn.run(l, x, c.n_rows, c.picks, y);
        }
        std::vector<double> wake, cpu, seen;
        const auto start = std::chrono::steady_clock::now();
        while (ms(std::chrono::steady_clock::now() - start) < seconds * 1e3) {
            for (const int l : layers) {
                std::this_thread::sleep_for(std::chrono::microseconds(idle_us));
                ffn.start(l, x, c.n_rows, c.picks, y);
                const ttiom::host::JobTimes t = ffn.wait();
                const auto back = std::chrono::steady_clock::now();
                wake.push_back(ms(t.first_task - t.start));
                cpu.push_back(ms(t.done - t.start));
                seen.push_back(ms(back - t.done));
            }
        }
        std::printf(
            "| %s | %d | %zu | %.4f | %.4f | %.4f |\n",
            set.c_str(),
            pool.size(),
            cpu.size(),
            median(wake),
            median(cpu),
            median(seen));
        std::fflush(stdout);
    }
    std::printf("\nend: %s\n", machine_load().c_str());
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<std::string> core_sets;
    double seconds = 2.0;
    std::string kernels = "both";
    bool stream = false;
    int idle_us = 0;   // the wake mode: the decode case only, the caller idle N µs between runs (A_L's ≈ 5,000)
    int spin_us = -1;  // the pool's spin_us (default: ThreadPoolOptions')
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--cpus") == 0 && i + 1 < argc) {
            core_sets.emplace_back(argv[++i]);
        } else if (std::strcmp(argv[i], "--seconds") == 0 && i + 1 < argc) {
            seconds = std::atof(argv[++i]);
        } else if (std::strcmp(argv[i], "--kernels") == 0 && i + 1 < argc) {
            kernels = argv[++i];
        } else if (std::strcmp(argv[i], "--stream") == 0) {
            stream = true;
        } else if (std::strcmp(argv[i], "--idle-us") == 0 && i + 1 < argc) {
            idle_us = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--spin-us") == 0 && i + 1 < argc) {
            spin_us = std::atoi(argv[++i]);
        } else {
            kernels = "";
            break;
        }
    }
    if (kernels != "ggml" && kernels != "own" && kernels != "both") {
        std::fprintf(
            stderr,
            "usage: hostexp_bench [--cpus LIST]... [--seconds S] [--kernels ggml|own|both] [--stream]\n"
            "       hostexp_bench --idle-us N [--spin-us N] [--cpus LIST]... [--seconds S]\n");
        return 64;
    }
    std::vector<bool> forced_ggml;  // per kernel set
    if (kernels != "own") {
        forced_ggml.push_back(true);
    }
    if (kernels != "ggml") {
        forced_ggml.push_back(false);
    }
    if (core_sets.empty()) {
        core_sets = {"0-15", "2-15"};
    }
    const char* dir = std::getenv("TTIOM_ISTA_DIR");
    if (dir == nullptr || *dir == '\0') {
        std::fprintf(stderr, "hostexp_bench: set TTIOM_ISTA_DIR\n");
        return 64;
    }
    const ttiom::IstaGguf gguf(dir, ttiom::MapMode::map);

    std::vector<Case> cases{decode_case()};
    for (const int r : {1, 2, 3, 4, 5, 6, 7, 8, 16, 64, 256}) {
        cases.push_back(batch_case(r));
    }
    int max_rows = 1;
    for (const auto& c : cases) {
        max_rows = std::max(max_rows, c.n_rows);
    }
    ttiom::test::host::Rng rng(7);
    std::vector<float> x(static_cast<std::size_t>(max_rows) * hidden);
    for (auto& v : x) {
        v = static_cast<float>(0.4 * rng.normal());
    }
    std::vector<float> y(x.size());

    std::printf("start: %s\n\n", machine_load().c_str());
    if (idle_us > 0) {
        return wake_mode(gguf, core_sets, idle_us, spin_us, seconds, x, y);
    }
    std::printf("| core set | threads | kernels | case | rows | ms per run() | rows/s | GB/s |\n");
    std::printf("|---|---|---|---|---|---|---|---|\n");
    std::vector<std::string> ceilings;
    for (const auto& set : core_sets) {
        ThreadPool pool(ThreadPoolOptions{ttiom::host::parse_cpu_list(set)});
        ColdExpertFfn ffn(gguf, pool, max_rows);
        for (const auto& c : cases) {
            for (const bool ggml : forced_ggml) {
                ttiom::host::detail::force_ggml_vec_dots(ggml);  // between runs: no matmul_rows runs
                // warm-up: fault the slices in, one pass per layer
                for (const int l : layers) {
                    ffn.run(l, x, c.n_rows, c.picks, y);
                }
                int runs = 0;
                std::uint64_t bytes = 0;
                const auto start = std::chrono::steady_clock::now();
                double elapsed = 0;
                do {
                    for (const int l : layers) {
                        ffn.run(l, x, c.n_rows, c.picks, y);
                        bytes += layer_bytes(gguf, l) * static_cast<std::uint64_t>(c.experts);
                        ++runs;
                    }
                    elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                } while (elapsed < seconds);
                std::printf(
                    "| %s | %d | %s | %s | %d | %.3f | %.0f | %.1f |\n",
                    set.c_str(),
                    pool.size(),
                    ggml ? "ggml" : "own",
                    c.name.c_str(),
                    c.n_rows,
                    1e3 * elapsed / runs,
                    c.n_rows * runs / elapsed,
                    static_cast<double>(bytes) / elapsed / 1e9);
                std::fflush(stdout);
            }
        }
        ttiom::host::detail::force_ggml_vec_dots(false);
        if (stream) {
            char line[128];
            std::snprintf(
                line,
                sizeof line,
                "stream ceiling %s (%d threads): %.1f GB/s",
                set.c_str(),
                pool.size(),
                stream_gbps(pool));
            ceilings.emplace_back(line);
        }
    }
    std::printf("\n");
    for (const auto& line : ceilings) {
        std::printf("%s\n", line.c_str());
    }
    std::printf("end: %s\n", machine_load().c_str());
    return 0;
}
