// SPDX-License-Identifier: Apache-2.0

// hostexp_bench: ColdExpertFfn::run() on the ISTA weights of layers 0, 17, 23 and 25,
// for decode (1 row, 6 experts), batches of R rows per expert over 64 experts, and n sessions in
// decode (G=n: n rows, row i in group i, 6 picks each, shared experts or spread over 384).
// Prints a Markdown table: ms per run(), rows/s and GB/s of expert weights read
// (the 3 slices of each distinct picked expert), per core set and kernel set, and
// optionally the DRAM read ceiling of the same core set. Built, not registered in
// ctest; run it under `scripts/device-run --device --ram` (timing-sensitive). How to
// run and read it: docs/PERF.md § Host kernels.
//
//   hostexp_bench [--cpus LIST | --unpinned N]... [--seconds S] [--kernels ggml|own|both]
//                 [--path auto|vec_dot|tiled|both] [--stream]
//   hostexp_bench --idle-us N [--spin-us N] [--cpus LIST | --unpinned N]... [--seconds S]
//
// Without --cpus or --unpinned: the core sets 0-15 (16 threads) and 2-15 (one worker per core from the third). --cpus:
// one pinned worker per CPU; --unpinned N: N workers that the OS places over the process's affinity at start. Each
// pool's placement column names the L3 groups (CCDs, from sysfs, printed first) its CPUs are on.
// --kernels: the vec_dot path's kernels (experts with < tiled_min_rows rows): ggml's AVX2
// vec_dots, ttiom's AVX-512 rows, or both in turn per case (default). --path: every expert's
// path: by its rows (auto, as the engine), forced to the vec_dots or the tiled kernel, or
// both in turn for the cases from R=7 on (default; auto below). --stream: each worker reads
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
#include <map>
#include <sched.h>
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
using ttiom::host::detail::Path;

namespace {

constexpr int hidden = 5120;
constexpr int layers[] = {0, 17, 23, 25};

struct Case {
    std::string name;
    int n_rows;
    std::vector<ColdPick> picks;
    int experts;
    int expert_rows;  // rows per expert
};

Case decode_case() {
    Case c{"decode", 1, {}, 6, 1};
    for (int i = 0; i < 6; ++i) {
        c.picks.push_back({0, 17 + 61 * i, 0.25F});
    }
    return c;
}

// 64 experts (every 6th), each with exactly rows_per_expert rows; picks laid out
// expert-minor so each row's (at most) 6 picks are distinct experts.
Case batch_case(int rows_per_expert) {
    const int n_picks = 64 * rows_per_expert;
    Case c{"R=" + std::to_string(rows_per_expert), (n_picks + 5) / 6, {}, 64, rows_per_expert};
    for (int p = 0; p < n_picks; ++p) {
        c.picks.push_back({p / 6, 6 * (p % 64), 0.25F});
    }
    return c;
}

// n sessions in decode: n rows, row i in group i with 6 picks. shared: every row picks the decode case's 6 experts;
// spread: 6 distinct experts per row, drawn uniform over the layer's 384 (seeded). One path (no expert reaches the
// tiled threshold), so expert_rows = 1: the vec_dot path only.
Case group_case(int n, bool shared, std::uint64_t seed) {
    Case c{"G=" + std::to_string(n) + (shared ? " shared" : " spread"), n, {}, 0, 1};
    const Case decode = decode_case();
    ttiom::test::host::Rng rng(seed);
    std::vector<bool> used(384, false);
    for (int r = 0; r < n; ++r) {
        std::vector<int> experts;
        if (shared) {
            for (const ColdPick& p : decode.picks) {
                experts.push_back(p.expert);
            }
        } else {
            while (experts.size() < 6) {
                const int e = static_cast<int>(rng.below(384));
                if (std::find(experts.begin(), experts.end(), e) == experts.end()) {
                    experts.push_back(e);
                }
            }
        }
        for (const int e : experts) {
            c.picks.push_back({r, e, 0.25F, r});
            used[static_cast<std::size_t>(e)] = true;
        }
    }
    c.experts = static_cast<int>(std::count(used.begin(), used.end(), true));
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

std::string format_cpus(const std::vector<int>& cpus) {
    std::string out;
    for (std::size_t i = 0; i < cpus.size();) {
        std::size_t j = i;
        while (j + 1 < cpus.size() && cpus[j + 1] == cpus[j] + 1) {
            ++j;
        }
        out += (out.empty() ? "" : ",") + std::to_string(cpus[i]) + (j > i ? "-" + std::to_string(cpus[j]) : "");
        i = j + 1;
    }
    return out;
}

// Each CPU's L3 group (a CCD on Zen 5), numbered by the groups' first CPU; empty without sysfs.
std::map<int, int> l3_groups(std::vector<std::string>& lists) {
    std::map<std::string, int> first_cpu;  // shared_cpu_list → its first CPU
    std::map<int, std::string> list_of;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/cache/index3/shared_cpu_list");
        std::string list;
        if (!(f >> list)) {
            continue;
        }
        first_cpu.emplace(list, cpu);
        list_of[cpu] = list;
    }
    std::map<int, std::string> by_first;
    for (const auto& [list, cpu] : first_cpu) {
        by_first[cpu] = list;
    }
    std::map<std::string, int> index;
    for (const auto& [cpu, list] : by_first) {
        index[list] = static_cast<int>(lists.size());
        lists.push_back(list);
    }
    std::map<int, int> group;
    for (const auto& [cpu, list] : list_of) {
        group[cpu] = index[list];
    }
    return group;
}

struct Pool {
    std::string set;  // the table's core set column
    ThreadPoolOptions options;
    std::string placement;  // e.g. "L3 1", "L3 0+1 (2+2)", "unpinned over 0-31"
};

std::string placement_of(const std::vector<int>& cpus, const std::map<int, int>& group) {
    std::map<int, int> count;  // L3 group → CPUs of the set on it
    for (const int cpu : cpus) {
        const auto g = group.find(cpu);
        ++count[g == group.end() ? -1 : g->second];
    }
    std::string ids, counts;
    for (const auto& [g, n] : count) {
        ids += (ids.empty() ? "" : "+") + (g < 0 ? std::string("?") : std::to_string(g));
        counts += (counts.empty() ? "" : "+") + std::to_string(n);
    }
    return "L3 " + ids + (count.size() > 1 ? " (" + counts + ")" : "");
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
    const std::vector<Pool>& pools,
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
    std::printf(
        "| core set | threads | placement | runs | wake ms | cpu ms | seen ms |\n|---|---|---|---|---|---|---|\n");
    for (const Pool& p : pools) {
        ThreadPoolOptions options = p.options;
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
            "| %s | %d | %s | %zu | %.4f | %.4f | %.4f |\n",
            p.set.c_str(),
            pool.size(),
            p.placement.c_str(),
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
    std::vector<std::pair<bool, std::string>> pool_args;  // (unpinned, LIST or N) in command-line order
    double seconds = 2.0;
    std::string kernels = "both";
    std::string path = "both";
    bool stream = false;
    int idle_us = 0;   // the wake mode: the decode case only, the caller idle N µs between runs (A_L's ≈ 5,000)
    int spin_us = -1;  // the pool's spin_us (default: ThreadPoolOptions')
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--cpus") == 0 && i + 1 < argc) {
            pool_args.emplace_back(false, argv[++i]);
        } else if (std::strcmp(argv[i], "--unpinned") == 0 && i + 1 < argc) {
            pool_args.emplace_back(true, argv[++i]);
        } else if (std::strcmp(argv[i], "--seconds") == 0 && i + 1 < argc) {
            seconds = std::atof(argv[++i]);
        } else if (std::strcmp(argv[i], "--kernels") == 0 && i + 1 < argc) {
            kernels = argv[++i];
        } else if (std::strcmp(argv[i], "--path") == 0 && i + 1 < argc) {
            path = argv[++i];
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
    if ((kernels != "ggml" && kernels != "own" && kernels != "both") ||
        (path != "auto" && path != "vec_dot" && path != "tiled" && path != "both")) {
        std::fprintf(
            stderr,
            "usage: hostexp_bench [--cpus LIST | --unpinned N]... [--seconds S] [--kernels ggml|own|both]\n"
            "                     [--path auto|vec_dot|tiled|both] [--stream]\n"
            "       hostexp_bench --idle-us N [--spin-us N] [--cpus LIST | --unpinned N]... [--seconds S]\n");
        return 64;
    }
    std::vector<bool> forced_ggml;  // per kernel set
    if (kernels != "own") {
        forced_ggml.push_back(true);
    }
    if (kernels != "ggml") {
        forced_ggml.push_back(false);
    }
    // A case's runs: (tiled, forced ggml) per path and, on the vec_dot path, kernel set.
    const auto variants = [&](const Case& c) {
        std::vector<bool> tiled;
        if (path == "vec_dot" || path == "tiled") {
            tiled.push_back(path == "tiled");
        } else if (path == "both" && c.expert_rows >= 7) {
            tiled = {false, true};
        } else {
            tiled.push_back(ttiom::host::detail::tiled_for(c.expert_rows));
        }
        std::vector<std::pair<bool, bool>> out;
        for (const bool t : tiled) {
            if (t) {
                out.emplace_back(true, false);
            } else {
                for (const bool ggml : forced_ggml) {
                    out.emplace_back(false, ggml);
                }
            }
        }
        return out;
    };
    if (pool_args.empty()) {
        pool_args = {{false, "0-15"}, {false, "2-15"}};
    }
    std::vector<int> affinity;  // read before any pool exists
    {
        cpu_set_t set;
        CPU_ZERO(&set);
        sched_getaffinity(0, sizeof set, &set);
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
            if (CPU_ISSET(cpu, &set)) {
                affinity.push_back(cpu);
            }
        }
    }
    std::vector<std::string> l3_lists;
    const std::map<int, int> group = l3_groups(l3_lists);
    std::vector<Pool> pools;
    for (const auto& [unpinned, arg] : pool_args) {
        if (unpinned) {
            const int n = std::atoi(arg.c_str());
            if (n <= 0) {
                std::fprintf(stderr, "hostexp_bench: --unpinned needs a positive count\n");
                return 64;
            }
            pools.push_back(
                {"unpinned " + arg,
                 ThreadPoolOptions{.cpus = affinity, .unpinned = n},
                 "unpinned over " + format_cpus(affinity)});
        } else {
            const auto cpus = ttiom::host::parse_cpu_list(arg);
            pools.push_back({arg, ThreadPoolOptions{cpus}, placement_of(cpus, group)});
        }
    }
    const char* dir = std::getenv("TTIOM_ISTA_DIR");
    if (dir == nullptr || *dir == '\0') {
        std::fprintf(stderr, "hostexp_bench: set TTIOM_ISTA_DIR\n");
        return 64;
    }
    const ttiom::IstaGguf gguf(dir, ttiom::MapMode::map);

    std::vector<Case> cases{decode_case()};
    for (const int r : {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 24, 32, 48, 64, 128, 256}) {
        cases.push_back(batch_case(r));
    }
    for (const int n : {8, 32}) {
        cases.push_back(group_case(n, true, 0));
        cases.push_back(group_case(n, false, 100 + static_cast<std::uint64_t>(n)));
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

    std::printf("start: %s\n", machine_load().c_str());
    for (std::size_t g = 0; g < l3_lists.size(); ++g) {
        std::printf("L3 %zu: CPUs %s\n", g, l3_lists[g].c_str());
    }
    std::printf("\n");
    if (idle_us > 0) {
        return wake_mode(gguf, pools, idle_us, spin_us, seconds, x, y);
    }
    std::printf("| core set | threads | placement | path | kernels | case | rows | ms per run() | rows/s | GB/s |\n");
    std::printf("|---|---|---|---|---|---|---|---|---|---|\n");
    std::vector<std::string> ceilings;
    for (const Pool& p : pools) {
        const std::string& set = p.set;
        ThreadPool pool(p.options);
        ColdExpertFfn ffn(gguf, pool, max_rows);
        for (const auto& c : cases) {
            for (const auto& [p_tiled, ggml] : variants(c)) {
                // between runs: no matmul_rows runs
                ttiom::host::detail::force_path(p_tiled ? Path::tiled : Path::vec_dot);
                ttiom::host::detail::force_ggml_vec_dots(ggml);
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
                    "| %s | %d | %s | %s | %s | %s | %d | %.3f | %.0f | %.1f |\n",
                    set.c_str(),
                    pool.size(),
                    p.placement.c_str(),
                    p_tiled ? "tiled" : "vec_dot",
                    p_tiled ? "-"
                    : ggml  ? "ggml"
                            : "own",
                    c.name.c_str(),
                    c.n_rows,
                    1e3 * elapsed / runs,
                    c.n_rows * runs / elapsed,
                    static_cast<double>(bytes) / elapsed / 1e9);
                std::fflush(stdout);
            }
        }
        ttiom::host::detail::force_ggml_vec_dots(false);
        ttiom::host::detail::force_path(Path::by_rows);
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
