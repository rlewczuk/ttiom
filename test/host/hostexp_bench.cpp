// SPDX-License-Identifier: Apache-2.0

// hostexp_bench: ColdExpertFfn::run() on the ISTA weights of layers 0, 17, 23 and 25,
// for decode (1 row, 6 experts), batches of R rows per expert over 64 experts, n sessions in
// decode (G=n: n rows, row i in group i, 6 picks each, shared experts or spread over 384) and a
// prefill chunk (2,048 rows, layer 0); with --form records|both, the IQ2_XS HostKernel on Host Pack
// records beside it.
// Prints a Markdown table: ms per run(), rows/s and GB/s of expert weights read
// (the 3 slices of each distinct picked expert), per core set and kernel set, and
// optionally the DRAM read ceiling of the same core set. Built, not registered in
// ctest; run it under `scripts/device-run --device --ram` (timing-sensitive). How to
// run and read it: docs/PERF.md § Host kernels.
//
//   hostexp_bench [--cpus LIST | --unpinned N]... [--seconds S] [--kernels ggml|own|both]
//                 [--path auto|vec_dot|tiled|both] [--stream] --form ista
//   hostexp_bench [--cpus LIST | --unpinned N]... [--seconds S] [--form records|both]
//   hostexp_bench --idle-us N [--spin-us N] [--cpus LIST | --unpinned N]... [--seconds S]
//   hostexp_bench --form mxfp4 [--cases decode,G,chunk,R] [--cpus LIST | --unpinned N]... [--seconds S] [--stream]
//
// Without --cpus or --unpinned: the core sets 0-15 (16 threads) and 2-15 (one worker per core from the third). --cpus:
// one pinned worker per CPU; --unpinned N: N workers that the OS places over the process's affinity at start. Each
// pool's placement column names the L3 groups (CCDs, from sysfs, printed first) its CPUs are on.
// --kernels: the vec_dot path's kernels (experts with < tiled_min_rows rows): ggml's AVX2
// vec_dots, ttiom's AVX-512 rows, or both in turn per case (default). --path: every expert's
// path: by its rows (auto, as the engine), forced to the vec_dots or the tiled kernel, or
// both in turn for the cases from R=7 on (default; auto below). --stream: each worker reads
// its share of a 2 GiB buffer with 512-bit loads, best of 5, printed as GB/s.
// --form (default both): ista, the table above; records, the HostKernel alone; both, ista and records in turn per
// case (A-B-B-A), for decode, the G cases and chunk, on the own rows by rows. The records are read by O_DIRECT from
// $TTIOM_MODEL_DIR/host-pack.gguf (only the cases' experts, at most 10 GB). TTIOM_ISTA_DIR names the shards.
// --form mxfp4: the MXFP4 HostKernel on $TTIOM_MODEL_DIR/coded-pack.gguf's records alone (mxfp4_mode).

#include <immintrin.h>
#include <sys/mman.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <sched.h>
#include <string>
#include <thread>
#include <vector>

#include "host/kernels.hpp"
#include "synthetic.hpp"
#include "ttiom/host/cold_expert_ffn.hpp"
#include "ttiom/host/host_form.hpp"
#include "ttiom/loader/ista.hpp"
#include "ttiom/loader/model_dir.hpp"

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
    int expert_rows;                            // rows per expert
    std::vector<int> layers = {0, 17, 23, 25};  // run in turn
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

// A prefill chunk: 2,048 rows, 6 distinct experts per row drawn uniform over 384 (seed 2048), layer 0, as
// MXFP4-KERNEL-BENCH's branch. expert_rows: its mean, 32.
Case chunk_case() {
    Case c{"chunk", 2048, {}, 0, 32, {0}};
    ttiom::test::host::Rng rng(2048);
    std::vector<bool> used(384, false);
    for (int r = 0; r < c.n_rows; ++r) {
        std::vector<int> experts;
        while (experts.size() < 6) {
            const int e = static_cast<int>(rng.below(384));
            if (std::find(experts.begin(), experts.end(), e) == experts.end()) {
                experts.push_back(e);
            }
        }
        for (const int e : experts) {
            c.picks.push_back({r, e, 0.25F});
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

// The 64-bit FNV-1a of the y bits, chained over calls.
std::uint64_t fnv1a(std::uint64_t h, const float* y, std::size_t n) {
    const auto* b = reinterpret_cast<const unsigned char*>(y);
    for (std::size_t i = 0; i < n * sizeof(float); ++i) {
        h = (h ^ b[i]) * 0x100000001b3ULL;
    }
    return h;
}

// The form's records of the cases' experts, read by O_DIRECT from the form's pack file (reader) into one anonymous
// region at their slot sizes, if they fit max_bytes.
class Records {
public:
    Records(
        const ttiom::io::DirectReader& reader,
        const ttiom::host::HostForm& form,
        const std::vector<Case>& cases,
        std::uint64_t max_bytes) :
        max_bytes_(max_bytes) {
        std::vector<std::pair<int, int>> list;  // (layer, expert), file order
        for (const Case& c : cases) {
            for (const int l : c.layers) {
                for (const ColdPick& p : c.picks) {
                    list.emplace_back(l, p.expert);
                }
            }
        }
        std::sort(list.begin(), list.end());
        list.erase(std::unique(list.begin(), list.end()), list.end());
        std::vector<std::uint64_t> at;
        for (const auto& [l, e] : list) {
            at.push_back(size_);
            size_ += form.slot_bytes(l, e);
        }
        count_ = list.size();
        if (size_ > max_bytes_) {
            return;
        }
        void* p = mmap(nullptr, size_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) {
            throw std::runtime_error("hostexp_bench: no memory for the records");
        }
        base_ = static_cast<std::byte*>(p);
        locked_ = mlock(base_, size_) == 0;
        const auto t0 = std::chrono::steady_clock::now();
        std::atomic<std::size_t> next{0};
        std::vector<std::thread> threads;
        for (int t = 0; t < 8; ++t) {
            threads.emplace_back([&] {
                for (std::size_t i; (i = next++) < list.size();) {
                    const auto [l, e] = list[i];
                    const ttiom::FileRange r = form.locate(l, e);
                    reader.read(r.offset, {base_ + at[i], r.size});
                }
            });
        }
        for (auto& t : threads) {
            t.join();
        }
        load_s_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        for (std::size_t i = 0; i < list.size(); ++i) {
            where_[list[i]] = base_ + at[i];
        }
    }
    ~Records() {
        if (base_ != nullptr) {
            munmap(base_, size_);
        }
    }
    Records(const Records&) = delete;
    Records& operator=(const Records&) = delete;

    std::uint64_t max_bytes() const { return max_bytes_; }
    bool loaded() const { return base_ != nullptr; }
    std::uint64_t bytes() const { return size_; }
    std::size_t count() const { return count_; }
    double load_s() const { return load_s_; }
    bool locked() const { return locked_; }
    const std::byte* get(int layer, int expert) const { return where_.at({layer, expert}); }

private:
    std::uint64_t max_bytes_;
    std::byte* base_ = nullptr;
    std::uint64_t size_ = 0;
    std::size_t count_ = 0;
    double load_s_ = 0;
    bool locked_ = false;
    std::map<std::pair<int, int>, const std::byte*> where_;
};

// --form records|both: the IQ2_XS HostKernel on Host Pack records against ColdExpertFfn on the ISTA mapping, both on
// the own rows by rows (the engine's path). both: per case ista, records, records, ista, half the case's seconds each
// (and ≥ 3 runs), then the medians of each form's runs, their ratio and the hash of each form's y over the case's
// layers.
int form_mode(
    const ttiom::IstaGguf& gguf,
    const std::vector<Pool>& pools,
    const std::vector<Case>& cases,
    const std::string& form_arg,
    double seconds,
    std::vector<float>& x,
    std::vector<float>& y) {
    const char* model = std::getenv("TTIOM_MODEL_DIR");
    if (model == nullptr || *model == '\0') {
        std::fprintf(stderr, "hostexp_bench: --form %s needs TTIOM_MODEL_DIR\n", form_arg.c_str());
        return 64;
    }
    const ttiom::ModelDir dir = ttiom::ModelDir::open(model, ttiom::MapMode::none);
    const auto form = ttiom::host::make_host_form(ttiom::host::FormKind::iq2_xs, dir);
    const Records rec(dir.host_pack().reader(0), *form, cases, 10'000'000'000ULL);
    std::printf("records: %zu, %.2f GB (budget %.0f GB)", rec.count(), rec.bytes() / 1e9, rec.max_bytes() / 1e9);
    if (!rec.loaded()) {
        std::printf(": over the budget, not read\n");
        return 2;
    }
    std::printf(
        ", read by O_DIRECT from host-pack.gguf in %.1f s (%.2f GB/s), %s\n\n",
        rec.load_s(),
        rec.bytes() / 1e9 / rec.load_s(),
        rec.locked() ? "mlocked" : "not mlocked");
    const bool ista = form_arg == "both";
    int max_rows = 1;
    for (const auto& c : cases) {
        max_rows = std::max(max_rows, c.n_rows);
    }
    const auto ms = [](auto d) { return std::chrono::duration<double, std::milli>(d).count(); };
    const auto median = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v.empty() ? 0.0 : v[v.size() / 2];
    };
    std::printf(
        "| core set | threads | placement | case | rows | experts | ms ista | ms records | records / ista | y hash "
        "ista | "
        "y hash records |\n|---|---|---|---|---|---|---|---|---|---|---|\n");
    for (const Pool& p : pools) {
        ThreadPool pool(p.options);
        ColdExpertFfn ffn(gguf, pool, max_rows);
        const auto kernel = form->make_kernel(pool, max_rows);
        for (const auto& c : cases) {
            std::map<int, std::vector<ColdPick>> picks;  // per layer, with the records
            for (const int l : c.layers) {
                auto& pl = picks[l];
                pl = c.picks;
                for (auto& q : pl) {
                    q.record = rec.get(l, q.expert);
                }
            }
            const auto run = [&](bool records, int l) {
                if (records) {
                    kernel->start(l, x, c.n_rows, picks[l], y, -1, {});
                    kernel->wait();
                } else {
                    ffn.run(l, x, c.n_rows, c.picks, y);
                }
            };
            std::vector<double> times[2];  // ista, records
            const auto quarter = [&](bool records) {
                int runs = 0;
                const auto start = std::chrono::steady_clock::now();
                do {
                    for (const int l : c.layers) {
                        const auto t0 = std::chrono::steady_clock::now();
                        run(records, l);
                        times[records ? 1 : 0].push_back(ms(std::chrono::steady_clock::now() - t0));
                        ++runs;
                    }
                } while (ms(std::chrono::steady_clock::now() - start) < seconds * 500 || runs < 3);
            };
            for (const int l : c.layers) {  // warm-up
                run(true, l);
                if (ista) {
                    run(false, l);
                }
            }
            if (ista) {
                quarter(false);
            }
            quarter(true);
            quarter(true);
            if (ista) {
                quarter(false);
            }
            std::uint64_t hash[2] = {0xcbf29ce484222325ULL, 0xcbf29ce484222325ULL};
            for (const bool records : {false, true}) {
                if (!records && !ista) {
                    continue;
                }
                for (const int l : c.layers) {
                    run(records, l);
                    hash[records ? 1 : 0] =
                        fnv1a(hash[records ? 1 : 0], y.data(), static_cast<std::size_t>(c.n_rows) * hidden);
                }
            }
            const double m_ista = median(times[0]);
            const double m_rec = median(times[1]);
            char ratio[32] = "-";
            char h_ista[24] = "-";
            char t_ista[32] = "-";
            if (ista) {
                std::snprintf(t_ista, sizeof t_ista, "%.3f", m_ista);
                std::snprintf(ratio, sizeof ratio, "%.4f", m_rec / m_ista);
                std::snprintf(h_ista, sizeof h_ista, "%016llx", static_cast<unsigned long long>(hash[0]));
            }
            std::printf(
                "| %s | %d | %s | %s | %d | %d | %s | %.3f | %s | %s | %016llx |\n",
                p.set.c_str(),
                pool.size(),
                p.placement.c_str(),
                c.name.c_str(),
                c.n_rows,
                c.experts,
                t_ista,
                m_rec,
                ratio,
                h_ista,
                static_cast<unsigned long long>(hash[1]));
            std::fflush(stdout);
        }
    }
    std::printf("\nend: %s\n", machine_load().c_str());
    return 0;
}

// --form mxfp4 (from MXFP4-KERNEL-BENCH's branch, research/mxfp4-kernel-bench 1e109c0): the MXFP4 HostKernel on
// Coded Pack records. decode: 1 row, experts 17 + 61i; G=8 / G=32 spread: 32 rows of 6 distinct experts uniform over
// 384 (seed 132), G=8 their first 8 rows; these rotate over layers 0, 17, 23, 25. chunk: 2,048 rows, 6 distinct
// uniform experts each (seed 2048), layer 0; R=r: 64 experts (every 6th) × r rows, layer 0. The records of decode and
// G (11.4 GB), then of chunk and R (layer 0's 384, 7.2 GB), are read in turn, at most 12 GB at once.
std::vector<ColdPick> spread(int rows, std::uint64_t seed) {
    ttiom::test::host::Rng rng(seed);
    std::vector<ColdPick> p;
    for (int r = 0; r < rows; ++r) {
        std::vector<int> ex;
        while (ex.size() < 6) {
            const int e = static_cast<int>(rng.below(384));
            if (std::find(ex.begin(), ex.end(), e) == ex.end()) {
                ex.push_back(e);
            }
        }
        for (const int e : ex) {
            p.push_back({r, e, 0.25F});
        }
    }
    return p;
}

int distinct(const std::vector<ColdPick>& p) {
    std::vector<bool> u(384);
    for (const auto& q : p) {
        u[static_cast<std::size_t>(q.expert)] = true;
    }
    return static_cast<int>(std::count(u.begin(), u.end(), true));
}

// The branch's FNV-1a offset basis (a digit short of the standard one): with it, the y hashes compare with
// MXFP4-KERNEL-BENCH's K-BF16 tables.
constexpr std::uint64_t branch_basis = 1469598103934665603ULL;

int mxfp4_mode(const std::vector<Pool>& pools, const std::string& cases_arg, double seconds, bool stream) {
    const char* model = std::getenv("TTIOM_MODEL_DIR");
    if (model == nullptr || *model == '\0') {
        std::fprintf(stderr, "hostexp_bench: --form mxfp4 needs TTIOM_MODEL_DIR\n");
        return 64;
    }
    const auto want = [&](const char* c) {
        return ("," + cases_arg + ",").find(std::string(",") + c + ",") != std::string::npos;
    };
    const std::vector<int> rot = {0, 17, 23, 25};
    std::vector<std::vector<Case>> groups(2);  // records read per group
    if (want("decode")) {
        Case c{"decode", 1, {}, 6, 1, rot};
        for (int i = 0; i < 6; ++i) {
            c.picks.push_back({0, 17 + 61 * i, 0.25F});
        }
        groups[0].push_back(c);
    }
    if (want("G")) {
        const auto g32 = spread(32, 132);
        const std::vector<ColdPick> g8(g32.begin(), g32.begin() + 48);
        groups[0].push_back({"G=8 spread", 8, g8, distinct(g8), 1, rot});
        groups[0].push_back({"G=32 spread", 32, g32, distinct(g32), 1, rot});
    }
    if (want("chunk")) {
        const auto p = spread(2048, 2048);
        groups[1].push_back({"chunk", 2048, p, distinct(p), 32, {0}});
    }
    if (want("R")) {
        for (const int r : {1, 2, 4, 8, 16, 32, 64, 128, 256}) {
            Case c{"R=" + std::to_string(r), (64 * r + 5) / 6, {}, 64, r, {0}};
            for (int q = 0; q < 64 * r; ++q) {
                c.picks.push_back({q / 6, 6 * (q % 64), 0.25F});
            }
            groups[1].push_back(c);
        }
    }
    if (groups[0].empty() && groups[1].empty()) {
        std::fprintf(stderr, "hostexp_bench: --form mxfp4 needs --cases of decode,G,chunk,R\n");
        return 64;
    }
    const ttiom::ModelDir dir = ttiom::ModelDir::open(model, ttiom::MapMode::none);
    const auto form = ttiom::host::make_host_form(ttiom::host::FormKind::mxfp4, dir);
    int max_rows = 1;
    for (const auto& g : groups) {
        for (const auto& c : g) {
            max_rows = std::max(max_rows, c.n_rows);
        }
    }
    ttiom::test::host::Rng rng(7);
    std::vector<float> x(static_cast<std::size_t>(max_rows) * hidden);
    for (auto& v : x) {
        v = static_cast<float>(0.4 * rng.normal());  // the kernel rounds it to bf16, as the branch's bench did
    }
    std::vector<float> y(x.size());
    std::printf(
        "| core set | workers | placement | case | rows | experts | ms per run | rows/s | GB/s | %% stream | y hash "
        "|\n|---|---|---|---|---|---|---|---|---|---|---|\n");
    std::map<std::string, double> ceiling;
    for (const auto& cases : groups) {
        if (cases.empty()) {
            continue;
        }
        const Records rec(dir.coded_pack().reader(0), *form, cases, 12'000'000'000ULL);
        if (!rec.loaded()) {
            std::printf("records: %.2f GB over the budget of 12 GB, not read\n", rec.bytes() / 1e9);
            return 2;
        }
        std::printf(
            "\nrecords: %zu, %.2f GB read by O_DIRECT from coded-pack.gguf in %.1f s (%.2f GB/s), %s\n\n",
            rec.count(),
            rec.bytes() / 1e9,
            rec.load_s(),
            rec.bytes() / 1e9 / rec.load_s(),
            rec.locked() ? "mlocked" : "not mlocked");
        for (const Pool& p : pools) {
            ThreadPool pool(p.options);
            if (stream && ceiling.count(p.set) == 0) {
                ceiling[p.set] = stream_gbps(pool);
            }
            const auto kernel = form->make_kernel(pool, max_rows);
            for (const auto& c : cases) {
                std::map<int, std::vector<ColdPick>> picks;  // per layer, with the records
                for (const int l : c.layers) {
                    auto& pl = picks[l];
                    pl = c.picks;
                    for (auto& q : pl) {
                        q.record = rec.get(l, q.expert);
                    }
                }
                const auto run = [&](int l) {
                    kernel->start(l, x, c.n_rows, picks[l], y, -1, {});
                    kernel->wait();
                };
                for (const int l : c.layers) {
                    run(l);
                }
                int runs = 0;
                const auto start = std::chrono::steady_clock::now();
                double elapsed = 0;
                do {
                    for (const int l : c.layers) {
                        run(l);
                        ++runs;
                    }
                    elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                } while (elapsed < seconds);
                run(c.layers[0]);
                const double gbs = static_cast<double>(c.experts) * static_cast<double>(form->locate(0, 0).size) *
                                   runs / elapsed / 1e9;
                char pct[16] = "-";
                if (stream) {
                    std::snprintf(pct, sizeof pct, "%ld %%", std::lround(100 * gbs / ceiling[p.set]));
                }
                std::printf(
                    "| %s | %d | %s | %s | %d | %d | %.3f | %.0f | %.1f | %s | %016llx |\n",
                    p.set.c_str(),
                    pool.size(),
                    p.placement.c_str(),
                    c.name.c_str(),
                    c.n_rows,
                    c.experts,
                    1e3 * elapsed / runs,
                    c.n_rows * runs / elapsed,
                    gbs,
                    pct,
                    static_cast<unsigned long long>(
                        fnv1a(branch_basis, y.data(), static_cast<std::size_t>(c.n_rows) * hidden)));
                std::fflush(stdout);
            }
        }
    }
    std::printf("\n");
    for (const auto& [set, gbs] : ceiling) {
        std::printf("stream ceiling %s: %.1f GB/s\n", set.c_str(), gbs);
    }
    std::printf("end: %s\n", machine_load().c_str());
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
    std::string form = "both";
    std::string mx_cases = "decode,G,chunk,R";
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
        } else if (std::strcmp(argv[i], "--form") == 0 && i + 1 < argc) {
            form = argv[++i];
        } else if (std::strcmp(argv[i], "--cases") == 0 && i + 1 < argc) {
            mx_cases = argv[++i];
        } else {
            kernels = "";
            break;
        }
    }
    if ((kernels != "ggml" && kernels != "own" && kernels != "both") ||
        (path != "auto" && path != "vec_dot" && path != "tiled" && path != "both") ||
        (form != "ista" && form != "records" && form != "both" && form != "mxfp4")) {
        std::fprintf(
            stderr,
            "usage: hostexp_bench [--cpus LIST | --unpinned N]... [--seconds S] [--kernels ggml|own|both]\n"
            "                     [--path auto|vec_dot|tiled|both] [--stream] --form ista\n"
            "       hostexp_bench [--cpus LIST | --unpinned N]... [--seconds S] [--form records|both]\n"
            "       hostexp_bench --idle-us N [--spin-us N] [--cpus LIST | --unpinned N]... [--seconds S]\n"
            "       hostexp_bench --form mxfp4 [--cases decode,G,chunk,R] [--cpus LIST | --unpinned N]... [--seconds "
            "S] [--stream]\n");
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
    if (form == "mxfp4") {
        std::printf("start: %s\n", machine_load().c_str());
        for (std::size_t g = 0; g < l3_lists.size(); ++g) {
            std::printf("L3 %zu: CPUs %s\n", g, l3_lists[g].c_str());
        }
        std::printf("\n");
        return mxfp4_mode(pools, mx_cases, seconds, stream);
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
    cases.push_back(chunk_case());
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
    if (form != "ista") {
        std::vector<Case> six;
        for (const auto& c : cases) {
            if (c.name == "decode" || c.name.rfind("G=", 0) == 0 || c.name == "chunk") {
                six.push_back(c);
            }
        }
        return form_mode(gguf, pools, six, form, seconds, x, y);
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
                for (const int l : c.layers) {
                    ffn.run(l, x, c.n_rows, c.picks, y);
                }
                int runs = 0;
                std::uint64_t bytes = 0;
                const auto start = std::chrono::steady_clock::now();
                double elapsed = 0;
                do {
                    for (const int l : c.layers) {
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
