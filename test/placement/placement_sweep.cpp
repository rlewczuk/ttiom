// SPDX-License-Identifier: Apache-2.0

// placement_sweep: replays a routing trace (placement.trace of a speed run) through
// make_policy() over a grid of Placement Policy keys, cache reserves, chunk sizes and Host
// Cache budgets, with an emulated Expert Cache and, with host.bytes, an emulated Host Cache
// and MOE route. Host only, no device. How to run and read it: docs/PERF.md § Placement sweep.
//
//   placement_sweep --trace T --slots N [--profile P] --summarize
//   placement_sweep --trace T --slots N [--profile P] [--model-dir D] [--set K=V ...] [--grid G.json]
//                   [--mode emulated|recorded] [--io LOADS_START,LATENCY,MS_PER_MIB] [--threads 8] [--out F.tsv]
//
// --slots: the run's ready.cache_slots; the Placement's per-layer counts and cache_bytes
// follow from it (docs/architecture.md § 5.1's slot bytes, Strata's rule). --profile:
// default $TTIOM_MODEL_DIR/usage-profile.shipped (speed runs read the shipped profile
// only). --set: the traced run's own overrides of the keys below, as ttiom-eval took them;
// they are the base row (first) and what the grid's rows override. --io: the emulated queue;
// without it, fitted to the trace's Results (fit_io). --grid: a JSON object of lists per key
// (Cartesian product): every parse_config key (placement.policy, placement.strata.*, ...),
// prefill.chunk_tokens, cache.reserve_mib and host.bytes, host.form, host.reserve_floor.
// --model-dir (default $TTIOM_MODEL_DIR): its host-pack.gguf gives the IQ2_XS record sizes.

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <nlohmann/json.hpp>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "sweep.hpp"
#include "ttiom/loader/gguf.hpp"
#include "ttiom/placement/config.hpp"
#include "ttiom/placement/usage_profile.hpp"

namespace fs = std::filesystem;
using nlohmann::json;
using namespace ttiom::placement;
namespace sw = ttiom::placement::sweep;

namespace {

constexpr std::uint64_t kScanBytesPerSlot = 1'097'728;       // § 4.3 item 4
constexpr std::uint64_t kActivations2048 = 1'346'768'896;    // `dense memory: activations` at R = 2,048
constexpr std::uint64_t kRingBytesPerRow = 40ull * 512 * 2;  // KV window rings: 40 layers x 512 bf16 per slot
constexpr double kDefaultChunk = 2048;                       // prefill.chunk_tokens's default
constexpr double kDefaultReserve = 600;                      // cache.reserve_mib's default
constexpr std::uint64_t kMxfp4Slot = 18'800'640;             // the MXFP4 Host Form's slot bytes
constexpr double kDefaultFloor = 18;                         // host.reserve_floor's default

[[noreturn]] void usage(const std::string& why) {
    std::cerr
        << "placement_sweep: " << why
        << "\nusage: placement_sweep --trace T --slots N [--profile P] (--summarize | [--set K=V ...] [--grid G.json]"
           " [--mode emulated|recorded] [--io START,LATENCY,MS_PER_MIB] [--threads N] [--out F.tsv])\n";
    std::exit(2);
}

struct Args {
    fs::path trace, profile, model_dir, grid, out;
    std::uint32_t slots = 0;
    sw::Settings base;  // --set
    bool summarize = false;
    sw::CacheModel model = sw::CacheModel::emulated;
    std::optional<sw::IoModel> io;
    unsigned threads = 8;
};

// A whole number from 0 to max, or usage().
unsigned count(const std::string& option, const std::string& v, unsigned max) {
    const bool digits =
        !v.empty() && v.size() <= 9 && std::all_of(v.begin(), v.end(), [](char c) { return c >= '0' && c <= '9'; });
    if (!digits || std::stoul(v) > max) {
        usage(option + " takes a whole number up to " + std::to_string(max) + ", not " + v);
    }
    return static_cast<unsigned>(std::stoul(v));
}

Args parse(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) {
                usage(k + " needs a value");
            }
            return argv[++i];
        };
        if (k == "--trace") {
            a.trace = value();
        } else if (k == "--profile") {
            a.profile = value();
        } else if (k == "--model-dir") {
            a.model_dir = value();
        } else if (k == "--grid") {
            a.grid = value();
        } else if (k == "--out") {
            a.out = value();
        } else if (k == "--slots") {
            a.slots = count(k, value(), 100'000);
        } else if (k == "--set") {
            const auto [key, v] = sw::parse_setting(value());
            a.base[key] = v;
        } else if (k == "--summarize") {
            a.summarize = true;
        } else if (k == "--mode") {
            const std::string m = value();
            if (m != "emulated" && m != "recorded") {
                usage("--mode is emulated or recorded");
            }
            a.model = m == "recorded" ? sw::CacheModel::recorded : sw::CacheModel::emulated;
        } else if (k == "--io") {
            sw::IoModel io;
            char c1 = 0, c2 = 0;
            std::istringstream s(value());
            if (!(s >> io.loads_start_ms >> c1 >> io.latency_ms >> c2 >> io.ms_per_mib) || c1 != ',' || c2 != ',') {
                usage("--io takes START,LATENCY,MS_PER_MIB");
            }
            a.io = io;
        } else if (k == "--threads") {
            a.threads = std::max(1u, count(k, value(), 1024));
        } else {
            usage("unknown argument " + k);
        }
    }
    if (a.trace.empty() || a.slots == 0) {
        usage("--trace and --slots are required");
    }
    const char* dir = std::getenv("TTIOM_MODEL_DIR");  // NOLINT(concurrency-mt-unsafe): before any thread
    if (a.model_dir.empty() && dir != nullptr) {
        a.model_dir = dir;
    }
    if (a.profile.empty()) {
        if (a.model_dir.empty()) {
            usage("--profile, --model-dir or TTIOM_MODEL_DIR is required");
        }
        a.profile = a.model_dir / "usage-profile.shipped";
    }
    return a;
}

// What the trace itself says: residency, Promotions and their Result delays.
struct TraceFacts {
    std::uint64_t picks = 0, hot = 0, decode_picks = 0, decode_hot = 0, tokens = 0, decode_tokens = 0;
    std::uint64_t loads = 0, promotions = 0, decode_promotions = 0, results = 0;
    std::map<std::uint32_t, std::uint32_t> decided_at;  // swap id -> tick
    std::map<std::uint32_t, std::uint32_t> result_at;   // swap id -> tick
    std::map<int, std::uint64_t> delays;                // Result tick - decision tick - 1
    double decode_seconds = 0;                          // first to last decode tick
    std::vector<std::uint64_t> layer_picks, layer_hot;  // per layer of the trace header
};

TraceFacts facts_of(const sw::Trace& t) {
    TraceFacts f;
    f.layer_picks.assign(t.header.layers, 0);
    f.layer_hot.assign(t.header.layers, 0);
    std::uint32_t r = 0;
    double first_decode = -1, last_decode = 0;
    for (const sw::Segment& seg : t.segments) {
        ++r;
        for (const sw::TraceStep& s : seg.steps) {
            const bool decode = s.phase != Phase::prefill;
            f.tokens += s.tokens;
            f.decode_tokens += decode ? s.tokens : 0;
            for (const StepRecord& rec : s.layers) {
                const auto hot = static_cast<std::uint64_t>(std::count(rec.on_device.begin(), rec.on_device.end(), 1));
                f.picks += rec.experts.size();
                f.hot += hot;
                if (decode) {
                    f.decode_picks += rec.experts.size();
                    f.decode_hot += hot;
                    f.layer_picks[rec.layer] += rec.experts.size();
                    f.layer_hot[rec.layer] += hot;
                }
            }
        }
        if (!seg.tick) {
            continue;
        }
        const TickRecord& tick = *seg.tick;
        if (tick.phase != Phase::prefill) {
            const double ms = static_cast<double>(tick.t_ns) / 1e6;
            first_decode = first_decode < 0 ? ms : first_decode;
            last_decode = ms;
        }
        for (const Result& res : tick.results) {
            ++f.results;
            if (const auto it = f.decided_at.find(res.id); it != f.decided_at.end()) {
                f.result_at[res.id] = r;
                ++f.delays[static_cast<int>(r - it->second) - 1];
            } else {
                ++f.loads;
            }
        }
        for (const Promotion& p : tick.decisions.promote) {
            f.decided_at[p.id] = r;
            ++f.promotions;
            f.decode_promotions += tick.phase != Phase::prefill ? 1 : 0;
        }
    }
    f.decode_seconds = first_decode < 0 ? 0 : (last_decode - first_decode) / 1e3;
    return f;
}

struct Row {
    sw::Settings keys;  // the grid's keys and values
    Config config;
    Budgets budgets;
};

struct Setup {
    sw::Trace trace;
    UsageProfile profile;
    std::vector<std::uint64_t> slot_bytes = sw::table_5_1();
    std::uint64_t cache_bytes = 0;  // the trace's Placement
    std::uint64_t raw_budget = 0;   // before MOE's sizing loop, at the trace's chunk and reserve
    double chunk = kDefaultChunk, reserve_mib = kDefaultReserve;  // the trace's (--set)
    sw::ColdFit cold{};
    TraceFacts facts{};
    fs::path model_dir{};
    std::vector<std::uint64_t> iq2_slot_bytes{};  // per (layer, expert), read once when a row needs them
};

std::uint32_t total(const std::vector<std::uint16_t>& s) { return std::accumulate(s.begin(), s.end(), 0u); }

// The budget before the sizing loop: the smallest whose settled Placement has the trace's slots.
std::uint64_t raw_budget_of(const Setup& s, std::uint32_t slots) {
    auto settled = [&](std::uint64_t b) {
        return total(
            sw::slot_counts(sw::settle(b, kScanBytesPerSlot, s.slot_bytes, s.profile), s.slot_bytes, s.profile));
    };
    std::uint64_t lo = s.cache_bytes, hi = s.cache_bytes + 100 * kScanBytesPerSlot;
    while (lo < hi) {
        const std::uint64_t mid = lo + (hi - lo) / 2;
        if (settled(mid) >= slots) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    return lo;
}

// prefill.chunk_tokens R and cache.reserve_mib change the budget by the activations' R-proportional
// bytes (all of them, an upper bound: docs/architecture.md § 4.4), the KV rings' rows and the reserve.
std::uint64_t budget_for(const Setup& s, double chunk, double reserve_mib) {
    if (chunk <= 0 || chunk != std::floor(chunk) || reserve_mib < 0) {
        throw std::invalid_argument(
            "prefill.chunk_tokens must be a positive integer and cache.reserve_mib not negative");
    }
    if (chunk == s.chunk && reserve_mib == s.reserve_mib) {
        return s.cache_bytes;
    }
    const double delta = static_cast<double>(kActivations2048) * (s.chunk - chunk) / 2048 +
                         static_cast<double>(kRingBytesPerRow) * (s.chunk - chunk) +
                         (s.reserve_mib - reserve_mib) * 1048576.0;
    const auto raw = static_cast<std::uint64_t>(std::max(0.0, static_cast<double>(s.raw_budget) + delta));
    return sw::settle(raw, kScanBytesPerSlot, s.slot_bytes, s.profile);
}

// The IQ2_XS Host Form's slot bytes per (layer, expert): the Host Pack's tensor infos, one per record in
// layer-major order (docs/formats.md § Host Pack, Records), rounded up to 4 KiB.
std::vector<std::uint64_t> host_pack_slot_bytes(const fs::path& model_dir, std::size_t records) {
    if (model_dir.empty()) {
        usage("host.form iq2_xs needs --model-dir or TTIOM_MODEL_DIR (its host-pack.gguf)");
    }
    const ttiom::gguf::Reader pack(model_dir / "host-pack.gguf");
    const auto tensors = pack.tensors();
    if (tensors.size() != records) {
        throw std::runtime_error(
            (model_dir / "host-pack.gguf").string() + " has " + std::to_string(tensors.size()) + " records, not " +
            std::to_string(records));
    }
    std::vector<std::uint64_t> out;
    out.reserve(records);
    for (const ttiom::gguf::TensorInfo& t : tensors) {
        out.push_back((t.size + 4095) / 4096 * 4096);
    }
    return out;
}

// A row's Host budget from host.bytes, host.form and host.reserve_floor; none without host.bytes.
HostBudget host_of(Setup& s, const sw::Settings& keys) {
    const auto it = keys.find("host.bytes");
    if (it == keys.end()) {
        return {};
    }
    const auto form = keys.find("host.form");
    const bool mxfp4 = form != keys.end() && form->second == "mxfp4";
    const auto floor = keys.find("host.reserve_floor");
    const std::size_t records = std::size_t{s.trace.header.layers} * s.trace.header.experts;
    if (!mxfp4 && s.iq2_slot_bytes.empty()) {
        s.iq2_slot_bytes = host_pack_slot_bytes(s.model_dir, records);
    }
    const std::vector<std::uint64_t> mx(mxfp4 ? records : 0, kMxfp4Slot);
    HostBudget h = host_classes(
        it->second.get<std::uint64_t>(),
        mxfp4 ? mx : s.iq2_slot_bytes,
        static_cast<std::uint32_t>(floor == keys.end() ? kDefaultFloor : floor->second.get<double>()),
        s.profile);
    h.copies_feed_promotions = mxfp4;  // HostForm::slots_hold_coded_form()
    return h;
}

// Row 0 is the base (the trace's own configuration, --set); the grid's rows override it.
std::vector<Row> rows_of(Setup& s, const sw::Settings& base, const fs::path& grid_path) {
    json grid;
    if (!grid_path.empty()) {
        std::ifstream f(grid_path);
        if (!f) {
            usage("cannot read " + grid_path.string());
        }
        grid = json::parse(f);
    }
    std::vector<Row> rows;
    for (const sw::Settings& keys : sw::grid_rows(base, grid)) {
        auto get = [&](const char* k, double fallback) {
            const auto it = keys.find(k);
            return it == keys.end() ? fallback : it->second.get<double>();
        };
        rows.push_back(Row{
            keys,
            sw::config_of(keys),
            sw::budgets_of(
                s.trace,
                budget_for(s, get("prefill.chunk_tokens", kDefaultChunk), get("cache.reserve_mib", kDefaultReserve)),
                s.slot_bytes)});
        rows.back().budgets.host = host_of(s, keys);
    }
    return rows;
}

double median(std::vector<double> v) {
    if (v.empty()) {
        return 0;
    }
    std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(v.size() / 2), v.end());
    return v[v.size() / 2];
}

// The queue from the trace's measured Results: its throughput is the median spacing of queue_ms
// between successive Results of one tick, per MiB of the earlier one; its latency the median
// read_ms + upload_ms of a swap; the loads enter so that the last one finishes at its recorded
// time before the first prompt's first step.
sw::IoModel fit_io(const Setup& s) {
    std::vector<double> spacing, latency;
    double loads_ms = 0, prompt_ms = -1;
    for (const sw::Segment& seg : s.trace.segments) {
        if (prompt_ms < 0 && !seg.steps.empty()) {
            prompt_ms = seg.steps.front().begin_ms;
        }
        if (!seg.tick) {
            continue;
        }
        std::vector<Result> r = seg.tick->results;
        std::sort(r.begin(), r.end(), [](const Result& x, const Result& y) { return x.id < y.id; });
        for (std::size_t i = 0; i < r.size(); ++i) {
            const bool swap = s.facts.decided_at.contains(r[i].id);
            if (swap) {
                latency.push_back(r[i].read_ms + r[i].upload_ms);
            } else {
                loads_ms = std::max(loads_ms, static_cast<double>(r[i].queue_ms + r[i].read_ms + r[i].upload_ms));
            }
            if (i > 0 && r[i - 1].bytes > 0 && r[i].id == r[i - 1].id + 1) {
                spacing.push_back(
                    (r[i].queue_ms - r[i - 1].queue_ms) / (static_cast<double>(r[i - 1].bytes) / 1048576.0));
            }
        }
    }
    return {std::max(0.0, prompt_ms - loads_ms), median(latency), median(spacing)};
}

void print_summary(const Setup& s) {
    const TraceFacts& f = s.facts;
    std::printf("trace: %s\n", s.trace.header.writer.c_str());
    std::printf(
        "tokens %llu (decode %llu), slots %u (layer 0 %u), cache_bytes %llu\n",
        static_cast<unsigned long long>(f.tokens),
        static_cast<unsigned long long>(f.decode_tokens),
        total(sw::slot_counts(s.cache_bytes, s.slot_bytes, s.profile)),
        sw::slot_counts(s.cache_bytes, s.slot_bytes, s.profile)[0],
        static_cast<unsigned long long>(s.cache_bytes));
    std::printf(
        "hot_share %.5f, decode %.5f\n",
        static_cast<double>(f.hot) / static_cast<double>(f.picks),
        f.decode_picks ? static_cast<double>(f.decode_hot) / static_cast<double>(f.decode_picks) : 0.0);
    std::printf(
        "initial loads %llu; swaps decided %llu (decode %llu), %.3f per decode token, %.1f per s of decode\n",
        static_cast<unsigned long long>(f.loads),
        static_cast<unsigned long long>(f.promotions),
        static_cast<unsigned long long>(f.decode_promotions),
        f.decode_tokens ? static_cast<double>(f.decode_promotions) / static_cast<double>(f.decode_tokens) : 0.0,
        f.decode_seconds > 0 ? static_cast<double>(f.decode_promotions) / f.decode_seconds : 0.0);
    std::printf("Result delays (ticks after the next):");
    for (const auto& [d, n] : f.delays) {
        std::printf(" %d:%llu", d, static_cast<unsigned long long>(n));
    }
    std::printf(
        "\ndecode cpu_ms per layer = %.4f + %.4f x Cold picks (%llu records)\n",
        s.cold.a,
        s.cold.b,
        static_cast<unsigned long long>(s.cold.n));
    std::printf("decode hit rate per layer:");
    for (std::size_t l = 0; l < f.layer_picks.size(); ++l) {
        std::printf(
            " %.3f",
            f.layer_picks[l] ? static_cast<double>(f.layer_hot[l]) / static_cast<double>(f.layer_picks[l]) : 0.0);
    }
    std::printf("\n");
}

double per(std::uint64_t n, std::uint64_t d) { return d > 0 ? static_cast<double>(n) / static_cast<double>(d) : 0.0; }

}  // namespace

static int run(int argc, char** argv) {
    const Args args = parse(argc, argv);
    Setup s{
        sw::load_trace(args.trace),
        UsageProfile::load({.shipped = args.profile, .learned = "unused.learned", .shipped_only = true})};
    s.model_dir = args.model_dir;
    s.cache_bytes = sw::cache_bytes_for_total(args.slots, s.slot_bytes, s.profile);
    s.raw_budget = raw_budget_of(s, args.slots);
    if (const auto it = args.base.find("prefill.chunk_tokens"); it != args.base.end()) {
        s.chunk = it->second.get<double>();
    }
    if (const auto it = args.base.find("cache.reserve_mib"); it != args.base.end()) {
        s.reserve_mib = it->second.get<double>();
    }
    s.cold = sw::fit_cold(s.trace);
    s.facts = facts_of(s.trace);
    if (args.summarize) {
        print_summary(s);
        return 0;
    }
    const sw::IoModel io = args.io ? *args.io : fit_io(s);
    std::fprintf(stderr, "io: --io %.1f,%.1f,%.4f\n", io.loads_start_ms, io.latency_ms, io.ms_per_mib);

    const std::vector<Row> rows = rows_of(s, args.base, args.grid);
    std::vector<sw::Metrics> out(rows.size());
    {
        std::vector<std::thread> pool;
        pool.reserve(args.threads);
        std::atomic<std::size_t> next{0};
        for (unsigned t = 0; t < args.threads; ++t) {
            pool.emplace_back([&] {
                for (std::size_t i = next++; i < rows.size(); i = next++) {
                    out[i] = sw::replay(
                        s.trace,
                        s.profile,
                        rows[i].budgets,
                        rows[i].config,
                        {.model = args.model, .io = io, .keep_promotions = i == 0});
                }
            });
        }
        for (std::thread& t : pool) {
            t.join();
        }
    }

    // Validation of the model at the trace's own configuration (row 0, --set) against the trace.
    const sw::Metrics& base = out[0];
    const TraceFacts& f = s.facts;
    std::uint64_t matched = 0, within = 0;
    for (const auto& decided : base.decided) {  // named, not bound: clang-analyzer's false NullDereference
        const auto& tick = decided.first;
        const auto& p = decided.second;
        if (const auto it = f.decided_at.find(p.id); it != f.decided_at.end() && it->second == tick) {
            const auto want = f.result_at.find(p.id);
            const auto got =
                std::find_if(base.results.begin(), base.results.end(), [&](auto& r) { return r.second == p.id; });
            if (want != f.result_at.end() && got != base.results.end()) {
                ++matched;
                within += std::abs(static_cast<int>(got->first) - static_cast<int>(want->second)) <= 1 ? 1 : 0;
            }
        }
    }
    std::fprintf(
        stderr,
        "base vs trace: hot_share %.5f / %.5f, decode %.5f / %.5f, swaps %llu / %llu, "
        "Result ticks within 1 of the trace's %llu of %llu same Promotions, on_device mismatches %.4f\n",
        base.hot_share(),
        per(f.hot, f.picks),
        base.decode_hot_share(),
        per(f.decode_hot, f.decode_picks),
        static_cast<unsigned long long>(base.promotions),
        static_cast<unsigned long long>(f.promotions),
        static_cast<unsigned long long>(within),
        static_cast<unsigned long long>(matched),
        per(base.mismatches, base.compared));
    if (base.host) {
        const HostBudget& h = rows[0].budgets.host;
        std::fprintf(
            stderr, "host: %llu B in %zu classes:", static_cast<unsigned long long>(h.bytes), h.classes.size());
        for (const HostClass& c : h.classes) {
            std::fprintf(
                stderr,
                " %llu x %u (floor %u)",
                static_cast<unsigned long long>(c.slot_bytes),
                c.slots,
                c.reserve_floor);
        }
        std::fprintf(
            stderr,
            "\nbase vs trace: tier mismatches %llu of %llu picks compared, transients mismatches %llu of %llu ticks\n",
            static_cast<unsigned long long>(base.tier_mismatches),
            static_cast<unsigned long long>(base.tier_compared),
            static_cast<unsigned long long>(base.transients_mismatches),
            static_cast<unsigned long long>(base.transients_compared));
    }

    std::ostringstream tsv;
    std::set<std::string> keys;
    for (const Row& r : rows) {
        for (const auto& [k, v] : r.keys) {
            keys.insert(k);
        }
    }
    for (const std::string& k : keys) {
        tsv << k << '\t';
    }
    tsv << "slots\tslots_l0\thot_share\tdecode_hot_share\tpromotions_per_token\tdecode_promotions_per_token"
           "\tevictions_per_token\tdecode_evictions_per_token\tdecode_promotions_per_s\tdecode_cold_picks_per_step"
           "\tpred_decode_cpu_ms\tpred_delta_ms\tdiverged_tick";
    const std::size_t layers = s.trace.header.layers;
    for (std::size_t l = 0; l < layers; ++l) {
        tsv << "\thit_l" << l;
    }
    tsv << "\tdevice_share\thost_share\toffline_share\tdecode_device_share\tdecode_host_share\tdecode_offline_share"
           "\tdecode_offline_distinct_per_layer_step\tadmissions_per_token\thost_evictions_per_token\tgate_mass_share"
           "\ttier_mismatches\ttransients_mismatches\n";
    auto cold_per_step = [](const sw::Metrics& m) { return per(m.decode_picks - m.decode_hot, m.decode_steps); };
    auto pred = [&](const sw::Metrics& m) {
        return static_cast<double>(layers) * s.cold.a + s.cold.b * cold_per_step(m);
    };
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const sw::Metrics& m = out[i];
        for (const std::string& k : keys) {
            const auto it = rows[i].keys.find(k);
            const bool none = it == rows[i].keys.end();
            tsv << (none                     ? std::string("-")
                    : it->second.is_string() ? it->second.get<std::string>()
                                             : it->second.dump())
                << '\t';
        }
        tsv << total(m.slots) << '\t' << m.slots[0] << '\t' << m.hot_share() << '\t' << m.decode_hot_share() << '\t'
            << per(m.promotions, m.tokens) << '\t' << per(m.decode_promotions, m.decode_tokens) << '\t'
            << per(m.evictions, m.tokens) << '\t' << per(m.decode_evictions, m.decode_tokens) << '\t'
            << (f.decode_seconds > 0 ? static_cast<double>(m.decode_promotions) / f.decode_seconds : 0.0) << '\t'
            << cold_per_step(m) << '\t' << pred(m) << '\t' << pred(m) - pred(base) << '\t' << m.diverged_tick;
        for (std::size_t l = 0; l < layers; ++l) {
            tsv << '\t' << per(m.layer_decode_hot[l], m.layer_decode_picks[l]);
        }
        if (!m.host) {
            for (int c = 0; c < 12; ++c) {
                tsv << "\t-";
            }
            tsv << '\n';
            continue;
        }
        const auto sum = [](const std::array<std::uint64_t, 4>& a) { return a[0] + a[1] + a[2] + a[3]; };
        for (const auto* a : {&m.tier_picks, &m.decode_tier_picks}) {
            for (std::size_t t = 0; t < 3; ++t) {
                tsv << '\t' << per((*a)[t], sum(*a));
            }
        }
        tsv << '\t' << per(m.decode_offline_distinct, m.decode_layer_steps) << '\t' << per(m.admissions, m.tokens)
            << '\t' << per(m.host_evictions, m.tokens) << '\t' << m.gate_mass_share() << '\t' << m.tier_mismatches
            << '\t' << m.transients_mismatches << '\n';
    }
    if (args.out.empty()) {
        std::cout << tsv.str();
    } else {
        std::ofstream f(args.out);
        f << tsv.str();
        f.close();
        if (!f) {
            std::cerr << "placement_sweep: cannot write " << args.out << '\n';
            return 1;
        }
        std::fprintf(stderr, "wrote %zu rows to %s\n", rows.size(), args.out.c_str());
    }
    return 0;
}

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        usage(e.what());
    }
}
