// SPDX-License-Identifier: Apache-2.0

// moe_overlap and moe_initial_load (002-ENGINE/MOE/TIMING, the Epic's acceptance items 6 and 7), both on a 40-layer
// MoeStack with the "auto" budget and no Engram hook.
// - overlap: the same Reproducible Mode decode after s2 with overlap = false, then with overlap; over the decode layer
//   steps whose picks are both Hot and Cold (from the routing trace), the median layer_ms with overlap must save at
//   least 0.7 × the median of min(device_ms, cpu_ms) of the run without.
// - initial_load: requests (s2's prompt + 256 greedy decodes) while load_initial_experts(wait = false) is filling the
//   Expert Cache: ≥ 32 decode steps start before its done, every step completes, the load fails nothing, and the
//   residency map changes only inside begin.

#include <doctest/doctest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <unistd.h>

#include "device_fixture.hpp"
#include "golden.hpp"
#include "moe_stack.hpp"

namespace moe = ttiom::test::moe;
namespace placement = ttiom::placement;
using ttiom::test::dense::device;
using ttiom::test::dense::Golden;

namespace {

using Clock = std::chrono::steady_clock;
constexpr int kLayers = 40;
constexpr int kContext = 1'024;
constexpr int kChunk = 256;  // s2's 200-token prompt is one chunk
// Decode steps per overlap run: ≥ 500 qualifying layer steps each (~10 % Hot picks: most decode layer steps mix).
constexpr int kOverlapDecodes = 128;
constexpr int kLoadDecodes = 256;    // per initial_load request
constexpr double kHangMs = 30'000;   // a hang guard, not a speed bound
constexpr int kMinLoadDecodes = 32;  // decode steps that must start during the initial load
constexpr std::size_t kMinQualifying = 500;
// initial_load's pool: at the kit's 8, s2's all-Cold prefill takes ~11 s of the ~16 s load (TIMING plan, Round 0).
constexpr int kLoadPool = 24;

double ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

// The 1-minute load and /proc/pressure/io's full avg60 (AGENTS.md: quiet below 16 and 5).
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

const Golden& s2() {
    static const Golden g = Golden::open("s2");
    return g;
}

std::vector<std::int32_t> s2_prompt() {
    const std::vector<std::int32_t>& t = s2().tokens();
    return {t.begin(), t.begin() + s2().n_tokens()};
}

std::unique_ptr<moe::MoeStepKit> kit_or_skip(const moe::MoeStepOptions& o) {
    try {
        return moe::make_moe_step(moe::model_dir(), o);
    } catch (const std::invalid_argument& e) {
        std::cerr << "skipped: " << e.what() << "\n";
        std::exit(77);
    }
}

// initial_load's Promotion pipeline: valid but slower than the defaults (69,632-byte parts, 64 KiB writes), same
// budget and code path, so the load spans enough decode steps (TIMING plan, Round 0; PROMOTION-READS).
ttiom::ExpertCacheConfig load_cache() {
    ttiom::ExpertCacheConfig c;
    c.part_bytes = 69'632;
    c.write_bytes = std::size_t{64} << 10;
    return c;
}

double median(std::vector<double> v) {
    if (v.empty()) {
        return 0;
    }
    std::sort(v.begin(), v.end());
    const std::size_t n = v.size();
    return n % 2 == 1 ? v[n / 2] : (v[(n / 2) - 1] + v[n / 2]) / 2;
}

// ---- overlap

struct LayerSample {
    double cpu_ms, device_ms, layer_ms;
};

struct OverlapRun {
    std::vector<std::int32_t> tokens;
    std::map<std::pair<std::uint64_t, int>, LayerSample> qualifying;  // (pos, layer) → timings
    std::size_t decode_records = 0;
    double open_s = 0, decode_s = 0;
};

bool mixes(const std::vector<std::uint8_t>& on_device) {
    const bool hot = std::find(on_device.begin(), on_device.end(), 1) != on_device.end();
    const bool cold = std::find(on_device.begin(), on_device.end(), 0) != on_device.end();
    return hot && cold;
}

OverlapRun run_overlap(bool overlap, const std::filesystem::path& trace_path) {
    const char* name = overlap ? "overlap" : "overlap = false";
    std::cout << "moe_overlap: " << name << " start: " << machine_state() << "\n";
    OverlapRun run;
    {
        placement::Config cfg;
        cfg.trace = trace_path;
        std::unique_ptr<placement::TraceRecorder> rec = placement::open_trace(cfg, {40, 384, 6});
        REQUIRE(rec != nullptr);
        {
            const auto t0 = Clock::now();
            moe::MoeStack stack(
                device(),
                moe::model_dir(),
                kit_or_skip({.moe = {.reproducible = true, .overlap = overlap}, .trace = rec.get()}),
                {.config = {.context_length = kContext, .chunk_tokens = kChunk}});
            run.open_s = std::chrono::duration<double>(Clock::now() - t0).count();
            std::int32_t t = stack.prefill(s2_prompt());
            run.tokens.push_back(t);
            const auto t1 = Clock::now();
            for (int i = 0; i < kOverlapDecodes; ++i) {
                t = stack.decode(t);
                run.tokens.push_back(t);
            }
            run.decode_s = std::chrono::duration<double>(Clock::now() - t1).count();
        }
        rec->flush();
    }
    placement::TraceReader reader(trace_path);
    while (const std::optional<placement::TraceRecord> r = reader.next()) {
        const auto* s = std::get_if<placement::StepRecord>(&*r);
        if (s == nullptr || s->phase != placement::Phase::decode) {
            continue;
        }
        ++run.decode_records;
        if ((s->flags & 3U) == 3U && mixes(s->on_device)) {
            run.qualifying[{s->pos, s->layer}] = {s->timing.cpu_ms, s->timing.device_ms, s->timing.layer_ms};
        }
    }
    CHECK_FALSE(reader.truncated());
    std::cout << "moe_overlap: " << name << ": open + initial load " << std::fixed << std::setprecision(1) << run.open_s
              << " s, " << kOverlapDecodes << " decodes " << run.decode_s << " s, " << run.decode_records
              << " decode layer steps, " << run.qualifying.size() << " qualifying" << std::defaultfloat << "\n";
    std::cout << "moe_overlap: " << name << " end: " << machine_state() << "\n";
    return run;
}

struct Medians {
    double cpu, device, layer, min_device_cpu;
};

Medians medians(const OverlapRun& run, std::optional<int> layer = std::nullopt) {
    std::vector<double> cpu, dev, lay, mn;
    for (const auto& [key, s] : run.qualifying) {
        if (layer && key.second != *layer) {
            continue;
        }
        cpu.push_back(s.cpu_ms);
        dev.push_back(s.device_ms);
        lay.push_back(s.layer_ms);
        mn.push_back(std::min(s.cpu_ms, s.device_ms));
    }
    return {median(cpu), median(dev), median(lay), median(mn)};
}

// ---- initial_load

using Snapshot = std::vector<std::vector<int>>;

// Forwards every call to the MoeStep and checks that the residency map changes only across a begin: every snapshot
// from after a begin up to the next begin's "before" equals the one taken after that begin.
class ObservingHook final : public ttiom::dense::MoeHook {
public:
    ObservingHook(ttiom::MoeStep& moe, const std::atomic<bool>& done) : moe_(moe), done_(done) {}

    int steps = 0;               // begins seen
    int changing_begins = 0;     // begins whose before ≠ after
    int changing_in_load = 0;    // of them, started before done
    int mismatches = 0;          // snapshots outside begin unequal to the one after the last begin
    std::string first_mismatch;  // "step n, <phase>"

    void prepare(const ttiom::dense::Context& c) override { moe_.prepare(c); }
    void begin(const ttiom::dense::Step& s) override {
        const bool in_load = !done_.load();
        if (current_) {
            check("before begin");
        }
        Snapshot before = snapshot();
        moe_.begin(s);
        current_ = snapshot();
        ++steps;
        if (before != *current_) {
            ++changing_begins;
            changing_in_load += in_load ? 1 : 0;
        }
    }
    void route(const ttiom::dense::MoeInput& in) override {
        check("before route");
        moe_.route(in);
        check("after route");
    }
    void hot(const ttiom::dense::MoeDeviceInput& in) override { moe_.hot(in); }
    void cold(const ttiom::dense::MoeInput& in) override {
        check("before cold");
        moe_.cold(in);
        check("after cold");
    }
    void combine(const ttiom::dense::MoeDeviceInput& in, ttnn::Tensor& out) override { moe_.combine(in, out); }
    void end(const ttiom::dense::Step& s) override {
        check("before end");
        moe_.end(s);
        check("after end");
    }

private:
    Snapshot snapshot() {
        Snapshot out(kLayers);
        for (int l = 0; l < kLayers; ++l) {
            const std::span<const int> r = moe_.cache().residency(l);
            out[l].assign(r.begin(), r.end());
        }
        return out;
    }
    void check(const char* where) {
        if (!current_) {
            return;
        }
        for (int l = 0; l < kLayers; ++l) {
            const std::span<const int> r = moe_.cache().residency(l);
            if (!std::equal(r.begin(), r.end(), (*current_)[l].begin(), (*current_)[l].end())) {
                if (mismatches++ == 0) {
                    first_mismatch = std::format("step {}, {}, layer {}", steps - 1, where, l);
                }
                return;
            }
        }
    }

    ttiom::MoeStep& moe_;
    const std::atomic<bool>& done_;
    std::optional<Snapshot> current_;
};

}  // namespace

// Two 40-layer stacks, each with the "auto" initial load, s2's prefill and kOverlapDecodes decodes: minutes, the
// opt-in `model` entry moe_overlap.
TEST_CASE("overlap") {
    (void)moe::model_dir();  // the exit 77 before the device opens
    const std::filesystem::path dir = std::filesystem::temp_directory_path();
    const std::filesystem::path off_path = dir / std::format("moe_overlap_{}_off.trace", ::getpid());
    const std::filesystem::path on_path = dir / std::format("moe_overlap_{}_on.trace", ::getpid());
    const OverlapRun off = run_overlap(false, off_path);
    const OverlapRun on = run_overlap(true, on_path);

    std::cout << "moe_overlap: per layer: qualifying, median cpu/device/layer ms (overlap = false) | cpu/layer ms "
                 "(overlap)\n"
              << std::fixed << std::setprecision(3);
    for (int l = 0; l < kLayers; ++l) {
        const Medians a = medians(off, l);
        const Medians b = medians(on, l);
        const auto n = std::count_if(
            off.qualifying.begin(), off.qualifying.end(), [&](const auto& kv) { return kv.first.second == l; });
        std::cout << "moe_overlap: L" << std::setw(2) << l << " " << std::setw(4) << n << "  " << a.cpu << " "
                  << a.device << " " << a.layer << " | " << b.cpu << " " << b.layer << "\n";
    }
    std::cout << std::defaultfloat;

    // Preconditions: Reproducible Mode gives both runs the same tokens and the same qualifying layer steps.
    bool ok = true;
    const auto expect = [&](bool c) {
        ok = ok && c;
        return c;
    };
    if (!expect(on.tokens == off.tokens)) {
        std::size_t i = 0;
        while (i < on.tokens.size() && i < off.tokens.size() && on.tokens[i] == off.tokens[i]) {
            ++i;
        }
        FAIL_CHECK("Reproducible Mode defect: greedy tokens differ first at token " << i);
    }
    std::vector<std::pair<std::uint64_t, int>> keys_off, keys_on;
    for (const auto& kv : off.qualifying) {
        keys_off.push_back(kv.first);
    }
    for (const auto& kv : on.qualifying) {
        keys_on.push_back(kv.first);
    }
    if (!expect(keys_on == keys_off)) {
        FAIL_CHECK(
            "Reproducible Mode defect: qualifying layer steps differ (" << keys_off.size() << " without overlap, "
                                                                        << keys_on.size() << " with)");
    }
    int unmeasured = 0;
    for (const auto& [key, s] : off.qualifying) {
        if (!(s.device_ms > 0 && s.cpu_ms > 0)) {
            if (unmeasured++ == 0) {
                FAIL_CHECK(
                    "overlap = false: pos " << key.first << " layer " << key.second << ": device_ms " << s.device_ms
                                            << ", cpu_ms " << s.cpu_ms);
            }
        }
    }
    CHECK(expect(unmeasured == 0));
    CHECK(expect(off.qualifying.size() >= kMinQualifying));
    CHECK(expect(on.qualifying.size() >= kMinQualifying));

    const Medians a = medians(off);
    const Medians b = medians(on);
    const double bound = a.layer - (0.7 * a.min_device_cpu);
    std::cout << std::fixed << std::setprecision(3) << "moe_overlap: median layer_ms overlap " << b.layer
              << ", overlap = false " << a.layer << ", min(device_ms, cpu_ms) " << a.min_device_cpu << " (cpu " << a.cpu
              << ", device " << a.device << "); bound " << bound << ", margin " << bound - b.layer << std::defaultfloat
              << "\n";
    CHECK_MESSAGE(
        expect(b.layer <= bound),
        "median layer_ms with overlap " << b.layer << " > " << bound << " (" << machine_state() << ")");
    if (ok) {
        std::filesystem::remove(off_path);
        std::filesystem::remove(on_path);
    }
}

// One 40-layer stack and requests until the "auto" initial load has ended, then one more: minutes, the opt-in
// `model` entry moe_initial_load.
TEST_CASE("initial_load") {
    (void)moe::model_dir();  // the exit 77 before the device opens
    std::vector<std::string> notes;
    const std::vector<int> pools = moe::clamp_pools({kLoadPool}, moe::pool_cpus_available(), &notes);
    for (const std::string& note : notes) {
        std::cout << "moe_initial_load: " << note << '\n';
    }
    if (pools.empty()) {
        std::cerr << "skipped: no pool fits the affinity\n";
        std::exit(77);
    }
    const int load_pool = pools.front();
    std::cout << "moe_initial_load: start: " << machine_state() << "; pool " << load_pool << ", parts of "
              << load_cache().part_bytes << " B, writes " << (load_cache().write_bytes >> 10) << " KiB\n";
    std::atomic<bool> done{false};
    std::mutex mu;
    std::optional<ttiom::InitialLoadReport> report;

    // KitHost::full: on the small Host Cache every step's demand reads go before the load's Promotion reads on the one
    // drive, so the load never ended within the entry's timeout (OFFLINE-MISS/ENGINE-CAPS).
    auto kit = kit_or_skip(
        {.moe = {.reproducible = false, .overlap = true},
         .cache = load_cache(),
         .pool_size = load_pool,
         .host = moe::KitHost::full});
    ObservingHook obs(kit->step(), done);
    const auto t_open = Clock::now();
    moe::MoeStack stack(
        device(),
        moe::model_dir(),
        std::move(kit),
        {.config = {.context_length = kContext, .chunk_tokens = kChunk},
         .hook = &obs,
         .initial_load = moe::InitialLoad::None});
    const double open_s = std::chrono::duration<double>(Clock::now() - t_open).count();
    const auto t_load = Clock::now();
    stack.moe().load_initial_experts(false, [&](const ttiom::InitialLoadReport& r) {
        {
            const std::lock_guard lock(mu);
            report = r;
        }
        done.store(true);
    });

    int decodes_in_load = 0, requests = 0;
    double longest = 0;
    std::vector<double> prefill_in, prefill_after, decode_in, decode_after;
    const std::vector<std::int32_t> prompt = s2_prompt();
    const auto timed = [&](auto&& step, std::vector<double>& in, std::vector<double>& after, bool is_decode) {
        const bool in_load = !done.load();
        const auto t0 = Clock::now();
        const std::int32_t t = step();
        const double ms = ms_since(t0);
        longest = std::max(longest, ms);
        CHECK_MESSAGE(ms < kHangMs, "a step took " << ms << " ms");
        (in_load ? in : after).push_back(ms);
        decodes_in_load += (in_load && is_decode) ? 1 : 0;
        return t;
    };
    bool last = false;
    while (true) {
        last = done.load();  // the request after the one during which done ran is the last
        stack.reset();
        std::int32_t t = timed([&] { return stack.prefill(prompt); }, prefill_in, prefill_after, false);
        for (int i = 0; i < kLoadDecodes; ++i) {
            t = timed([&] { return stack.decode(t); }, decode_in, decode_after, true);
        }
        ++requests;
        if (last) {
            break;
        }
    }

    REQUIRE(done.load());
    const ttiom::InitialLoadReport r = [&] {
        const std::lock_guard lock(mu);
        return *report;
    }();
    std::cout << std::fixed << std::setprecision(1) << "moe_initial_load: open " << open_s << " s; initial load "
              << r.ms << " ms, " << r.experts << " experts, " << r.failed << " failed (wall from start "
              << ms_since(t_load) << " ms at the end)\n"
              << "moe_initial_load: " << requests << " requests; decode steps during the load " << decodes_in_load
              << "; prefill ms during/after " << median(prefill_in) << " / " << median(prefill_after)
              << ", median decode ms during/after " << median(decode_in) << " / " << median(decode_after)
              << "; longest step " << longest << " ms\n"
              << "moe_initial_load: " << obs.steps << " begins, " << obs.changing_begins << " changed residency ("
              << obs.changing_in_load << " during the load), " << obs.mismatches << " snapshots outside begin changed"
              << std::defaultfloat << "\n"
              << "moe_initial_load: end: " << machine_state() << "\n";
    CHECK(r.failed == 0);
    CHECK_MESSAGE(
        decodes_in_load >= kMinLoadDecodes,
        decodes_in_load << " decode steps during the load (" << machine_state() << ")");
    CHECK_MESSAGE(obs.mismatches == 0, "residency changed outside begin, first at " << obs.first_mismatch);
    CHECK(obs.changing_in_load > 0);
}
