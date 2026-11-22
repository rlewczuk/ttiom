// SPDX-License-Identifier: Apache-2.0

// The Expert Cache on the real Coded Pack ($TTIOM_MODEL_DIR): the initial placement of the
// "auto" budget, and the Promotion throughput alone, end to end and beside a decode-like CQ0
// loop (002-ENGINE/CACHE acceptance, model items). Each case exits 77 while the Model
// Directory has no manifest.json.

#include <doctest/doctest.h>

#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

#include <tt-metalium/buffer.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_command_queue.hpp>
#include <ttnn/operations/data_movement/tilize_with_val_padding/tilize_with_val_padding.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/operations/trace.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "device_fixture.hpp"
#include "placement_test.hpp"
#include "test_paths.hpp"
#include "ttiom/cache/expert_cache.hpp"
#include "ttiom/loader/coded_pack.hpp"
#include "ttiom/loader/device_pack.hpp"
#include "ttiom/placement/strata_policy.hpp"
#include "ttiom/placement/usage_profile.hpp"
#include "ttiom/reader/reader.hpp"

using namespace ttiom;
using namespace std::chrono_literals;
using ttiom::test::dense::device;
using Clock = std::chrono::steady_clock;
using placement::Result;

namespace {

constexpr int kLayers = 40;

const std::filesystem::path& model_path() {
    static const std::filesystem::path path = [] {
        const auto p = ttiom::test::require_path("TTIOM_MODEL_DIR");
        if (!std::filesystem::exists(p / "manifest.json")) {
            std::cerr << "skipped: no " << (p / "manifest.json").string()
                      << "; the Model Directory is built by 002-ENGINE/CONVERT\n";
            std::exit(77);
        }
        return p;
    }();
    return path;
}

// The real Coded Pack, opened against the Device Pack, which is only its base.
const CodedPack& coded_pack() {
    static const DevicePack base = DevicePack::open(model_path() / "device-pack.gguf");
    static const CodedPack pack = CodedPack::open(model_path() / "coded-pack.gguf", base);
    return pack;
}

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

double percentile(std::vector<double> v, int p) {
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, v.size() * p / 100)];
}

ttnn::Tensor device_tensor(ttnn::DataType dtype, ttnn::Layout layout, const ttnn::Shape& shape) {
    return ttnn::create_device_tensor(
        tt::tt_metal::TensorSpec(
            shape, tt::tt_metal::TensorLayout(dtype, tt::tt_metal::PageConfig(layout), tt::tt_metal::MemoryConfig{})),
        &device());
}

// ENGINE's defaults, CACHE's thread and the reader's pools on CPU 1 (a service CPU).
ExpertCacheConfig model_config() {
    ExpertCacheConfig config;
    config.cpus = {1};
    return config;
}

// CACHE's default ExpertReader over a Reader of the real Coded Pack, as ENGINE builds it.
struct ModelReader {
    reader::Reader reader;
    std::unique_ptr<cache::ExpertReader> expert;

    ModelReader() :
        reader(reader::ReaderFiles{.coded = {model_path() / "coded-pack.gguf"}}, reader::ReaderConfig{.cpus = {1}}),
        expert(cache::make_reader_expert_reader(reader)) {}
    operator cache::ExpertReader&() { return *expert; }
};

// 5 slots in every layer, no loads: room for 5 Promotions per layer.
placement::CardPlacement five_per_layer() {
    placement::CardPlacement p;
    p.slots.assign(kLayers, 5);
    p.spare.assign(kLayers, 1);
    return p;
}

// Promotion i of a phase: layer i % 40, expert base + i / 40, 200 distinct experts for base 0..379.
placement::Promotion nth(std::uint32_t i, int base) {
    return {i + 1, static_cast<std::uint16_t>(i % kLayers), static_cast<placement::Expert>(base + i / kLayers), -1};
}

// Leaves the staging buffer's bytes as they are: the pipeline then times its writes alone.
class StagingOnly final : public cache::ExpertReader {
public:
    cache::Ticket submit(std::uint64_t, std::span<std::byte> dst) override {
        sizes_[next_] = dst.size();
        return next_++;
    }
    cache::PartRead wait(cache::Ticket t) override {
        const auto n = sizes_.at(t);
        sizes_.erase(t);
        return {n, 0};
    }
    void cancel(cache::Ticket) override {}

private:
    std::map<cache::Ticket, std::uint64_t> sizes_;
    cache::Ticket next_ = 1;
};

struct Phase {
    double ms = 0;
    std::uint64_t bytes = 0;
    std::size_t promotions = 0;
    double gbps() const { return static_cast<double>(bytes) / ms / 1e6; }
    double per_s() const { return static_cast<double>(promotions) / ms * 1e3; }
};

// Promotions through a cache, at most 8 in flight (Strata's max_inflight); latencies are from
// apply() to the commit that returned the Result, polled every 0.2 ms.
Phase promote_all(ExpertCache& cache, int base, std::vector<double>* latency = nullptr) {
    Phase phase;
    std::map<std::uint32_t, Clock::time_point> applied;
    std::uint32_t next = 0;
    const auto start = Clock::now();
    while (phase.promotions < 200) {
        while (applied.size() < 8 && next < 200) {
            const auto p = nth(next++, base);
            applied[p.id] = Clock::now();
            cache.apply({{p}, {}, {}, {}});
        }
        for (const Result& r : cache.commit()) {
            REQUIRE(r.status == Result::Status::done);
            if (latency != nullptr) {
                latency->push_back(ms_since(applied.at(r.id)));
            }
            applied.erase(r.id);
            phase.bytes += r.bytes;
            ++phase.promotions;
        }
        std::this_thread::sleep_for(200us);
    }
    phase.ms = ms_since(start);
    return phase;
}

void pin_self(int cpu) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    pthread_setaffinity_np(pthread_self(), sizeof set, &set);
}

}  // namespace

TEST_SUITE("model") {
    // ~14 s: about 765 experts (14 GB) from the SSD, then 153 of them read back.
    TEST_CASE("model pack: the \"auto\" budget's initial placement loads, and the promoted slots verify") {
        // DENSE, ENGRAM and MOE's buffers, as ARCH § 4.2 budgets them (plan Decision 22).
        const ttnn::Tensor others = device_tensor(
            ttnn::DataType::BFLOAT16, ttnn::Layout::TILE, ttnn::Shape({1, 1, 18'240'815'104 / 2048 * 32, 32}));
        const ExpertCacheConfig config = model_config();
        const placement::CardBudget budgets = ExpertCache::budgets(device(), coded_pack(), config);
        MESSAGE("auto budget " << budgets.cache_bytes << " B (ARCH § 4.2: 15,174,552,576 B)");
        CHECK(budgets.cache_bytes >= 15'174'552'576ull * 99 / 100);
        CHECK(budgets.cache_bytes <= 15'174'552'576ull * 101 / 100);
        const auto profile = placement::UsageProfile::load(
            {.shipped = model_path() / "usage-profile.shipped",
             .learned = ttiom::test::placement::scratch_dir() / "unused.learned",
             .shipped_only = true});
        placement::StrataPolicy policy;
        const placement::CardPlacement placement =
            policy.initial(ttiom::test::placement::one_card(budgets.cache_bytes, budgets.slot_bytes), profile)
                .cards.at(0);
        std::size_t slots = 0;
        for (std::uint16_t s : placement.slots) {
            slots += s;
        }
        MESSAGE(slots << " slots, " << placement.loads.size() << " loads");

        ModelReader model_reader;
        ExpertCache cache(device(), coded_pack(), placement, config, model_reader);
        std::optional<InitialLoadReport> report;
        std::mutex mu;
        const auto start = Clock::now();
        cache.start_initial_load([&](const InitialLoadReport& r) {
            std::lock_guard lock(mu);
            report = r;
        });
        const double start_ms = ms_since(start);
        cache.wait_initial_load();
        const auto results = cache.commit();
        std::uint64_t bytes = 0;
        for (const Result& r : results) {
            CHECK(r.status == Result::Status::done);
            bytes += r.bytes;
        }
        {
            std::lock_guard lock(mu);
            REQUIRE(report.has_value());
            const InitialLoadReport r = report.value_or(InitialLoadReport{0, 0, 0});
            MESSAGE(
                "initial load: " << r.experts << " experts, " << bytes << " B in " << r.ms << " ms ("
                                 << static_cast<double>(bytes) / r.ms / 1e6 << " GB/s); start " << start_ms << " ms");
            CHECK(r.experts == placement.loads.size());
            CHECK(r.failed == 0);
        }

        // Every fifth load, over all layers: at least 100 experts.
        int verified = 0;
        auto& cq0 = device().mesh_command_queue(0);
        io::AlignedBuffer back;
        for (std::size_t i = 0; i < placement.loads.size(); i += 5) {
            const placement::Promotion& p = placement.loads[i];
            const int slot = cache.slot(p.layer, p.expert);
            REQUIRE(slot >= 0);
            const SlotTensors& t = cache.slots(p.layer);
            for (int m = 0; m < 3; ++m) {
                const CodedMatrix& matrix = coded_pack().expert(p.layer, p.expert).matrices[m];
                back.resize(matrix.bytes.size);
                ttnn::copy_to_host(
                    cq0,
                    m == 0   ? t.gate
                    : m == 1 ? t.up
                             : t.down,
                    back.data(),
                    tt::tt_metal::BufferRegion(slot * matrix.bytes.size, matrix.bytes.size),
                    true);
                INFO(matrix.name << " in slot " << slot);
                CHECK(coded_pack().verify(matrix, back.span()));
            }
            ++verified;
        }
        MESSAGE(verified << " experts verified on the device");
        CHECK(verified >= 100);
    }

    // ~15 s: 4 phases of 200 Promotions (≈ 3.8 GB each) and a decode-like loop of ~85 steps.
    TEST_CASE("promotion: throughput alone and end to end, and beside a decode-like CQ0 loop") {
        const ExpertCacheConfig config = model_config();

        // SSD reads alone, in the pipeline's parts (Pipeline::part_unit) but one at a time: O_DIRECT, one
        // matrix in parts of part_bytes rounded down to whole pages and alignment units.
        Phase ssd;
        {
            const io::DirectReader reader(model_path() / "coded-pack.gguf", true);
            REQUIRE(reader.direct());
            const std::size_t unit = std::lcm<std::size_t>(CodedPack::page_bytes, io::AlignedBuffer::alignment);
            const std::size_t chunk = std::max<std::size_t>(unit, config.part_bytes / unit * unit);
            io::AlignedBuffer buf(chunk);
            const auto start = Clock::now();
            for (int i = 0; i < 200; ++i) {
                for (const CodedMatrix& t : coded_pack().expert(i % kLayers, i / kLayers).matrices) {
                    for (std::uint64_t off = 0; off < t.bytes.size; off += chunk) {
                        const auto n = std::min<std::uint64_t>(chunk, t.bytes.size - off);
                        REQUIRE(reader.read_into(t.bytes.offset + off, n, buf).size() == n);
                        ssd.bytes += n;
                    }
                }
                ++ssd.promotions;
            }
            ssd.ms = ms_since(start);
        }

        // Device writes alone, from the staging buffers: the pipeline with a reader that reads nothing.
        Phase writes;
        {
            StagingOnly staging;
            ExpertCache cache(device(), coded_pack(), five_per_layer(), config, staging);
            writes = promote_all(cache, 5);
        }

        // End to end: SSD to slot.
        Phase e2e;
        std::vector<double> latency;
        ExpertCacheStats e2e_stats;
        {
            ModelReader model_reader;
            ExpertCache cache(device(), coded_pack(), five_per_layer(), config, model_reader);
            e2e = promote_all(cache, 10, &latency);
            e2e_stats = cache.stats();
        }
        const double slower = std::min(ssd.gbps(), writes.gbps());
        MESSAGE("SSD reads alone: " << ssd.gbps() << " GB/s, " << ssd.per_s() << " Promotions/s");
        MESSAGE(
            "device writes alone (from staging): " << writes.gbps() << " GB/s, " << writes.per_s() << " Promotions/s");
        MESSAGE(
            "end to end: " << e2e.gbps() << " GB/s, " << e2e.per_s() << " Promotions/s (" << e2e.gbps() / slower * 100
                           << "% of the slower part); latency p50 " << percentile(latency, 50) << " ms, p99 "
                           << percentile(latency, 99) << " ms (at most 8 in flight); per Promotion read "
                           << e2e_stats.read_ms / e2e.promotions << " ms, upload "
                           << e2e_stats.upload_ms / e2e.promotions << " ms");
        CHECK(e2e.gbps() >= 0.8 * slower);

        // Beside a decode-like CQ0 loop: E11's step (ARCH experiments/E11/e11_mutex.cpp), 40 layers of
        // replay A, a blocking readback, two small writes, replay B, the 1.1 ms Cold spin with the
        // write gate open and the L3 row write; then replay H with the gate open after it.
        const auto F32 = ttnn::DataType::FLOAT32, BF16 = ttnn::DataType::BFLOAT16;
        const auto TL = ttnn::Layout::TILE, RM = ttnn::Layout::ROW_MAJOR;
        constexpr std::uint32_t R = 32, H = 5120;
        auto* mesh = &device();
        auto& cq0 = device().mesh_command_queue(0);
        auto W = device_tensor(BF16, TL, ttnn::Shape({1, 1, H, H}));
        auto x = device_tensor(BF16, TL, ttnn::Shape({1, 1, R, H}));
        auto y = device_tensor(BF16, TL, ttnn::Shape({1, 1, R, H}));
        auto l3 = device_tensor(F32, RM, ttnn::Shape({1, 1, R, H}));
        auto hot = device_tensor(F32, TL, ttnn::Shape({1, 1, R, H}));
        auto outc = device_tensor(F32, TL, ttnn::Shape({1, 1, R, H}));
        auto stage = device_tensor(F32, RM, ttnn::Shape({1, 1, R, 5504}));
        auto mask = device_tensor(BF16, RM, ttnn::Shape({1, 1, 1, 32}));
        auto wts = device_tensor(F32, RM, ttnn::Shape({1, 1, R, 32}));
        auto tok = device_tensor(ttnn::DataType::UINT32, RM, ttnn::Shape({1, 1, 1, 32}));
        std::vector<std::uint16_t> wbf(std::size_t{H} * H, 0x3c00), xbf(std::size_t{R} * H, 0x3f80), m16(32, 0x3f80);
        std::vector<float> zf(std::size_t{R} * 5504, 0.0f), row(H, 0.5f), wrow(std::size_t{R} * 32, 0.25f);
        std::vector<float> zt(std::size_t{R} * H, 0.0f);
        std::vector<std::uint32_t> t32(32, 0);
        auto B = [](auto& v) { return reinterpret_cast<std::byte*>(v.data()); };
        ttnn::copy_to_device(cq0, B(wbf), W);
        ttnn::copy_to_device(cq0, B(xbf), x);
        ttnn::copy_to_device(cq0, B(zf), l3, tt::tt_metal::BufferRegion(0, std::size_t{R} * H * 4));
        ttnn::copy_to_device(cq0, B(zf), stage);
        ttnn::copy_to_device(cq0, B(m16), mask);
        ttnn::copy_to_device(cq0, B(wrow), wts);
        ttnn::copy_to_device(cq0, B(t32), tok);
        ttnn::copy_to_device(cq0, B(zt), hot);
        tt::tt_metal::distributed::Finish(cq0);
        std::vector<ttnn::Tensor> keep;
        auto mm = [&](int k) {
            for (int i = 0; i < k; ++i) {
                ttnn::matmul(
                    x,
                    W,
                    false,
                    false,
                    std::nullopt,
                    std::nullopt,
                    std::nullopt,
                    std::nullopt,
                    std::nullopt,
                    std::nullopt,
                    std::nullopt,
                    y);
            }
        };
        auto segA = [&] {
            auto t = ttnn::tilize_with_zero_padding(l3);
            ttnn::add(t, hot, std::nullopt, std::nullopt, outc);
            keep.push_back(t);
            mm(5);
        };
        auto segB = [&] { mm(2); };
        auto segH = [&] { mm(20); };
        auto capture = [&](auto&& f) {
            f();
            tt::tt_metal::distributed::Finish(cq0);
            auto id = ttnn::operations::trace::begin_trace_capture(mesh, ttnn::QueueId(0));
            f();
            ttnn::operations::trace::end_trace_capture(mesh, id, ttnn::QueueId(0));
            return id;
        };
        const auto trA = capture(segA), trB = capture(segB), trH = capture(segH);
        auto replay = [&](auto id) { ttnn::operations::trace::execute_trace(mesh, id, ttnn::QueueId(0), false); };
        std::vector<std::byte> rb(std::size_t{5504} * 4), tb(128);
        auto spin = [](double ms) {
            const auto a = Clock::now();
            while (ms_since(a) < ms) {
            }
        };

        // One step; with a cache, the gate and the commit as MoeStep does them.
        double close_ms = 0, commit_ms = 0;  // summed over the steps with a cache
        auto close = [&](ExpertCache* cache) {
            const auto a = Clock::now();
            cache->pause_writes();
            close_ms += ms_since(a);
        };
        auto step = [&](ExpertCache* cache, Phase* promoted) {
            const auto start = Clock::now();
            if (cache != nullptr) {
                close(cache);  // MoeStep::begin
                const auto a = Clock::now();
                const auto results = cache->commit();
                commit_ms += ms_since(a);
                for (const Result& r : results) {
                    REQUIRE(r.status == Result::Status::done);
                    promoted->bytes += r.bytes;
                    ++promoted->promotions;
                }
            }
            for (int layer = 0; layer < kLayers; ++layer) {
                replay(trA);
                ttnn::copy_to_host(
                    cq0, stage, rb.data(), tt::tt_metal::BufferRegion(0, std::size_t{5504} * 4), true);  // L1
                ttnn::copy_to_device(cq0, B(m16), mask);                                                 // L2
                ttnn::copy_to_device(cq0, B(wrow), wts);
                replay(trB);
                if (cache != nullptr) {
                    cache->resume_writes();
                }
                spin(1.121);  // the Cold Experts: no device call
                if (cache != nullptr) {
                    close(cache);
                }
                ttnn::copy_to_device(cq0, B(row), l3, tt::tt_metal::BufferRegion(0, std::size_t{H} * 4));  // L3
            }
            replay(trH);
            if (cache != nullptr) {
                cache->resume_writes();  // MoeStep::end
            }
            ttnn::copy_to_host(cq0, tok, tb.data(), tt::tt_metal::BufferRegion(0, 128), true);  // T
            return ms_since(start);
        };

        pin_self(0);  // the step thread
        std::vector<double> quiet, busy;
        for (int i = 0; i < 21; ++i) {
            const double ms = step(nullptr, nullptr);
            if (i > 0) {
                quiet.push_back(ms);
            }
        }
        Phase during;
        int steps_with_cache = 0;
        {
            ModelReader model_reader;
            ExpertCache cache(device(), coded_pack(), five_per_layer(), config, model_reader);
            std::vector<placement::Promotion> all;
            all.reserve(200);
            for (std::uint32_t i = 0; i < 200; ++i) {
                all.push_back(nth(i, 15));
            }
            const auto start = Clock::now();
            cache.apply({all, {}, {}, {}});
            while (during.promotions < 200) {
                const std::size_t before = during.promotions;
                const double ms = step(&cache, &during);
                ++steps_with_cache;
                if (before > 0 && during.promotions < 200) {
                    busy.push_back(ms);  // a step with Promotions in flight throughout
                }
                REQUIRE(ms_since(start) < 120'000);
            }
            // The last Results came at the start of the last step: its time is not Promotion time.
            during.ms = ms_since(start) - (busy.empty() ? 0 : percentile(busy, 50));
        }
        for (int i = 0; i < 20; ++i) {
            quiet.push_back(step(nullptr, nullptr));
        }
        cpu_set_t all;
        CPU_ZERO(&all);
        for (int c = 0; c < static_cast<int>(std::thread::hardware_concurrency()); ++c) {
            CPU_SET(c, &all);
        }
        pthread_setaffinity_np(pthread_self(), sizeof all, &all);
        for (auto id : {trA, trB, trH}) {
            ttnn::operations::trace::release_trace(mesh, id);
        }
        keep.clear();

        const double quiet_ms = percentile(quiet, 50), busy_ms = percentile(busy, 50);
        MESSAGE(
            "decode-like loop: step median "
            << quiet_ms << " ms without Promotions, " << busy_ms << " ms with (" << (busy_ms / quiet_ms - 1) * 100
            << "% slower, " << busy.size() << " steps); Promotions during the loop " << during.gbps() << " GB/s ("
            << during.gbps() / ssd.gbps() * 100 << "% of the SSD alone); per step: gate closes "
            << close_ms / steps_with_cache << " ms, commit " << commit_ms / steps_with_cache << " ms");
        REQUIRE(busy.size() >= 5);
        CHECK(busy_ms <= 1.02 * quiet_ms);
        CHECK(during.gbps() >= 0.8 * ssd.gbps());
    }
}
