// SPDX-License-Identifier: Apache-2.0

// The Expert Cache on the device, over the synthetic Device Pack: page placement byte for
// byte, allocation, the budget of 0 and the initial load (002-ENGINE/CACHE acceptance).

#include <doctest/doctest.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <mutex>
#include <random>
#include <set>
#include <thread>
#include <unistd.h>
#include <vector>

#include <tt-metalium/allocator.hpp>
#include <tt-metalium/buffer.hpp>
#include <tt-metalium/buffer_types.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_command_queue.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/operations/trace.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "cache_test.hpp"
#include "device_fixture.hpp"
#include "placement_test.hpp"
#include "ttiom/dense/device.hpp"
#include "ttiom/devexp/hot_expert_ffn.hpp"
#include "ttiom/placement/strata_policy.hpp"
#include "ttiom/placement/usage_profile.hpp"

using namespace ttiom;
using namespace ttiom::test::cache;
using namespace std::chrono_literals;
using ttiom::test::dense::device;

namespace {

inline const char* const kDevicePackFile = "model/device-pack.gguf";

inline const DevicePack& pack() {
    static const DevicePack opened = DevicePack::open(fixture("model/device-pack.gguf"));
    return opened;
}

// The record's entry of a matrix (0 gate w1, 1 up w3, 2 down w2) in record[part]: pack or coded.
inline const nlohmann::json& tensor_record(int layer, int expert, int matrix, const char* part = "pack") {
    static const char* const names[3] = {"w1", "w3", "w2"};
    const std::string name =
        "layers." + std::to_string(layer) + ".ffn.experts." + std::to_string(expert) + "." + names[matrix] + ".weight";
    for (const auto& t : record()[part]["tensors"]) {
        if (t["name"] == name) {
            return t;
        }
    }
    throw std::runtime_error(name + ": not in record.json");
}

// The matrix's payload, read from the file by the record's offset and size.
inline std::vector<std::byte> pack_bytes(
    int layer, int expert, int matrix, const char* part = "pack", const char* file = kDevicePackFile) {
    const auto& t = tensor_record(layer, expert, matrix, part);
    std::vector<std::byte> bytes(t["size"].get<std::size_t>());
    std::ifstream f(fixture(file), std::ios::binary);
    f.seekg(t["offset"].get<std::streamoff>());
    f.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    return bytes;
}

ExpertCacheConfig device_config() {
    ExpertCacheConfig config;
    config.io_cpus = {};
    return config;
}

std::pair<std::uint64_t, std::uint64_t> allocated() {
    const auto& a = device().allocator();
    return {
        a->get_statistics(tt::tt_metal::BufferType::DRAM).total_allocated_bytes,
        a->get_statistics(tt::tt_metal::BufferType::L1).total_allocated_bytes};
}

// The slot's pages of one matrix, read back on CQ0 (after the made_hot wait); part: record.json's pack or coded.
std::vector<std::byte> read_slot(const ExpertCache& cache, int layer, int matrix, int slot, const char* part = "pack") {
    const SlotTensors& t = cache.slots(layer);
    const ttnn::Tensor& tensor = matrix == 0 ? t.gate : matrix == 1 ? t.up : t.down;
    const std::size_t bytes = tensor_record(layer, 0, matrix, part)["size"].get<std::size_t>();
    std::vector<std::byte> out(bytes);
    ttnn::copy_to_host(
        device().mesh_command_queue(0), tensor, out.data(), tt::tt_metal::BufferRegion(slot * bytes, bytes), true);
    return out;
}

ttnn::Tensor device_tensor(ttnn::DataType dtype, const ttnn::Shape& shape) {
    return ttnn::create_device_tensor(
        tt::tt_metal::TensorSpec(
            shape,
            tt::tt_metal::TensorLayout(
                dtype, tt::tt_metal::PageConfig(ttnn::Layout::TILE), tt::tt_metal::MemoryConfig{})),
        &device());
}

std::vector<std::byte> to_host(const ttnn::Tensor& t, std::size_t bytes) {
    std::vector<std::byte> out(bytes);
    ttnn::copy_to_host(device().mesh_command_queue(0), t, out.data(), tt::tt_metal::BufferRegion(0, bytes), true);
    return out;
}

void check_hot_slots(const ExpertCache& cache, const std::vector<std::set<int>>& hot, bool coded = false) {
    for (int l = 0; l < kLayers; ++l) {
        std::set<int> seen;
        for (int e = 0; e < kExperts; ++e) {
            CHECK((cache.slot(l, e) >= 0) == (hot[l].count(e) != 0));
        }
        for (int e : hot[l]) {
            const int s = cache.slot(l, e);
            REQUIRE(s >= 0);
            CHECK(seen.insert(s).second);
            for (int m = 0; m < 3; ++m) {
                INFO("layer " << l << " expert " << e << " slot " << s << " matrix " << m);
                CHECK(
                    read_slot(cache, l, m, s, coded ? "coded" : "pack") ==
                    (coded ? coded_bytes(l, e, m) : pack_bytes(l, e, m)));
            }
        }
    }
}

// The initial loads, then at least 500 random Promotions and Evictions (some cancelled); returns the Hot experts.
std::vector<std::set<int>> random_changes(ExpertCache& cache, const Placement& placement) {
    cache.start_initial_load();
    cache.wait_initial_load();
    std::vector<std::set<int>> hot(kLayers);
    for (const Result& r : cache.commit()) {
        REQUIRE(r.status == Status::done);
        const Promotion& p = placement.loads[r.id - 1];
        hot[p.layer].insert(p.expert);
    }

    std::mt19937 rng(500);
    std::map<std::uint32_t, Promotion> pending;
    std::uint32_t next_id = 100;
    int changes = 0, cancels = 0;
    const auto deadline = Clock::now() + 90s;
    while (changes < 500 && Clock::now() < deadline) {
        Decisions d;
        for (int l = 0; l < kLayers; ++l) {
            bool busy = false;
            for (const auto& [id, p] : pending) {
                busy = busy || p.layer == l;
            }
            if (busy || rng() % 3 != 0) {
                continue;
            }
            std::vector<int> cold, warm(hot[l].begin(), hot[l].end());
            for (int e = 0; e < kExperts; ++e) {
                if (hot[l].count(e) == 0) {
                    cold.push_back(e);
                }
            }
            const int in = cold[rng() % cold.size()];
            if (hot[l].size() >= 2 && rng() % 8 == 0) {
                d.evict.push_back(
                    {static_cast<std::uint16_t>(l), static_cast<placement::Expert>(warm[rng() % warm.size()])});
                continue;
            }
            const int out = hot[l].size() >= 5 ? warm[rng() % warm.size()] : -1;
            const Promotion p = promotion(next_id++, l, in, out);
            d.promote.push_back(p);
            pending[p.id] = p;
            if (rng() % 16 == 0) {
                d.cancel.push_back(p.id);  // cancelled next apply, while queued or in flight
            }
        }
        std::vector<std::uint32_t> cancel_now = std::move(d.cancel);
        d.cancel.clear();
        cache.apply(d);
        if (!cancel_now.empty()) {
            cache.apply({{}, {}, {}, cancel_now});
        }
        for (const Result& r : cache.commit()) {
            const Promotion p = pending.at(r.id);
            pending.erase(r.id);
            if (r.status == Status::done) {
                hot[p.layer].insert(p.expert);
                if (p.replaces >= 0) {
                    hot[p.layer].erase(p.replaces);
                }
                ++changes;
            } else {
                REQUIRE(r.status == Status::cancelled);
                ++cancels;
            }
        }
        for (const Eviction& e : d.evict) {  // applied by that commit
            hot[e.layer].erase(e.expert);
            ++changes;
        }
        std::this_thread::sleep_for(1ms);
    }
    REQUIRE(changes >= 500);
    MESSAGE(changes << " Promotions and Evictions, " << cancels << " cancelled");
    return hot;
}

}  // namespace

TEST_SUITE("device") {
    TEST_CASE("after 500 random Promotions and Evictions every Hot slot holds its pages; the allocator is unchanged") {
        const auto placement = make_placement(
            {6, 6, 6, 6},
            {{0, 0}, {1, 0}, {2, 0}, {3, 0}, {0, 1}, {1, 1}, {2, 1}, {3, 1}, {0, 2}, {1, 2}, {2, 2}, {3, 2}});
        const auto before = allocated();
        // The cache reads the pack from memory, so that it does not wait on O_DIRECT reads of the fixtures' disk
        // (21.6 s with /v/data2 saturated; 002-ENGINE/TESTS-SLOW-UNDER-DATA2-IO). FileReader stays covered by
        // host_cache and "the initial load…".
        MemoryReader reader(fixture("model/device-pack.gguf"));
        ExpertCache cache(device(), pack(), placement, device_config(), &reader);
        const auto constructed = allocated();
        CHECK(constructed.first > before.first);
        const auto hot = random_changes(cache, placement);
        CHECK(allocated() == constructed);
        check_hot_slots(cache, hot);
    }

    TEST_CASE("the initial load: start returns at once, done runs once, nothing changes after freeze") {
        std::vector<std::pair<int, int>> loads;
        for (int e = 0; e < 6; ++e) {
            for (int l = 0; l < kLayers; ++l) {
                loads.push_back({l, 31 - e});
            }
        }
        const auto placement = make_placement({7, 7, 7, 7}, loads);
        ExpertCache cache(device(), pack(), placement, device_config());
        std::mutex mu;
        std::vector<InitialLoadReport> reports;
        const auto start = Clock::now();
        cache.start_initial_load([&](const InitialLoadReport& r) {
            std::lock_guard lock(mu);
            reports.push_back(r);
        });
        const double start_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        CHECK(start_ms <= 10.0);
        cache.wait_initial_load();
        cache.freeze();
        {
            std::lock_guard lock(mu);
            REQUIRE(reports.size() == 1);
            MESSAGE("initial load of 24 experts: " << reports[0].ms << " ms; start_initial_load " << start_ms << " ms");
            CHECK(reports[0].experts == 24);
            CHECK(reports[0].failed == 0);
        }
        CHECK(cache.commit().size() == 24);
        CHECK(cache.stats().done == reports[0].experts);
        CHECK(cache.stats().failed + cache.stats().cancelled == reports[0].failed);
        std::vector<std::vector<int>> frozen;
        for (int l = 0; l < kLayers; ++l) {
            frozen.emplace_back(cache.residency(l).begin(), cache.residency(l).end());
            for (int e = 0; e < 6; ++e) {
                CHECK(cache.slot(l, 31 - e) == e);
            }
        }
        for (int i = 0; i < 20; ++i) {
            cache.apply(
                {{promotion(100 + i, i % 4, i, -1), promotion(200 + i, i % 4, 10 + i % 10, 31)},
                 {Eviction{static_cast<std::uint16_t>(i % 4), 30}},
                 {},
                 {}});
            for (const Result& r : cache.commit()) {
                CHECK(r.status == Status::cancelled);
            }
            std::this_thread::sleep_for(1ms);
        }
        for (int l = 0; l < kLayers; ++l) {
            CHECK(std::vector<int>(cache.residency(l).begin(), cache.residency(l).end()) == frozen[l]);
        }
        std::vector<std::set<int>> hot(kLayers);
        for (const auto& [l, e] : loads) {
            hot[l].insert(e);
        }
        check_hot_slots(cache, hot);
    }

    TEST_CASE("with cache.budget_mib = 0 there are no slots: every expert is Cold and nothing is allocated") {
        ExpertCacheConfig config = device_config();
        config.budget_mib = 0;
        placement::Budgets budgets = ExpertCache::budgets(device(), pack(), config);
        CHECK(budgets.cache_bytes == 0);
        REQUIRE(budgets.slot_bytes.size() == kLayers);
        // The policy's shape is 40 Backbone layers; the fixture's 4 repeat.
        while (budgets.slot_bytes.size() < placement::kLayers) {
            const std::uint64_t bytes = budgets.slot_bytes[budgets.slot_bytes.size() % kLayers];
            budgets.slot_bytes.push_back(bytes);
        }
        ttiom::test::placement::ProfileFile file;
        file.counts.assign(std::size_t{placement::kLayers} * placement::kExperts, 1);
        const auto path = ttiom::test::placement::scratch_dir() / "budget0.profile";
        ttiom::test::placement::write_file(path, file.bytes());
        const auto profile = placement::UsageProfile::load(
            {.shipped = path, .learned = path.string() + ".learned", .shipped_only = true});
        placement::Placement p = placement::StrataPolicy().initial(budgets, profile);
        for (std::uint16_t s : p.slots) {
            CHECK(s == 0);
        }
        CHECK(p.loads.empty());
        p.slots.resize(kLayers);
        p.spare.resize(kLayers);

        const auto before = allocated();
        ExpertCache cache(device(), pack(), p, config);
        CHECK(allocated() == before);
        int calls = 0;
        cache.start_initial_load([&](const InitialLoadReport& r) {
            ++calls;
            CHECK(r.experts == 0);
        });
        CHECK(calls == 1);
        for (int l = 0; l < kLayers; ++l) {
            CHECK(cache.slots(l).count == 0);
            for (int e = 0; e < kExperts; ++e) {
                CHECK(cache.slot(l, e) == -1);
            }
        }
        cache.apply(promote({promotion(1, 0, 0)}));
        const auto results = cache.commit();
        REQUIRE(results.size() == 1);
        CHECK(results[0].status == Status::cancelled);
    }

    TEST_CASE("under \"auto\" the budget is the free DRAM minus cache.reserve_mib") {
        const ExpertCacheConfig config = device_config();
        const placement::Budgets budgets = ExpertCache::budgets(device(), pack(), config);
        // ARCH § 4.1 (E4): 8 banks of 4,272,341,376 B after open, less the default trace region
        const std::uint64_t usable =
            (8 * std::uint64_t{4'272'341'376}) - ttiom::dense::DeviceConfig{}.trace_region_bytes;
        CHECK(budgets.cache_bytes > 0);
        CHECK(budgets.cache_bytes <= usable - (std::uint64_t{600} << 20));
        CHECK(budgets.cache_bytes >= usable - (std::uint64_t{600} << 20) - (std::uint64_t{1} << 30));
    }

    // Decision 21 of the plan: the probe op reads the slot behind a long CQ0 workload, and the
    // Promotion into the freed slot starts right after the commit. The workload is a trace
    // replay, which enqueues in microseconds whatever the host's load. A trial counts when its
    // Promotion was ready (every write enqueued on CQ1) before the device could have finished the
    // workload: without the E_free wait on CQ1, such a trial's probe reads the new expert's pages
    // (50 of 50 counted trials did, with the wait disabled by hand). The Promotion reads from
    // memory, because an O_DIRECT read of the machine-wide fixtures on a busy disk takes longer
    // than the CQ0 delay.
    TEST_CASE("fence: a device op enqueued before the commit that evicts an expert reads its original pages") {
        constexpr int layer = 3;  // bfp8_b gate, up and down
        constexpr int needed = 50, most = 200;
        const std::size_t gate_bytes = tensor_record(layer, 0, 0)["size"].get<std::size_t>();
        MemoryReader reader(fixture("model/device-pack.gguf"));
        ExpertCache cache(device(), pack(), make_placement({0, 0, 0, 1}, {{layer, 0}}), device_config(), &reader);
        cache.start_initial_load();
        cache.wait_initial_load();
        REQUIRE(cache.commit().size() == 1);
        const ttnn::Tensor& slot = cache.slots(layer).gate;  // [1, 1, 512, 256]: the one slot
        ttnn::Tensor probe = device_tensor(ttnn::DataType::BFLOAT8_B, ttnn::Shape({1, 1, 512, 256}));
        ttnn::Tensor reference = device_tensor(ttnn::DataType::BFLOAT8_B, ttnn::Shape({1, 1, 512, 256}));
        ttnn::Tensor x = device_tensor(ttnn::DataType::BFLOAT16, ttnn::Shape({1, 1, 4096, 4096}));
        ttnn::Tensor w = device_tensor(ttnn::DataType::BFLOAT16, ttnn::Shape({1, 1, 4096, 4096}));
        ttnn::Tensor y = device_tensor(ttnn::DataType::BFLOAT16, ttnn::Shape({1, 1, 4096, 4096}));
        auto& cq0 = device().mesh_command_queue(0);
        auto matmuls = [&] {
            for (int i = 0; i < 40; ++i) {
                ttnn::matmul(
                    x,
                    w,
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
        matmuls();                    // compiles the matmul
        ttnn::copy(slot, reference);  // and the copy
        tt::tt_metal::distributed::Finish(cq0);
        const auto trace = ttnn::operations::trace::begin_trace_capture(&device(), ttnn::QueueId(0));
        matmuls();
        ttnn::operations::trace::end_trace_capture(&device(), trace, ttnn::QueueId(0));
        auto delay = [&] { ttnn::operations::trace::execute_trace(&device(), trace, ttnn::QueueId(0), false); };
        // The device time of one replay: the shortest of five, so that host stalls do not lengthen it.
        double delay_ms = 1e9;
        for (int i = 0; i < 5; ++i) {
            const auto start = Clock::now();
            delay();
            tt::tt_metal::distributed::Finish(cq0);
            delay_ms = std::min(delay_ms, std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        }

        int expert = 0, trials = 0, counted = 0, failures = 0;
        std::vector<double> ready_ms;
        while (counted < needed && trials < most) {
            ttnn::copy(slot, reference);  // the Hot expert's pages, through the probe's op, at rest
            const auto expected = to_host(reference, gate_bytes);
            const auto start = Clock::now();
            delay();
            ttnn::copy(slot, probe);
            cache.apply({{}, {Eviction{layer, static_cast<placement::Expert>(expert)}}, {}, {}});
            REQUIRE(cache.commit().empty());
            const int next = (expert + 1) % kExperts;
            cache.apply(promote({promotion(100 + trials, layer, next)}));  // into the freed slot
            const auto results = commit_until(cache, 1);
            // An upper bound: the Promotion was ready before the commit that returned its Result.
            const double ready = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
            REQUIRE(results.size() == 1);
            REQUIRE(results[0].status == Status::done);
            REQUIRE(cache.slot(layer, next) == 0);
            ready_ms.push_back(ready);
            const bool differs = to_host(probe, gate_bytes) != expected;
            if (ready < delay_ms) {
                ++counted;
                failures += differs ? 1 : 0;
            } else {
                CHECK_FALSE(differs);  // the fence holds in every trial, counted or not
            }
            expert = next;
            ++trials;
        }
        ttnn::operations::trace::release_trace(&device(), trace);
        std::sort(ready_ms.begin(), ready_ms.end());
        MESSAGE(
            "CQ0 delay " << delay_ms << " ms; Promotion ready after a median " << ready_ms[ready_ms.size() / 2]
                         << " ms; " << counted << " of " << trials << " trials raced the delay, " << failures
                         << " of them read new pages");
        CHECK(counted >= needed);
        CHECK(failures == 0);
        ttnn::copy(slot, reference);
        CHECK(to_host(reference, gate_bytes) != to_host(probe, gate_bytes));  // the slot did change
    }

    TEST_CASE(
        "coded: after 500 random Promotions and Evictions every Hot slot holds its pages; the allocator is unchanged") {
        const auto placement = make_placement(
            {6, 6, 6, 6},
            {{0, 0}, {1, 0}, {2, 0}, {3, 0}, {0, 1}, {1, 1}, {2, 1}, {3, 1}, {0, 2}, {1, 2}, {2, 2}, {3, 2}});
        const auto before = allocated();
        MemoryReader reader(fixture(kCodedPackFile));  // as in the Native Form case above
        ExpertCache cache(device(), coded_pack(), placement, device_config(), &reader);
        const auto constructed = allocated();
        CHECK(constructed.first > before.first);
        CHECK(constructed.second == before.second);
        const auto hot = random_changes(cache, placement);
        CHECK(allocated() == constructed);
        check_hot_slots(cache, hot, true);
    }

    TEST_CASE("coded: slot tensors are UINT32 ROW_MAJOR [1, S, P, 272] of 1,088-B pages, slot s at s * matrix bytes") {
        // Layer 0: three slots loaded in order; slot s of each matrix is BufferRegion(s * bytes, bytes).
        const auto placement = make_placement({3, 1, 0, 2}, {{0, 7}, {0, 3}, {0, 30}, {1, 4}});
        ExpertCache cache(device(), coded_pack(), placement, device_config());
        cache.start_initial_load();
        cache.wait_initial_load();
        REQUIRE(cache.commit().size() == 4);
        for (int l = 0; l < kLayers; ++l) {
            const SlotTensors& t = cache.slots(l);
            CAPTURE(l);
            CHECK(t.form == ExpertForm::coded);
            CHECK(t.count == placement.slots[l]);
            if (t.count == 0) {
                continue;
            }
            for (int m = 0; m < 3; ++m) {
                CAPTURE(m);
                const ttnn::Tensor& tensor = m == 0 ? t.gate : m == 1 ? t.up : t.down;
                const auto pages = coded_record(l, 0, m)["pages"].get<std::uint32_t>();
                CHECK(tensor.logical_shape() == ttnn::Shape({1, t.count, pages, 272}));
                CHECK(tensor.dtype() == ttnn::DataType::UINT32);
                CHECK(tensor.layout() == ttnn::Layout::ROW_MAJOR);
                CHECK(tensor.memory_config().is_dram());
                CHECK(tensor.memory_config().memory_layout() == tt::tt_metal::TensorMemoryLayout::INTERLEAVED);
                CHECK(tensor.buffer()->page_size() == CodedPack::page_bytes);
                CHECK(tensor.buffer()->size() == std::uint64_t{t.count} * pages * CodedPack::page_bytes);
            }
        }
        const int experts[3] = {7, 3, 30};
        for (int s = 0; s < 3; ++s) {
            CHECK(cache.slot(0, experts[s]) == s);
            for (int m = 0; m < 3; ++m) {
                CHECK(read_slot(cache, 0, m, s, "coded") == coded_bytes(0, experts[s], m));
            }
        }
        CHECK(read_slot(cache, 1, 2, 0, "coded") == coded_bytes(1, 4, 2));
    }

    TEST_CASE("coded: with cache.budget_mib = 0 no slot tensor is allocated and every expert is Cold") {
        ExpertCacheConfig config = device_config();
        config.budget_mib = 0;
        const placement::Budgets budgets = ExpertCache::budgets(device(), coded_pack(), config);
        CHECK(budgets.cache_bytes == 0);
        CHECK(budgets.slot_bytes == ExpertCache::slot_bytes(coded_pack()));
        const auto before = allocated();
        ExpertCache cache(device(), coded_pack(), make_placement({0, 0, 0, 0}), config);
        CHECK(allocated() == before);
        cache.start_initial_load();
        for (int l = 0; l < kLayers; ++l) {
            CHECK(cache.slots(l).count == 0);
            CHECK(cache.slots(l).form == ExpertForm::coded);
            for (int e = 0; e < kExperts; ++e) {
                CHECK(cache.slot(l, e) == -1);
            }
        }
    }

    TEST_CASE("coded: HotExpertFfn refuses Coded Form slot tensors, naming the form") {
        const auto placement = make_placement({1, 0, 0, 0});
        ExpertCache cache(device(), coded_pack(), placement, device_config());
        HotExpertFfn ffn(device(), 32);
        ttnn::Tensor x, out;
        try {
            ffn.enqueue(0, cache.slots(0), x, out);
            FAIL_CHECK("enqueued");
        } catch (const std::invalid_argument& e) {
            const std::string what = e.what();
            CAPTURE(what);
            CHECK(what.find("Coded Form") != std::string::npos);
            CHECK(what.find("layer 0") != std::string::npos);
        }
    }
}

namespace {

// The Placement of the two-process repeat: 40 loads over the 4 layers in a fixed shuffled order.
placement::Placement repeat_placement() {
    std::vector<std::pair<int, int>> loads;
    std::mt19937 rng(20);
    for (int l = 0; l < kLayers; ++l) {
        std::vector<int> experts(kExperts);
        for (int e = 0; e < kExperts; ++e) {
            experts[e] = e;
        }
        std::shuffle(experts.begin(), experts.end(), rng);
        for (int i = 0; i < 10; ++i) {
            loads.push_back({l, experts[i]});
        }
    }
    std::shuffle(loads.begin(), loads.end(), rng);
    return make_placement({12, 12, 12, 12}, loads);
}

std::string read_text(const std::filesystem::path& path) {
    std::ifstream f(path);
    std::stringstream s;
    s << f.rdbuf();
    return s.str();
}

}  // namespace

TEST_SUITE("repeat-child") {
    // One process of the repeat: with TTIOM_CACHE_REPEAT_OUT set, it loads, freezes and writes the map there.
    TEST_CASE("repeat child: load, freeze and dump the residency map") {
        const char* out = std::getenv("TTIOM_CACHE_REPEAT_OUT");
        if (out == nullptr) {
            MESSAGE("TTIOM_CACHE_REPEAT_OUT is unset: nothing to do");
            return;
        }
        ExpertCacheConfig config = device_config();
        config.io_threads = 2;
        // From memory, as in the 500-change case (5.0 s with /v/data2 saturated; 002-ENGINE/TESTS-SLOW-UNDER-DATA2-IO).
        MemoryReader reader(fixture("model/device-pack.gguf"));
        ExpertCache cache(device(), pack(), repeat_placement(), config, &reader);
        cache.start_initial_load();
        cache.wait_initial_load();
        cache.freeze();
        REQUIRE(cache.commit().size() == 40);
        std::ofstream f(out);
        for (int l = 0; l < kLayers; ++l) {
            for (int s : cache.residency(l)) {
                f << s << ' ';
            }
            f << '\n';
        }
    }
}

TEST_SUITE("repeat") {
    // The parent never opens the device, so that each child can.
    TEST_CASE("wait_initial_load() then freeze() give the same residency map in two processes") {
        const std::filesystem::path exe = std::filesystem::read_symlink("/proc/self/exe");
        std::vector<std::string> maps;
        for (int run = 0; run < 2; ++run) {
            const auto out = std::filesystem::temp_directory_path() /
                             ("ttiom-cache-repeat-" + std::to_string(::getpid()) + "-" + std::to_string(run));
            const std::string command = "TTIOM_CACHE_REPEAT_OUT='" + out.string() + "' '" + exe.string() +
                                        "' --test-suite=repeat-child --no-intro --no-version";
            REQUIRE(std::system(command.c_str()) == 0);
            maps.push_back(read_text(out));
            std::filesystem::remove(out);
        }
        REQUIRE(!maps[0].empty());
        CHECK(maps[0] == maps[1]);
        // The i-th load of a layer is in slot i (the Placement alone decides it).
        const auto placement = repeat_placement();
        std::vector<std::vector<int>> expected(kLayers, std::vector<int>(kExperts, -1));
        std::vector<int> next(kLayers, 0);
        for (const auto& p : placement.loads) {
            expected[p.layer][p.expert] = next[p.layer]++;
        }
        std::stringstream text;
        for (const auto& layer : expected) {
            for (int s : layer) {
                text << s << ' ';
            }
            text << '\n';
        }
        CHECK(maps[0] == text.str());
    }
}
