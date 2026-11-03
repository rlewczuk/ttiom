// SPDX-License-Identifier: Apache-2.0

// docs/architecture.md § 2's two thread assumptions on the installed build: the only threads
// before the first are the libraries' load-time threads, and tt-metal creates all its threads
// inside the open (Experiments E10, E11). One test case, run as ENGINE starts: move the other
// threads, open with the caller pinned, warm up what tt-metal starts lazily. This binary never
// uses the fixture: the open is part of the test.

#include <doctest/doctest.h>
#include <sched.h>
#include <unistd.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <set>
#include <string>
#include <vector>

#include <tt-metalium/mesh_command_queue.hpp>
#include <tt-metalium/mesh_event.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/trace.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <ttnn/types.hpp>

#include "threads.hpp"
#include "ttiom/dense/device.hpp"

using ttiom::test::dense::list_threads;
using ttiom::test::dense::ThreadInfo;

namespace {

std::vector<int> caller_cpus() {
    cpu_set_t set;
    REQUIRE(sched_getaffinity(0, sizeof set, &set) == 0);
    std::vector<int> cpus;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (CPU_ISSET(cpu, &set)) {
            cpus.push_back(cpu);
        }
    }
    return cpus;
}

void pin_caller(int cpu) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    REQUIRE(sched_setaffinity(0, sizeof set, &set) == 0);
}

// "0-3,8" for an ascending list.
std::string cpu_list(const std::vector<int>& cpus) {
    std::string out;
    for (std::size_t i = 0; i < cpus.size();) {
        std::size_t j = i;
        while (j + 1 < cpus.size() && cpus[j + 1] == cpus[j] + 1) {
            ++j;
        }
        out += (out.empty() ? "" : ",") + std::to_string(cpus[i]);
        if (j > i) {
            out += "-" + std::to_string(cpus[j]);
        }
        i = j + 1;
    }
    return out;
}

std::string describe(const ThreadInfo& t) {
    return "tid " + std::to_string(t.tid) + " name '" + t.name + "' CPUs " + cpu_list(t.cpus);
}

void print_threads(const char* title, const std::vector<ThreadInfo>& threads) {
    std::printf("%s: %zu\n", title, threads.size());
    for (const auto& t : threads) {
        std::printf("  %s\n", describe(t).c_str());
    }
    std::fflush(stdout);
}

std::vector<ThreadInfo> new_threads(const std::vector<ThreadInfo>& now, const std::vector<ThreadInfo>& before) {
    std::set<pid_t> old;
    for (const auto& t : before) {
        old.insert(t.tid);
    }
    std::vector<ThreadInfo> fresh;
    for (const auto& t : now) {
        if (!old.contains(t.tid)) {
            fresh.push_back(t);
        }
    }
    return fresh;
}

// Every thread but the caller has a mask within `aux`; a failure lists the offenders.
void expect_within(const char* when, const std::vector<int>& aux, const std::vector<ThreadInfo>& threads) {
    const std::set<int> allowed(aux.begin(), aux.end());
    std::string offenders;
    for (const auto& t : threads) {
        if (t.tid == gettid()) {
            continue;
        }
        for (const int cpu : t.cpus) {
            if (!allowed.contains(cpu)) {
                offenders += "\n  " + describe(t);
                break;
            }
        }
    }
    INFO(when, ": threads outside CPUs ", cpu_list(aux), ":", offenders);
    CHECK(offenders.empty());
}

tt::tt_metal::TensorSpec tile_spec(std::uint32_t rows, std::uint32_t cols) {
    return tt::tt_metal::TensorSpec(
        ttnn::Shape(std::array<std::uint32_t, 2>{rows, cols}),
        tt::tt_metal::TensorLayout(
            ttnn::DataType::BFLOAT16, tt::tt_metal::PageConfig(ttnn::Layout::TILE), tt::tt_metal::MemoryConfig{}));
}

// The calls that may start tt-metal threads lazily (docs/architecture.md §§ 2, 5.3, 6): a JIT
// compile, a blocking readback on CQ0, a CQ1 write that CQ0 waits on through a device-only
// event, and a trace capture and replay. Every tensor is allocated before the capture.
void warm_up(ttnn::MeshDevice& mesh) {
    // Small integers are exact in BFLOAT16, so products compare exactly.
    constexpr std::uint32_t rows = 64;
    constexpr std::uint32_t cols = 96;  // a shape and an op the fixture test does not use
    const auto spec = tile_spec(rows, cols);
    auto values = [&](int mod, float offset) {
        std::vector<float> v(std::size_t{rows} * cols);
        for (std::size_t i = 0; i < v.size(); ++i) {
            v[i] = static_cast<float>(static_cast<int>(i) % mod) + offset;
        }
        return v;
    };
    auto check_product = [](const std::vector<float>& got, const std::vector<float>& a, const std::vector<float>& b) {
        REQUIRE(got.size() == a.size());
        int wrong = 0;
        for (std::size_t i = 0; i < got.size(); ++i) {
            wrong += got[i] != a[i] * b[i] ? 1 : 0;
        }
        CHECK(wrong == 0);
    };

    const auto a0 = values(7, 0.0f);
    const auto b0 = values(5, -2.0f);
    ttnn::Tensor a = ttnn::Tensor::from_vector(a0, spec, &mesh);
    ttnn::Tensor b = ttnn::Tensor::from_vector(b0, spec, &mesh);
    ttnn::Tensor out = ttnn::create_device_tensor(spec, &mesh);
    auto op = [&] { ttnn::multiply(a, b, std::nullopt, std::nullopt, out); };

    op();                                           // JIT compile
    check_product(out.to_vector<float>(), a0, b0);  // blocking readback on CQ0

    // A CQ1 write that CQ0 waits on through a device-only event (E10's pattern).
    const tt::tt_metal::TensorSpec raw_spec(
        ttnn::Shape(std::array<std::uint32_t, 2>{32, 256}),
        tt::tt_metal::TensorLayout(
            ttnn::DataType::UINT32, tt::tt_metal::PageConfig(ttnn::Layout::ROW_MAJOR), tt::tt_metal::MemoryConfig{}));
    ttnn::Tensor slot = ttnn::create_device_tensor(raw_spec, &mesh);
    std::vector<std::byte> bytes(std::size_t{32} * 256 * sizeof(std::uint32_t));
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        bytes[i] = static_cast<std::byte>((i * 37 + 11) & 0xff);
    }
    auto& cq0 = mesh.mesh_command_queue(0);
    auto& cq1 = mesh.mesh_command_queue(1);
    ttnn::copy_to_device(cq1, bytes.data(), slot);
    const auto ready = cq1.enqueue_record_event();
    cq0.enqueue_wait_for_event(ready);
    std::vector<std::byte> back(bytes.size());
    ttnn::copy_to_host(cq0, slot, back.data(), std::nullopt, true);
    CHECK(back == bytes);

    const auto trace = ttnn::operations::trace::begin_trace_capture(&mesh, ttnn::QueueId(0));
    op();
    ttnn::operations::trace::end_trace_capture(&mesh, trace, ttnn::QueueId(0));
    const auto a1 = values(9, 1.0f);
    ttnn::copy_to_device(ttnn::Tensor::from_vector(a1, spec), a, ttnn::QueueId(0));
    ttnn::operations::trace::execute_trace(&mesh, trace, ttnn::QueueId(0), false);
    check_product(out.to_vector<float>(), a1, b0);
    ttnn::operations::trace::release_trace(&mesh, trace);
}

}  // namespace

TEST_CASE("tt-metal's threads and the load-time threads stay on aux") {
    // 1. CPU sets from the start mask: step its lowest CPU, aux its upper half (the SMT siblings here).
    const std::vector<int> start = caller_cpus();
    if (start.size() < 4) {
        FAIL("the process has ", start.size(), " CPUs (", cpu_list(start), "); the test needs at least 4");
    }
    const int step = start.front();
    const std::vector<int> aux(start.begin() + static_cast<std::ptrdiff_t>(start.size() / 2), start.end());
    std::printf("step CPU %d, aux CPUs %s\n", step, cpu_list(aux).c_str());

    // 2. The threads from before the first: moved to aux as ENGINE does at startup.
    print_threads("threads at start", list_threads());
    ttiom::dense::move_other_threads(aux);
    expect_within("after move_other_threads", aux, list_threads());

    // 3. The open, with the caller pinned to step as the Step Thread is.
    pin_caller(step);
    const auto before_open = list_threads();
    ttiom::dense::DeviceConfig config;
    config.metal_thread_cpus = aux;
    auto mesh = ttiom::dense::open_device(config);
    CHECK(caller_cpus() == std::vector<int>{step});
    const auto after_open = list_threads();
    expect_within("after open_device", aux, after_open);
    std::printf("threads the open created: %zu\n", new_threads(after_open, before_open).size());

    // 4. What tt-metal starts lazily.
    warm_up(*mesh);
    const auto after_warm_up = list_threads();
    expect_within("after the warm-up", aux, after_warm_up);
    print_threads("threads new since the open (expected none)", new_threads(after_warm_up, after_open));

    mesh.reset();
}
