// SPDX-License-Identifier: Apache-2.0

#pragma once

// Helpers shared by the test_hostexp suites.

#include <sched.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include "host/kernels.hpp"
#include "ttiom/host/thread_pool.hpp"

namespace ttiom::test::host {

// The CPUs of the process's affinity, in ascending order.
inline std::vector<int> allowed_cpus() {
    cpu_set_t set;
    CPU_ZERO(&set);
    sched_getaffinity(0, sizeof set, &set);
    std::vector<int> cpus;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (CPU_ISSET(cpu, &set)) {
            cpus.push_back(cpu);
        }
    }
    return cpus;
}

// The first n CPUs of the affinity (fewer if it has fewer).
inline std::vector<int> first_cpus(std::size_t n) {
    auto cpus = allowed_cpus();
    if (cpus.size() > n) {
        cpus.resize(n);
    }
    return cpus;
}

// A pool of n unpinned workers (fewer if the affinity has fewer) over every allowed CPU. The tests of kernel results
// use it: pinned to the first CPUs, which every checkout's tests and pinned benchmarks share, a worker preempted on
// its CPU stalls the job's phase barrier under CPU load. Pinning is tested in test_thread_pool.cpp.
inline ttiom::host::ThreadPoolOptions pool_options(std::size_t n, int spin_us = 2000, int jitter_us = 0) {
    auto cpus = allowed_cpus();
    const auto workers = static_cast<int>(std::min(n, cpus.size()));
    return {.cpus = std::move(cpus), .spin_us = spin_us, .test_jitter_us = jitter_us, .unpinned = workers};
}

// Whether a and b hold the same floats bit for bit: -0.0 differs from 0.0, a NaN equals the same NaN.
inline bool same_bits(std::span<const float> a, std::span<const float> b) {
    constexpr auto bits = [](float v) { return std::bit_cast<std::uint32_t>(v); };
    return std::ranges::equal(a, b, {}, bits, bits);
}

// The vec_dot path runs ggml's AVX2 vec_dots while this object lives (the reference of
// the own kernels' bit-identity tests). Not thread-safe; no matmul_rows may run meanwhile.
class ScopedGgmlVecDots {
public:
    ScopedGgmlVecDots() { ttiom::host::detail::force_ggml_vec_dots(true); }
    ~ScopedGgmlVecDots() { ttiom::host::detail::force_ggml_vec_dots(false); }
    ScopedGgmlVecDots(const ScopedGgmlVecDots&) = delete;
    ScopedGgmlVecDots& operator=(const ScopedGgmlVecDots&) = delete;
};

// Every expert takes the given path while this object lives (tests of each path whatever
// tiled_min_rows is). Not thread-safe; no matmul_rows may run meanwhile.
class ScopedPath {
public:
    explicit ScopedPath(ttiom::host::detail::Path p) { ttiom::host::detail::force_path(p); }
    ~ScopedPath() { ttiom::host::detail::force_path(ttiom::host::detail::Path::by_rows); }
    ScopedPath(const ScopedPath&) = delete;
    ScopedPath& operator=(const ScopedPath&) = delete;
};

}  // namespace ttiom::test::host
