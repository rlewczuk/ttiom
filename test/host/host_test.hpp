// SPDX-License-Identifier: Apache-2.0

#pragma once

// Helpers shared by the test_hostexp suites.

#include <sched.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <span>
#include <vector>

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

// Whether a and b hold the same floats bit for bit: -0.0 differs from 0.0, a NaN equals the same NaN.
inline bool same_bits(std::span<const float> a, std::span<const float> b) {
    constexpr auto bits = [](float v) { return std::bit_cast<std::uint32_t>(v); };
    return std::ranges::equal(a, b, {}, bits, bits);
}

}  // namespace ttiom::test::host
