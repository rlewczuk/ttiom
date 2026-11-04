// SPDX-License-Identifier: Apache-2.0

#pragma once

// Helpers shared by the test_hostexp suites.

#include <sched.h>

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

}  // namespace ttiom::test::host
