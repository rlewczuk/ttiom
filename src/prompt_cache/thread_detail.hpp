// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <pthread.h>
#include <sched.h>

#include <thread>
#include <vector>

namespace ttiom::prompt_cache::detail {

// Names a just-started thread and pins it to cpus (empty: keeps the creator's mask), best effort and silent. Called
// from the creating thread, not inside the thread, so both hold once the constructor that starts it returns.
inline void name_and_pin(std::thread& t, const char* name, const std::vector<int>& cpus) {
    pthread_setname_np(t.native_handle(), name);
    if (cpus.empty()) {
        return;
    }
    cpu_set_t set;
    CPU_ZERO(&set);
    for (const int c : cpus) {
        if (c >= 0 && c < CPU_SETSIZE) {
            CPU_SET(c, &set);
        }
    }
    pthread_setaffinity_np(t.native_handle(), sizeof set, &set);
}

}  // namespace ttiom::prompt_cache::detail
