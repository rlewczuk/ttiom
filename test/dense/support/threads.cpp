// SPDX-License-Identifier: Apache-2.0

#include "threads.hpp"

#include <sched.h>

#include <cerrno>
#include <fstream>
#include <string>
#include <system_error>

#include "dense/cpu_mask.hpp"

namespace ttiom::test::dense {

std::vector<ThreadInfo> list_threads() {
    std::vector<ThreadInfo> threads;
    for (const pid_t tid : ttiom::dense::detail::task_ids()) {
        ThreadInfo info{tid, {}, {}};
        std::ifstream comm("/proc/self/task/" + std::to_string(tid) + "/comm");
        if (!std::getline(comm, info.name)) {
            continue;  // the thread exited
        }
        cpu_set_t set;
        if (sched_getaffinity(tid, sizeof set, &set) != 0) {
            if (errno == ESRCH) {
                continue;
            }
            throw std::system_error(errno, std::generic_category(), "sched_getaffinity: tid " + std::to_string(tid));
        }
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
            if (CPU_ISSET(cpu, &set)) {
                info.cpus.push_back(cpu);
            }
        }
        threads.push_back(std::move(info));
    }
    return threads;
}

}  // namespace ttiom::test::dense
