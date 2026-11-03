// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <sys/types.h>

#include <string>
#include <vector>

namespace ttiom::test::dense {

struct ThreadInfo {
    pid_t tid;
    std::string name;
    std::vector<int> cpus;  // its sched_getaffinity mask, ascending
};

// Every thread of this process, from /proc/self/task; a thread that exits while it is read is left out.
std::vector<ThreadInfo> list_threads();

}  // namespace ttiom::test::dense
