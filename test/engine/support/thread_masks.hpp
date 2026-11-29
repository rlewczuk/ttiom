// SPDX-License-Identifier: Apache-2.0

// The CPU masks of a process's threads, from /proc: the engine's thread placement checks (docs/engine.md § Startup).

#pragma once

#include <sys/types.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>
#include <vector>

#include "ttiom/host/thread_pool.hpp"

namespace ttiom::test::engine {

struct ThreadMask {
    pid_t tid;
    std::string name;
    std::vector<int> cpus;  // ascending
};

// Cpus_allowed_list of every thread of pid.
inline std::vector<ThreadMask> thread_masks(pid_t pid) {
    std::vector<ThreadMask> r;
    const std::filesystem::path task = "/proc/" + std::to_string(pid) + "/task";
    std::error_code ec;
    for (const auto& e : std::filesystem::directory_iterator(task, ec)) {
        std::ifstream f(e.path() / "status");
        ThreadMask m{.tid = static_cast<pid_t>(std::stol(e.path().filename().string())), .name = {}, .cpus = {}};
        std::string line;
        while (std::getline(f, line)) {
            if (line.starts_with("Name:")) {
                m.name = line.substr(line.find_first_not_of(" \t", 5));
            } else if (line.starts_with("Cpus_allowed_list:")) {
                m.cpus = ttiom::host::parse_cpu_list(line.substr(18));
                std::sort(m.cpus.begin(), m.cpus.end());
            }
        }
        if (!m.cpus.empty()) {  // a thread that exited while listed has no status
            r.push_back(m);
        }
    }
    return r;
}

}  // namespace ttiom::test::engine
