// SPDX-License-Identifier: Apache-2.0

// The host side of ttiom/dense/device.hpp: CPU lists, masks and /proc/self/task.
// Internal; host tests include it to reach what open_device does around the device call.

#pragma once

#include <sched.h>
#include <sys/types.h>

#include <span>
#include <vector>

namespace ttiom::dense::detail {

// The mask of a CPU list. Throws std::invalid_argument for an entry < 0 or >= CPU_SETSIZE,
// and for an empty list unless allow_empty. Duplicates are allowed.
cpu_set_t cpu_set_from(std::span<const int> cpus, bool allow_empty);

// The thread ids in /proc/self/task, ascending.
std::vector<pid_t> task_ids();

// Sets the calling thread's mask to a CPU list for its lifetime, then restores the saved one.
// An empty list changes nothing. Throws like cpu_set_from (before any change), or
// std::system_error when the kernel rejects the mask.
class ScopedCallerCpus {
public:
    explicit ScopedCallerCpus(std::span<const int> cpus);
    ~ScopedCallerCpus();

    ScopedCallerCpus(const ScopedCallerCpus&) = delete;
    ScopedCallerCpus& operator=(const ScopedCallerCpus&) = delete;

private:
    bool active_ = false;
    cpu_set_t saved_;
};

}  // namespace ttiom::dense::detail
