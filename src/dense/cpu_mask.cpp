// SPDX-License-Identifier: Apache-2.0

#include "dense/cpu_mask.hpp"

#include <dirent.h>
#include <pthread.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>

#include "ttiom/dense/device.hpp"

namespace ttiom::dense {

namespace detail {

cpu_set_t cpu_set_from(std::span<const int> cpus, bool allow_empty) {
    if (cpus.empty() && !allow_empty) {
        throw std::invalid_argument("CPU list is empty");
    }
    cpu_set_t set;
    CPU_ZERO(&set);
    for (const int cpu : cpus) {
        if (cpu < 0 || cpu >= CPU_SETSIZE) {
            throw std::invalid_argument(
                "CPU " + std::to_string(cpu) + " is out of range [0, " + std::to_string(CPU_SETSIZE) + ")");
        }
        CPU_SET(cpu, &set);
    }
    return set;
}

void name_and_pin(std::thread& t, const char* name, std::span<const int> cpus) noexcept {
    (void)pthread_setname_np(t.native_handle(), name);
    if (cpus.empty()) {
        return;
    }
    cpu_set_t set;
    CPU_ZERO(&set);
    for (const int cpu : cpus) {
        if (cpu >= 0 && cpu < CPU_SETSIZE) {
            CPU_SET(cpu, &set);
        }
    }
    (void)pthread_setaffinity_np(t.native_handle(), sizeof set, &set);
}

std::vector<pid_t> task_ids() {
    const std::unique_ptr<DIR, int (*)(DIR*)> dir(opendir("/proc/self/task"), closedir);
    if (!dir) {
        throw std::system_error(errno, std::generic_category(), "opendir /proc/self/task");
    }
    std::vector<pid_t> tids;
    while (const dirent* entry = readdir(dir.get())) {
        if (entry->d_name[0] != '.') {
            tids.push_back(static_cast<pid_t>(std::stol(entry->d_name)));
        }
    }
    std::sort(tids.begin(), tids.end());
    return tids;
}

ScopedCallerCpus::ScopedCallerCpus(std::span<const int> cpus) {
    const cpu_set_t set = cpu_set_from(cpus, true);
    if (cpus.empty()) {
        return;
    }
    if (sched_getaffinity(0, sizeof saved_, &saved_) != 0) {
        throw std::system_error(errno, std::generic_category(), "sched_getaffinity: caller");
    }
    if (sched_setaffinity(0, sizeof set, &set) != 0) {
        throw std::system_error(errno, std::generic_category(), "sched_setaffinity: caller");
    }
    active_ = true;
}

ScopedCallerCpus::~ScopedCallerCpus() {
    if (active_) {
        sched_setaffinity(0, sizeof saved_, &saved_);  // the saved mask was valid; nothing to do on failure
    }
}

}  // namespace detail

namespace {

[[noreturn]] void throw_errno(const char* function, pid_t tid) {
    throw std::system_error(errno, std::generic_category(), std::string(function) + ": tid " + std::to_string(tid));
}

}  // namespace

void move_other_threads(std::span<const int> cpus) {
    const cpu_set_t target = detail::cpu_set_from(cpus, false);
    // The kernel keeps only the allowed CPUs of a mask, so a moved thread may read back less than
    // `target`; threads it creates inherit that mask, which counts as moved too.
    cpu_set_t applied = target;
    const pid_t self = gettid();
    // Until a pass changes nothing: a thread started meanwhile by a thread not yet moved is
    // caught by the next pass, and one started by a moved thread already has the mask.
    for (bool changed = true; changed;) {
        changed = false;
        for (const pid_t tid : detail::task_ids()) {
            if (tid == self) {
                continue;
            }
            cpu_set_t current;
            if (sched_getaffinity(tid, sizeof current, &current) != 0) {
                if (errno == ESRCH) {
                    continue;  // the thread exited
                }
                throw_errno("sched_getaffinity", tid);
            }
            if (CPU_EQUAL(&current, &target) || CPU_EQUAL(&current, &applied)) {
                continue;
            }
            if (sched_setaffinity(tid, sizeof target, &target) != 0) {
                if (errno == ESRCH) {
                    continue;
                }
                throw_errno("sched_setaffinity", tid);
            }
            if (sched_getaffinity(tid, sizeof applied, &applied) != 0) {
                applied = target;  // the thread exited after the move
            }
            changed = true;
        }
    }
}

}  // namespace ttiom::dense
