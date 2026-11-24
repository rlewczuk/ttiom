// SPDX-License-Identifier: Apache-2.0
#pragma once

// The blow-up bounds of host_grammar and host_chat, CHECK(timer.seconds() < bound * time_scale()), are on this
// thread's CPU time (CpuTimer), not wall time: at load 87-106 on 16 physical cores the test thread waited for a core
// most of the time, and wall-clock bounds counted those waits (61-128 ms against 50 ms, 2-3 s against 1 s). A
// blow-up is the code's own work, so it still shows in full. The timed code must run on the calling thread: work of
// a thread it starts is not counted (src/grammar and src/chat start none).
//
// time_scale() is the factor for slower builds, which slow CPU time as much as wall time: bounds set for the plain
// build fail there, while a scaled bound still catches the exponential blow-up it is there for. Measured (wall time)
// 2026-11-24 on host_chat's 1 s grammar builds (plain ~58 ms): the ASan + UBSan build takes ~0.45-0.5 s at load 11,
// ~1.0-1.2 s at load 33 and up to 5.4 s while the load climbed past 24 to 50, so 20 keeps a margin of ~4x there.
// Plain build, CPU time, 2026-11-24: quiet (load 7, io full avg60 4.5) the parse-stack steps take <= 3.9 ms of 50,
// the 1 s builds <= 63 ms; at load 45-128 (cpu some avg10 up to 99 %; SMT and cache contention) <= 7.7 ms, <= 0.16 s.

#include <cstdlib>
#include <ctime>

namespace ttiom::test {

#if defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
#define TTIOM_TEST_TIME_SANITIZED 1
#endif
#endif
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
#define TTIOM_TEST_TIME_SANITIZED 1
#endif

// 20 under ASan or TSan, 50 under a test wrapper (valgrind, ~20-50x), 1 otherwise.
inline double time_scale() {
#if defined(TTIOM_TEST_TIME_SANITIZED)
    return 20.0;
#else
    const char* wrapper = std::getenv("TTIOM_TEST_WRAPPER");
    return wrapper != nullptr && *wrapper != '\0' ? 50.0 : 1.0;
#endif
}

// This thread's CPU time in seconds (CLOCK_THREAD_CPUTIME_ID).
inline double thread_cpu_seconds() {
    timespec t{};
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
    return static_cast<double>(t.tv_sec) + static_cast<double>(t.tv_nsec) * 1e-9;
}

// This thread's CPU time since construction.
struct CpuTimer {
    double start = thread_cpu_seconds();
    double seconds() const { return thread_cpu_seconds() - start; }
    double ms() const { return seconds() * 1000.0; }
};

}  // namespace ttiom::test
