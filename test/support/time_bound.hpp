// SPDX-License-Identifier: Apache-2.0
#pragma once

// The factor for a test's wall-clock bound, CHECK(s < bound * time_scale()): bounds set for the plain build fail in
// a slower build under load, while a scaled bound still catches the exponential blow-up it is there for. Measured
// 2026-11-24 on host_chat's 1 s grammar builds (plain ~58 ms): the ASan + UBSan build takes ~0.45-0.5 s at load 11,
// ~1.0-1.2 s at load 33 and up to 5.4 s while the load climbed past 24 to 50, so 20 keeps a margin of ~4x there.

#include <cstdlib>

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

}  // namespace ttiom::test
