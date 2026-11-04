// SPDX-License-Identifier: Apache-2.0

// test_hostexp's main: the kernel suites exit 77 (ctest's skip) when the CPU lacks
// an instruction set the kernels need, e.g. under valgrind. The check runs here, in
// baseline code, before doctest runs a case that could raise SIGILL.

#define DOCTEST_CONFIG_IMPLEMENT
#include <doctest/doctest.h>

#include <cstring>
#include <iostream>

#include "host/cpu_features.hpp"
#include "test_times.hpp"

int main(int argc, char** argv) {
    bool pool_only = false;
    for (int i = 1; i < argc; ++i) {
        pool_only = pool_only || std::strcmp(argv[i], "--test-suite=pool") == 0;
    }
    if (!pool_only) {
        if (const char* missing =
                ttiom::host::detail::missing_cpu_feature(ttiom::host::detail::detect_cpu_features())) {
            std::cerr << "skipped: the CPU lacks " << missing << ", which the Host Variant kernels need\n";
            return 77;
        }
    }
    doctest::Context context(argc, argv);
    return context.run();
}
