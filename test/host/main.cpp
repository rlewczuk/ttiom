// SPDX-License-Identifier: Apache-2.0

// test_hostexp's main: the kernel suites exit 77 (ctest's skip) when the CPU lacks
// an instruction set the kernels need, e.g. under valgrind: the mxfp4* suites the MXFP4
// kernel's set, the others the IQ2_XS kernels'. The check runs here, in baseline code,
// before doctest runs a case that could raise SIGILL.

#define DOCTEST_CONFIG_IMPLEMENT
#include <doctest/doctest.h>

#include <cstring>
#include <iostream>

#include "host/cpu_features.hpp"
#include "test_times.hpp"

int main(int argc, char** argv) {
    namespace hd = ttiom::host::detail;
    bool pool_only = false;
    bool mxfp4 = false;
    for (int i = 1; i < argc; ++i) {
        pool_only = pool_only || std::strcmp(argv[i], "--test-suite=pool") == 0;
        mxfp4 = mxfp4 || std::strncmp(argv[i], "--test-suite=mxfp4", 18) == 0;
    }
    if (!pool_only) {
        const hd::CpuFeatures f = hd::detect_cpu_features();
        if (const char* missing = mxfp4 ? hd::missing_mxfp4_cpu_feature(f) : hd::missing_cpu_feature(f)) {
            std::cerr << "skipped: the CPU lacks " << missing << ", which the Host Variant kernels need\n";
            return 77;
        }
    }
    doctest::Context context(argc, argv);
    return context.run();
}
