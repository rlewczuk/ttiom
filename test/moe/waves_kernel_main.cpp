// SPDX-License-Identifier: Apache-2.0

// test_moe_waves_kernel's main: it exits 77 (ctest's skip) when the CPU lacks an instruction set the IQ2_XS or the
// MXFP4 kernel needs, checked here, in baseline code, before doctest runs a case that could raise SIGILL. doctest's
// implementation is compiled here, apart from the cases: in their file clang-analyzer reported NewDeleteLeaks inside
// doctest's String (a false positive of its small-string union) on the paths of their CHECKs and REQUIREs.

#define DOCTEST_CONFIG_IMPLEMENT
#include <doctest/doctest.h>

#include <iostream>

#include "host/cpu_features.hpp"
#include "test_times.hpp"

int main(int argc, char** argv) {
    namespace hd = ttiom::host::detail;
    if (const char* missing = hd::missing_cpu_feature(hd::detect_cpu_features())) {
        std::cerr << "skipped: the CPU lacks " << missing << ", which the IQ2_XS kernel needs\n";
        return 77;
    }
    if (const char* missing = hd::missing_mxfp4_cpu_feature(hd::detect_cpu_features())) {
        std::cerr << "skipped: the CPU lacks " << missing << ", which the MXFP4 kernel needs\n";
        return 77;
    }
    doctest::Context context(argc, argv);
    return context.run();
}
