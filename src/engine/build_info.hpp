// SPDX-License-Identifier: Apache-2.0

#pragma once

namespace ttiom::engine::detail {

// What the build recorded for the config event (cmake/TtiomBuildInfo.cmake writes the definition).
struct BuildInfo {
    const char* version;          // PROJECT_VERSION
    const char* ttiom_commit;     // git rev-parse HEAD, or "unknown"
    bool ttiom_dirty;             // tracked files changed
    const char* tt_metal_commit;  // the installed tt-metalium package's hash, or "unknown"
};

BuildInfo build_info();

}  // namespace ttiom::engine::detail
