// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <filesystem>
#include <string_view>

namespace ttiom::test {

// The path option `name` (e.g. "TTIOM_MODEL_DIR") from the environment, which
// ctest fills from the CMake cache. Throws std::runtime_error naming the option
// when it is unset or empty. The path is not checked to exist.
std::filesystem::path require_path(std::string_view name);

}  // namespace ttiom::test
