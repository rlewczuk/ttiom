// SPDX-License-Identifier: Apache-2.0

#include "test_paths.hpp"

#include <cstdlib>
#include <stdexcept>
#include <string>

namespace ttiom::test {

std::filesystem::path require_path(std::string_view name) {
    const std::string option{name};
    const char* value = std::getenv(option.c_str());
    if (value == nullptr || *value == '\0') {
        throw std::runtime_error(option + " is not set; see README \"Path options\"");
    }
    return value;
}

}  // namespace ttiom::test
