// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ttiom {

// Errors about files and their contents (I/O, structure, checks). A caller bug,
// such as a range past the end of a file, is std::out_of_range instead.
class LoadError : public std::runtime_error {
public:
    explicit LoadError(const std::string& what) : std::runtime_error(what) {}
    // what(): "<file>: <reason>"
    LoadError(const std::filesystem::path& file, std::string_view reason) :
        std::runtime_error(file.string() + ": " + std::string(reason)) {}
};

}  // namespace ttiom
