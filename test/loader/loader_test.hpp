// SPDX-License-Identifier: Apache-2.0

// What every test_loader source shares: the files make_fixtures.py wrote (the
// loader_fixtures setup) and their record.json.

#pragma once

#include <unistd.h>

#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <system_error>

namespace ttiom::test::loader {

// A path under the fixture directory.
inline std::filesystem::path fixture(const std::filesystem::path& relative) {
    return std::filesystem::path(TTIOM_LOADER_FIXTURES) / relative;
}

// record.json, parsed once.
inline const nlohmann::json& record() {
    static const nlohmann::json parsed = [] {
        std::ifstream f(fixture("record.json"));
        if (!f) {
            throw std::runtime_error(fixture("record.json").string() + ": cannot open; run the loader_fixtures test");
        }
        return nlohmann::json::parse(f);
    }();
    return parsed;
}

// <fixtures>-scratch/<pid>/, made on first use and removed when the process exits.
// Outside the fixture directory, which loader_fixtures_deterministic compares while
// test_loader may be running.
inline const std::filesystem::path& scratch_dir() {
    struct Dir {
        std::filesystem::path path =
            std::filesystem::path(TTIOM_LOADER_FIXTURES "-scratch") / std::to_string(::getpid());
        Dir() { std::filesystem::create_directories(path); }
        Dir(const Dir&) = delete;
        Dir& operator=(const Dir&) = delete;
        ~Dir() {
            std::error_code ignored;
            std::filesystem::remove_all(path, ignored);
        }
    };
    static const Dir dir;
    return dir.path;
}

}  // namespace ttiom::test::loader
