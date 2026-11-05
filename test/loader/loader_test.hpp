// SPDX-License-Identifier: Apache-2.0

// What every test_loader source shares: the files make_fixtures.py wrote (the
// loader_fixtures setup) and their record.json.

#pragma once

#include <doctest/doctest.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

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

// /dev/shm/ttiom-loader-<pid>-<name>, a copy of fixture(relative) made on first use and removed when the process
// exits: for the cases whose thousands of O_DIRECT reads would otherwise wait on the fixtures' disk, shared by every
// checkout (002-ENGINE/TESTS-SLOW-UNDER-DATA2-IO). tmpfs takes O_DIRECT but not its alignment rule, so the grid case
// "with direct I/O" keeps alignment covered on the disk. ~8.6 MiB of RAM while test_loader runs.
inline const std::filesystem::path& shm_copy(const std::filesystem::path& relative) {
    struct Copy {
        std::filesystem::path path;
        Copy(std::filesystem::path to, const std::filesystem::path& from) : path(std::move(to)) {
            // An earlier process's copy, read-only like the fixture: copy_file cannot overwrite it.
            std::filesystem::remove(path);
            std::filesystem::copy_file(from, path);
        }
        Copy(const Copy&) = delete;
        Copy& operator=(const Copy&) = delete;
        ~Copy() {
            std::error_code ignored;
            std::filesystem::remove(path, ignored);
        }
    };
    static std::mutex mutex;
    static std::map<std::filesystem::path, Copy> copies;
    const std::lock_guard lock(mutex);
    auto it = copies.find(relative);
    if (it == copies.end()) {
        auto name = relative.generic_string();
        std::replace(name.begin(), name.end(), '/', '-');
        it = copies
                 .try_emplace(
                     relative, "/dev/shm/ttiom-loader-" + std::to_string(::getpid()) + "-" + name, fixture(relative))
                 .first;
    }
    return it->second.path;
}

// The process's writable copy of model/<name>, made on first use: a test may change it in
// place (ModelCopy links to it) and then restores it (restore), instead of copying the file.
// ~30 MiB once per process (the Pack, at least its 16 MiB D), on its first user.
inline std::filesystem::path scratch_file(const std::string& name) {
    const auto path = scratch_dir() / "linked" / name;
    if (!std::filesystem::exists(path)) {
        std::filesystem::create_directories(path.parent_path());
        std::filesystem::copy_file(fixture("model") / name, path);
        std::filesystem::permissions(path, std::filesystem::perms::owner_write, std::filesystem::perm_options::add);
    }
    return path;
}

// path back to the bytes and size of original, rewriting only the 4 KiB blocks that differ
// (docs/TESTING_MANUAL.md § Test disk writes). Called from destructors: it checks, never throws.
inline void restore(const std::filesystem::path& path, const std::filesystem::path& original) noexcept {
    constexpr std::size_t block = 4096;
    std::error_code error;
    const auto size = std::filesystem::file_size(original, error);
    std::ifstream from(original, std::ios::binary);
    std::fstream to(path, std::ios::binary | std::ios::in | std::ios::out);
    CHECK_MESSAGE((!error && from && to), "cannot restore ", path);
    if (error || !from || !to) {
        return;
    }
    std::vector<char> want(1U << 20);
    std::vector<char> have(want.size());
    for (std::uintmax_t at = 0; at < size; at += want.size()) {
        const auto n = static_cast<std::streamsize>(std::min<std::uintmax_t>(want.size(), size - at));
        from.read(want.data(), n);
        to.clear();
        to.seekg(static_cast<std::streamoff>(at));
        to.read(have.data(), n);
        const auto got = to.gcount();
        to.clear();
        for (std::streamsize b = 0; b < n; b += block) {
            const auto len = std::min<std::streamsize>(block, n - b);
            if (b + len > got || !std::equal(want.begin() + b, want.begin() + b + len, have.begin() + b)) {
                to.seekp(static_cast<std::streamoff>(at) + b);
                to.write(want.data() + b, len);
            }
        }
    }
    to.close();
    std::filesystem::resize_file(path, size, error);
    CHECK_MESSAGE((!error && !to.fail()), "cannot restore ", path);
}

}  // namespace ttiom::test::loader
