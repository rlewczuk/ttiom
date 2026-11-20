// SPDX-License-Identifier: Apache-2.0

// The reader tests' temp directory under TMPDIR and the fake sysfs tree.

#pragma once

#include <doctest/doctest.h>
#include <stdlib.h>  // mkdtemp
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <sys/types.h>

#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>

namespace ttiom::test::reader {

// A per-case directory under TMPDIR, removed at the end of the case.
struct TempDir {
    std::filesystem::path path;
    TempDir() {
        std::string tmpl = (std::filesystem::temp_directory_path() / "ttiom-reader-XXXXXX").string();
        REQUIRE(mkdtemp(tmpl.data()) != nullptr);
        path = tmpl;
    }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

// <sysfs>/dev/block/<dev> -> a fake disk directory (a partition of <disk> when partition is set).
inline void map_dev(const std::filesystem::path& sysfs, dev_t dev, const std::string& disk, bool partition) {
    std::filesystem::path dir = sysfs / "devices/virtual" / disk;
    if (partition) {
        dir /= disk + "p1";
        std::filesystem::create_directories(dir);
        std::ofstream(dir / "partition") << "1\n";
    } else {
        std::filesystem::create_directories(dir);
    }
    std::filesystem::create_directories(sysfs / "dev/block");
    std::filesystem::create_symlink(
        dir, sysfs / "dev/block" / (std::to_string(major(dev)) + ":" + std::to_string(minor(dev))));
}

inline dev_t dev_of(const std::filesystem::path& p) {
    struct stat st{};
    REQUIRE(::stat(p.c_str(), &st) == 0);
    return st.st_dev;
}

// The fake disk of map_dev gets sysfs's device/model and device/serial.
inline void set_identity(
    const std::filesystem::path& sysfs, const std::string& disk, const std::string& model, const std::string& serial) {
    const std::filesystem::path dir = sysfs / "devices/virtual" / disk / "device";
    std::filesystem::create_directories(dir);
    std::ofstream(dir / "model") << model << "  \n";
    std::ofstream(dir / "serial") << serial << "\n";
}

}  // namespace ttiom::test::reader
