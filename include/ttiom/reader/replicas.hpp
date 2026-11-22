// SPDX-License-Identifier: Apache-2.0

// The Replicas (docs/architecture.md § 10.4): the pack copies the Reader reads, the Model Directory's and those in the
// reader.replica_dirs directories, checked at step `reader` and kept one per whole disk.

#pragma once

#include <array>
#include <filesystem>
#include <functional>
#include <span>
#include <string>
#include <vector>

#include "ttiom/reader/reader.hpp"

namespace ttiom {
class ModelDir;
}

namespace ttiom::reader {

struct Copy {
    Pack pack;
    std::filesystem::path path;  // as listed (a symlink stays a symlink)
    std::string disk;            // the whole-disk name (Reader::disk)
};

class Replicas {
public:
    // Checks each directory in order, the first failure throwing std::runtime_error("replica <file or directory>:
    // <why>"): it must open and hold at least one pack the manifest lists (coded-pack.gguf, host-pack.gguf when
    // listed); each such pack must have the manifest's size and header checksum. A copy on a disk that already has
    // one is checked, then left out. The disk is disk_of(path) (a test seam, ReaderFiles::disk_of) or the disk of
    // stat(path), which follows a symlink.
    static Replicas open(
        const ModelDir&,
        std::span<const std::filesystem::path> dirs,
        const std::filesystem::path& sysfs = "/sys",
        std::function<std::string(const std::filesystem::path&)> disk_of = {});

    std::span<const Copy> copies(Pack) const;  // the used ones: the Model Directory's first, then dirs in order
    ReaderFiles files() const;                 // copies(coded/host), engram.gguf, sysfs, disk_of

private:
    std::array<std::vector<Copy>, 2> copies_;
    std::filesystem::path engram_, sysfs_;
    std::function<std::string(const std::filesystem::path&)> disk_of_;
};

}  // namespace ttiom::reader
