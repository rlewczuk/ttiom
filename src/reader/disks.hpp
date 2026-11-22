// SPDX-License-Identifier: Apache-2.0

// Whole disks from a file's st_dev (docs/architecture.md § 10.4, decision 9). Internal; the host tests include it.

#pragma once

#include <sys/types.h>

#include <filesystem>
#include <functional>
#include <string>

namespace ttiom::reader::detail {

struct WholeDisk {
    std::string name;                 // "nvme0n1"; "dev-MAJ:MIN" without a block device
    std::filesystem::path sysfs_dir;  // the disk's sysfs directory; empty without a block device
};

// <sysfs>/dev/block/MAJ:MIN resolved; a partition (it has a `partition` file) gives its parent disk. A device-mapper
// or md device is its own disk.
WholeDisk whole_disk(dev_t dev, const std::filesystem::path& sysfs);

// stat(2)'s st_dev; throws std::runtime_error naming the path.
dev_t device_of(const std::filesystem::path&);

// The whole disk of a file: with disk_of set (ReaderFiles::disk_of, a test seam), {disk_of(path),
// <sysfs>/block/<name>}; else whole_disk(device_of(path), sysfs), which follows a symlink to its target's disk.
WholeDisk disk_for(
    const std::filesystem::path& path,
    const std::filesystem::path& sysfs,
    const std::function<std::string(const std::filesystem::path&)>& disk_of);

}  // namespace ttiom::reader::detail
