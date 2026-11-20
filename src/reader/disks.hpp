// SPDX-License-Identifier: Apache-2.0

// Whole disks from a file's st_dev (docs/architecture.md § 10.4, decision 9). Internal; the host tests include it.

#pragma once

#include <sys/types.h>

#include <filesystem>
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

}  // namespace ttiom::reader::detail
