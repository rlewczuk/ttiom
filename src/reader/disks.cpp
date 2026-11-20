// SPDX-License-Identifier: Apache-2.0

#include "reader/disks.hpp"

#include <sys/sysmacros.h>

#include <system_error>

namespace ttiom::reader::detail {

WholeDisk whole_disk(dev_t dev, const std::filesystem::path& sysfs) {
    const std::string id = std::to_string(major(dev)) + ":" + std::to_string(minor(dev));
    std::error_code ec;
    std::filesystem::path dir = std::filesystem::canonical(sysfs / "dev/block" / id, ec);
    if (ec) {
        return {"dev-" + id, {}};
    }
    if (std::filesystem::exists(dir / "partition", ec)) {
        dir = dir.parent_path();
    }
    return {dir.filename().string(), dir};
}

}  // namespace ttiom::reader::detail
