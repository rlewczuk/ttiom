// SPDX-License-Identifier: Apache-2.0

#include "reader/disks.hpp"

#include <sys/stat.h>
#include <sys/sysmacros.h>

#include <cerrno>
#include <cstring>
#include <stdexcept>
#include <string>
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

dev_t device_of(const std::filesystem::path& path) {
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0) {
        throw std::runtime_error(path.string() + ": cannot stat: " + std::strerror(errno));
    }
    return st.st_dev;
}

}  // namespace ttiom::reader::detail
