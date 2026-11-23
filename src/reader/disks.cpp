// SPDX-License-Identifier: Apache-2.0

#include "reader/disks.hpp"

#include <sys/stat.h>
#include <sys/sysmacros.h>

#include <cctype>
#include <cerrno>
#include <cstddef>
#include <cstring>
#include <iterator>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>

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

WholeDisk disk_for(
    const std::filesystem::path& path,
    const std::filesystem::path& sysfs,
    const std::function<std::string(const std::filesystem::path&)>& disk_of) {
    if (disk_of) {
        std::string name = disk_of(path);
        std::filesystem::path dir = sysfs / "block" / name;
        return {std::move(name), std::move(dir)};
    }
    return whole_disk(device_of(path), sysfs);
}

namespace {

bool is_root_complex(const std::string& c) {  // pci<dddd>:<bb>, hex digits
    if (c.size() != 10 || !c.starts_with("pci") || c[7] != ':') {
        return false;
    }
    for (std::size_t i = 3; i < c.size(); ++i) {
        if (i != 7 && std::isxdigit(static_cast<unsigned char>(c[i])) == 0) {
            return false;
        }
    }
    return true;
}

// The root complex and the first PCI function below it; empty if the path has no root complex followed by one.
std::pair<std::string, std::string> upstream(const std::filesystem::path& p) {
    for (auto it = p.begin(); it != p.end(); ++it) {
        if (is_root_complex(it->string())) {
            const auto next = std::next(it);
            if (next == p.end()) {
                return {};
            }
            return {it->string(), next->string()};
        }
    }
    return {};
}

}  // namespace

std::uint32_t card_links(const std::filesystem::path& drive, std::span<const std::filesystem::path> cards) {
    const auto d = upstream(drive);
    std::uint32_t bits = 0;
    if (d.first.empty()) {
        return bits;
    }
    for (std::size_t c = 0; c < cards.size() && c < 32; ++c) {
        if (upstream(cards[c]) == d) {
            bits |= std::uint32_t{1} << c;
        }
    }
    return bits;
}

}  // namespace ttiom::reader::detail
