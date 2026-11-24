// SPDX-License-Identifier: Apache-2.0

#include "ttiom/reader/replicas.hpp"

#include <dirent.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <system_error>
#include <utility>

#include "reader/disks.hpp"
#include "reader/replica_check.hpp"
#include "ttiom/loader/io.hpp"
#include "ttiom/loader/model_dir.hpp"

namespace ttiom::reader {

namespace fs = std::filesystem;

namespace detail {

void check_copy(const fs::path& file, const CopyEntry& e) {
    const auto fail = [&](const std::string& why) {
        return std::runtime_error("replica " + file.string() + ": " + why);
    };
    std::error_code ec;
    const std::uint64_t size = fs::file_size(file, ec);
    if (ec) {
        throw fail("cannot open: " + ec.message());
    }
    if (size != e.size) {
        throw fail("size " + std::to_string(size) + " B, manifest " + std::to_string(e.size) + " B");
    }
    Checksum found;
    try {
        const io::DirectReader reader(file);
        io::AlignedBuffer buf;
        found = checksum(reader, 0, e.header_bytes, buf);
    } catch (const std::exception& x) {
        throw fail(std::string("cannot open: ") + x.what());
    }
    if (found != e.checksum) {
        throw fail(
            "header [0, " + std::to_string(e.header_bytes) + ") checksum " + found.hex() +
            " does not match the manifest's " + e.checksum.hex());
    }
}

}  // namespace detail

namespace {

constexpr std::array<const char*, 2> kNames = {"coded-pack.gguf", "host-pack.gguf"};

// The manifest's entry of each pack it lists; an entry's checksum covers the header, or the whole file.
std::array<std::optional<detail::CopyEntry>, 2> pack_entries(const nlohmann::json& manifest) {
    std::array<std::optional<detail::CopyEntry>, 2> out;
    for (const auto& f : manifest.at("files")) {
        for (std::size_t p = 0; p < kNames.size(); ++p) {
            if (f.at("name") == kNames[p]) {
                const auto size = f.at("size").get<std::uint64_t>();
                out[p] = detail::CopyEntry{
                    .name = kNames[p],
                    .size = size,
                    .checksum = Checksum::from_hex(f.at("checksum").get<std::string>()),
                    .header_bytes =
                        f.value("covers", "file") == "header" ? f.at("header_bytes").get<std::uint64_t>() : size};
            }
        }
    }
    return out;
}

void check_directory(const fs::path& dir) {
    DIR* d = ::opendir(dir.c_str());
    if (d == nullptr) {
        throw std::runtime_error("replica " + dir.string() + ": cannot open the directory: " + std::strerror(errno));
    }
    ::closedir(d);
}

}  // namespace

Replicas Replicas::open(
    const ModelDir& dir,
    std::span<const fs::path> dirs,
    const fs::path& sysfs,
    std::function<std::string(const fs::path&)> disk_of) {
    Replicas r;
    r.sysfs_ = sysfs;
    r.disk_of_ = std::move(disk_of);
    r.engram_ = dir.engram().path();
    const auto add = [&](Pack p, const fs::path& path) {
        std::string disk = detail::disk_for(path, r.sysfs_, r.disk_of_).name;
        auto& list = r.copies_[static_cast<std::size_t>(p)];
        if (std::none_of(list.begin(), list.end(), [&](const Copy& c) { return c.disk == disk; })) {
            list.push_back({.pack = p, .path = path, .disk = std::move(disk)});
        }
    };
    // The Model Directory's copies passed ModelDir::open's quick check.
    add(Pack::coded, dir.coded_pack().reader(0).path());
    if (dir.has_host_pack()) {
        add(Pack::host, dir.host_pack().reader(0).path());
    }
    const auto entries = pack_entries(dir.manifest());
    for (const fs::path& d : dirs) {
        check_directory(d);
        std::string listed;
        bool any = false;
        for (std::size_t p = 0; p < entries.size(); ++p) {
            const auto& entry = entries[p];
            if (!entry) {
                continue;  // not in the manifest: a file of that name in a Replica is ignored
            }
            listed += listed.empty() ? "" : ", ";
            listed += entry->name;
            const fs::path file = d / entry->name;
            std::error_code ec;
            if (!fs::exists(fs::symlink_status(file, ec))) {
                continue;
            }
            any = true;
            detail::check_copy(file, *entry);
            add(static_cast<Pack>(p), file);
        }
        if (!any) {
            throw std::runtime_error("replica " + d.string() + ": holds no pack the manifest lists (" + listed + ")");
        }
    }
    return r;
}

std::span<const Copy> Replicas::copies(Pack p) const { return copies_[static_cast<std::size_t>(p)]; }

ReaderFiles Replicas::files() const {
    ReaderFiles f;
    for (const Copy& c : copies_[0]) {
        f.coded.push_back(c.path);
    }
    for (const Copy& c : copies_[1]) {
        f.host.push_back(c.path);
    }
    f.engram = engram_;
    f.sysfs = sysfs_;
    f.disk_of = disk_of_;
    return f;
}

}  // namespace ttiom::reader
