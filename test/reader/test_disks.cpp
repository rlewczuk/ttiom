// SPDX-License-Identifier: Apache-2.0

// reader::detail::whole_disk on a fake sysfs tree (spec § Drives and pools), disk_for with and without disk_of, and
// card_links on this machine's resolved paths (005-SSD-STREAMING/HOST-TIER/REPLICAS/SHARED-LINK § Flag).

#include <doctest/doctest.h>
#include <sys/sysmacros.h>

#include <filesystem>
#include <fstream>
#include <vector>

#include "reader/disks.hpp"
#include "reader_test.hpp"

namespace fs = std::filesystem;
using ttiom::reader::detail::card_links;
using ttiom::reader::detail::disk_for;
using ttiom::reader::detail::whole_disk;

namespace {

// <sysfs>/devices/<disk> with partitions <disk>p<n> (each with a partition file), and the dev/block links.
void add_disk(const fs::path& sysfs, const std::string& disk, unsigned major, unsigned minor, int partitions) {
    const fs::path dir = sysfs / "devices/pci0000:00/nvme" / disk;
    fs::create_directories(dir);
    fs::create_directories(sysfs / "dev/block");
    fs::create_symlink(dir, sysfs / "dev/block" / (std::to_string(major) + ":" + std::to_string(minor)));
    for (int p = 1; p <= partitions; ++p) {
        const fs::path part = dir / (disk + "p" + std::to_string(p));
        fs::create_directories(part);
        std::ofstream(part / "partition") << p << '\n';
        fs::create_symlink(part, sysfs / "dev/block" / (std::to_string(major) + ":" + std::to_string(minor + p)));
    }
}

}  // namespace

TEST_SUITE("reader") {
    TEST_CASE("disks: partitions share their disk, disks differ, no block device gives dev-MAJ:MIN") {
        ttiom::test::reader::TempDir tmp;
        const fs::path sysfs = tmp.path / "sys";
        add_disk(sysfs, "nvme0n1", 259, 0, 2);
        add_disk(sysfs, "nvme1n1", 259, 4, 0);

        const auto p1 = whole_disk(makedev(259, 1), sysfs);
        const auto p2 = whole_disk(makedev(259, 2), sysfs);
        const auto disk = whole_disk(makedev(259, 0), sysfs);
        CHECK(p1.name == "nvme0n1");
        CHECK(p2.name == "nvme0n1");
        CHECK(disk.name == "nvme0n1");
        CHECK(p1.sysfs_dir == fs::canonical(sysfs / "devices/pci0000:00/nvme/nvme0n1"));
        CHECK(p1.sysfs_dir == p2.sysfs_dir);

        const auto other = whole_disk(makedev(259, 4), sysfs);
        CHECK(other.name == "nvme1n1");
        CHECK(other.sysfs_dir != p1.sysfs_dir);

        const auto tmpfs = whole_disk(makedev(0, 45), sysfs);
        CHECK(tmpfs.name == "dev-0:45");
        CHECK(tmpfs.sysfs_dir.empty());
    }

    TEST_CASE("disks: disk_for takes disk_of's name and <sysfs>/block/<name>; without it, the disk of st_dev") {
        ttiom::test::reader::TempDir tmp;
        const fs::path sysfs = tmp.path / "sys";
        const fs::path file = tmp.path / "f.bin";
        std::ofstream(file) << "x";
        const auto faked =
            disk_for(file, sysfs, [](const fs::path& p) { return p.filename() == "f.bin" ? "fake1n1" : ""; });
        CHECK(faked.name == "fake1n1");
        CHECK(faked.sysfs_dir == sysfs / "block/fake1n1");

        ttiom::test::reader::map_dev(sysfs, ttiom::test::reader::dev_of(file), "nvme9n1", true);
        const auto real = disk_for(file, sysfs, {});
        CHECK(real.name == "nvme9n1");
        CHECK(real.sysfs_dir == fs::canonical(sysfs / "devices/virtual/nvme9n1"));
    }

    TEST_CASE("disks: card_links sets bit c when the drive and card c share the first PCI function below the root") {
        const fs::path nvme2 = "/sys/devices/pci0000:00/0000:00:02.1/0000:04:00.0/0000:05:00.0/0000:06:00.0/nvme/nvme2";
        const fs::path nvme0 = "/sys/devices/pci0000:00/0000:00:01.4/0000:02:00.0/nvme/nvme0";
        const fs::path nvme1 = "/sys/devices/pci0000:00/0000:00:01.5/0000:03:00.0/nvme/nvme1";
        const fs::path card =
            "/sys/devices/pci0000:00/0000:00:02.1/0000:04:00.0/0000:05:08.0/0000:0b:00.0/0000:0c:08.0/0000:11:00.0";
        const std::vector<fs::path> one{card};
        CHECK(card_links(nvme2, one) == 1);
        CHECK(card_links(nvme0, one) == 0);
        CHECK(card_links(nvme1, one) == 0);
        CHECK(card_links(nvme2, std::vector<fs::path>{fs::path{}}) == 0);
        CHECK(card_links(nvme2, {}) == 0);
        CHECK(card_links(nvme2, std::vector<fs::path>{nvme0.parent_path().parent_path(), card}) == 2);
        const fs::path other_root = "/sys/devices/pci0000:40/0000:00:02.1/0000:41:00.0/nvme/nvme3";
        CHECK(card_links(other_root, one) == 0);
        CHECK(card_links({}, one) == 0);
    }
}
