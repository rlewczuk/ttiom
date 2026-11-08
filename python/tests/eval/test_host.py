# SPDX-License-Identifier: Apache-2.0
"""The host facts of summary.json from crafted procfs/sysfs files, and memlock_ok from crafted stderr events."""

from ttiom.eval import host
from ttiom.eval.runs import memlock_ok


def _device(root, name, vendor, speed="8.0 GT/s PCIe", width="16"):
    d = root / name
    d.mkdir(parents=True)
    (d / "vendor").write_text(f"{vendor}\n")
    (d / "current_link_speed").write_text(f"{speed}\n")
    (d / "current_link_width").write_text(f"{width}\n")


def test_pcie_link_of_the_tenstorrent_device(tmp_path):
    _device(tmp_path, "0000:00:01.0", "0x1022")  # sorts before it
    _device(tmp_path, "0000:01:00.0", "0x1e52", "16.0 GT/s PCIe", "4")
    _device(tmp_path, "0000:02:00.0", "0x10de")
    assert host.pcie_link(tmp_path) == ("16.0 GT/s PCIe", 4)


def test_pcie_link_without_one(tmp_path):
    _device(tmp_path, "0000:00:01.0", "0x1022")
    assert host.pcie_link(tmp_path) == (None, None)
    assert host.pcie_link(tmp_path / "missing") == (None, None)


def test_cpu_and_ram(tmp_path):
    cpuinfo = tmp_path / "cpuinfo"
    cpuinfo.write_text(
        "processor\t: 0\nvendor_id\t: AuthenticAMD\nmodel name\t: AMD Ryzen 9 9950X 16-Core Processor\n\n"
        "processor\t: 1\nmodel name\t: other\n"
    )
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:       196608000 kB\nMemFree:        1000 kB\n")
    assert host.cpu(cpuinfo) == "AMD Ryzen 9 9950X 16-Core Processor"
    assert host.ram_gib(meminfo) == round(196608000 / 2**20, 1)
    assert host.cpu(tmp_path / "missing") is None
    assert host.ram_gib(tmp_path / "missing") is None


def test_memlock_ok():
    config = {"type": "config", "config": {}}
    other = {"type": "warning", "code": "promotion_failed", "message": "x"}
    failed = {"type": "warning", "code": "memory_lock_failed", "message": "RLIMIT_MEMLOCK"}
    assert memlock_ok([config, other, {"type": "ready"}])
    assert memlock_ok([])
    assert not memlock_ok([config, other, failed])
    # the code alone is not enough: an error event with it is not the warning
    assert memlock_ok([{"type": "error", "code": "memory_lock_failed"}])
