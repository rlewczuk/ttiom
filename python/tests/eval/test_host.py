# SPDX-License-Identifier: Apache-2.0
"""The host facts of summary.json from crafted procfs/sysfs files, and memlock_ok from crafted config events."""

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
    def config(lock):
        return {"type": "config", "config": {"memory.lock_host_variants": lock, "sessions": 1}}

    assert memlock_ok(config(True))
    assert not memlock_ok(config(False))
    assert not memlock_ok({"type": "config", "config": {}})
    assert not memlock_ok({})


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def test_load1_and_io_full(tmp_path):
    _write(tmp_path / "loadavg", "15.99 12.00 10.50 3/1200 4242\n")
    _write(
        tmp_path / "pressure" / "io",
        "some avg10=7.00 avg60=6.00 avg300=1.00 total=100\nfull avg10=2.50 avg60=4.99 avg300=0.50 total=50\n",
    )
    assert host.load1(tmp_path) == 15.99
    assert host.io_full(tmp_path) == (2.5, 4.99)
    assert host.load1(tmp_path / "missing") is None
    assert host.io_full(tmp_path / "missing") == (None, None)
    _write(tmp_path / "pressure" / "io", "some avg10=7.00 avg60=6.00 avg300=1.00 total=100\n")
    assert host.io_full(tmp_path) == (None, None)


def test_meminfo_in_bytes(tmp_path):
    _write(tmp_path / "meminfo", "MemTotal:       1000 kB\nCached:          250 kB\nHugePages_Total:       4\n")
    assert host.meminfo(tmp_path) == {"MemTotal": 1024000, "Cached": 256000, "HugePages_Total": 4}
    assert host.meminfo(tmp_path / "missing") is None


def test_nvme_temps_per_controller(tmp_path):
    _write(tmp_path / "class" / "nvme" / "nvme1" / "hwmon3" / "temp1_input", "51850\n")
    _write(tmp_path / "class" / "nvme" / "nvme0" / "hwmon2" / "temp1_input", "44850\n")
    (tmp_path / "class" / "nvme" / "nvme2").mkdir()  # no hwmon
    temps = host.nvme_temps(tmp_path)
    assert temps == {"nvme0": 44.85, "nvme1": 51.85}
    assert list(temps) == ["nvme0", "nvme1"]
    assert host.nvme_temps(tmp_path / "missing") is None
