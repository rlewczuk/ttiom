# SPDX-License-Identifier: Apache-2.0
"""The host facts of a report: CPU model, RAM and the Tenstorrent card's PCIe link. Each is None when unknown."""

from pathlib import Path

TT_VENDOR = "0x1e52"


def cpu(cpuinfo: Path = Path("/proc/cpuinfo")) -> str | None:
    """The first `model name`."""
    try:
        lines = cpuinfo.read_text().splitlines()
    except OSError:
        return None
    for line in lines:
        key, _, value = line.partition(":")
        if key.strip() == "model name":
            return value.strip()
    return None


def ram_gib(meminfo: Path = Path("/proc/meminfo")) -> float | None:
    """MemTotal in GiB, 1 decimal."""
    try:
        lines = meminfo.read_text().splitlines()
    except OSError:
        return None
    for line in lines:
        key, _, value = line.partition(":")
        if key == "MemTotal":
            return round(int(value.split()[0]) / 2**20, 1)  # kB
    return None


def pcie_link(root: Path = Path("/sys/bus/pci/devices")) -> tuple[str | None, int | None]:
    """(current_link_speed, current_link_width) of the first device, by name, whose vendor is Tenstorrent's."""
    try:
        devices = sorted(root.iterdir())
    except OSError:
        return None, None
    for d in devices:
        try:
            if (d / "vendor").read_text().strip() != TT_VENDOR:
                continue
            return (d / "current_link_speed").read_text().strip(), int((d / "current_link_width").read_text())
        except (OSError, ValueError):
            continue
    return None, None
