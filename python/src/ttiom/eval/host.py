# SPDX-License-Identifier: Apache-2.0
"""The host facts of a report: CPU model, RAM and the Tenstorrent card's PCIe link; the machine's state (load, I/O
pressure, memory, drive temperatures). Each is None when unknown."""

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


def load1(proc: Path = Path("/proc")) -> float | None:
    """The 1-minute load average."""
    try:
        return float((proc / "loadavg").read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return None


def io_full(proc: Path = Path("/proc")) -> tuple[float | None, float | None]:
    """(avg10, avg60) of the `full` line of pressure/io."""
    try:
        lines = (proc / "pressure" / "io").read_text().splitlines()
    except OSError:
        return None, None
    for line in lines:
        kind, *fields = line.split()
        if kind == "full":
            try:
                values = dict(f.split("=", 1) for f in fields)
                return float(values["avg10"]), float(values["avg60"])
            except (KeyError, ValueError):
                return None, None
    return None, None


def meminfo(proc: Path = Path("/proc")) -> dict[str, int] | None:
    """meminfo's fields in bytes (kB × 1024); fields without a unit as they are."""
    try:
        lines = (proc / "meminfo").read_text().splitlines()
    except OSError:
        return None
    fields = {}
    for line in lines:
        key, _, value = line.partition(":")
        parts = value.split()
        try:
            fields[key.strip()] = int(parts[0]) * (1024 if parts[1:] == ["kB"] else 1)
        except (ValueError, IndexError):
            continue
    return fields


def nvme_temps(sys: Path = Path("/sys")) -> dict[str, float] | None:
    """°C by controller, sorted by name, from class/nvme/nvme*/hwmon*/temp1_input (millidegrees)."""
    root = sys / "class" / "nvme"
    if not root.is_dir():
        return None
    temps = {}
    for path in sorted(root.glob("nvme*/hwmon*/temp1_input")):
        try:
            temps.setdefault(path.parent.parent.name, int(path.read_text()) / 1000)
        except (OSError, ValueError):
            continue
    return dict(sorted(temps.items()))
