# SPDX-License-Identifier: Apache-2.0
"""The cgroup scope runner (BENCH-HARNESS spec § Cgroup runner): the engine alone in a memory-capped systemd user
scope, optionally pinned to one L3's 8 cores; its 1 Hz memory sampler, its OOM kill detected after the exit, and the
per-run `memory` verdict. Every systemd call is a subprocess by name on PATH (tests shim them: fake_systemd)."""

import resource
import statistics
import subprocess
import threading
import time
from pathlib import Path

from ttiom.client import EngineError
from ttiom.eval import host
from ttiom.eval.errors import RunError

GIB = 1 << 30
SPARE = 8 * GIB  # --cap-gib default: MemAvailable less this, the engine's "auto" rule (docs/engine.md memory.cap_mib)
# The stderr line of ttiom.eval.default_cap: plain text, which the client keeps as a client_unparsed event and the
# server's supervisor as a wrapper message (an unknown JSON event would be a bad line there).
STARTED_LINE = (
    "ttiom-eval: --cap-gib default: MemoryMax={cap} at the start (RLIMIT_MEMLOCK {memlock}, MemAvailable {available})"
)
STARTED_PREFIX = STARTED_LINE.partition("{cap}")[0]
HELPER_PREFIX = "ttiom-eval: --cap-gib default: "  # every line of the helper, its errors included
CALL_TIMEOUT_S = 10  # every systemctl / journalctl call
OOM_WAIT_S = 5  # how long check_oom waits for a scope still active or deactivating
OOM_LINE = "killed by the OOM killer"  # journalctl --user -u <unit>.scope, when show fails
TOLERANCE = 0.03  # cap_honoured: |ledger_ratio - 1|
CORES = 8
# memory.tsv's columns, then <nvmeN>_temp per drive. Bytes, but t (s), procs, load1, io_full_avg10 and °C.
COLUMNS = (
    "run",
    "t",
    "procs",
    "VmRSS",
    "VmLck",
    "HugetlbPages",
    "memory.current",
    "memory.peak",
    "anon",
    "file",
    "shmem",
    "unevictable",
    "MemAvailable",
    "Cached",
    "load1",
    "io_full_avg10",
)
# A run's memory object (verdict), and each config's in summary.json (report.memory) with per_run.
MEMORY_KEYS = (
    "cap_bytes",
    "memory_max",
    "peak_rss",
    "peak_anon",
    "ledger_total",
    "ledger_ratio",
    "oom_killed",
    "cap_honoured",
)
STATUS_KEYS = ("VmRSS", "VmLck", "HugetlbPages")
STAT_KEYS = ("anon", "file", "shmem", "unevictable")


class OomKilled(EngineError):
    """An engine run whose scope ended with Result=oom-kill. memory: the run's memory object (verdict)."""

    def __init__(self, name: str, unit: str, memory: dict, exit_code: int | None = None, events: list | None = None):
        cap = memory.get("cap_bytes")
        what = "" if cap is None else f" (cap {cap / GIB:g} GiB)"
        Exception.__init__(self, f"engine run {name}: OOM-killed in {unit}.scope{what}")
        self.exit_code = exit_code
        self.events = events or []
        self.name = name
        self.unit = unit
        self.memory = memory


def parse_cpulist(text: str) -> list[int]:
    """A sysfs cpulist ("0-7,16-23") as its CPUs, ascending."""
    cpus = set()
    for part in text.strip().split(","):
        if not part:
            continue
        first, _, last = part.partition("-")
        cpus.update(range(int(first), int(last or first) + 1))
    return sorted(cpus)


def format_cpulist(cpus) -> str:
    """CPUs as a cpulist with ranges: [0, 1, 2, 5] → "0-2,5"."""
    parts = []
    for cpu in sorted(set(cpus)):
        if parts and parts[-1][1] == cpu - 1:
            parts[-1][1] = cpu
        else:
            parts.append([cpu, cpu])
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in parts)


def default_cap_bytes(memlock: int, mem_available: int | None) -> int:
    """--cap-gib default: min(soft RLIMIT_MEMLOCK, MemAvailable - 8 GiB); an infinite limit leaves the second."""
    if mem_available is None:
        raise RunError("--cap-gib default: MemAvailable is unreadable")
    cap = mem_available - SPARE
    if memlock != resource.RLIM_INFINITY:
        cap = min(cap, memlock)
    if cap < GIB:
        raise RunError(f"--cap-gib default: the cap would be {cap / GIB:.2f} GiB, under 1 GiB")
    return cap


def started_cap(events: list[dict]) -> int | None:
    """The MemoryMax ttiom.eval.default_cap started the scope with, from its STARTED_LINE among the events; or None."""
    for e in events:
        text = e.get("text", "") if e.get("type") == "client_unparsed" else ""
        if text.startswith(STARTED_PREFIX):
            value = text.removeprefix(STARTED_PREFIX).partition(" ")[0]
            if value.isdigit():
                return int(value)
    return None


def refused_cap(events: list[dict]) -> str | None:
    """Why ttiom.eval.default_cap refused to start the scope (its error line without "ttiom-eval: "); or None."""
    for e in events:
        text = e.get("text", "") if e.get("type") == "client_unparsed" else ""
        if text.startswith(HELPER_PREFIX) and not text.startswith(STARTED_PREFIX):
            return text.removeprefix("ttiom-eval: ")
    return None


def cores8_cpus(sys: Path = Path("/sys")) -> str:
    """--cores 8: the first 8 cores (by first CPU) sharing CPU 0's L3, with their SMT siblings, as a cpulist."""
    cpu_dir = sys / "devices" / "system" / "cpu"
    l3 = None
    for index in sorted((cpu_dir / "cpu0" / "cache").glob("index*")):
        try:
            if (index / "level").read_text().strip() == "3":
                l3 = parse_cpulist((index / "shared_cpu_list").read_text())
                break
        except (OSError, ValueError):
            continue
    if not l3:
        raise RunError(f"--cores {CORES}: no L3 cache of CPU 0 under {cpu_dir}")
    in_l3 = set(l3)
    cores = set()
    for cpu in l3:
        try:
            siblings = parse_cpulist((cpu_dir / f"cpu{cpu}" / "topology" / "thread_siblings_list").read_text())
        except (OSError, ValueError):
            siblings = [cpu]
        cores.add(tuple(sorted(in_l3.intersection(siblings) or {cpu})))
    if len(cores) < CORES:
        raise RunError(f"--cores {CORES}: CPU 0's L3 has {len(cores)} cores")
    chosen = sorted(cores)[:CORES]
    return format_cpulist(cpu for core in chosen for cpu in core)


def verdict(samples: list[dict], cap_bytes: int | None, ledger: dict | None, oom: bool, memory_max=None) -> dict:
    """One engine run's memory object from its samples (memory.tsv's keys plus after_fill), the memory_ledger event
    (or None) and the OOM check. HugetlbPages is never added to the RSS."""
    rss = [s["VmRSS"] for s in samples if s.get("VmRSS") is not None]
    anon = [s["anon"] + (s.get("shmem") or 0) for s in samples if s.get("anon") is not None]
    filled = [s["VmRSS"] for s in samples if s.get("after_fill") and s.get("VmRSS") is not None]
    peak_rss = max(rss, default=None)
    ledger_total = None if ledger is None else ledger.get("anonymous")
    ratio = None if ledger_total is None or not filled else ledger_total / statistics.median(filled)
    if oom or (peak_rss is not None and cap_bytes is not None and peak_rss > cap_bytes):
        honoured = False
    elif ratio is None:
        honoured = None
    else:
        honoured = abs(ratio - 1) <= TOLERANCE
    return {
        "cap_bytes": cap_bytes,
        "memory_max": memory_max,
        "peak_rss": peak_rss,
        "peak_anon": max(anon, default=None),
        "ledger_total": ledger_total,
        "ledger_ratio": ratio,
        "oom_killed": oom,
        "cap_honoured": honoured,
    }


def _call(argv: list[str]) -> subprocess.CompletedProcess | None:
    try:
        return subprocess.run(argv, capture_output=True, text=True, timeout=CALL_TIMEOUT_S, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None


def _show(unit: str, *props: str) -> dict | None:
    """systemctl --user show <unit>.scope -p ...; None when it fails."""
    argv = ["systemctl", "--user", "show", f"{unit}.scope"]
    for p in props:
        argv += ["-p", p]
    result = _call(argv)
    if result is None or result.returncode != 0:
        return None
    return dict(line.partition("=")[::2] for line in result.stdout.splitlines() if "=" in line)


def check_oom(unit: str, since: float | None = None, wait_s: float = OOM_WAIT_S, poll_s: float = 0.2) -> bool:
    """After the engine's exit: whether its scope was OOM-killed (Result=oom-kill; when show fails, the journal from
    `since`, epoch seconds before the engine's start: a unit name of an earlier boot's run must not count). Always
    ends with reset-failed, so a failed scope does not stay loaded."""
    try:
        deadline = time.monotonic() + wait_s
        while True:
            props = _show(unit, "Result", "ActiveState")
            if props is None or "Result" not in props:
                bound = [] if since is None else ["--since", f"@{int(since)}"]
                journal = _call(["journalctl", "--user", "-u", f"{unit}.scope", *bound, "--no-pager"])
                return journal is not None and OOM_LINE in journal.stdout
            if props.get("ActiveState") not in ("active", "deactivating") or time.monotonic() >= deadline:
                return props["Result"] == "oom-kill"
            time.sleep(poll_s)
    finally:
        _call(["systemctl", "--user", "reset-failed", f"{unit}.scope"])


def _int(path: Path) -> int | None:
    try:
        return int(path.read_text())
    except (OSError, ValueError):
        return None


def _pairs(path: Path) -> dict[str, str]:
    """Lines of `key value` or `key: value ...`."""
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return {}
    pairs = {}
    for line in lines:
        key, _, value = line.replace(":", " ", 1).partition(" ")
        pairs[key] = value.strip()
    return pairs


def _field(value) -> str:
    if value is None:
        return ""
    return f"{value:g}" if isinstance(value, float) else str(value)


class Sampler:
    """One engine run's 1 Hz sampler: a row per second into `path` (memory.tsv) and `samples`, from start() to
    stop(). The scope's columns stay empty until `systemctl show` names a cgroup ending in /<unit>.scope."""

    def __init__(
        self,
        unit: str,
        path: Path,
        run: int,
        *,
        proc: Path = Path("/proc"),
        sys: Path = Path("/sys"),
        cgroup: Path = Path("/sys/fs/cgroup"),
        interval_s: float = 1.0,
    ):
        self.unit = unit
        self.path = Path(path)
        self.run = run
        self.proc, self.sys, self.cgroup = proc, sys, cgroup
        self.interval_s = interval_s
        self.samples: list[dict] = []
        self.memory_max: int | None = None  # the scope's memory.max, read once
        self._scope: Path | None = None
        self._max_read = False
        self._after_fill = False
        self._t0: float | None = None
        self._columns: list[str] | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, name=f"ttiom-eval-sampler-{self.unit}", daemon=True)
        self._thread.start()

    def mark_fill(self) -> None:
        """The Host Cache fill has ended: later samples count for ledger_ratio."""
        self._after_fill = True

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)

    def _loop(self) -> None:
        t0 = time.monotonic()
        k = 0
        while True:
            try:
                self.sample()
            except OSError:
                pass  # memory.tsv unwritable: the next second tries again
            k += 1
            if self._stop.wait(max(0.0, t0 + k * self.interval_s - time.monotonic())):
                return

    def sample(self) -> dict:
        """One row, appended to samples and memory.tsv."""
        now = time.monotonic()
        if self._t0 is None:
            self._t0 = now
        row: dict = {"run": self.run, "t": round(now - self._t0, 2)}
        if self._scope is None:
            group = (_show(self.unit, "ControlGroup") or {}).get("ControlGroup", "")
            if group.endswith(f"/{self.unit}.scope"):
                self._scope = self.cgroup / group.lstrip("/")
        if self._scope is not None:
            row |= self._scope_values(self._scope)
        mem = host.meminfo(self.proc) or {}
        row["MemAvailable"] = mem.get("MemAvailable")
        row["Cached"] = mem.get("Cached")
        row["load1"] = host.load1(self.proc)
        row["io_full_avg10"] = host.io_full(self.proc)[0]
        for drive, celsius in (host.nvme_temps(self.sys) or {}).items():
            row[f"{drive}_temp"] = celsius
        row["after_fill"] = self._after_fill
        self.samples.append(row)
        self._append(row)
        return row

    def _scope_values(self, scope: Path) -> dict:
        values: dict = {}
        try:
            pids = sorted(int(p) for p in (scope / "cgroup.procs").read_text().split())
            values["procs"] = len(pids)
        except (OSError, ValueError):
            pids = []
        if pids:  # the engine: the lowest PID
            status = _pairs(self.proc / str(pids[0]) / "status")
            for key in STATUS_KEYS:
                fields = status.get(key, "").split()
                values[key] = int(fields[0]) * 1024 if fields and fields[0].isdigit() else None  # kB
        values["memory.current"] = _int(scope / "memory.current")
        values["memory.peak"] = _int(scope / "memory.peak")
        stat = _pairs(scope / "memory.stat")
        for key in STAT_KEYS:
            values[key] = int(stat[key]) if stat.get(key, "").isdigit() else None
        if not self._max_read:
            try:
                text = (scope / "memory.max").read_text().strip()
                self.memory_max = None if text == "max" else int(text)
                self._max_read = True
            except (OSError, ValueError):
                pass
        return values

    def _append(self, row: dict) -> None:
        if self._columns is None:
            try:
                with open(self.path) as f:
                    header = f.readline().rstrip("\n")
            except FileNotFoundError:
                header = ""
            if header:  # a later run of the same configuration: its header stays
                self._columns = header.split("\t")
            else:
                drives = list(host.nvme_temps(self.sys) or {})
                self._columns = [*COLUMNS, *(f"{d}_temp" for d in drives)]
                with open(self.path, "a") as f:
                    f.write("\t".join(self._columns) + "\n")
        with open(self.path, "a") as f:
            f.write("\t".join(_field(row.get(c)) if c != "t" else f"{row['t']:.2f}" for c in self._columns) + "\n")
