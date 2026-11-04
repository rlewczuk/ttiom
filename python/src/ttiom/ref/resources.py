# SPDX-License-Identifier: Apache-2.0
"""Peak anonymous memory and wall time of this process (and optionally of other processes, such as its workers), as
every ttiom-ref subcommand reports them."""

import contextlib
import dataclasses
import threading
import time
from collections.abc import Callable, Iterable, Iterator


@dataclasses.dataclass
class Usage:
    peak_rss_anon: int = 0  # bytes
    wall_s: float = 0.0

    def summary(self) -> str:
        return f"wall {self.wall_s:.1f} s, peak RssAnon {self.peak_rss_anon / 1e9:.2f} GB"


def _rss_anon(pid: int | str = "self") -> int:
    """RssAnon of /proc/<pid>/status in bytes; 0 for a PID that is gone or has no RssAnon (a zombie). Anonymous
    memory only, since the mapped shards' clean pages can be dropped by the kernel. Adapted from colibri
    c/tools/qwenimage_ref.py rss_gb (e0db083c, Apache-2.0)."""
    try:
        with open(f"/proc/{pid}/status") as f:
            return next((int(line.split()[1]) for line in f if line.startswith("RssAnon:")), 0) * 1024
    except (FileNotFoundError, ProcessLookupError):
        return 0


@contextlib.contextmanager
def sample(interval: float = 1.0, pids: Callable[[], Iterable[int]] | None = None) -> Iterator[Usage]:
    """Yields a Usage that is filled in on exit: RssAnon read on entry, every `interval` s by a daemon thread, and on
    exit. `pids`, called at each sample, names further processes whose RssAnon adds to this one's."""

    def now() -> int:
        return _rss_anon() + (sum(_rss_anon(pid) for pid in pids()) if pids is not None else 0)

    usage, stop = Usage(peak_rss_anon=now()), threading.Event()

    def poll():
        while not stop.wait(interval):
            usage.peak_rss_anon = max(usage.peak_rss_anon, now())

    thread = threading.Thread(target=poll, daemon=True)
    start = time.monotonic()
    thread.start()
    try:
        yield usage
    finally:
        usage.wall_s = time.monotonic() - start
        stop.set()
        thread.join()
        usage.peak_rss_anon = max(usage.peak_rss_anon, now())
