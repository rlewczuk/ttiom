# SPDX-License-Identifier: Apache-2.0
"""Peak anonymous memory and wall time of this process, as every ttiom-ref subcommand reports them."""

import contextlib
import dataclasses
import threading
import time
from collections.abc import Iterator


@dataclasses.dataclass
class Usage:
    peak_rss_anon: int = 0  # bytes
    wall_s: float = 0.0

    def summary(self) -> str:
        return f"wall {self.wall_s:.1f} s, peak RssAnon {self.peak_rss_anon / 1e9:.2f} GB"


def _rss_anon() -> int:
    """RssAnon of /proc/self/status in bytes. Anonymous memory only, since the mapped shards' clean pages can be
    dropped by the kernel. Adapted from colibri c/tools/qwenimage_ref.py rss_gb (e0db083c, Apache-2.0)."""
    with open("/proc/self/status") as f:
        return next(int(line.split()[1]) for line in f if line.startswith("RssAnon:")) * 1024


@contextlib.contextmanager
def sample(interval: float = 1.0) -> Iterator[Usage]:
    """Yields a Usage that is filled in on exit: RssAnon read on entry, every `interval` s by a daemon thread, and on
    exit."""
    usage, stop = Usage(peak_rss_anon=_rss_anon()), threading.Event()

    def poll():
        while not stop.wait(interval):
            usage.peak_rss_anon = max(usage.peak_rss_anon, _rss_anon())

    thread = threading.Thread(target=poll, daemon=True)
    start = time.monotonic()
    thread.start()
    try:
        yield usage
    finally:
        usage.wall_s = time.monotonic() - start
        stop.set()
        thread.join()
        usage.peak_rss_anon = max(usage.peak_rss_anon, _rss_anon())
