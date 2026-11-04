# SPDX-License-Identifier: Apache-2.0
# Long (docs/TESTING_MANUAL.md § Which language). Default coverage: convert/test_build.py (the build's peak RSS through
# resources.sample with child pids).
import mmap
import subprocess
import sys
import time

import pytest

from ttiom.ref import resources

pytestmark = pytest.mark.long


def _rss_anon() -> int:
    with open("/proc/self/status") as f:
        return next(int(line.split()[1]) for line in f if line.startswith("RssAnon:")) * 1024


def test_peak_sees_a_fresh_256_mb_buffer():
    n = 256_000_000
    # A fresh private mapping always faults new pages; a bytearray can reuse freed, still
    # resident malloc heap and leave RssAnon unchanged. MAP_SHARED would count in RssShmem.
    with mmap.mmap(-1, n, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS) as buf:
        start = _rss_anon()
        with resources.sample(interval=0.05) as usage:
            for i in range(0, n, mmap.PAGESIZE):
                buf[i] = 1
    assert usage.peak_rss_anon >= start + 200_000_000


def test_wall_time_of_a_sleep():
    with resources.sample(interval=0.05) as usage:
        time.sleep(0.5)
    assert abs(usage.wall_s - 0.5) <= 0.1


def test_exit_does_not_wait_out_the_interval():
    t = time.monotonic()
    with resources.sample(interval=60):
        pass
    assert time.monotonic() - t < 1


def test_summary_format():
    assert resources.Usage(peak_rss_anon=45_670_000_000, wall_s=1234.5).summary() == (
        "wall 1234.5 s, peak RssAnon 45.67 GB"
    )


_HOLD_256_MB = """
import sys, time
buf = bytearray(b"\\x01") * (256 << 20)
print("ready", flush=True)
time.sleep(60)
"""


def test_pids_add_a_childs_anonymous_memory():
    child = subprocess.Popen([sys.executable, "-c", _HOLD_256_MB], stdout=subprocess.PIPE, text=True)
    try:
        assert child.stdout.readline().strip() == "ready"
        with resources.sample(interval=0.05, pids=lambda: [child.pid]) as tree:
            with resources.sample(interval=0.05) as alone:
                time.sleep(0.2)
    finally:
        child.kill()
        child.wait()
    assert tree.peak_rss_anon >= alone.peak_rss_anon + (256 << 20)


def test_a_pid_that_exits_while_sampled_counts_zero():
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    with resources.sample(interval=0.02, pids=lambda: [child.pid, 2**22 + 1]) as usage:
        child.wait()  # a zombie, then reaped: no RssAnon, then no /proc entry
        time.sleep(0.1)
    assert usage.peak_rss_anon > 0
