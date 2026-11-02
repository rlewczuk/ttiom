# SPDX-License-Identifier: Apache-2.0
import mmap
import time

from ttiom.ref import resources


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
