# SPDX-License-Identifier: Apache-2.0
"""Throughput of bfp.pack: N processes at once, each packing one in-memory expert matrix.

python -m ttiom.convert.bfp_bench [--procs N] [--seconds S]: every process times
pack(to_tiles(m), fmt) on its own fp32 [2304, 5120] FP4-grid matrix (dequant excluded), for each
format in turn, all processes starting together, and the tiles/s per process (minimum, median) and
in total are printed. The Spec's target is ≥ 5,000 tiles/s per process with 16 processes.
"""

import argparse
import os
import statistics
import sys
import time

SHAPE = (1, 2304, 5120)  # one expert matrix (docs/formats.md § Expert regions)
STARTUP_S = 120.0  # allowance for a process to start, and for each format to start after the last


def _worker(index: int, seconds: float, chunk: int | None, barrier, results) -> None:
    import numpy as np

    from ttiom.convert import bfp, bfp_cases, tiles

    m = bfp_cases.fp4_grid(np.random.default_rng(index), SHAPE)
    kwargs = {} if chunk is None else {"chunk": chunk}
    for fmt in bfp.FORMATS:
        bfp.pack(tiles.to_tiles(m[:, :64]), fmt, **kwargs)  # warm up
        barrier.wait()
        packed = 0
        start = time.perf_counter()
        while (elapsed := time.perf_counter() - start) < seconds:
            packed += bfp.pack(tiles.to_tiles(m), fmt, **kwargs).shape[0]
        results.put((fmt, index, packed / elapsed))


def run(procs: int, seconds: float, chunk: int | None = None) -> dict[str, list[float]]:
    """fmt → tiles/s of each process. Raises RuntimeError when a process fails or the run overruns."""
    import multiprocessing

    os.environ["OMP_NUM_THREADS"] = "1"  # inherited by the spawned workers before numpy loads
    ctx = multiprocessing.get_context("spawn")
    # Startup (imports, the matrix) and each timed format must fit in STARTUP_S + seconds.
    barrier, results = ctx.Barrier(procs, timeout=STARTUP_S + seconds), ctx.Queue()
    workers = [ctx.Process(target=_worker, args=(i, seconds, chunk, barrier, results)) for i in range(procs)]
    for w in workers:
        w.start()
    deadline = time.monotonic() + STARTUP_S + 2 * (STARTUP_S + seconds)
    rates: dict[str, list[float]] = {}
    try:
        for _ in range(2 * procs):
            fmt, rate = _next_rate(workers, results, deadline)
            rates.setdefault(fmt, []).append(rate)
    except BaseException:
        for w in workers:
            w.terminate()
        raise
    finally:
        for w in workers:
            w.join()
    codes = [w.exitcode for w in workers if w.exitcode]
    if codes:
        raise RuntimeError(f"bench processes exited with {codes}")
    return rates


def _next_rate(workers, results, deadline: float) -> tuple[str, float]:
    import queue

    while True:
        try:
            fmt, _, rate = results.get(timeout=1)
            return fmt, rate
        except queue.Empty:
            codes = [w.exitcode for w in workers if w.exitcode]
            if codes:
                raise RuntimeError(f"bench processes exited with {codes}") from None
            if time.monotonic() > deadline:
                raise RuntimeError("bench processes did not finish in time") from None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ttiom.convert.bfp_bench", description=__doc__.splitlines()[0])
    parser.add_argument("--procs", type=int, default=16, help="processes packing at once (default 16)")
    parser.add_argument("--seconds", type=float, default=20.0, help="timed seconds per format (default 20)")
    parser.add_argument("--chunk", type=int, default=None, help=argparse.SUPPRESS)  # for tuning bfp.CHUNK
    args = parser.parse_args(argv)
    if args.procs < 1 or args.seconds <= 0:
        parser.error("--procs and --seconds must be positive")
    from ttiom.convert import bfp

    chunk = bfp.CHUNK if args.chunk is None else args.chunk
    print(f"bfp_bench: {args.procs} processes, {args.seconds:g} s per format, chunk {chunk}, matrix {SHAPE[1:]}")
    for fmt, rates in run(args.procs, args.seconds, args.chunk).items():
        print(
            f"{fmt}: tiles/s per process min {min(rates):,.0f} median {statistics.median(rates):,.0f}; "
            f"total {sum(rates):,.0f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
