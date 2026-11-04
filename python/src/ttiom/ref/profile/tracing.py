# SPDX-License-Identifier: Apache-2.0
"""ttiom-ref profile trace: the routing traces of the Calibration Set, batch by batch, resumable.

A full run (--source golden, all layers, no limit) stages in $TTIOM_DATA_DIR/staging/traces/calibration/ and is
finished into refdata/traces/calibration/; every other run writes to the --traces directory given and is never
finished. A batch is complete when its trace and sidecar are both present; anything else of it is removed and rerun.
Nothing is removed or written before the options are compared and the lock refusals have passed."""

import json
import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from ttiom import paths
from ttiom.ref import calibration
from ttiom.ref.calibration import reader
from ttiom.ref.profile import golden, plan

FINAL = Path("refdata") / "traces" / "calibration"
STAGING = Path("staging") / "traces" / "calibration"
SET = "traces/calibration"
MANIFEST = "manifest.json"


def _stderr(line: str) -> None:
    print(f"ttiom-ref profile trace: {line}", file=sys.stderr, flush=True)


def locks_held(env=None) -> set[str]:
    """The locks scripts/device-run says it holds (TTIOM_LOCKS_HELD)."""
    env = os.environ if env is None else env
    return {x.strip() for x in env.get("TTIOM_LOCKS_HELD", "").split(",")} - {""}


def finished(final: Path) -> bool:
    """refdata's set is complete: store.adopt makes its directory read-only last."""
    return final.is_dir() and not final.stat().st_mode & 0o222


def is_full(source: str, layers: int | None, limit_tokens: int | None) -> bool:
    return source == "golden" and layers is None and limit_tokens is None


def where(source: str, layers: int | None, limit_tokens: int | None, traces: Path | None) -> tuple[Path, bool]:
    """(the traces directory, whether it is the full run's staging); ValueError for a run in the wrong place."""
    full = is_full(source, layers, limit_tokens)
    if full:
        if traces is not None:
            raise ValueError(f"a full golden run stages in $TTIOM_DATA_DIR/{STAGING} and takes no --traces")
        return paths.data_dir() / STAGING, True
    if traces is None:
        raise ValueError("--source ref, --layers and --limit-tokens runs need --traces DIR")
    data = paths.get("TTIOM_DATA_DIR")
    if data is not None and Path(traces).resolve().is_relative_to((data / "refdata").resolve()):
        raise ValueError(f"--traces {traces} is inside $TTIOM_DATA_DIR/refdata/: only a full golden run goes there")
    return Path(traces), False


def _clear(traces: Path, name: str) -> None:
    for suffix in (".trace", ".json", ".trace.tmp", ".json.tmp"):
        (traces / f"{name}{suffix}").unlink(missing_ok=True)


def trace(
    *,
    source: str = "golden",
    layers: int | None = None,
    limit_tokens: int | None = None,
    batch_tokens: int | None = None,
    traces: Path | None = None,
    calibration_dir: Path | None = None,
    threads: int | None = None,
    golden_cmd: Sequence[str] | None = None,
    lock_wait_s: float = golden.LOCK_WAIT_S,
    timeout_s: float = golden.TIMEOUT_S,
    kill_after_s: float = golden.KILL_AFTER_S,
    log: Callable[[str], None] = _stderr,
    model_factory: Callable | None = None,
) -> Path:
    """Run every planned batch that is not complete; returns the traces directory (refdata's set after a full run).
    ValueError (PlanError, RunError) names what refused or failed; golden.Signalled after a signal."""
    golden_cmd = golden.GOLDEN if golden_cmd is None else golden_cmd  # read here, so the CLI tests can patch it
    if source not in ("golden", "ref"):
        raise ValueError(f"--source {source!r} is not golden or ref")
    if threads is not None and source != "ref":
        raise ValueError("--threads is for --source ref only")
    traces, full = where(source, layers, limit_tokens, traces)
    if full:
        final = paths.data_dir() / FINAL
        if finished(final):
            log(f"{final} is finished; nothing to do")
            return final
        if (final / MANIFEST).is_file() and not traces.exists():
            log(f"{final}: completing an interrupted --finish")
            golden.finish(golden_cmd, traces, SET)
            return final
    cal_dir = Path(calibration_dir) if calibration_dir is not None else reader.default_dir()
    cal_json = json.loads((cal_dir / "calibration.json").read_text())
    opts = plan.options(cal_json, source=source, layers=layers, limit_tokens=limit_tokens, batch_tokens=batch_tokens)
    new = plan.make_plan(calibration.load(cal_dir), opts)
    plan.check_options(traces, opts)
    held = locks_held()
    if source == "golden" and held & {"ram", "gpu"}:
        raise ValueError(
            f"TTIOM_LOCKS_HELD={','.join(sorted(held))}: --source golden takes the ram and gpu locks per batch,"
            " so it never runs under an outer one"
        )
    if source == "ref" and "ram" not in held:
        raise ValueError("--source ref runs only under scripts/device-run --ram (TTIOM_LOCKS_HELD has no ram)")
    plan.write_plan(traces, new)
    L = opts["layers"]
    batches = plan.planned(traces)

    if source == "golden":

        def run(name: str, batch_file: Path, out: Path) -> float:
            argv = golden.batch_command(
                golden_cmd,
                paths.lock_dir(),
                batch_file,
                out,
                L,
                lock_wait_s=lock_wait_s,
                timeout_s=timeout_s,
                kill_after_s=kill_after_s,
            )
            return golden.run_batch(argv, name, log=log, kill_after_s=kill_after_s)
    else:
        from ttiom.ref.profile import ref

        run = ref.runner(L, threads, model_factory)

    def complete(n: int) -> bool:
        return all((traces / f"{plan.name(n)}{x}").is_file() for x in (".trace", ".json"))

    todo = [(n, tokens) for n, tokens in batches if not complete(n)]
    for n, _ in batches:
        for suffix in (".trace.tmp", ".json.tmp"):  # a complete batch's leftovers: --finish refuses any *.tmp
            (traces / f"{plan.name(n)}{suffix}").unlink(missing_ok=True)
    if len(todo) < len(batches):
        log(f"{len(batches) - len(todo)} of {len(batches)} batches complete, skipped")
    walls, waits = [], []
    with golden.signals():
        for i, (n, tokens) in enumerate(todo):
            name = plan.name(n)
            _clear(traces, name)
            log(f"batch {name}: started, {tokens} tokens")
            elapsed = run(name, traces / plan.BATCHES / f"{name}.json", traces / f"{name}.trace")
            wall = float(json.loads((traces / f"{name}.json").read_text())["wall_s"])
            walls.append(wall)
            waits.append(max(0.0, elapsed - wall))
            log(
                f"batch {name}: {tokens} tokens, lock wait {waits[-1]:.1f} s (elapsed - the sidecar's wall_s),"
                f" wall {wall:.1f} s"
            )
            left = len(todo) - i - 1
            per = sum(walls) / len(walls) + sum(waits) / len(waits)
            log(
                f"{tokens / wall if wall > 0 else float('inf'):.1f} tok/s; {left} batches left, projected"
                f" {left * per:.0f} s more ({left} x {per:.1f} s), {sum(walls) + sum(waits) + left * per:.0f} s"
                " for this run"
            )
    if not full:
        return traces
    golden.finish(golden_cmd, traces, SET)
    return paths.data_dir() / FINAL
