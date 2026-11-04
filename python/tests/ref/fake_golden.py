# SPDX-License-Identifier: Apache-2.0
"""A stand-in for scripts/golden trace in test_profile.py: `trace --batch FILE --out OUT.trace [--layers N]` and
`trace --finish STAGING --set SET`.

It writes a valid trace (picks and weights derived from the ids) and a golden-like sidecar as golden does: the trace
into OUT.trace.tmp, the sidecar through OUT.json.tmp and renamed, then the trace renamed. $FAKE_GOLDEN is a JSON
control file: "log" (a JSONL file: argv, pid, session, batch, whether ram.lock and gpu.lock were held; the child's
pid), "lock_dir", "sleep" {batch: s} (after the .tmp is written, with a child `sleep` as long), "exit" {batch: code}."""

import fcntl
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def _traces():
    """ttiom.ref.traces by path: it needs numpy only, while importing ttiom.ref imports torch (2 s)."""
    path = Path(__file__).resolve().parents[2] / "src/ttiom/ref/traces.py"
    spec = importlib.util.spec_from_file_location("fake_golden_traces", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TraceWriter = _traces().TraceWriter


def picks(ids, layer: int) -> tuple[np.ndarray, np.ndarray]:
    """[T, 6] distinct experts in 0..383 (61 * j apart) and weights 0.25 each, from the ids and the layer."""
    ids = np.asarray(ids, np.int64)
    experts = (ids[:, None] * 7 + layer * 13 + np.arange(6) * 61) % 384
    return experts.astype(np.int16), np.full(experts.shape, 0.25, np.float32)


def _held(lock: Path) -> bool:
    with open(lock, "a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(f, fcntl.LOCK_UN)
        return False


def _log(control: dict, entry: dict) -> None:
    with open(control["log"], "a") as f:
        f.write(json.dumps(entry) + "\n")


def main(argv: list[str]) -> int:
    control = json.loads(Path(os.environ["FAKE_GOLDEN"]).read_text())
    args = dict(zip(argv[1::2], argv[2::2], strict=False))
    entry = {"argv": argv, "pid": os.getpid()}
    if "--finish" in args:
        _log(control, entry)
        return int(control.get("finish_exit", 0))
    batch = json.loads(Path(args["--batch"]).read_text())
    n, out = str(batch["batch"]), Path(args["--out"])
    lock_dir = Path(control["lock_dir"])
    entry |= {"batch": batch["batch"], "locks": [_held(lock_dir / f"{x}.lock") for x in ("ram", "gpu")]}
    _log(control, entry | {"sid": os.getsid(0)})
    start = time.monotonic()
    layers = int(args.get("--layers", 40))
    trace_tmp, side_tmp = out.with_name(out.name + ".tmp"), out.with_suffix(".json.tmp")
    with TraceWriter(trace_tmp, layers, writer="ttiom-golden trace") as w:
        for d in batch["documents"]:
            e, g = zip(*(picks(d["ids"], layer) for layer in range(layers)), strict=True)
            w.document(d["session"], e, g, d["decode"])
    if n in control.get("sleep", {}):
        child = subprocess.Popen(["sleep", str(control["sleep"][n])])
        _log(control, {"batch": batch["batch"], "child": child.pid})
        time.sleep(control["sleep"][n])
        child.wait()
    if n in control.get("exit", {}):
        return int(control["exit"][n])
    tokens = sum(len(d["ids"]) for d in batch["documents"])
    wall = time.monotonic() - start
    sidecar = {"batch": batch["batch"], "layers": layers, "tokens": tokens, "wall_s": wall, "tokens_per_s": 1.0}
    side_tmp.write_text(json.dumps(sidecar) + "\n")
    os.replace(side_tmp, out.with_suffix(".json"))
    os.replace(trace_tmp, out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
