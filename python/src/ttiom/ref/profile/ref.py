# SPDX-License-Identifier: Apache-2.0
"""trace --source ref: a batch on CPU REF, one prefill(ids, logits="none") per document, picks and weights from the
router.picks and router.weights hook. The hook stops the prefill after the last traced layer's weights, so that
layer's Routed Experts and every later block never run."""

import argparse
import json
import os
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

from ttiom.ref.calibration.sample import git_commit
from ttiom.ref.traces import TraceWriter

POINTS = ("router.picks", "router.weights")


class _Stop(Exception):
    pass


def default_model(layers: int):
    """REF's Model with its default numerics, as the CLI builds it (blocks 0..layers-1)."""
    from ttiom.ref import cli

    return cli.make_model(argparse.Namespace(layers=layers))


def route(model, ids, layers: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Per layer 0..layers-1, the picks (i16) and weights (f32), [T, k], of one B = 1 prefill of ids."""
    picks: list = [None] * layers
    weights: list = [None] * layers

    def hook(ctx, point, value):
        if ctx.layer is None or ctx.layer >= layers:
            return None
        rows = value[0].detach().cpu().numpy()
        if point == "router.picks":
            picks[ctx.layer] = rows.astype(np.int16)
        else:
            weights[ctx.layer] = rows.astype(np.float32)
            if ctx.layer == layers - 1:
                raise _Stop
        return None

    handle = model.add_hook(hook, POINTS)
    try:
        model.prefill(torch.tensor([list(ids)]), logits="none")
    except _Stop:
        pass
    finally:
        handle.remove()
    missing = [i for i in range(layers) if picks[i] is None or weights[i] is None]
    if missing:
        raise ValueError(f"the model fired no router.picks or router.weights at layers {missing}")
    return picks, weights


def run_batch(batch_file: Path, out: Path, layers: int, model) -> dict:
    """The batch file's documents into OUT.trace and its sidecar OUT.json, each via .tmp and renamed, the sidecar
    first (as scripts/golden does). Returns the sidecar."""
    start = time.monotonic()
    batch = json.loads(Path(batch_file).read_text())
    out = Path(out)
    side = out.with_suffix(".json")
    trace_tmp, side_tmp = out.with_name(out.name + ".tmp"), side.with_name(side.name + ".tmp")
    with TraceWriter(trace_tmp, layers) as writer:
        for d in batch["documents"]:
            picks, weights = route(model, d["ids"], layers)
            writer.document(d["session"], picks, weights, d["decode"])
    wall = time.monotonic() - start
    tokens = sum(len(d["ids"]) for d in batch["documents"])
    commit, dirty = git_commit()
    sidecar = {
        "batch": batch["batch"],
        "layers": layers,
        "documents": [{"session": d["session"], "tokens": len(d["ids"])} for d in batch["documents"]],
        "tokens": tokens,
        "wall_s": round(wall, 3),
        "tokens_per_s": round(tokens / wall, 3) if wall > 0 else None,
        "threads": torch.get_num_threads(),
        "commit": commit + ("-dirty" if dirty else ""),
    }
    side_tmp.write_text(json.dumps(sidecar, indent=2) + "\n")
    os.replace(side_tmp, side)
    os.replace(trace_tmp, out)
    return sidecar


def runner(layers: int, threads: int | None, model_factory: Callable | None) -> Callable[[str, Path, Path], float]:
    """The batch runner of tracing.trace: the Model is built once, at the first batch that runs."""
    factory = model_factory or default_model
    model = []

    def run(_name: str, batch_file: Path, out: Path) -> float:
        start = time.monotonic()
        if not model:
            if threads is not None:
                torch.set_num_threads(threads)
            model.append(factory(layers))
        run_batch(batch_file, out, layers, model[0])
        return time.monotonic() - start

    return run
