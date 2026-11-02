# SPDX-License-Identifier: Apache-2.0
"""Runs one model.py scenario in a fresh `python -I` process, for the tests (Decision 2: model.py's `kernel` is
fixed per process, and the pytest process may hold the real one).

    python -I runner.py <tools/golden/src> <scenario> <out dir> [args]

The first argument goes first on sys.path, so the process imports the parent's tree even when the shared venv's
editable install points elsewhere. CPU scenarios install REF's kernel shim; GPU ones use kernel.py. Results go to
<out dir> as golden sets and torch.save files; the tests compare them.
"""

import dataclasses
import gc
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, sys.argv[1])

import torch  # noqa: E402

from ttiom_golden import capture, store, stream  # noqa: E402

from ttiom.ref import testing, tokenizer  # noqa: E402  isort: skip
from ttiom.ref.testing import SITES  # noqa: E402  isort: skip

CONFIG = stream.SMALL["engram"]
PROMPT = 40
DECODE = [[[7]], [[11]]]


def _ids(n: int, seed: int) -> torch.Tensor:
    return torch.randint(0, CONFIG.vocab_size, (1, n), generator=torch.Generator().manual_seed(seed))


def _checkpoint(out: Path) -> Path:
    ckpt = out / "checkpoint"
    if not (ckpt / "model.safetensors.index.json").exists():
        testing.write_checkpoint(ckpt, CONFIG, seed=0)
    return ckpt


def _calls(run, ids: torch.Tensor) -> list[torch.Tensor]:
    """The logits of the prefill of ids and of the decode steps of DECODE."""
    logits = [run(ids, 0)]
    for i, step in enumerate(DECODE):
        logits.append(run(torch.tensor(step), ids.size(1) + i))
    return logits


def _capture(mp, model, args, out: Path, name: str, **kwargs):
    writer = store.SetWriter(name, root=out)
    fixed = {"fixture": f"test/{name}", "prompt": name, "rounding": "official", "commit": "c0ffee"}
    shim = sys.modules["kernel"].__name__ != "kernel"  # REF's shim is ttiom.ref.kernels
    cap = capture.Capture(model, args, sink=writer.add, fixed=fixed, allow_shim=shim, **kwargs)
    return writer, cap


def capture_cpu(out: Path):
    """DeepSeekReference.points(SITES) and Capture on Whole, on the same calls; then Capture with last_n and a layer
    filter."""
    mp, ckpt, tok = stream.model_py(shim=True), _checkpoint(out), tokenizer.load()
    ids = _ids(PROMPT, 1)
    ref = testing.DeepSeekReference(ckpt, CONFIG, tokenizer=tok)
    points = ref.points(SITES)
    ref_logits = _calls(lambda x, pos, ref=ref: ref._run(x, pos)[0], ids)
    torch.save({"/".join(map(str, k)): v for k, v in points.items()}, out / "reference.pt")
    del ref, points
    gc.collect()

    for name, kwargs in (("full", {"points": SITES}), ("trim", {"points": SITES, "last_n": 8, "layers": [1, 3]})):
        args = stream.model_args(mp, CONFIG)
        whole = stream.Whole(mp, ckpt, args, tok)
        writer, cap = _capture(mp, whole.model, args, out, name, **kwargs)
        with cap.wrapped(mp):
            logits = _calls(whole, ids)
        writer.finish({})
        torch.save({"logits": logits, "reference_logits": ref_logits}, out / f"{name}.pt")
        del whole, cap
        gc.collect()


def _driven(mp, model, args, out: Path, name: str, run, ids: torch.Tensor):
    """Captures SITES of the prefill of ids and DECODE into the set `name`; saves the logits as <name>.pt."""
    writer, cap = _capture(mp, model, args, out, name, points=SITES)
    with cap.wrapped(mp):
        logits = _calls(run, ids)
    writer.finish({})
    torch.save({"logits": logits}, out / f"{name}.pt")


def streamed_vs_whole(out: Path, device: str = "cpu"):
    """Whole and Streamed on the same calls, each captured; the Engram gather against the full table; the names the
    streamed loader reads, against checkpoint_layout."""
    shim = device == "cpu"
    mp, ckpt, tok = _model_py(shim), _checkpoint(out), tokenizer.load()
    ids = _ids(PROMPT, 1)
    args = stream.model_args(mp, CONFIG)

    whole = stream.Whole(mp, ckpt, args, tok, device)
    _driven(mp, whole.model, args, out, "whole", whole, ids)
    rows = torch.randint(0, min(args.engram_num_embeddings), (1, 300, 24), generator=torch.Generator().manual_seed(3))
    full_rows = [  # forward(): no capture hooks
        whole.model.layers[layer].engram.embed.forward(rows.to(device)).cpu() for layer in args.engram_layer_ids
    ]
    del whole
    gc.collect()

    streamed = stream.Streamed(mp, ckpt, args, tok, device)
    _driven(mp, streamed, args, out, "streamed", streamed, ids)
    with stream.runtime(torch.device(device)):
        gathered = [
            streamed.layers[layer].engram.embed.forward(rows.to(device)).cpu() for layer in args.engram_layer_ids
        ]
    torch.save({"full": full_rows, "gathered": gathered}, out / "engram.pt")
    (out / "names.json").write_text(json.dumps(sorted(streamed.checkpoint_names())))


def _model_py(shim: bool):
    """model.py with REF's shim, or with kernel.py and the grouped sparse_attn of the captures."""
    mp = stream.model_py(shim=shim)
    if not shim:
        from ttiom_golden import upstream

        mp.sparse_attn = upstream.sparse_attn_grouped
    return mp


def sets_cpu(out: Path):
    """sets.capture_into on Whole: points `out` with call records in layers 0 and 3 (prefill and decode step 0), and
    a logits-only prompt."""
    from ttiom_golden import sets

    mp, ckpt, tok = _model_py(True), _checkpoint(out), tokenizer.load()
    ids = _ids(PROMPT, 1)[0].tolist()
    driver = stream.whole_driver(mp, ckpt, CONFIG, tok, "cpu")
    plans = {"calls": sets.Plan(frozenset({"out"}), 2, calls=(0, 3)), "teacher": sets.LOGITS_ONLY}
    for name, plan in plans.items():
        writer = store.SetWriter(name, root=out)
        sets.capture_into(writer, mp, driver, ids, plan, fixture=name, prompt=name, commit="c0ffee", allow_shim=True)
        writer.finish({})
        gc.collect()


def real(out: Path, name: str, n_decode: str, allocator: str):
    """One real prompt streamed on the GPU with its PLAN points (and call records) and n_decode decode steps, as the
    model command captures it, into the set <out>/<name>; allocator is "default" or "managed"."""
    from ttiom import paths

    from ttiom_golden import cli, prompts, sets

    cli._gpu(allocator == "managed")
    mp, checkpoint = cli._model_py(), paths.checkpoint_dir()
    ids = prompts.load()[name]
    plan = dataclasses.replace(sets.PLAN[name], n_decode=int(n_decode))
    config = json.loads((checkpoint / "inference" / "config.json").read_text())
    driver = stream.streamed_driver(mp, checkpoint, config, tokenizer.load())
    writer = store.SetWriter(name, root=out)
    got = sets.capture_into(writer, mp, driver, ids, plan, fixture=name, prompt=name, commit=store.commit())
    writer.finish({"peak_gpu_bytes": got.peak_gpu_bytes})


def managed_peak(out: Path):
    """The managed allocator's peak around a 256 MiB tensor, then after sets.peak_reset() with only 1 MiB held."""
    from ttiom_golden import cli, sets

    cli._gpu(True)
    sets.peak_reset()
    big = torch.empty(256 << 20, dtype=torch.uint8, device="cuda")
    del big
    first = sets.peak()
    sets.peak_reset()
    small = torch.empty(1 << 20, dtype=torch.uint8, device="cuda")
    (out / "peaks.json").write_text(json.dumps({"first": first, "after_reset": sets.peak(), "held": small.numel()}))


SCENARIOS = {
    "real": real,
    "managed_peak": managed_peak,
    "sets_cpu": sets_cpu,
    "capture_cpu": capture_cpu,
    "streamed_vs_whole": streamed_vs_whole,
}


if __name__ == "__main__":
    out = Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    SCENARIOS[sys.argv[2]](out, *sys.argv[4:])
    print(json.dumps({"scenario": sys.argv[2], "seconds": round(time.monotonic() - start, 1)}))
