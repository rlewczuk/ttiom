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


def _capture(mp, model, args, out: Path, name: str, plan):
    writer = store.SetWriter(name, root=out)
    fixed = {"fixture": f"test/{name}", "prompt": name, "rounding": "official", "commit": "c0ffee"}
    shim = sys.modules["kernel"].__name__ != "kernel"  # REF's shim is ttiom.ref.kernels
    cap = capture.Capture(model, args, select=plan.select, sink=writer.add, fixed=fixed, allow_shim=shim)
    return writer, cap


def _mixed():
    """l1-inject's table on the small config, prefill rows 40 or the last 8: every layer's routed.out (derived),
    router and attn.topk; layer 1's Engram points; most of `all` at layer 3; `core` at the last 8; all in decode."""
    from ttiom_golden import sets

    from ttiom.ref.dump import POINT_SETS  # isort: skip
    from ttiom.ref.points import TOP  # isort: skip

    all_, core, prefill = POINT_SETS["all"], POINT_SETS["core"], ("prefill",)
    return sets.Plan.from_rules(
        len(DECODE),
        [
            sets.Rule(frozenset({"routed.out", "router.picks", "router.weights", "attn.topk"}), phases=prefill),
            sets.Rule(frozenset({"in", "engram.in", "engram.gate"}), layers=(1,), phases=prefill),
            sets.Rule(all_ - TOP - {"attn.q", "attn.o", "routed.h", "routed.each"}, layers=(3,), phases=prefill),
            sets.Rule(core, last_n=8, phases=prefill),
            sets.Rule(frozenset({"ids", "embed"}), phases=prefill),
            sets.Rule(all_, phases=("decode",)),
        ],
        derive={"routed.out"},
    )


def capture_cpu(out: Path):
    """DeepSeekReference.points(SITES) and Capture on Whole, on the same calls; then Capture with last_n and a layer
    filter, with the mixed plan (its file selection saved as mixed.json), and with the mixed plan and layer 3's
    shared expert output changed after the capture saw it (the exception saved as corrupt.json)."""
    from ttiom_golden import sets

    mp, ckpt, tok = stream.model_py(shim=True), _checkpoint(out), tokenizer.load()
    ids = _ids(PROMPT, 1)
    ref = testing.DeepSeekReference(ckpt, CONFIG, tokenizer=tok)
    points = ref.points(SITES)
    ref_logits = _calls(lambda x, pos, ref=ref: ref._run(x, pos)[0], ids)
    torch.save({"/".join(map(str, k)): v for k, v in points.items()}, out / "reference.pt")
    del ref, points
    gc.collect()

    plans = {
        "full": sets.Plan(frozenset(SITES), len(DECODE)),
        "trim": sets.Plan(frozenset(SITES), len(DECODE), last_n=8, layers=(1, 3)),
        "mixed": _mixed(),
        "corrupt": _mixed(),
    }
    for name, plan in plans.items():
        args = stream.model_args(mp, CONFIG)
        whole = stream.Whole(mp, ckpt, args, tok)
        writer, cap = _capture(mp, whole.model, args, out, name, plan)
        if name == "corrupt":
            shared = whole.model.layers[3].ffn.shared_experts
            shared.register_forward_hook(lambda m, a, o: o + 1)  # after the Capture's hook: ffn.out changes
            try:
                with cap.wrapped(mp):
                    _calls(whole, ids)
            except AssertionError as e:
                written = sorted(p.relative_to(writer.dir).as_posix() for p in writer.dir.rglob("*.safetensors"))
                (out / "corrupt.json").write_text(json.dumps({"error": str(e), "written": written}))
            writer.abort()
            continue
        with cap.wrapped(mp):
            logits = _calls(whole, ids)
        writer.finish({})
        torch.save({"logits": logits, "reference_logits": ref_logits}, out / f"{name}.pt")
        (out / f"{name}.json").write_text(json.dumps(cap.selected))
        del whole, cap
        gc.collect()


def _driven(mp, model, args, out: Path, name: str, run, ids: torch.Tensor):
    """Captures SITES of the prefill of ids and DECODE into the set `name`; saves the logits as <name>.pt."""
    from ttiom_golden import sets

    writer, cap = _capture(mp, model, args, out, name, sets.Plan(frozenset(SITES), len(DECODE)))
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


# (tokens, session, decode spans): above and below the 128-token window, odd lengths, a long one after a short one
TRACE_DOCS = ((300, 5, [[100, 150], [200, 260]]), (7, 9, []), (129, 2, [[120, 129]]), (40, 0, []), (200, 11, []))


def trace_cpu(out: Path):
    """trace.route on one batch of TRACE_DOCS, on each document alone and with 3 layers, on one Streamed whose
    checkpoint reads and Engram table lookups are logged; the Gate's values in Streamed.forward on each document
    alone (a fresh Streamed each); then trace.run's files. Arrays in routes.npz as <run>/<doc>/<layer>/<picks or
    weights>, the logs in logs.json."""
    import numpy as np

    from ttiom_golden import trace

    mp, ckpt, tok = _model_py(True), _checkpoint(out), tokenizer.load()
    docs = [_ids(n, 20 + i)[0].tolist() for i, (n, _, _) in enumerate(TRACE_DOCS)]
    arrays, logs = {}, {}

    def keep(run: str, routes, first: int = 0):
        for d, (picks, weights) in enumerate(routes, start=first):
            for layer, (p, w) in enumerate(zip(picks, weights, strict=True)):
                arrays[f"{run}/{d}/{layer}/picks"], arrays[f"{run}/{d}/{layer}/weights"] = p, w

    def build(max_seq_len: int):
        return stream.Streamed(mp, ckpt, stream.model_args(mp, CONFIG, max_seq_len=max_seq_len), tok, "cpu")

    model = build(stream.max_seq_len(max(map(len, docs)), 0))
    names, tables = [], []
    tensor, rows = model.checkpoint.tensor, model.layers[1].engram.embed.rows
    table = rows.table
    model.checkpoint.tensor = lambda name: (names.append(name), tensor(name))[1]
    rows.table = lambda layer: (tables.append(layer), table(layer))[1]

    def logged(run: str, docs, layers: int, first: int = 0, model=model):
        names.clear(), tables.clear()
        keep(run, trace.route(model, docs, layers), first)
        logs[run] = {"names": list(names), "tables": list(tables)}

    logged("batch", docs, CONFIG.n_layers)
    for d, ids in enumerate(docs):
        logged(f"alone{d}", [ids], CONFIG.n_layers, d)
    logged("layers3", docs, 3)
    for key in [k for k in arrays if k.startswith("alone")]:
        arrays["alone/" + key.split("/", 1)[1]] = arrays.pop(key)
    del model
    gc.collect()

    for d, ids in enumerate(docs):
        ref, got = build(stream.max_seq_len(len(ids), 0)), {}
        for i, block in enumerate(ref.layers):
            block.ffn.gate.register_forward_hook(
                lambda m, a, o, i=i, got=got: got.__setitem__(i, (o[1].to(torch.int16).numpy(), o[0].clone().numpy()))
            )
        ref(torch.tensor([ids]), 0)
        keep("forward", [([got[i][0] for i in sorted(got)], [got[i][1] for i in sorted(got)])], d)
        del ref
        gc.collect()

    batch = [
        trace.Document(s, ids, [tuple(x) for x in spans]) for ids, (_, s, spans) in zip(docs, TRACE_DOCS, strict=True)
    ]
    trace.run(
        out / "b.trace",
        batch,
        layers=CONFIG.n_layers,
        build=build,
        provenance={"synthetic": True},
        allocator="cpu",
        batch=3,
    )
    np.savez(out / "routes.npz", **arrays)
    (out / "logs.json").write_text(json.dumps(logs))


SCENARIOS = {
    "trace_cpu": trace_cpu,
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
