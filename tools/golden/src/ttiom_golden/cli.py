# SPDX-License-Identifier: Apache-2.0
"""ttiom-golden env | kernels [--force] [--check] | prompts [--force] | small [--force]
| model [--prompts set,set] [--force] [--managed-memory] [--cut]
| trace --batch FILE --out OUT.trace [--layers N] [--managed-memory] | trace --prompt NAME --out OUT.trace
| trace --finish STAGING --set traces/calibration | verify | reports DIR [--force] | readme.

Run it through scripts/golden (docs/REFDATA.md)."""

import argparse
import dataclasses
import json
import sys
from pathlib import Path

from ttiom_golden import REPO, store

OOM_EXIT = 3


def _dirty() -> bool:
    """A capture runs from a commit: True, with the message, when its sources have uncommitted changes."""
    if store.golden_tree_dirty():
        print(
            "ttiom-golden: tools/golden or python/src/ttiom has uncommitted changes; commit before a capture",
            file=sys.stderr,
        )
        return True
    return False


def _kernel_py():
    from ttiom_golden import upstream

    store.require_sm120()
    return upstream.load(["kernel"])["kernel"]


def _env(args) -> int:
    store.require_sm120()
    print(json.dumps(store.provenance(), indent=2))
    return 0


def _kernels(args) -> int:
    from ttiom.ref import golden

    from ttiom_golden import kernels

    root = store.root_dir()
    if args.check:
        K = _kernel_py()
        n = 0
        for set_name in kernels.SETS:
            set_dir = root / "kernels" / set_name
            n += kernels.check(K, set_name, lambda case, d=set_dir: golden.read(d / f"{case}.safetensors")[0])
        print(f"kernels --check: {n} cases rerun bitwise equal, no NaN")
        return 0
    if _dirty():
        return 1
    K = _kernel_py()
    provenance = store.provenance()
    for set_name in kernels.SETS:
        rel = f"kernels/{set_name}"
        if (root / rel).exists() and not args.force:
            print(f"{rel}: exists, skipped (--force replaces it)")
            continue
        files, manifest = kernels.capture(K, set_name)
        store.write_set(rel, files, manifest | {"provenance": provenance}, force=args.force)
        print(f"{rel}: written, {len(files)} cases")
    store.write_readme((REPO / "docs" / "REFDATA.md").read_text())
    return 0


def _prompts(args) -> int:
    from ttiom_golden import prompts

    if _dirty():
        return 1
    try:
        prompts.write(force=args.force)
    except FileExistsError as e:
        print(e)
        return 1
    print(f"{prompts.REL}: written, {len(prompts.NAMES)} prompts")
    store.write_readme((REPO / "docs" / "REFDATA.md").read_text())
    return 0


def _gpu(managed_memory: bool) -> str:
    """Sets up CUDA before its first use and returns the allocator's name for the manifests."""
    import torch

    from ttiom_golden import managed

    if managed_memory:
        managed.install()
        allocator = "cudaMallocManaged (ttiom_golden.managed)"
    else:
        torch.cuda.memory._set_allocator_settings("expandable_segments:True")  # generate.py L117
        allocator = "torch's caching allocator, expandable_segments (generate.py L117)"
    store.require_sm120()
    return allocator


def _model_py():
    """model.py with kernel.py, and sparse_attn in 16-head groups (the one call-site adaptation)."""
    from ttiom_golden import stream, upstream

    mp = stream.model_py()
    mp.sparse_attn = upstream.sparse_attn_grouped
    return mp


def _small(args) -> int:
    from ttiom.ref import testing, tokenizer

    from ttiom_golden import sets, stream

    allocator = _gpu(False)
    if _dirty():
        return 1
    mp, commit, provenance = _model_py(), store.commit(), store.provenance()
    for name, config in stream.SMALL.items():
        rel = f"model/small/{name}"
        if (store.root_dir() / rel).exists() and not args.force:
            print(f"{rel}: exists, skipped (--force replaces it)")
            continue
        plan = dataclasses.replace(sets.SMALL_PLAN, calls=tuple(range(config.n_layers)))
        writer = store.SetWriter(rel, force=args.force)
        try:
            checkpoint = testing.write_checkpoint(writer.dir / "checkpoint", config, seed=0)
            tok = tokenizer.load() if config.engram_layer_ids else None
            driver = stream.whole_driver(mp, checkpoint, config, tok)
            entries = {}
            for i, prompt in enumerate(sets.SMALL_PROMPTS):
                ids = sets.small_ids(i, config.vocab_size)
                got = sets.capture_into(
                    writer,
                    mp,
                    driver,
                    ids,
                    plan,
                    fixture=rel,
                    prompt=prompt,
                    commit=commit,
                    prefix=prompt,
                    call_steps=None,
                )
                entry = sets.manifest(
                    rel=f"{rel}/{prompt}",
                    name=prompt,
                    ids=ids,
                    plan=plan,
                    args=got.args,
                    result=got.result,
                    adaptations=[sets.ADAPT_GROUPED, sets.ADAPT_FULL_LOGITS],
                    allocator=allocator,
                    wall_seconds=got.wall_seconds,
                    peak_gpu_bytes=got.peak_gpu_bytes,
                    provenance={},
                    call_steps=None,
                )
                del entry["provenance"]
                entries[prompt] = entry
                print(f"{rel}/{prompt}: {entry['wall_seconds']} s, peak {entry['peak_gpu_bytes'] / 1e9:.2f} GB")
            config_json = {k: list(v) if isinstance(v, tuple) else v for k, v in dataclasses.asdict(config).items()}
            writer.finish(
                {
                    "set": rel,
                    "config": config_json,
                    "checkpoint": "checkpoint/: ttiom.ref.testing.write_checkpoint(dir, config, seed=0)",
                    "prompts": entries,
                    "provenance": provenance,
                }
            )
        except BaseException:
            writer.abort()
            raise
        print(f"{rel}: written")
    store.write_readme((REPO / "docs" / "REFDATA.md").read_text())
    return 0


def _model(args) -> int:
    import torch
    from ttiom import paths
    from ttiom.ref import tokenizer, weights

    from ttiom_golden import prompts, sets, stream

    allocator = _gpu(args.managed_memory)
    entries, flagged = prompts.load(), prompts.logits_only()
    try:
        plans = sets.plans(entries, flagged)
    except sets.PlanError as e:
        print(f"ttiom-golden: {e}", file=sys.stderr)
        return 1
    names = args.prompts.split(",") if args.prompts else list(plans)
    unknown = [n for n in names if n not in plans]
    if unknown:
        print(f"ttiom-golden: unknown sets {unknown}; the sets are {list(plans)}", file=sys.stderr)
        return 1
    skipped = [n for n in names if not args.force and (store.root_dir() / f"model/real/{n}").exists()]
    for name in skipped:
        print(f"model/real/{name}: exists, skipped (--force replaces it)")
    names = [n for n in names if n not in skipped]
    if _dirty():
        return 1
    ref_args = weights.config()
    over = False
    for name in names:
        plan = plans[name]
        if plan.budget is None:
            continue
        estimate = sets.estimate_bytes(plan, ref_args, len(entries[plan.prompt or name]))
        if estimate > plan.budget:
            print(
                f"model/real/{name}: estimated {estimate / 1e9:.1f} GB, over its budget of {plan.budget / 1e9:.0f} GB",
                file=sys.stderr,
            )
            over = True
    if over:
        print("ttiom-golden: nothing captured; trim the plan (layer list first)", file=sys.stderr)
        return 1
    mp, commit, provenance = _model_py(), store.commit(), store.provenance()
    checkpoint = paths.checkpoint_dir()
    config = json.loads((checkpoint / "inference" / "config.json").read_text())
    tok, digest = tokenizer.load(), sets.prompts_sha256()
    driver = stream.streamed_driver(mp, checkpoint, config, tok)
    for name in names:
        rel = f"model/real/{name}"
        plan = plans[name]
        prompt = plan.prompt or name

        def attempt(ids, plan=plan, rel=rel, prompt=prompt):
            writer = store.SetWriter(rel, force=args.force)
            try:
                return writer, sets.capture_into(
                    writer, mp, driver, ids, plan, fixture=rel, prompt=prompt, commit=commit
                )
            except BaseException:
                writer.abort()
                raise

        try:
            (writer, got), cut = sets.with_cut(entries[prompt], attempt, cut=args.cut)
        except torch.OutOfMemoryError as e:
            print(
                f"{rel}: out of GPU memory, nothing written; rerun with --managed-memory, or --cut ({e})",
                file=sys.stderr,
            )
            return OOM_EXIT
        ids = entries[prompt] if cut is None else entries[prompt][: cut["to"]]
        adaptations = [
            sets.ADAPT_GROUPED,
            sets.ADAPT_FULL_LOGITS,
            *sets.ADAPT_STREAMED,
            f"max_seq_len {got.args.max_seq_len} (model.py's default 4,096; config.json sets none): cache sizes only",
        ]
        if args.managed_memory:
            adaptations.append(sets.ADAPT_MANAGED)
        if cut is not None:
            adaptations.append(f"cut to the first {cut['to']} of {cut['from']} ids: the full prompt ran out of memory")
        if plan.head_rows is not None:
            adaptations.append(sets.ADAPT_HEAD_ROWS.format(rows=plan.head_rows))
        manifest = sets.manifest(
            rel=rel,
            name=prompt,
            ids=ids,
            plan=plan,
            args=got.args,
            result=got.result,
            adaptations=adaptations,
            allocator=allocator,
            wall_seconds=got.wall_seconds,
            peak_gpu_bytes=got.peak_gpu_bytes,
            provenance=provenance,
            cut=cut,
            prompts_digest=digest,
        )
        writer.finish(manifest)
        print(f"{rel}: written, {manifest['wall_seconds']} s, peak {got.peak_gpu_bytes / 1e9:.2f} GB", flush=True)
        store.write_readme((REPO / "docs" / "REFDATA.md").read_text())
    return 0


def _streamed(config: dict, max_seq_len: int):
    """The trace driver's model: model.py layer-streamed on the GPU, max_seq_len raised (cache sizes only)."""
    from ttiom import paths
    from ttiom.ref import tokenizer

    from ttiom_golden import stream

    mp = _model_py()
    args = stream.model_args(mp, config, max_seq_len=max_seq_len)
    return stream.Streamed(mp, paths.checkpoint_dir(), args, tokenizer.load(), "cuda")


def _refuse(message: str) -> int:
    print(f"ttiom-golden trace: {message}", file=sys.stderr)
    return 1


def _trace(args) -> int:
    """One batch file or golden prompt into OUT.trace and its sidecar, or --finish. Every refusal comes before CUDA
    is touched: the arguments, an existing OUT.trace, the batch or prompt, then uncommitted changes."""
    import torch
    from ttiom import paths

    from ttiom_golden import prompts, trace

    if args.finish is not None:
        if args.set is None or args.out is not None:
            return _refuse("--finish takes --set, and no --out")
        try:
            manifest = trace.finish(Path(args.finish), args.set)
        except trace.FinishError as e:
            return _refuse(str(e))
        print(f"{args.set}: adopted, {len(manifest['batches'])} batches, {manifest['tokens']} tokens")
        return 0
    if args.out is None or args.set is not None:
        return _refuse("--batch and --prompt take --out, and no --set")
    out = Path(args.out)
    try:
        trace.sidecar_path(out)
    except ValueError as e:
        return _refuse(str(e))
    config = json.loads((paths.checkpoint_dir() / "inference" / "config.json").read_text())
    if args.layers is None:
        args.layers = trace.LAYERS  # the full depth, which --finish requires
    if not 1 <= args.layers <= config["n_layers"]:
        return _refuse(f"--layers {args.layers} is not in 1..{config['n_layers']}")
    if out.exists():
        return _refuse(f"{out} exists; a trace is never overwritten")
    try:
        if args.batch is not None:
            batch = trace.read_batch(args.batch, vocab_size=config["vocab_size"])
            if batch.layers is not None and batch.layers != args.layers:
                raise trace.BatchError(f"{args.batch}: layers {batch.layers}, but --layers {args.layers}")
            number, docs = batch.batch, batch.documents
        else:
            entries = prompts.load()
            if args.prompt not in entries:
                raise trace.BatchError(f"unknown prompt {args.prompt!r}; the prompts are {list(entries)}")
            number, docs = None, [trace.Document(0, entries[args.prompt], [])]
    except trace.BatchError as e:
        return _refuse(str(e))
    if _dirty():
        return 1
    managed = trace.use_managed(max(len(d.ids) for d in docs), args.managed_memory)
    allocator = _gpu(managed)
    try:
        sidecar = trace.run(
            out,
            docs,
            layers=args.layers,
            build=lambda max_seq_len: _streamed(config, max_seq_len),
            provenance=store.provenance(),
            allocator=allocator,
            batch=number,
            managed=managed,
        )
    except torch.OutOfMemoryError as e:
        for p in trace.tmp_paths(out):
            p.unlink(missing_ok=True)
        print(f"{out}: out of GPU memory, nothing written ({e})", file=sys.stderr)
        return OOM_EXIT
    print(
        f"{out}: {sidecar['tokens']} tokens, {sidecar['wall_s']} s ({sidecar['tokens_per_s']} tok/s), build "
        f"{sidecar['build_s']} s, load {sidecar['load_s']} s, peak {sidecar['peak_gpu_bytes'] / 1e9:.2f} GB",
        flush=True,
    )
    return 0


def _verify(args) -> int:
    try:
        n = store.verify()
    except store.IntegrityError as e:
        print(f"verify: FAIL {e}", file=sys.stderr)
        return 1
    print(f"verify: OK, {n} files in {store.root_dir()}")
    return 0


def _reports(args) -> int:
    """GOLDEN-CHECK's comparison reports (ttiom.ref.golden.compare's JSON, one file per run) as the set
    reports/ref-<commit>/, all from one clean commit; CPU only. A report re-evaluated under later bounds names the
    tree of python/src/ttiom/ref whose bounds produced its `bound` and `failures` in `bounds_tree`; by default that
    is the run's own ref_tree."""
    files = sorted(Path(args.dir).glob("*.json"))
    if not files:
        print(f"ttiom-golden: no *.json in {args.dir}", file=sys.stderr)
        return 1
    reports = {f.name: json.loads(f.read_text()) for f in files}
    commits = sorted({r["commit"] for r in reports.values()})
    if len(commits) != 1 or not all(c in "0123456789abcdef" for c in commits[0]):
        print(f"ttiom-golden: the reports must come from one clean commit, not {commits}", file=sys.stderr)
        return 1
    commit = commits[0]
    torch_versions = sorted({r["torch"] for r in reports.values()})
    ref_tree = store._run("git", "-C", str(REPO), "rev-parse", f"{commit}:python/src/ttiom/ref")
    bounds_trees = sorted({r.get("bounds_tree", ref_tree) for r in reports.values()})
    if len(bounds_trees) != 1:
        print(f"ttiom-golden: the reports were evaluated under different bounds: {bounds_trees}", file=sys.stderr)
        return 1
    rel = f"reports/ref-{commit}"
    try:
        writer = store.SetWriter(rel, force=args.force)
    except FileExistsError as e:
        print(f"ttiom-golden: {e}", file=sys.stderr)
        return 1
    try:
        runs = []
        for name, r in reports.items():
            writer.add_json(name, r)
            bound = r["bound"]  # None: the run is reported only, so it neither passes nor fails
            runs.append(
                {"file": name, "prompt": r["run"]["prompt"], "mode": r["run"]["mode"], "wall_s": r["wall_s"]}
                | {"peak_rss_anon": r["peak_rss_anon"], "bound": bound}
                | {"pass": None if bound is None else not r["failures"], "failures": len(r["failures"])}
            )
        manifest = {"set": rel, "commit": commit, "torch": ", ".join(torch_versions), "ref_tree": ref_tree}
        manifest["bounds_tree"] = bounds_trees[0]
        writer.finish(manifest | {"runs": runs})
    except BaseException:
        writer.abort()
        raise
    print(f"{rel}: written, {len(runs)} reports")
    store.write_readme((REPO / "docs" / "REFDATA.md").read_text())
    return 0


def _readme(args) -> int:
    store.write_readme((REPO / "docs" / "REFDATA.md").read_text())
    print(f"{store.root_dir() / store.README}: refreshed")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ttiom-golden", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("env", help="print the provenance JSON; fails without CUDA or an sm_120 GPU").set_defaults(run=_env)
    kernels = sub.add_parser("kernels", help="capture refdata/kernels/ from kernel.py on the GPU")
    kernels.add_argument("--force", action="store_true", help="replace sets that exist")
    kernels.add_argument("--check", action="store_true", help="rerun the stored inputs, compare bitwise; write nothing")
    kernels.set_defaults(run=_kernels)
    prompts = sub.add_parser("prompts", help="build the golden prompts' ids into refdata/model/prompts.json (CPU)")
    prompts.add_argument("--force", action="store_true", help="replace the file if it exists")
    prompts.set_defaults(run=_prompts)
    small = sub.add_parser("small", help="capture refdata/model/small/ from model.py whole on the GPU")
    small.add_argument("--force", action="store_true", help="replace sets that exist")
    small.set_defaults(run=_small)
    model = sub.add_parser("model", help="capture refdata/model/real/<set>/ from model.py layer-streamed on the GPU")
    model.add_argument("--prompts", help="comma-separated set names (default: every set, sets.plans)")
    model.add_argument("--force", action="store_true", help="replace sets that exist")
    model.add_argument("--managed-memory", action="store_true", help="allocate through cudaMallocManaged")
    model.add_argument("--cut", action="store_true", help="on out of memory, keep the first 1024*k ids that fit")
    model.set_defaults(run=_model)
    tr = sub.add_parser("trace", help="routing traces from model.py layer-streamed on the GPU (docs/REFDATA.md)")
    source = tr.add_mutually_exclusive_group(required=True)
    source.add_argument("--batch", metavar="FILE", help="a batch file: several documents in one pass")
    source.add_argument("--prompt", metavar="NAME", help="one golden prompt (prompts.json), session 0, prefill")
    source.add_argument("--finish", metavar="STAGING", help="adopt a staged run as the write-once set --set (CPU)")
    tr.add_argument("--out", metavar="OUT.trace", help="the trace; its sidecar is OUT.json")
    tr.add_argument("--layers", type=int, help="trace layers 0..N-1 (default: the full depth, which --finish requires)")
    tr.add_argument("--managed-memory", action="store_true", help="allocate through cudaMallocManaged")
    tr.add_argument("--set", help="--finish: the set under refdata/, e.g. traces/calibration")
    tr.set_defaults(run=_trace)
    sub.add_parser("verify", help="check refdata/SHA256SUMS and the read-only bits").set_defaults(run=_verify)
    reports = sub.add_parser("reports", help="publish DIR/*.json (GOLDEN-CHECK's reports) as reports/ref-<commit>/")
    reports.add_argument("dir", metavar="DIR")
    reports.add_argument("--force", action="store_true", help="replace the set if it exists")
    reports.set_defaults(run=_reports)
    sub.add_parser("readme", help="copy docs/REFDATA.md to refdata/README.md").set_defaults(run=_readme)
    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
