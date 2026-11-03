# SPDX-License-Identifier: Apache-2.0
"""ttiom-golden trace (docs/REFDATA.md § Routing traces): several B = 1 documents per pass over the checkpoint,
layer-major, recording only the Gate's picks and weights into one routing trace (docs/formats.md § Routing trace)
with a JSON sidecar; and --finish, which adopts a staged run as the write-once set refdata/traces/calibration/.
"""

import dataclasses
import json
import os
import re
import time
from collections.abc import Callable, Sequence
from pathlib import Path, PurePosixPath

import torch

from ttiom_golden import sets, store, stream

from ttiom.ref.traces import TraceWriter  # isort: skip  (python/src: ttiom_golden puts it on sys.path)

WRITER = "ttiom-golden trace"
LAYERS = 40
MANAGED_ABOVE = 12_288  # tokens: the caching allocator runs out near 14K (cs2's 15,217 peaked at 33.7 GB)


class BatchError(ValueError):
    """A batch file, or a --prompt, the driver refuses."""


class FinishError(ValueError):
    """A staged run --finish refuses to adopt; nothing was moved."""


@dataclasses.dataclass(frozen=True)
class Document:
    session: int
    ids: list[int]
    decode: list[tuple[int, int]]


@dataclasses.dataclass(frozen=True)
class Batch:
    batch: int | None
    layers: int | None
    documents: list[Document]


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _document(i: int, d, vocab_size: int) -> Document:
    if not isinstance(d, dict):
        raise BatchError(f"document {i}: not an object")
    session, ids, decode = d.get("session"), d.get("ids"), d.get("decode", [])
    if not _is_int(session) or not 0 <= session < 1 << 32:
        raise BatchError(f"document {i}: session {session!r} is not an int in u32")
    if not isinstance(ids, list) or not ids:
        raise BatchError(f"document {i}: empty, or ids not a list")
    if not all(_is_int(x) and 0 <= x < vocab_size for x in ids):
        raise BatchError(f"document {i}: ids outside the vocabulary [0, {vocab_size})")
    spans, prev = [], 0
    for span in decode if isinstance(decode, list) else [None]:
        ok = isinstance(span, list) and len(span) == 2 and all(map(_is_int, span))
        if not ok or not prev <= span[0] < span[1] <= len(ids):
            raise BatchError(
                f"document {i}: decode spans {decode!r} are not sorted, disjoint, non-empty spans in [0, {len(ids)}]"
            )
        spans.append((span[0], span[1]))
        prev = span[1]
    return Document(session, ids, spans)


def read_batch(path: Path | str, *, vocab_size: int) -> Batch:
    """PIPELINE's batch file {"batch", "layers" (optional), "documents": [{"session", "ids", "decode"}]}; BatchError
    names what is wrong. Decode spans are [start, end) pairs, sorted, non-empty, adjacent allowed."""
    try:
        obj = json.loads(Path(path).read_text())
    except (OSError, ValueError) as e:
        raise BatchError(f"{path}: not a readable JSON file ({e})") from e
    if not isinstance(obj, dict):
        raise BatchError(f"{path}: not a JSON object")
    batch, layers, documents = obj.get("batch"), obj.get("layers"), obj.get("documents")
    if not _is_int(batch):
        raise BatchError(f"{path}: batch {batch!r} is not an int")
    if layers is not None and not _is_int(layers):
        raise BatchError(f"{path}: layers {layers!r} is not an int")
    if not isinstance(documents, list) or not documents:
        raise BatchError(f"{path}: no documents")
    return Batch(batch, layers, [_document(i, d, vocab_size) for i, d in enumerate(documents)])


def use_managed(longest: int, forced: bool) -> bool:
    """CUDA managed memory for a longest document over MANAGED_ABOVE tokens, or when --managed-memory asks."""
    return forced or longest > MANAGED_ABOVE


def sidecar_path(out: Path) -> Path:
    """OUT.trace's sidecar OUT.json; ValueError when out does not end in .trace."""
    out = Path(out)
    if out.suffix != ".trace":
        raise ValueError(f"--out {out} must end in .trace")
    return out.with_suffix(".json")


class _Stop(Exception):
    """Raised by the last traced layer's Gate hook: its Routed Experts and everything after never run."""


# model.py's shared_attn fields (L1169-1183): what a document's layer i hands to its layer i + 1
_SHARED = ("topk_idxs", "candidates", "compress_kv", "index_k")


@dataclasses.dataclass
class _State:
    """One document between two layers (Spec § Several documents per pass)."""

    h: torch.Tensor
    pre_mix: torch.Tensor
    hashes: torch.Tensor | None
    shared: dict


def _saved(block, shared, tokens: int) -> dict:
    """The shared_attn fields after the document's run of block. compress_kv and index_k alias a source's cache
    buffer, whose rows the next document's run of that layer overwrites: those are copied, rows [:1, :T // ratio]
    (consumers slice [:bsz, :compress_len]). topk_idxs and candidates are fresh tensors no one writes in place."""
    saved = {name: getattr(shared, name) for name in _SHARED}
    attn = block.attn
    sources = (
        ("compress_kv", getattr(attn, "compress_kv_cache", None), attn.compress_ratio),
        ("index_k", getattr(attn.indexer, "k_cache", None), attn.compress_ratio),
    )
    for name, buffer, ratio in sources:
        if buffer is not None and saved[name] is buffer:
            saved[name] = buffer[:1, : tokens // ratio].clone()
    return saved


def route(model: stream.Streamed, docs: Sequence[Sequence[int]], layers: int) -> list[tuple[list, list]]:
    """Per document, the Gate's picks (i16) and weights (f32), [T, k] numpy arrays of layers 0..layers-1, from one
    pass over model's layers: layer i runs for every document (its state restored, then saved) before layer i + 1.
    Each document is a B = 1 prefill at start_pos 0, as Streamed.forward runs it. Layer layers-1 stops after its
    Gate, so its Routed Experts, later layers, the norm and the head are never loaded."""
    if not 1 <= layers <= len(model.layers):
        raise ValueError(f"layers {layers} is not in 1..{len(model.layers)}")
    mp, shared = model.mp, model.mp.shared_attn
    picks = [[None] * layers for _ in docs]
    weights = [[None] * layers for _ in docs]
    at = [0, 0]  # the running layer and document

    def record(gate, args, out):
        w, idx = out  # [T, k]: MoE.forward flattens B = 1
        layer, d = at
        picks[d][layer] = idx.to(torch.int16).cpu().numpy()
        weights[d][layer] = w.cpu().clone().numpy()
        if layer == layers - 1:
            raise _Stop

    # prepend: before Streamed's _load_experts hook, so the stop comes before the last layer's experts load
    handles = [model.layers[i].ffn.gate.register_forward_hook(record, prepend=True) for i in range(layers)]
    engram = [i for i, block in enumerate(model.layers) if block.engram is not None]
    try:
        with torch.inference_mode(), stream.runtime(model.device):
            states = []
            with model._loaded(model.embed, "embed."):
                for ids in docs:
                    x = torch.tensor([list(ids)], device=model.device)
                    hashes = model.engram_hash(x, 0, None) if model.engram_hash is not None else None
                    h = model.embed(x).unsqueeze(2).repeat(1, 1, model.hc_mult, 1)
                    pre_mix = mp.make_identity_pre_mix(h, model.hc_mult)
                    states.append(_State(h, pre_mix, hashes, dict.fromkeys(_SHARED)))
            for i in range(layers):
                block = model.layers[i]
                with model._loaded(block, f"layers.{i}."):
                    for d, st in enumerate(states):
                        at[:] = i, d
                        for name in _SHARED:
                            setattr(shared, name, st.shared[name])
                        h = st.h
                        if block.engram is not None:
                            h = block.engram(h, st.hashes[:, :, block.engram.layer_hash_index, :], None)
                        try:
                            st.h, st.pre_mix = block(h, 0, st.pre_mix, None)
                        except _Stop:
                            continue
                        st.shared = _saved(block, shared, h.size(1))
                if engram and i == engram[-1]:
                    for st in states:
                        st.hashes = None
    finally:
        for handle in handles:
            handle.remove()
    return list(zip(picks, weights, strict=True))


_EVERY_CALL = "every call through all layers in order"
assert _EVERY_CALL in sets.ADAPT_STREAMED[0]
ADAPT_LAYER_MAJOR = (
    "a batch's documents run layer-major (ttiom_golden.trace.route): layer i for every document, then layer i + 1, "
    "each document a B = 1 prefill at start_pos 0; its h, pre_mix, Engram hashes and model.py's shared_attn fields "
    "are saved after each layer and restored before the next, with the rows of the source caches that compress_kv "
    "and index_k alias copied"
)
ADAPT_UNION = (
    "a layer's Routed Experts are loaded once per batch, the union of its documents' picks (a reload would be the "
    "same bytes in a fresh allocation)"
)
ADAPT_STOP = (
    "the pass stops after the Gate of its last layer: that layer's Routed Experts, the final norm and the head never "
    "run; only the Gate's picks and weights are recorded"
)


def adaptations(max_seq_len: int, managed: bool) -> list[str]:
    """The sidecar's adaptations: the model sets' streamed ones with the layer-major interleave in place of "every
    call through all layers in order", the union loading, the stop, max_seq_len, and managed memory when used."""
    streamed = [sets.ADAPT_STREAMED[0].replace(_EVERY_CALL, "the documents interleaved layer-major (below)")]
    out = [sets.ADAPT_GROUPED, *streamed, *sets.ADAPT_STREAMED[1:], ADAPT_LAYER_MAJOR, ADAPT_UNION, ADAPT_STOP]
    out.append(f"max_seq_len {max_seq_len} from the longest document (model.py's default 4,096): cache sizes only")
    return out + ([sets.ADAPT_MANAGED] if managed else [])


def since_start() -> float:
    """Seconds since this process started (/proc/self/stat's starttime), so the Python and torch imports count."""
    ticks = int(Path("/proc/self/stat").read_text().rpartition(")")[2].split()[19])  # field 22
    return time.clock_gettime(time.CLOCK_BOOTTIME) - ticks / os.sysconf("SC_CLK_TCK")


def tmp_paths(out: Path) -> list[Path]:
    """The .tmp files a run of OUT.trace writes before renaming them."""
    return [p.with_name(p.name + ".tmp") for p in (Path(out), sidecar_path(out))]


def run(
    out: Path,
    docs: Sequence[Document],
    *,
    layers: int,
    build: Callable[[int], stream.Streamed],
    provenance: dict,
    allocator: str,
    batch: int | None = None,
    managed: bool = False,
) -> dict:
    """One batch: build(max_seq_len) gives the Streamed, route() the picks and weights, written as the trace OUT
    (TraceWriter into OUT.trace.tmp) and its sidecar (into OUT.json.tmp); the sidecar is renamed into place, then the
    trace. Returns the sidecar."""
    out = Path(out)
    side = sidecar_path(out)
    trace_tmp, side_tmp = tmp_paths(out)
    sets.peak_reset()
    model = build(stream.max_seq_len(max(len(d.ids) for d in docs), 0))
    build_s = since_start()
    load_s, load = [0.0], model._load

    def timed(*args, **kwargs):
        start = time.monotonic()
        try:
            return load(*args, **kwargs)
        finally:
            load_s[0] += time.monotonic() - start

    model._load = timed
    routes = route(model, [d.ids for d in docs], layers)
    peak = sets.peak()
    with TraceWriter(trace_tmp, layers, writer=WRITER) as writer:
        for d, (picks, weights) in zip(docs, routes, strict=True):
            writer.document(d.session, picks, weights, d.decode)
    digest = store._sha256(trace_tmp)
    wall_s = since_start()
    tokens = sum(len(d.ids) for d in docs)
    sidecar = {
        "batch": batch,
        "layers": layers,
        "documents": [{"session": d.session, "tokens": len(d.ids)} for d in docs],
        "tokens": tokens,
        "wall_s": round(wall_s, 3),
        "build_s": round(build_s, 3),
        "load_s": round(load_s[0], 3),
        "tokens_per_s": round(tokens / wall_s, 3),
        "peak_gpu_bytes": peak,
        "allocator": allocator,
        "max_seq_len": model.args.max_seq_len,
        "adaptations": adaptations(model.args.max_seq_len, managed),
        "trace_sha256": digest,
        "provenance": provenance,
    }
    side_tmp.write_text(json.dumps(sidecar, indent=2) + "\n")
    os.replace(side_tmp, side)
    os.replace(trace_tmp, out)
    return sidecar


_SHARED_PROVENANCE = ("ttiom_commit", "uv_lock_sha256", "upstream_sha256")
_BATCH_FILE = re.compile(r"^\d+\.json$")


def _sidecars(staging: Path) -> dict[str, dict]:
    """{NNNN: its sidecar} of every batches/NNNN.json, after the checks of Spec § Finish on the files."""
    stray = sorted(p.relative_to(staging).as_posix() for p in staging.rglob("*.tmp"))
    if stray:
        raise FinishError(f"{staging}: leftover *.tmp files {stray}: an interrupted batch")
    if not (staging / "index.json").is_file():
        raise FinishError(f"{staging}: index.json is missing")
    names = sorted(p.stem for p in (staging / "batches").glob("*.json") if _BATCH_FILE.match(p.name))
    if not names:
        raise FinishError(f"{staging}: no batches/NNNN.json")
    missing = [f for n in names for f in (f"{n}.trace", f"{n}.json") if not (staging / f).is_file()]
    if missing:
        raise FinishError(f"{staging}: missing {missing}")
    extra = sorted(p.name for p in staging.glob("*.trace") if p.stem not in names)
    if extra:
        raise FinishError(f"{staging}: {extra} have no batch file")
    sidecars = {}
    for n in names:
        try:
            sidecar = json.loads((staging / f"{n}.json").read_text())
        except ValueError as e:
            raise FinishError(f"{staging / n}.json: not JSON ({e})") from e
        if sidecar.get("layers") != LAYERS:
            raise FinishError(f"{n}.json: layers {sidecar.get('layers')}, not {LAYERS}: a fast run is never finished")
        if sidecar.get("trace_sha256") != store._sha256(staging / f"{n}.trace"):
            raise FinishError(f"{n}.trace: its sha256 differs from {n}.json's trace_sha256")
        sidecars[n] = sidecar
    for key in _SHARED_PROVENANCE:
        values = sorted({str(s["provenance"].get(key)) for s in sidecars.values()})
        if len(values) != 1:
            raise FinishError(f"the sidecars differ in provenance {key}: {values}")
    commit = str(next(iter(sidecars.values()))["provenance"].get("ttiom_commit"))
    if commit.endswith("-dirty"):
        raise FinishError(f"ttiom_commit {commit}: the run had uncommitted changes")
    return sidecars


def _manifest(rel: str, sidecars: dict[str, dict]) -> dict:
    provenances = [s["provenance"] for s in sidecars.values()]
    differ = ("utc", "command")  # per batch, even when there is one
    shared = {k: v for k, v in provenances[0].items() if k not in differ and all(p.get(k) == v for p in provenances)}
    utc = sorted(p["utc"] for p in provenances)
    adaptations = list(dict.fromkeys(a for s in sidecars.values() for a in s["adaptations"]))
    return {
        "set": rel,
        "provenance": shared | {"utc_first": utc[0], "utc_last": utc[-1]},
        "layers": LAYERS,
        "batches": [
            {"file": f"{n}.trace", "batch": s["batch"], "sessions": [d["session"] for d in s["documents"]]}
            | {k: s[k] for k in ("tokens", "wall_s", "build_s", "peak_gpu_bytes", "allocator")}
            for n, s in sidecars.items()
        ],
        "tokens": sum(s["tokens"] for s in sidecars.values()),
        "wall_s": round(sum(s["wall_s"] for s in sidecars.values()), 3),
        "adaptations": adaptations,
        "index": "index.json",
    }


def _on_filesystem_of(staging: Path, path: Path):
    existing = next(p for p in [path, *path.parents] if p.exists())
    if staging.stat().st_dev != existing.stat().st_dev:
        raise FinishError(f"{staging} is not on the filesystem of {existing}: the rename would copy")


def finish(staging: Path | str, rel: str, *, root: Path | None = None) -> dict:
    """Check the staged run STAGING (Spec § Finish), write its manifest.json, and adopt it as the write-once set
    refdata/<rel> (store.adopt). Every check comes before anything moves; FinishError names the cause. A rerun after
    an interrupted adopt (STAGING gone, store.interrupted_adopt) completes it. Returns the manifest."""
    staging, root = Path(staging), Path(root) if root is not None else store.root_dir()
    parts = PurePosixPath(rel).parts
    if not parts or PurePosixPath(rel).is_absolute() or ".." in parts:
        raise FinishError(f"--set {rel!r} must be a relative path under refdata/, without ..")
    final = root / rel
    if not staging.exists() and store.interrupted_adopt(rel, root=root):
        store.adopt(staging, rel, root=root)  # resumes the interrupted adopt
        return json.loads((final / store.MANIFEST).read_text())
    if final.exists():
        raise FinishError(f"{final} exists: a set is written once")
    if not staging.is_dir():
        raise FinishError(f"{staging}: no staging directory")
    if staging.resolve().is_relative_to(root.resolve()):
        raise FinishError(f"{staging} must be outside {root}: store.verify fails on unlisted files")
    _on_filesystem_of(staging, root)
    manifest = _manifest(rel, _sidecars(staging))
    tmp = staging / f"{store.MANIFEST}.tmp"
    tmp.write_text(json.dumps(manifest, indent=2) + "\n")
    os.replace(tmp, staging / store.MANIFEST)
    store.adopt(staging, rel, root=root)
    return manifest
