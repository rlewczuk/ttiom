# SPDX-License-Identifier: Apache-2.0
"""ttiom-ref profile build: check the routing traces of a trace run and count them into the Usage Profile.

Checks (any violation fails, naming file, session, layer and pos): every token of every document in index.json is
covered exactly once at each of the L layers; every row has 6 distinct experts in 0..383; every row's gate weights
sum to 1.5 +- 1e-3. Deterministic in its inputs, with no timestamps: a rerun gives the same bytes."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from ttiom.ref import traces as trace_codec
from ttiom.ref import usage_profile
from ttiom.ref.calibration import reader
from ttiom.ref.profile import plan
from ttiom.ref.profile.golden import CHECKOUT

DEFAULT_OUT = CHECKOUT / "data" / "usage-profile"
PROFILE, CALIBRATION, MANIFEST = "usage-profile.shipped", "calibration.json", "manifest.json"
K, EXPERTS, WEIGHT_SUM, WEIGHT_TOL = 6, 384, 1.5, 1e-3
MODEL = "DeepSeek-V4.1-Flash-1017"
TOP = 32


class BuildError(ValueError):
    """A trace that fails a structural check, or inputs that do not belong together."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def layer_stats(counts: np.ndarray) -> dict:
    """The coefficient of variation (population std / mean over the experts) and the top-32 share of one layer."""
    c = counts.astype(np.float64)
    total = c.sum()
    cv = float(c.std() / c.mean()) if total else None
    top = float(np.sort(c)[::-1][:TOP].sum() / total) if total else None
    return {"cv": cv, "top32_share": top}


def _atomic_write(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _check_rows(where: str, pos: int, experts: np.ndarray, weights: np.ndarray) -> None:
    bad = np.flatnonzero(((experts < 0) | (experts >= EXPERTS)).any(axis=1))
    if bad.size:
        r = bad[0]
        raise BuildError(f"{where} pos {pos + r}: experts {experts[r].tolist()} outside 0..{EXPERTS - 1}")
    s = np.sort(experts, axis=1)
    bad = np.flatnonzero((s[:, 1:] == s[:, :-1]).any(axis=1))
    if bad.size:
        r = bad[0]
        raise BuildError(f"{where} pos {pos + r}: experts {experts[r].tolist()}: {len(set(s[r]))} distinct, not {K}")
    sums = weights.astype(np.float64).sum(axis=1)
    bad = np.flatnonzero(np.abs(sums - WEIGHT_SUM) > WEIGHT_TOL)
    if bad.size:
        r = bad[0]
        raise BuildError(f"{where} pos {pos + r}: gate weights sum to {sums[r]:.4f}, not {WEIGHT_SUM} +- {WEIGHT_TOL}")


def check_and_count(traces: Path) -> tuple[np.ndarray, dict]:
    """The [L, 384] pick counts of the traces after every check, and index.json."""
    traces = Path(traces)
    index = plan.read_index(traces)
    if index is None:
        raise BuildError(f"{traces}: no {plan.INDEX}")
    L = index["options"]["layers"]
    counts = np.zeros((L, EXPERTS), np.uint64)
    for name, entries in sorted(index["files"].items()):
        path = traces / name
        if not path.is_file():
            raise BuildError(f"{path}: missing")
        layers = trace_codec.read_header(path)["layers"]
        if layers != L:
            raise BuildError(f"{path}: header layers {layers}, but the plan's {L}")
        mine = {}
        for e in entries:
            mine[e["session"]] = np.zeros((L, e["tokens"]), np.uint16)
        for kind, h, experts, weights, *_ in trace_codec.read_trace(path):
            if kind != "step":
                continue
            session, layer, pos, tokens = h["session"], h["layer"], h["pos"], h["tokens"]
            where = f"{name}: session {session} layer {layer}"
            if session not in mine:
                raise BuildError(f"{where} pos {pos}: session not planned in {name}")
            if h["k"] != K or layer >= L or pos + tokens > mine[session].shape[1]:
                raise BuildError(f"{where} pos {pos}: k {h['k']}, {tokens} tokens: outside the plan")
            _check_rows(where, pos, experts, weights)
            mine[session][layer, pos : pos + tokens] += 1
            counts[layer] += np.bincount(experts.ravel(), minlength=EXPERTS).astype(np.uint64)
        for session, c in mine.items():
            bad = np.argwhere(c != 1)
            if bad.size:
                layer, pos = bad[0]
                what = "missing" if c[layer, pos] == 0 else f"covered {c[layer, pos]} times"
                raise BuildError(f"{name}: session {session} layer {layer} pos {pos}: {what}")
    return counts, index


def build(traces: Path, out: Path | None = None, calibration_dir: Path | None = None) -> dict:
    """Check the traces, write OUT/usage-profile.shipped and OUT/calibration.json (the set's calibration.json with
    `profile`); returns `profile`. The default OUT (the committed profile) takes only a finished 40-layer run."""
    traces = Path(traces)
    out = Path(out) if out is not None else DEFAULT_OUT
    cal_dir = Path(calibration_dir) if calibration_dir is not None else reader.default_dir()
    cal = json.loads((cal_dir / CALIBRATION).read_text())
    index = plan.read_index(traces)
    if index is None:
        raise BuildError(f"{traces}: no {plan.INDEX}")
    options = index["options"]
    if options["ids_sha256"] != cal["ids_sha256"]:
        raise BuildError(f"{traces} traced ids_sha256 {options['ids_sha256']}, but {cal_dir} has {cal['ids_sha256']}")
    if out.resolve() == DEFAULT_OUT.resolve():
        full = options["source"] == "golden" and options["limit_tokens"] is None
        if options["layers"] != plan.LAYERS or not full or not (traces / MANIFEST).is_file():
            raise BuildError(
                f"--out {out} is the committed profile: it takes only {plan.LAYERS} layers of a finished full golden"
                f" run ({traces} has {options['layers']} layers, source {options['source']}, limit_tokens"
                f" {options['limit_tokens']}); give another --out"
            )
    counts, index = check_and_count(traces)
    tokens = sum(e["tokens"] for es in index["files"].values() for e in es)
    profile = usage_profile.UsageProfile(counts, K, tokens, cal["name"], MODEL)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / f"{PROFILE}.tmp"
    usage_profile.write(tmp, profile)
    os.replace(tmp, out / PROFILE)
    manifest = traces / MANIFEST
    summary = {
        "sha256": _sha256(out / PROFILE),
        "layers": len(counts),
        "k": K,
        "tokens": tokens,
        "source": cal["name"],
        "traces": str(traces.resolve()),
        "manifest_sha256": _sha256(manifest) if manifest.is_file() else None,
        "per_layer": [{"layer": i} | layer_stats(c) for i, c in enumerate(counts)],
    }
    doc = {k: v for k, v in cal.items() if k not in ("profile", "compare")} | {"profile": summary}
    _atomic_write(out / CALIBRATION, (json.dumps(doc, indent=2) + "\n").encode())
    return summary
