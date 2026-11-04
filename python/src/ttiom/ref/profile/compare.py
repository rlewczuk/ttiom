# SPDX-License-Identifier: Apache-2.0
"""ttiom-ref profile compare: the Usage Profile against Strata's profile-2.25.bin, per layer.

Spearman is the Pearson correlation of average ranks (ties averaged); a constant layer has none (null). The top-32
overlap is |top-32 ∩ top-32| / 32, ties broken by expert index. No threshold: RUN judges the values."""

import json
from pathlib import Path

import numpy as np

from ttiom.ref import usage_profile
from ttiom.ref.calibration import reader
from ttiom.ref.profile.build import CALIBRATION, PROFILE, TOP, _atomic_write, _sha256, layer_stats

STRATA_PROFILE = "/home/rlew/tt/src/ttiom.ref/Strata/data/dsv41/profile-2.25.bin"
STRATA_ROWS, EXPERTS = 43, 384
STRATA_BYTES = 4 * STRATA_ROWS * EXPERTS


def ranks(x: np.ndarray) -> np.ndarray:
    """1-based ranks of x, ties given their average rank."""
    x = np.asarray(x, np.float64)
    order = np.argsort(x, kind="stable")
    sx = x[order]
    starts = np.r_[True, sx[1:] != sx[:-1]]
    first = np.flatnonzero(starts)
    last = np.r_[first[1:], len(x)] - 1
    out = np.empty(len(x))
    out[order] = ((first + last) / 2 + 1)[np.cumsum(starts) - 1]
    return out


def spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    ra, rb = ranks(a), ranks(b)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    denom = np.sqrt((ra * ra).sum() * (rb * rb).sum())
    return float((ra * rb).sum() / denom) if denom > 0 else None


def top(counts: np.ndarray, n: int = TOP) -> np.ndarray:
    """The n experts with the most picks, ties by expert index."""
    return np.lexsort((np.arange(len(counts)), -counts.astype(np.float64)))[:n]


def _summary(values: list) -> dict:
    present = [v for v in values if v is not None]
    return {
        "median": float(np.median(present)) if present else None,
        "minimum": float(min(present)) if present else None,
        "layers": values,
    }


def read_strata(path: Path) -> np.ndarray:
    """Strata's profile: raw LE u32 [43, 384]."""
    data = Path(path).read_bytes()
    if len(data) != STRATA_BYTES:
        raise ValueError(f"{path}: {len(data)} bytes, not {STRATA_BYTES} (raw u32, {STRATA_ROWS} x {EXPERTS})")
    return np.frombuffer(data, "<u4").reshape(STRATA_ROWS, EXPERTS)


def compare(out: Path, strata: Path | str = STRATA_PROFILE, calibration_dir: Path | None = None) -> dict:
    """Compare OUT/usage-profile.shipped with strata's rows 0..L-1; writes CALIBRATION_DIR/compare.json and adds
    `compare` to OUT/calibration.json. Returns the summary."""
    out = Path(out)
    cal_dir = Path(calibration_dir) if calibration_dir is not None else reader.default_dir()
    theirs = read_strata(strata)
    profile_path = out / PROFILE
    mine = usage_profile.read(profile_path).counts
    if len(mine) > STRATA_ROWS or mine.shape[1] != EXPERTS:
        raise ValueError(f"{profile_path}: {mine.shape}, not at most {STRATA_ROWS} layers of {EXPERTS} experts")
    cal_path = out / CALIBRATION
    cal = json.loads(cal_path.read_text())
    layers = []
    for i, (a, b) in enumerate(zip(mine, theirs, strict=False)):
        overlap = len(set(top(a).tolist()) & set(top(b).tolist())) / TOP
        sa, sb = layer_stats(a), layer_stats(b)
        layers.append(
            {"layer": i, "spearman": spearman(a, b), "top32_overlap": overlap}
            | {f"profile_{k}": v for k, v in sa.items()}
            | {f"strata_{k}": v for k, v in sb.items()}
        )
    summary = {
        "spearman": _summary([x["spearman"] for x in layers]),
        "top32_overlap": _summary([x["top32_overlap"] for x in layers]),
        "constant_layers": [x["layer"] for x in layers if x["spearman"] is None],
    }
    report = {
        "profile": {"path": str(profile_path.resolve()), "sha256": _sha256(profile_path)},
        "strata": {"path": str(Path(strata).resolve()), "sha256": _sha256(strata)},
        "summary": summary,
        "layers": layers,
    }
    cal_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write(cal_dir / "compare.json", (json.dumps(report, indent=2) + "\n").encode())
    _atomic_write(cal_path, (json.dumps(cal | {"compare": summary}, indent=2) + "\n").encode())
    return summary
