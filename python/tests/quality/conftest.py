# SPDX-License-Identifier: Apache-2.0
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

from ttiom.quality.rows import Row

SEGS, N, V = ("code", "docs", "english"), 200, 2000
_ORACLE = Path(__file__).resolve().parents[1] / "oracle" / "strata_quant_quality.py"


@pytest.fixture(scope="session")
def oracle():
    """Strata's read_run and compare, vendored verbatim (python/tests/oracle)."""
    spec = importlib.util.spec_from_file_location("strata_quant_quality", _ORACLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_rows(path: Path, ids: dict[str, list[int]]) -> None:
    """acceptance.md's row checks on a written rows file, from its text: per segment of `ids` (in order), one row per
    position 0 … len - 2 in the .seg.json's line range, target = ids[pos + 1], 64 `id:logp` entries in non-increasing
    logp order, argmax equal to the first entry, a correct argmax==target flag, and logsumexp(top 64) <= 1e-6."""
    lines = path.read_text().splitlines()
    segs = json.loads(Path(f"{path}.seg.json").read_text())["segments"]
    assert [s["name"] for s in segs] == list(ids)
    first = 0
    for s in segs:
        seg_ids = ids[s["name"]]
        n = len(seg_ids) - 1
        assert (s["first_line"], s["end_line"], s["n"]) == (first, first + n, n)
        for pos, line in enumerate(lines[first : first + n]):
            f = line.split("\t")
            where = f"{s['name']} pos {pos}"
            assert len(f) == 8 + 64, where
            assert int(f[0]) == pos, where
            assert int(f[1]) == seg_ids[pos + 1], where
            top = [(int(i), float(lp)) for i, lp in (z.split(":") for z in f[8:])]
            lps = [lp for _, lp in top]
            assert all(a >= b for a, b in zip(lps, lps[1:], strict=False)), where
            assert int(f[3]) == top[0][0] and float(f[4]) == top[0][1], where
            assert int(f[5]) == int(int(f[3]) == int(f[1])), where
            m = max(lps)
            assert m + math.log(sum(math.exp(lp - m) for lp in lps)) <= 1e-6, where
        first += n
    assert len(lines) == first


def assert_matches_oracle(ours: dict, theirs: dict) -> None:
    """acceptance.md: every number within 1e-12 relative (1e-15 absolute where the oracle's is 0), counts equal."""
    assert list(ours) == list(theirs)
    for seg, want in theirs.items():
        got = ours[seg]
        assert list(got) == list(want), seg
        for key, w in want.items():
            g = got[key]
            if key == "positions":
                assert type(g) is int and g == w, (seg, key)
            elif math.isnan(w):
                assert math.isnan(g), (seg, key)
            elif w == 0:
                assert abs(g) <= 1e-15, (seg, key, g)
            else:
                assert abs(g - w) <= 1e-12 * abs(w), (seg, key, g, w)


def _row(pos, target, top, eos_lp=-5.0):
    top = tuple(sorted(top, key=lambda t: (-t[1], t[0])))
    lt = dict(top).get(target, top[-1][1] - 1.0)
    return Row(pos, target, lt, top[0][0], top[0][1], eos_lp, top)


def synthetic(seed: int = 7):
    """Teacher and run rows: 3 segments x 200 positions; the run's lists miss some Teacher tokens, both have tied
    logps and logps down to -80, and the run lacks a few positions."""
    g = np.random.default_rng(seed)
    teacher, run = {}, {}
    for s, seg in enumerate(SEGS):
        t_rows, r_rows = [], []
        for pos in range(N):
            ids = g.choice(V, 64, replace=False)
            lps = np.sort(g.uniform(-80, 0, 64))[::-1]
            lps[: g.integers(0, 4)] = 0.0  # ties at the top, near p = 1 after renormalizing
            if pos % 7 == 0:
                lps[10:20] = lps[10]  # a run of ties
            target = int(ids[g.integers(0, 64)]) if pos % 3 else int(g.integers(0, V))
            t_rows.append(_row(pos, target, zip(ids.tolist(), lps.tolist(), strict=True)))
            if s == 2 and pos in (0, 5, 199):
                continue
            r_ids = ids.copy()
            missing = g.choice(64, g.integers(0, 12), replace=False)
            r_ids[missing] = V + g.choice(V, len(missing), replace=False)  # tokens the Teacher does not list
            r_lps = np.clip(lps + g.normal(0, 0.5 + 3 * (pos % 2), 64), -80, 0)
            if pos % 5 == 0:
                r_lps[30:40] = r_lps[30]
            r_rows.append(_row(pos, target, zip(r_ids.tolist(), r_lps.tolist(), strict=True)))
        teacher[seg], run[seg] = t_rows, r_rows
    return teacher, run
