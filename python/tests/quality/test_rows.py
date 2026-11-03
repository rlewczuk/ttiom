# SPDX-License-Identifier: Apache-2.0
"""ttiom.quality.rows on small synthetic logits; expected values from numpy and the formulas of Strata's row writer
(src/dsv41/ds4_main.cpp L1121-1147)."""

import json
import math

import numpy as np
import pytest
import torch

from ttiom.quality.rows import CHUNK, Row, read_rows, rows_from_logits, write_rows

from .conftest import check_rows

V, T, EOS = 300, 9, 1


def _logits(seed: int = 0) -> torch.Tensor:
    g = np.random.default_rng(seed)
    x = g.normal(0, 3, (T, V)).astype(np.float32)
    x[1, [7, 3, 250]] = x[1].max() + 1  # a three-way tie at the argmax: 3 first, then 7, 250
    x[2] = -10.0
    x[2, 200:263] = np.arange(63, dtype=np.float32) + 1  # 63 above the tie
    x[2, [100, 20]] = 0.5  # a tie at the 64th place: the lower id wins the cut
    return torch.from_numpy(x)


def _ids(logits: torch.Tensor) -> list[int]:
    ids = list(np.random.default_rng(1).integers(2, V, T))
    ids[4] = int(logits[3].argmax())  # the target is the argmax at pos 3
    ids[6] = EOS  # the target is eos at pos 5
    return [int(i) for i in ids]


def _expected(ids, logits, eos):
    x = logits.numpy().astype(np.float64)
    lp = x - (np.log(np.exp(x - x.max(1, keepdims=True)).sum(1, keepdims=True)) + x.max(1, keepdims=True))
    out = []
    for pos in range(len(ids) - 1):
        order = np.lexsort((np.arange(V), -logits[pos].numpy()))[:64]
        top = tuple((int(i), float(lp[pos, i])) for i in order)
        le = float(lp[pos, eos]) if eos < V else None
        tgt = ids[pos + 1]
        out.append(Row(pos, tgt, float(lp[pos, tgt]), top[0][0], top[0][1], le, top))
    return out


def _close(a: Row, b: Row) -> None:
    assert (a.pos, a.target, a.argmax) == (b.pos, b.target, b.argmax)
    assert [i for i, _ in a.top64] == [i for i, _ in b.top64]
    assert np.allclose([lp for _, lp in a.top64], [lp for _, lp in b.top64], rtol=0, atol=1e-12)
    assert a.logp_target == pytest.approx(b.logp_target, abs=1e-12)
    assert a.logp_argmax == pytest.approx(b.logp_argmax, abs=1e-12)
    assert (a.logp_eos is None) == (b.logp_eos is None)
    if a.logp_eos is not None:
        assert a.logp_eos == pytest.approx(b.logp_eos, abs=1e-12)


def test_rows_from_logits_matches_numpy():
    logits = _logits()
    ids = _ids(logits)
    rows = rows_from_logits(ids, logits, eos=EOS)
    assert len(rows) == T - 1
    for got, want in zip(rows, _expected(ids, logits, EOS), strict=True):
        _close(got, want)
    assert [i for i, _ in rows[1].top64[:3]] == [3, 7, 250]
    assert rows[3].argmax == rows[3].target
    assert rows[5].target == EOS


def test_ties_at_the_cut_keep_the_lower_id():
    rows = rows_from_logits(_ids(_logits()), _logits())
    top = [i for i, _ in rows[2].top64]
    assert 20 in top and 100 not in top


def test_top64_is_the_stable_descending_order_over_chunks():
    """Rows over three chunks against numpy's lexsort (logit descending, ties to the lower id): ties inside the top 64,
    ties at the cut (also at the chunk boundary), ±inf, fewer than 64 finite logits, coarse logits full of ties."""
    n, v = 2 * CHUNK + 44, 500
    g = np.random.default_rng(7)
    x = g.normal(0, 3, (n, v)).astype(np.float32)
    for r in range(n):
        top = np.lexsort((np.arange(v), -x[r]))[:64]
        if r % 3 == 0:  # ties inside the top 64: three other ids take the value of a top-10 id
            x[r, g.choice(v, 3, replace=False)] = x[r, top[g.integers(10)]]
        if r % 5 == 0 or r in (CHUNK - 1, CHUNK):  # a tie at the cut: ids outside the top 64 take the 64th value
            x[r, g.choice(np.setdiff1d(np.arange(v), top), 2, replace=False)] = x[r, top[63]]
    x[1, [4, 90, 91]] = np.inf
    x[1, :40] = -np.inf
    x[2, 10:] = -np.inf  # 10 finite logits
    x[4] = np.round(x[4])
    logits = torch.from_numpy(x)
    rows = rows_from_logits(list(g.integers(2, v, n + 1)), logits)
    for r, row in enumerate(rows):
        want = [int(i) for i in np.lexsort((np.arange(v), -x[r]))[:64]]
        assert [i for i, _ in row.top64] == want, f"row {r}"
        assert row.argmax == want[0]


def test_eos_out_of_range_is_none():
    logits = _logits()
    rows = rows_from_logits(_ids(logits), logits, eos=V)
    assert all(r.logp_eos is None for r in rows)


def test_logits_need_a_row_per_scored_position():
    logits = _logits()
    assert len(rows_from_logits(_ids(logits), logits[: T - 1])) == T - 1
    with pytest.raises(ValueError, match="logits"):
        rows_from_logits(_ids(logits), logits[: T - 2])


def _row(pos, target, lt, le, top):
    return Row(pos, target, lt, top[0][0], top[0][1], le, tuple(top))


TOP = [(5, -0.25), (9, -1.5)] + [(100 + j, -3.0 - j) for j in range(62)]


def _ds4_line(pos, tgt, lt, la, am, le, lt_ne, top):
    """ds4_main.cpp L1136-1139's fprintf, in Python's printf."""
    head = "%d\t%d\t%.6f\t%d\t%.6f\t%d\t%.6f\t%.6f" % (pos, tgt, lt, am, la, int(am == tgt), le, lt_ne)  # noqa: UP031
    return head + "".join("\t%d:%.6f" % (i, lp) for i, lp in top) + "\n"  # noqa: UP031


def test_row_text_is_strata_s(tmp_path):
    rows = [
        _row(0, 9, -1.5, -2.0, TOP),  # target != eos: logp(target) with eos left out
        _row(1, 1, -0.25, -0.25, TOP),  # the target is eos (id 1): logp(target) unchanged
        _row(2, 9, -1.5, None, TOP),  # eos out of range
    ]
    write_rows(tmp_path / "r.tsv", {"code": rows})
    lines = (tmp_path / "r.tsv").read_text().splitlines(keepends=True)
    ne = math.log(max(1e-300, math.exp(-1.5) / max(1e-300, 1.0 - math.exp(-2.0))))
    assert lines[0] == _ds4_line(0, 9, -1.5, -0.25, 5, -2.0, ne, TOP)
    assert lines[1] == _ds4_line(1, 1, -0.25, -0.25, 5, -0.25, -0.25, TOP)
    assert lines[2] == _ds4_line(2, 9, -1.5, -0.25, 5, -1e30, -1.5, TOP)
    assert lines[2].split("\t")[6] == "-1000000000000000019884624838656.000000"


def test_seg_json_bytes(tmp_path):
    a = [_row(0, 5, -0.25, -2.0, TOP), _row(1, 9, -1.5, -2.0, TOP)]
    b = [_row(0, 7, -1.0, -2.0, TOP)]
    write_rows(tmp_path / "r.tsv", {"code": a, "docs": b})
    text = (tmp_path / "r.tsv.seg.json").read_text()
    ppl_a, ppl_b = math.exp((0.25 + 1.5) / 2), math.exp(1.0)
    assert text == (
        '{"segments": [{"name": "code", "first_line": 0, "end_line": 2, "n": 2, "ppl": %.6f, "top1": %.6f}, '  # noqa: UP031
        '{"name": "docs", "first_line": 2, "end_line": 3, "n": 1, "ppl": %.6f, "top1": %.6f}]}\n'
        % (ppl_a, 0.5, ppl_b, 0.0)
    )
    assert json.loads(text)["segments"][1]["n"] == 1


def test_read_rows_round_trip(tmp_path):
    logits = _logits()
    ids = _ids(logits)
    rows = {"code": rows_from_logits(ids, logits), "docs": rows_from_logits(ids, logits, eos=V)}
    write_rows(tmp_path / "r.tsv", rows)
    check_rows(tmp_path / "r.tsv", {"code": ids, "docs": ids})
    back = read_rows(tmp_path / "r.tsv")
    assert list(back) == ["code", "docs"]
    for name, seg in rows.items():
        assert list(back[name]) == list(range(T - 1))
        for r in seg:
            got = back[name][r.pos]
            assert (got.pos, got.target, got.argmax) == (r.pos, r.target, r.argmax)
            assert got.logp_target == pytest.approx(r.logp_target, abs=5e-7)
            assert [i for i, _ in got.top64] == [i for i, _ in r.top64]
            assert np.allclose([lp for _, lp in got.top64], [lp for _, lp in r.top64], rtol=0, atol=5e-7)
            assert (got.logp_eos is None) == (name == "docs")
    assert all(float(f"{r.logp_target:.6f}") == back["code"][r.pos].logp_target for r in rows["code"])


def test_read_rows_skips_short_lines(tmp_path):
    write_rows(tmp_path / "r.tsv", {"code": [_row(0, 5, -0.25, -2.0, TOP), _row(1, 9, -1.5, -2.0, TOP)]})
    lines = (tmp_path / "r.tsv").read_text().splitlines()
    lines[0] = "\t".join(lines[0].split("\t")[:71])
    (tmp_path / "r.tsv").write_text("\n".join(lines) + "\n")
    assert list(read_rows(tmp_path / "r.tsv")["code"]) == [1]
