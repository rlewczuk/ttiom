# SPDX-License-Identifier: Apache-2.0
"""The mxfp4_matmul fixture oracle (test/ops/mxfp4_fixture.py): determinism, the pages' round trip, the values."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from ttiom.convert.quant import dequant_fp4

FIXTURE = Path(__file__).resolve().parents[2] / "test" / "ops" / "mxfp4_fixture.py"


def load_fixture():
    spec = importlib.util.spec_from_file_location("mxfp4_fixture", FIXTURE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def fx():
    return load_fixture()


@pytest.fixture(scope="module")
def out(fx, tmp_path_factory):
    d = tmp_path_factory.mktemp("mxfp4")
    fx.write(d)
    return d


def read_case(out: Path, c: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rows, cols, name = c["rows"], c["cols"], c["name"]
    codes = np.fromfile(out / f"{name}.codes", np.uint8).reshape(rows, cols // 2)
    scales = np.fromfile(out / f"{name}.scales", np.uint8).reshape(rows, cols // 32)
    pages = np.fromfile(out / f"{name}.pages", np.uint8)
    values = np.fromfile(out / f"{name}.values", "<f4").reshape(rows, cols)
    return codes, scales, pages, values


def cases(out: Path) -> list[dict]:
    return json.loads((out / "cases.json").read_text())


def test_deterministic(fx, out, tmp_path):
    fx.write(tmp_path)
    a = sorted(p.name for p in out.iterdir())
    assert a == sorted(p.name for p in tmp_path.iterdir())
    for name in a:
        assert (out / name).read_bytes() == (tmp_path / name).read_bytes(), name


def test_files(out):
    names = [c["name"] for c in cases(out)]
    assert "lossless" in names
    want = {"cases.json"} | {f"{n}.{x}" for n in names for x in ("codes", "scales", "pages", "values")}
    assert {p.name for p in out.iterdir()} == want
    assert sum(p.stat().st_size for p in out.iterdir()) <= 8 << 20
    for c in cases(out):
        assert c["rows"] % 32 == 0 and c["cols"] % 64 == 0
        _, _, pages, _ = read_case(out, c)
        assert pages.size == c["rows"] * c["cols"] // 2048 * 1088


def test_round_trip(fx, out):
    for c in cases(out):
        codes, scales, pages, _ = read_case(out, c)
        got_codes, got_scales = fx.unpack(pages, c["rows"], c["cols"])
        lo, hi = codes & 15, codes >> 4
        plus0 = np.where(lo == 8, 0, lo) | (np.where(hi == 8, 0, hi) << 4)
        np.testing.assert_array_equal(got_codes, plus0.astype(np.uint8), err_msg=c["name"])
        np.testing.assert_array_equal(got_scales, scales, err_msg=c["name"])


def test_values(out):
    for c in cases(out):
        codes, scales, _, values = read_case(out, c)
        want = dequant_fp4(codes, scales).astype(np.float32)
        want[want == 0] = 0.0  # -0 -> +0
        np.testing.assert_array_equal(values.view(np.uint32), want.view(np.uint32), err_msg=c["name"])
        assert not np.any(np.signbit(values[values == 0])), c["name"]


def test_lossless_coverage(out):
    c = next(c for c in cases(out) if c["name"] == "lossless")
    codes, scales, _, _ = read_case(out, c)
    nib = (codes & 15, codes >> 4)
    for tile in range(c["cols"] // 32):  # the tiles A and B of each page
        cols = slice(16 * tile, 16 * (tile + 1))
        for pos in nib:
            assert set(np.unique(pos[:, cols]).tolist()) == set(range(16)), (tile, pos is nib[1])
    s = set(np.unique(scales).tolist())
    assert {3, 252} | set(range(117, 128)) <= s
    assert len({v for v in s if 4 <= v <= 251 and not 117 <= v <= 127}) >= 8
