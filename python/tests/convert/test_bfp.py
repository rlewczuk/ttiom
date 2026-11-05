# SPDX-License-Identifier: Apache-2.0
# bfp8_b/bfp4_b pages of docs/formats.md § Tile byte layout, as tt-metal's host packer writes them.
import numpy as np
import pytest

from ttiom.convert import bfp, bfp_cases, tiles

EXP = 64  # exponent bytes per tile


def f32(*bits: int) -> np.ndarray:
    return np.array(bits, dtype=np.uint32).view(np.float32)


def tile_of(value: float) -> np.ndarray:
    return np.full((1, 32, 32), value, dtype=np.float32)


def test_tile_bytes_per_format():
    assert bfp.FORMATS == {"bfp8_b": 1088, "bfp4_b": 576}


@pytest.mark.parametrize(("fmt", "mantissa", "count"), [("bfp8_b", 0x40, 1024), ("bfp4_b", 0x44, 512)])
def test_an_all_one_tile_is_exponent_7f_and_mantissa_one(fmt, mantissa, count):
    pages = bfp.pack(tile_of(1.0), fmt)
    assert pages.dtype == np.uint8
    assert pages.shape == (1, bfp.FORMATS[fmt])
    assert pages.tobytes() == b"\x7f" * EXP + bytes([mantissa]) * count


@pytest.mark.parametrize(("fmt", "mantissa"), [("bfp8_b", 0xC0), ("bfp4_b", 0xCC)])
def test_an_all_minus_one_tile_sets_the_sign_bit(fmt, mantissa):
    pages = bfp.pack(tile_of(-1.0), fmt)
    assert set(pages[0, :EXP]) == {0x7F}
    assert set(pages[0, EXP:]) == {mantissa}


# Face row 0 of face 0, all values in [1, 2): shared exponent 127, no shift.
# bfp8_b keeps 7 bits of the 24-bit mantissa (17 dropped), bfp4_b keeps 3 (21 dropped).
ROUNDING = {
    "bfp8_b": [
        (f32(0x3F810000), 0x40),  # 1 + 2^-7: tie, guard bit 0 → down to 64
        (f32(0x3F830000), 0x42),  # 1 + 2^-6 + 2^-7: tie, guard bit 1 → up to 66
        (f32(0xBF830000), 0xC2),  # the same, negative
        (f32(0x3FFFFFFF), 0x7F),  # just below 2: rounds up to 128, saturates at 127
    ],
    "bfp4_b": [
        (f32(0x3F900000), 0x4),  # 1 + 2^-3: tie, guard bit 0 → down to 4
        (f32(0x3FB00000), 0x6),  # 1 + 2^-2 + 2^-3: tie, guard bit 1 → up to 6
        (f32(0xBFB00000), 0xE),  # the same, negative
        (f32(0x3FFFFFFF), 0x7),  # saturates at 7
    ],
}


def mantissa_codes(page: np.ndarray, fmt: str) -> np.ndarray:
    """The page's mantissa codes in m order."""
    body = page[EXP:]
    if fmt == "bfp8_b":
        return body.copy()
    return np.stack([body & 0xF, body >> 4], axis=-1).reshape(-1)


@pytest.mark.parametrize("fmt", ["bfp8_b", "bfp4_b"])
def test_rounding_ties_to_even_and_saturates(fmt):
    t = tile_of(1.0)
    for k, (value, _) in enumerate(ROUNDING[fmt]):
        t[0, 0, k] = value[0]
    page = bfp.pack(t, fmt)[0]
    assert page[0] == 0x7F
    codes = mantissa_codes(page, fmt)
    assert list(codes[: len(ROUNDING[fmt])]) == [code for _, code in ROUNDING[fmt]]


@pytest.mark.parametrize(("fmt", "big"), [("bfp8_b", 0x40), ("bfp4_b", 0x4)])
def test_minus_zero_denormal_and_far_smaller_values_give_zero(fmt, big):
    t = np.zeros((1, 32, 32), dtype=np.float32)
    t[0, 0, :4] = [2.0**40, -0.0, f32(0x00000001)[0], -1.0]
    t[0, 1, 0] = f32(0x807FFFFF)[0]  # a negative denormal alone in face row 1
    page = bfp.pack(t, fmt)[0]
    assert page[0] == 127 + 40
    assert page[1] == 0
    codes = mantissa_codes(page, fmt)
    assert codes[0] == big
    assert not codes[1:].any()


@pytest.mark.parametrize(
    ("fmt", "exponent_at", "mantissa_at", "mantissa"),
    [("bfp4_b", 92_760, 92_993, 0x04), ("bfp8_b", 175_192, 175_618, 0x40)],
)
def test_formats_example_element_40_50_lands_at_its_bytes(fmt, exponent_at, mantissa_at, mantissa):
    m = np.zeros((2304, 5120), dtype=np.float32)
    m[40, 50] = 1.0
    payload = bfp.pack(tiles.to_tiles(m), fmt).reshape(-1)
    assert payload.size == 11_520 * bfp.FORMATS[fmt]
    assert payload[exponent_at] == 0x7F
    assert payload[mantissa_at] == mantissa
    assert np.count_nonzero(payload) == 2


def test_pack_refuses_non_float32():
    with pytest.raises(TypeError):
        bfp.pack(np.ones((1, 32, 32), dtype=np.float64), "bfp8_b")


@pytest.mark.parametrize("bad", [np.inf, -np.inf, np.nan])
@pytest.mark.parametrize("chunk", [1, 2, bfp.CHUNK])
def test_pack_refuses_a_non_finite_value_naming_its_tile(bad, chunk):
    t = np.ones((5, 32, 32), dtype=np.float32)
    t[3, 17, 9] = bad
    with pytest.raises(ValueError, match=r"\btile 3\b"):
        bfp.pack(t, "bfp4_b", chunk=chunk)


def test_pack_refuses_a_shape_other_than_n_32_32():
    with pytest.raises(ValueError):
        bfp.pack(np.ones((32, 32), dtype=np.float32), "bfp8_b")
    with pytest.raises(ValueError):
        bfp.pack(np.ones((2, 32, 16), dtype=np.float32), "bfp8_b")


def test_pack_refuses_an_unknown_format():
    with pytest.raises(ValueError):
        bfp.pack(tile_of(1.0), "bfp2_b")


def page_of(fmt: str, exponent: int, code: int) -> np.ndarray:
    """One page whose 64 exponents are `exponent` and whose 1024 mantissa codes are `code`."""
    byte = code if fmt == "bfp8_b" else code | code << 4
    return np.array([[exponent] * EXP + [byte] * (bfp.FORMATS[fmt] - EXP)], dtype=np.uint8)


@pytest.mark.parametrize(
    ("fmt", "code", "value"),
    [
        ("bfp8_b", 0x40, 1.0),
        ("bfp8_b", 0xC0, -1.0),
        ("bfp8_b", 0x7F, 127 / 64),
        ("bfp8_b", 0x01, 2.0**-6),
        ("bfp8_b", 0x83, -3 * 2.0**-6),
        ("bfp4_b", 0x4, 1.0),
        ("bfp4_b", 0xC, -1.0),
        ("bfp4_b", 0x7, 7 / 4),
        ("bfp4_b", 0x1, 0.25),
        ("bfp4_b", 0xB, -0.75),
    ],
)
def test_unpack_gives_the_value_of_each_code(fmt, code, value):
    values = bfp.unpack(page_of(fmt, 127, code), fmt)
    assert values.dtype == np.float32
    assert values.shape == (1, 32, 32)
    assert np.array_equal(values, tile_of(value))


@pytest.mark.parametrize(("fmt", "code"), [("bfp8_b", 0x80), ("bfp4_b", 0x8)])
def test_unpack_gives_minus_zero_for_a_signed_zero_code(fmt, code):
    bits = bfp.unpack(page_of(fmt, 127, code), fmt).view(np.uint32)
    assert set(bits.reshape(-1)) == {0x80000000}


def test_unpack_returns_logical_order():
    t = tile_of(1.0)
    t[0, 20, 5] = -1.0  # face 2, face row 4: alone in its face row with the other ±1.0
    for fmt in bfp.FORMATS:
        assert np.array_equal(bfp.unpack(bfp.pack(t, fmt), fmt), t)


def test_unpack_takes_flat_bytes_of_whole_pages():
    pages = np.concatenate([page_of("bfp4_b", 127, 0x4), page_of("bfp4_b", 128, 0xC)])
    expected = np.concatenate([tile_of(1.0), tile_of(-2.0)])
    assert np.array_equal(bfp.unpack(pages.tobytes(), "bfp4_b"), expected)
    assert np.array_equal(bfp.unpack(pages.reshape(-1), "bfp4_b"), expected)
    with pytest.raises(ValueError):
        bfp.unpack(pages.tobytes()[:-1], "bfp4_b")


@pytest.mark.parametrize(("fmt", "code"), [("bfp8_b", 0x01), ("bfp4_b", 0x1)])
def test_unpack_refuses_a_nonzero_mantissa_under_shared_exponent_zero(fmt, code):
    with pytest.raises(ValueError):
        bfp.unpack(page_of(fmt, 0, code), fmt)


# A scalar transcription of tt-metal's convert_u32_to_bfp<Fmt, false> (is_exp_a = false) and
# convert_bfp_to_u32 (tt_metal/impl/data_format/blockfloat_common.cpp L136-334), and of
# pack_as_bfp_tiles' page layout (L402-474), written from the C++ source and not from bfp.py.
def ref_u32_to_bfp(value: int, shared_exp: int, width: int) -> int:
    shift = 24 - width
    mantissa = value & 0x007FFFFF
    exp = (value & 0x7F800000) >> 23
    sign = (value & 0x80000000) >> 31
    if exp == 0:
        return 0
    mantissa = (1 << 23) | mantissa
    if shared_exp > exp:
        exp_diff = shared_exp - exp
        while exp_diff > 31:
            mantissa = mantissa >> 31
            exp_diff -= 31
        mantissa = mantissa >> exp_diff
    tie = 1 << (shift - 1)
    round_value = mantissa & ((1 << shift) - 1)
    mantissa = mantissa >> shift
    guard_bit = mantissa & 1
    if round_value > tie or (round_value == tie and guard_bit == 1):
        mantissa += 1
    mantissa = min(mantissa, (1 << width) - 1)
    if mantissa == 0:
        sign = 0
    return (sign << width) | mantissa


def ref_bfp_to_u32(data: int, shared_exp: int, width: int) -> int:
    sign = data >> width
    man = data & ((1 << width) - 1)
    exp = shared_exp
    if man == 0:
        exp = 0
    else:
        shift_cnt = 0
        while man & (1 << (width - 1)) == 0:
            man <<= 1
            shift_cnt += 1
        man = (man << 1) & ((1 << width) - 1)
        assert exp >= shift_cnt, "TT_ASSERT: incorrect shift_cnt"
        exp -= shift_cnt
    return (sign << 31) | (exp << 23) | (man << (23 - width))


def ref_pack_tile(tile: np.ndarray, width: int) -> bytes:
    """One [32, 32] float32 tile in row-major order → its page."""
    u = tile.view(np.uint32)
    exponents, codes = [], []
    for face_r in range(2):
        for face_c in range(2):
            for i in range(16):
                row = [int(v) for v in u[16 * face_r + i, 16 * face_c : 16 * face_c + 16]]
                shared = max((v & 0x7F800000) >> 23 for v in row)
                exponents.append(shared)
                codes += [ref_u32_to_bfp(v, shared, width) for v in row]
    if width == 3:
        codes = [codes[k] | codes[k + 1] << 4 for k in range(0, len(codes), 2)]
    return bytes(exponents + codes)


def ref_unpack_page(page: bytes, width: int) -> np.ndarray:
    """One page → its [32, 32] float32 tile in row-major order."""
    out = np.zeros((32, 32), dtype=np.uint32)
    body = page[64:]
    for k in range(1024):
        f, fr, fc = k // 256, (k // 16) % 16, k % 16
        code = body[k] if width == 7 else (body[k // 2] >> (4 * (k % 2))) & 0xF
        out[16 * (f // 2) + fr, 16 * (f % 2) + fc] = ref_bfp_to_u32(code, page[16 * f + fr], width)
    return out.view(np.float32)


@pytest.fixture(scope="module")
def cases():
    return bfp_cases.cases()


@pytest.fixture(scope="module")
def case_pages(cases):
    """(case, fmt) → (tiles, pages)."""
    out = {}
    for name, x in cases.items():
        t = tiles.to_tiles(x)
        for fmt in bfp.FORMATS:
            out[name, fmt] = (t, bfp.pack(t, fmt))
    return out


def test_cases_have_the_spec_tile_counts(cases):
    counts = {name: tiles.to_tiles(x).shape[0] for name, x in cases.items()}
    assert counts == {"normal-rows": 4096, "normal-wide": 2048, "fp4": 3072, "ties": 512, "zeros": 256, "gaps": 256}
    for x in cases.values():
        assert x.dtype == np.float32 and x.ndim == 3 and x.shape[1] % 32 == 0 and x.shape[2] % 32 == 0
        assert np.isfinite(x).all()


def test_cases_are_deterministic(cases):
    again = bfp_cases.cases()
    assert all(np.array_equal(cases[name].view(np.uint32), again[name].view(np.uint32)) for name in cases)


@pytest.mark.parametrize("fmt", ["bfp8_b", "bfp4_b"])
@pytest.mark.parametrize("name", list(bfp_cases.CASES))
def test_pack_and_unpack_equal_the_scalar_transcription(case_pages, name, fmt):
    width = bfp.WIDTH[fmt]
    t, pages = case_pages[name, fmt]
    unpacked = bfp.unpack(pages, fmt)
    picks = np.random.default_rng(7).choice(t.shape[0], size=64, replace=False)
    for k in picks:
        assert pages[k].tobytes() == ref_pack_tile(t[k], width), f"tile {k}"
        assert np.array_equal(unpacked[k].view(np.uint32), ref_unpack_page(pages[k].tobytes(), width).view(np.uint32))


@pytest.mark.parametrize("fmt", ["bfp8_b", "bfp4_b"])
@pytest.mark.parametrize("name", list(bfp_cases.CASES))
def test_pack_of_unpack_gives_the_same_pages(case_pages, name, fmt):
    _, pages = case_pages[name, fmt]
    assert np.array_equal(bfp.pack(bfp.unpack(pages, fmt), fmt), pages)


def test_the_fp4_case_is_exact_in_bfp8_b(case_pages):
    t, pages = case_pages["fp4", "bfp8_b"]
    assert np.array_equal(bfp.unpack(pages, "bfp8_b").view(np.uint32), t.view(np.uint32))


@pytest.mark.parametrize("fmt", ["bfp8_b", "bfp4_b"])
def test_pages_do_not_depend_on_the_chunk_size(case_pages, fmt):
    picks = np.random.default_rng(3).choice(10_240, size=200, replace=False)
    t = np.concatenate([tt for (_, f), (tt, _) in case_pages.items() if f == fmt])[np.sort(picks)]
    pages = bfp.pack(t, fmt)
    for chunk in (1, 7):
        assert np.array_equal(bfp.pack(t, fmt, chunk=chunk), pages)


# ~137 MiB written (every case's f32 and pages), so opt-in (docs/TESTING_MANUAL.md § Test disk writes); the default
# test below writes one case. Run: set -a; . .cswd/machine.env; set +a; uv run --project python pytest -m long
# python/tests/convert/test_bfp.py -k writes_the_files
# ~0.8 s quiet (load ~2), 12.3 s at load ~30 when in the default set (002-ENGINE/CONVERT-BFP-PACK-SLOW-UNDER-LOAD)
@pytest.mark.long
def test_bfp_cases_writes_the_files_of_every_case(tmp_path, cases, case_pages):
    bfp_cases.main([str(tmp_path / "out")])
    out = tmp_path / "out"
    lines = (out / "index.txt").read_text().splitlines()
    assert lines == [f"{name} {' '.join(map(str, x.shape))}" for name, x in cases.items()]
    for name, x in cases.items():
        assert (out / f"{name}.f32").read_bytes() == x.astype("<f4").tobytes()
        for fmt in bfp.FORMATS:
            t, pages = case_pages[name, fmt]
            assert (out / f"{name}.{fmt}").read_bytes() == pages.tobytes()
            back = tiles.from_tiles(bfp.unpack(pages, fmt), x.shape)
            assert (out / f"{name}.{fmt}.f32").read_bytes() == back.astype("<f4").tobytes()


def test_bfp_cases_writes_the_index_and_the_five_files_of_a_case(tmp_path, monkeypatch):
    # The crucial aspect of the long test above, on its one case "gaps" (~3.5 MiB): main writes index.txt and, per
    # case, the f32 values and each format's pages and their unpacked f32, in that layout.
    monkeypatch.setattr(bfp_cases, "CASES", {"gaps": bfp_cases.CASES["gaps"]})
    bfp_cases.main([str(tmp_path / "out")])
    out = tmp_path / "out"
    (x,) = bfp_cases.cases().values()
    assert (out / "index.txt").read_text() == f"gaps {' '.join(map(str, x.shape))}\n"
    expected = {"gaps.f32", "index.txt"} | {f"gaps.{fmt}{suffix}" for fmt in bfp.FORMATS for suffix in ("", ".f32")}
    assert {p.name for p in out.iterdir()} == expected
    assert (out / "gaps.f32").read_bytes() == x.astype("<f4").tobytes()
    for fmt in bfp.FORMATS:
        pages = bfp.pack(tiles.to_tiles(x), fmt)
        assert (out / f"gaps.{fmt}").read_bytes() == pages.tobytes()
        back = tiles.from_tiles(bfp.unpack(pages, fmt), x.shape)
        assert (out / f"gaps.{fmt}.f32").read_bytes() == back.astype("<f4").tobytes()
