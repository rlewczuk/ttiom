# SPDX-License-Identifier: Apache-2.0
"""Generic GGUFs for gguf::Reader, their corrupted copies, and data.bin for io::DirectReader."""

import argparse
import struct
from pathlib import Path

import gguf
import numpy as np

from . import common

V = gguf.GGUFValueType
T = gguf.GGMLQuantizationType
ARCH = "ttiom-test"

# gguf::Type: the 14 ggml types the reader knows.
TYPES = [
    T.F32,
    T.F16,
    T.Q8_0,
    T.Q5_K,
    T.Q6_K,
    T.IQ2_XXS,
    T.IQ2_XS,
    T.IQ3_XXS,
    T.IQ4_NL,
    T.IQ2_S,
    T.I8,
    T.I32,
    T.I64,
    T.BF16,
]

F32_MAX = 3.4028234663852886e38  # exactly representable floats only: the record must equal what the file holds
F64_MAX = 1.7976931348623157e308

SCALARS = [
    ("test.uint8", V.UINT8, 255),
    ("test.int8", V.INT8, -128),
    ("test.uint16", V.UINT16, 65535),
    ("test.int16", V.INT16, -32768),
    ("test.uint32", V.UINT32, 2**32 - 1),
    ("test.int32", V.INT32, -(2**31)),
    ("test.float32", V.FLOAT32, -F32_MAX),
    ("test.bool", V.BOOL, True),
    ("test.bool_false", V.BOOL, False),
    ("test.string", V.STRING, "ttiom"),
    ("test.uint64", V.UINT64, 2**64 - 1),
    ("test.int64", V.INT64, -(2**63)),
    ("test.float64", V.FLOAT64, -F64_MAX),
    ("test.string_empty", V.STRING, ""),
    ("test.string_utf8", V.STRING, "zażółć ▁ 東京 🦙"),
]

ARRAYS = [
    ("test.arr.uint8", V.ARRAY, [0, 1, 255], V.UINT8),
    ("test.arr.int8", V.ARRAY, [-128, 0, 127], V.INT8),
    ("test.arr.uint16", V.ARRAY, [0, 65535, 7], V.UINT16),
    ("test.arr.int16", V.ARRAY, [-32768, 32767], V.INT16),
    ("test.arr.uint32", V.ARRAY, [0, 2**32 - 1, 129280], V.UINT32),
    ("test.arr.int32", V.ARRAY, [-(2**31), 2**31 - 1, -1], V.INT32),
    ("test.arr.float32", V.ARRAY, [-1.5, 0.0, 2.25, F32_MAX, 2.0**-149], V.FLOAT32),
    ("test.arr.bool", V.ARRAY, [True, False, True], V.BOOL),
    ("test.arr.uint64", V.ARRAY, [0, 2**64 - 1], V.UINT64),
    ("test.arr.int64", V.ARRAY, [-(2**63), 2**63 - 1, -5], V.INT64),
    ("test.arr.float64", V.ARRAY, [-F64_MAX, 0.1, 5e-324], V.FLOAT64),
    ("test.arr.string", V.ARRAY, ["a", "", "zażółć"], V.STRING),
    ("test.arr.empty", V.ARRAY, [], V.INT32),
]

NAME_63 = "t.a_name_of_63_bytes_the_longest_gguf_allows.".ljust(63, "x")
assert len(NAME_63.encode()) == 63

# (name, type, ne in GGUF order): 1-4 dims, some sizes not multiples of 32.
TENSORS = [
    ("t.f32", T.F32, [7]),
    ("t.f16", T.F16, [3, 5]),
    ("t.q8_0", T.Q8_0, [64, 3]),
    ("t.q5_k", T.Q5_K, [256, 2]),
    ("t.q6_k", T.Q6_K, [256]),
    ("t.iq2_xxs", T.IQ2_XXS, [256, 1, 2]),
    ("t.iq2_xs", T.IQ2_XS, [512, 2]),
    ("t.iq3_xxs", T.IQ3_XXS, [256, 3]),
    ("t.iq4_nl", T.IQ4_NL, [32, 5]),
    ("t.iq2_s", T.IQ2_S, [256, 1, 1, 2]),
    ("t.i8", T.I8, [5, 3]),
    ("t.i32", T.I32, [3, 2, 2]),
    (NAME_63, T.BF16, [9, 2, 2, 1]),
    ("t.i64", T.I64, [2, 600]),
]

N_VOCAB = 129280  # the tokenizer's array shapes


def _size(type_: T, ne: list[int]) -> int:
    block_elems, block_bytes = gguf.GGML_QUANT_SIZES[type_]
    return int(np.prod(ne)) // block_elems * block_bytes


def _payloads(rng: np.random.Generator, specs) -> list[tuple]:
    return [(name, t, ne, rng.integers(0, 256, _size(t, ne), dtype=np.uint8).tobytes()) for name, t, ne in specs]


def _kv_records(alignment: int | None, kvs) -> list[dict]:
    head = [common.kv_record("general.architecture", V.STRING, ARCH)]
    if alignment is not None:
        head.append(common.kv_record("general.alignment", V.UINT32, alignment))
    return head + [common.kv_record(*kv) for kv in kvs]


def _write(out: Path, name: str, kvs, tensors, alignment: int | None) -> dict:
    path = out / "gguf" / name
    common.write_gguf(path, ARCH, kvs, tensors, alignment)
    return common.describe_gguf(path, out) | {"kv": _kv_records(alignment, kvs)}


def _corrupt(src: Path, dst: Path, *, patch: tuple[int, bytes] | None = None, cut: int | None = None) -> None:
    data = bytearray(src.read_bytes())
    if patch is not None:
        offset, value = patch
        data[offset : offset + len(value)] = value
    if cut is not None:
        del data[cut:]
    dst.write_bytes(bytes(data))


def write(args: argparse.Namespace, record: dict) -> None:
    out: Path = args.out
    (out / "gguf").mkdir()
    rng = np.random.default_rng(0x6767)
    files = {}

    kvs = SCALARS + ARRAYS
    files["generic-a32.gguf"] = _write(out, "generic-a32.gguf", kvs, _payloads(rng, TENSORS), None)

    vocab = [f"tok{i}" if i % 7 else f"▁{i:x}" for i in range(N_VOCAB)]
    vocab[1] = ""
    token_ids = rng.integers(-(2**31), 2**31, N_VOCAB, dtype=np.int64).tolist()
    kvs_4096 = kvs + [
        ("test.vocab", V.ARRAY, vocab, V.STRING),
        ("test.token_ids", V.ARRAY, token_ids, V.INT32),
    ]
    files["generic-a4096.gguf"] = _write(out, "generic-a4096.gguf", kvs_4096, _payloads(rng, TENSORS), 4096)

    files["no-tensors.gguf"] = _write(out, "no-tensors.gguf", SCALARS[:3] + ARRAYS[-2:], [], None)

    fixed_kvs = [
        ("ttiom-test.version_major", V.UINT32, 1),
        ("ttiom-test.tensor.checksum", V.ARRAY, [0] * 6, V.UINT64),
        ("ttiom-test.names", V.ARRAY, ["page", "table", "bias"], V.STRING),
    ]
    fixed_tensors = _payloads(
        rng, [("t.pages", T.I8, [4096, 2]), ("t.table", T.I32, [100, 3]), ("t.bias", T.F32, [33])]
    )
    path = out / "gguf" / "fixed-d.gguf"
    fixed = common.write_fixed_d(path, ARCH, 65536, fixed_kvs, fixed_tensors, "ttiom-test.tensor.checksum", out=out)
    checksums = [v for t in fixed["tensors"] for v in common.lohi(bytes.fromhex(t["checksum"]))]
    pad = gguf.GGUFReader(path).get_field("ttiom-test.header_pad").contents()
    fixed_kvs[1] = (*fixed_kvs[1][:2], checksums, V.UINT64)
    fixed["kv"] = _kv_records(4096, fixed_kvs) + [common.kv_record("ttiom-test.header_pad", V.STRING, pad)]
    files["fixed-d.gguf"] = fixed

    a32 = out / "gguf" / "generic-a32.gguf"
    a4096 = out / "gguf" / "generic-a4096.gguf"
    first_key_length = 4 + 4 + 8 + 8
    # The u32 value follows the key bytes and the u32 value type. Found in the bytes: a second
    # GGUFReader parse of the 129,280-string vocab would take ~1.6 s.
    a4096_bytes, key = a4096.read_bytes(), b"general.alignment"
    assert a4096_bytes.count(key) == 1
    alignment_value = a4096_bytes.find(key) + len(key) + 4
    assert struct.unpack_from("<I", a4096_bytes, alignment_value) == (4096,)
    corrupt = {
        "bad-magic.gguf": (a32, {"patch": (0, b"GGUX")}, "magic"),
        "bad-version.gguf": (a32, {"patch": (4, struct.pack("<I", 2))}, "version"),
        "bad-truncated.gguf": (a32, {"cut": files["generic-a32.gguf"]["data_offset"] // 2}, "end of file"),
        "bad-string-length.gguf": (
            a32,
            {"patch": (first_key_length, struct.pack("<Q", a32.stat().st_size))},
            "length",
        ),
        "bad-alignment.gguf": (a4096, {"patch": (alignment_value, struct.pack("<I", 3000))}, "alignment"),
        "bad-tensor-eof.gguf": (a4096, {"cut": files["generic-a4096.gguf"]["tensors"][-1]["offset"] + 1}, "tensor"),
    }
    for name, (src, how, _) in corrupt.items():
        _corrupt(src, out / "gguf" / name, **how)

    data = out / "gguf" / "data.bin"
    data_size = 8 * 2**20 + 1234
    data.write_bytes(rng.integers(0, 256, data_size, dtype=np.uint8).tobytes())

    record["gguf"] = {
        "files": files,
        "corrupt": {name: word for name, (*_, word) in corrupt.items()},
        "types": {
            t.name: {
                "id": int(t),
                "block_elems": gguf.GGML_QUANT_SIZES[t][0],
                "block_bytes": gguf.GGML_QUANT_SIZES[t][1],
            }
            for t in TYPES
        },
        "data": {"file": data.relative_to(out).as_posix(), "size": data_size},
    }
