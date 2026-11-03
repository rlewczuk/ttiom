# SPDX-License-Identifier: Apache-2.0
"""The synthetic Engram File (docs/formats.md § Engram File) for EngramFile, its row oracle and faulty copies.

Writes OUT/model/engram.gguf, OUT/engram-rows/layer-{id}.bin (each table's rows at a 264-B stride) and
OUT/engram-bad/*.gguf (one broken rule each), and sets record["engram"].
"""

import argparse
from pathlib import Path

import gguf
import numpy as np

from . import common

V = gguf.GGUFValueType
T = gguf.GGMLQuantizationType
ARCH = "ttiom-engram"
D = 65536
ROW_BYTES, ROWS_PER_BLOCK, BLOCK_BYTES = 264, 15, 4096

LAYER_IDS = [1, 14]  # whatever --layers is (LOADER plan decision 16)
NUM_EMBEDDINGS = [1009, 1012]  # not multiples of 15: each table's last block is partial
N_COLUMNS = 24  # 3 n-gram sizes x 8 heads
N_MULTIPLIERS = 4
VOCAB = 300  # the token map's length V
COMPRESSED_VOCAB = 97
PAD_TOKEN_ID = 2
SOURCE_FILES = [
    "model-00047-of-00048.safetensors",
    "model-00048-of-00048.safetensors",
    "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-00001-of-00004.gguf",
]
HASH_TABLES = ["engram_token_map.weight", "engram_primes.weight", "engram_offsets.weight", "engram_multipliers.weight"]
CHECKSUM_KEY = f"{ARCH}.tensor.checksum"

# The faulty variants: file -> (the one change, the word the reader's error must name).
BAD = {
    "major2.gguf": ("major2", "version_major"),
    "row-bytes.gguf": ("row_bytes", "row_bytes"),
    "short-table.gguf": ("short_table", f"layers.{LAYER_IDS[1]}.engram.rows"),
}


def _blocks(rows: int) -> int:
    return -(-rows // ROWS_PER_BLOCK)


def _primes_below(n: int) -> list[int]:
    sieve = np.ones(n, dtype=bool)
    sieve[:2] = False
    for p in range(2, int(n**0.5) + 1):
        if sieve[p]:
            sieve[p * p :: p] = False
    return [int(p) for p in np.flatnonzero(sieve)]


def _data(rng: np.random.Generator) -> dict:
    """Rows and hash tables; the hash tables follow inference/engram.py's shapes, not its values."""
    candidates = _primes_below(128)
    primes, offsets = [], []
    for rows in NUM_EMBEDDINGS:
        while True:  # 24 distinct primes whose buckets fit the table: every row id < rows
            p = sorted(int(x) for x in rng.choice(candidates, N_COLUMNS, replace=False))
            if sum(p) <= rows:
                break
        primes.append(p)
        offsets.append([int(x) for x in np.concatenate([[0], np.cumsum(p)[:-1]])])
    return {
        "rows": [rng.integers(0, 256, (rows, ROW_BYTES), dtype=np.uint8) for rows in NUM_EMBEDDINGS],
        "token_map": [int(x) for x in rng.integers(0, COMPRESSED_VOCAB, VOCAB)],
        "primes": primes,
        "offsets": offsets,
        "multipliers": [[int(x) | 1 for x in rng.integers(1, 2**62, N_MULTIPLIERS)] for _ in LAYER_IDS],
    }


def _table(rows: np.ndarray, blocks: int) -> bytes:
    """rows (n, 264) placed 15 per zeroed 4 KiB block, blocks blocks long (cut short if fewer than needed)."""
    table = np.zeros((_blocks(len(rows)), BLOCK_BYTES), dtype=np.uint8)
    slots = np.zeros((len(table) * ROWS_PER_BLOCK, ROW_BYTES), dtype=np.uint8)
    slots[: len(rows)] = rows
    table[:, : ROWS_PER_BLOCK * ROW_BYTES] = slots.reshape(len(table), -1)
    return table[:blocks].tobytes()


def _build(data: dict, change: str | None) -> tuple[list, list]:
    """kvs and tensors of the Engram File; change names the one rule a faulty variant breaks."""
    blocks = [_blocks(rows) for rows in NUM_EMBEDDINGS]
    if change == "short_table":
        blocks[1] -= 1
    names = [f"layers.{layer}.engram.rows" for layer in LAYER_IDS] + HASH_TABLES
    sources = [f"layers.{layer}.engram.embed.weight,layers.{layer}.engram.embed.scale" for layer in LAYER_IDS]
    kvs = [
        ("general.name", V.STRING, "DeepSeek-V4.1-Flash-1017"),
        (f"{ARCH}.version_major", V.UINT32, 2 if change == "major2" else 1),
        (f"{ARCH}.version_minor", V.UINT32, 0),
        (f"{ARCH}.converter", V.STRING, "ttiom-convert 0.0.0+gsynthetic"),
        (f"{ARCH}.layer_ids", V.ARRAY, LAYER_IDS, V.INT32),
        (f"{ARCH}.num_embeddings", V.ARRAY, NUM_EMBEDDINGS, V.INT32),
        (f"{ARCH}.n_heads", V.UINT32, 8),
        (f"{ARCH}.head_dim", V.UINT32, 256),
        (f"{ARCH}.max_ngram_size", V.UINT32, 4),
        (f"{ARCH}.vocab_size", V.UINT32, 16000000),
        (f"{ARCH}.compressed_vocab_size", V.UINT32, COMPRESSED_VOCAB),
        (f"{ARCH}.pad_token_id", V.UINT32, PAD_TOKEN_ID),
        (f"{ARCH}.row_bytes", V.UINT32, ROW_BYTES - 1 if change == "row_bytes" else ROW_BYTES),
        (f"{ARCH}.rows_per_block", V.UINT32, ROWS_PER_BLOCK),
        (f"{ARCH}.block_bytes", V.UINT32, BLOCK_BYTES),
        (f"{ARCH}.source.files", V.ARRAY, SOURCE_FILES, V.STRING),
        (f"{ARCH}.tensor.source", V.ARRAY, sources + HASH_TABLES, V.STRING),
        (f"{ARCH}.tensor.source_file", V.ARRAY, [0, 1, 2, 2, 2, 2], V.UINT16),
        (CHECKSUM_KEY, V.ARRAY, [0] * 2 * len(names), V.UINT64),
    ]
    payloads = [_table(rows, n) for rows, n in zip(data["rows"], blocks, strict=True)]
    tensors = [(names[i], T.I8, [BLOCK_BYTES, blocks[i]], payloads[i]) for i in range(len(LAYER_IDS))]
    tensors += [
        (names[2], T.I32, [VOCAB], np.array(data["token_map"], dtype="<i4").tobytes()),
        (names[3], T.I64, [N_COLUMNS, 2], np.array(data["primes"], dtype="<i8").tobytes()),
        (names[4], T.I64, [N_COLUMNS, 2], np.array(data["offsets"], dtype="<i8").tobytes()),
        (names[5], T.I64, [N_MULTIPLIERS, 2], np.array(data["multipliers"], dtype="<i8").tobytes()),
    ]
    return kvs, tensors


def _fail(path: Path, reason: str) -> None:
    raise SystemExit(f"{path}: {reason}")


def _check(path: Path, described: dict, kv_records: list[dict], tensors: list, data: dict) -> None:
    """Re-reads the file with gguf-py and asserts docs/formats.md's rules, independently of the C++ reader."""
    reader = gguf.GGUFReader(path)
    if int(reader.data_offset) != D:
        _fail(path, f"data offset {reader.data_offset}, not D = {D}")
    keys = [field.name for field in reader.fields.values() if not field.name.startswith("GGUF.")]
    if keys != [kv["key"] for kv in kv_records] or len(keys) != 22:
        _fail(path, f"keys {keys} differ from the record's 22")
    offset = D
    for info, (name, *_, payload) in zip(described["tensors"], tensors, strict=True):
        if info["name"] != name or info["offset"] != offset or info["size"] != len(payload):
            _fail(path, f"tensor {info} is not {name} at {offset}, {len(payload)} B")
        offset += -(-len(payload) // BLOCK_BYTES) * BLOCK_BYTES
    if described["size"] != offset:
        _fail(path, f"size {described['size']}, the tensors end at {offset}")
    checksums = [int(x) for x in reader.get_field(CHECKSUM_KEY).contents()]
    if checksums != [v for *_, payload in tensors for v in common.cs_lohi(payload)]:
        _fail(path, f"{CHECKSUM_KEY} {checksums} differs from cs() of the payloads")
    file = np.fromfile(path, dtype=np.uint8)
    for info, rows in zip(described["tensors"][: len(LAYER_IDS)], data["rows"], strict=True):
        blocks = file[info["offset"] : info["offset"] + info["size"]].reshape(-1, BLOCK_BYTES)
        slots = blocks[:, : ROWS_PER_BLOCK * ROW_BYTES].reshape(-1, ROW_BYTES)
        if blocks[:, ROWS_PER_BLOCK * ROW_BYTES :].any() or slots[len(rows) :].any():
            _fail(path, f"{info['name']}: block bytes 3960-4095 or the slots after the last row are not zero")
        if not np.array_equal(slots[: len(rows)], rows):
            _fail(path, f"{info['name']}: rows differ from the oracle")


def write(args: argparse.Namespace, record: dict) -> None:
    out: Path = args.out
    for sub in ("model", "engram-rows", "engram-bad"):
        (out / sub).mkdir(parents=True, exist_ok=True)  # ISTA and PACK write OUT/model/ too
    data = _data(np.random.default_rng(0xE6A3))

    path = out / "model" / "engram.gguf"
    kvs, tensors = _build(data, None)
    described = common.write_fixed_d(path, ARCH, D, kvs, tensors, CHECKSUM_KEY, out=out)
    checksums = [v for t in described["tensors"] for v in common.lohi(bytes.fromhex(t["checksum"]))]
    kvs[-1] = (*kvs[-1][:2], checksums, V.UINT64)
    pad = gguf.GGUFReader(path).get_field(f"{ARCH}.header_pad").contents()
    kv_records = [
        common.kv_record("general.architecture", V.STRING, ARCH),
        common.kv_record("general.alignment", V.UINT32, BLOCK_BYTES),
        *(common.kv_record(*kv) for kv in kvs),
        common.kv_record(f"{ARCH}.header_pad", V.STRING, pad),
    ]
    _check(path, described, kv_records, tensors, data)

    rows = {}
    for layer, table in zip(LAYER_IDS, data["rows"], strict=True):
        oracle = out / "engram-rows" / f"layer-{layer}.bin"
        oracle.write_bytes(table.tobytes())
        rows[str(layer)] = oracle.relative_to(out).as_posix()

    bad = {}
    for name, (change, word) in BAD.items():
        bad_path = out / "engram-bad" / name
        common.write_fixed_d(bad_path, ARCH, D, *_build(data, change), CHECKSUM_KEY, out=out)
        bad[bad_path.relative_to(out).as_posix()] = word

    record["engram"] = described | {
        "kv": kv_records,
        "token_map": data["token_map"],
        "primes": data["primes"],
        "offsets": data["offsets"],
        "multipliers": data["multipliers"],
        "rows": rows,
        "bad": bad,
    }
