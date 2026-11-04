# SPDX-License-Identifier: Apache-2.0
"""ttiom.convert.gguf: expected values come from docs/formats.md's vectors, python-xxhash and gguf-py's GGUFReader."""

import random
import re

import gguf
import numpy as np
import pytest
import xxhash

from ttiom.convert import gguf as tg

P = 1 << 28

# docs/formats.md § Checksum, test vectors.
EMPTY = "99aa06d3014798d86001c324468d497f"
TTIOM = "cd64e49d26e81f0e365ce8d3160d61be"
ONE_PIECE = "e7e6e2cfd0fb193c998e510addb2da2d"
TWO_PIECES = "ab48184653c398f724ecb9e333a6902c"


@pytest.fixture(scope="module")
def zeros():
    """P + 1 zero bytes, shared: slice it with memoryview, never copy it."""
    return memoryview(bytes(P + 1))


VT = gguf.GGUFValueType
QT = gguf.GGMLQuantizationType
ARCH = "tst"
D = 65536
KVS = [
    ("tst.count", VT.UINT32, 7),
    ("tst.name", VT.STRING, "fixture"),
    ("tst.checksums", VT.ARRAY, [0] * 6, VT.UINT64),
    ("tst.flags", VT.ARRAY, [1, 2, 3], VT.UINT8),
    ("tst.labels", VT.ARRAY, ["a", "bc"], VT.STRING),
    ("tst.empty", VT.ARRAY, [], VT.UINT32),
]
# (name, type, ne, nbytes); the last two are not multiples of 4096.
TENSORS = [
    ("blk.0.a", QT.I8, [4096, 2], 8192),
    ("blk.0.b", QT.I32, [100, 3], 1200),
    ("blk.0.c", QT.F32, [33], 132),
]
OFFSETS = [D, D + 8192, D + 8192 + 4096]
SIZE = D + 8192 + 4096 + 4096


def user_keys(reader: gguf.GGUFReader) -> list[str]:
    return [name for name in reader.fields if not name.startswith("GGUF.")]


def random_bytes(n: int, seed: int) -> bytes:
    return random.Random(seed).randbytes(n)


# Checksums.


def test_piece_is_2_to_the_28():
    assert tg.PIECE == P


def test_cs_hex_gives_the_test_vectors(zeros):
    assert tg.cs_hex(b"") == EMPTY
    assert tg.cs_hex(b"ttiom") == TTIOM
    assert tg.cs_hex(zeros[:P]) == ONE_PIECE
    assert tg.cs_hex(zeros) == TWO_PIECES


def test_combine_pieces_of_the_two_piece_digests_is_cs(zeros):
    digests = [xxhash.xxh3_128_digest(zeros[:P]), xxhash.xxh3_128_digest(zeros[P:])]
    assert tg.combine_pieces(digests) == tg.cs(zeros)
    assert tg.combine_pieces(digests).hex() == TWO_PIECES


def test_combine_pieces_of_one_digest_is_itself():
    digest = xxhash.xxh3_128_digest(b"ttiom")
    assert tg.combine_pieces([digest]) == digest


def test_combine_pieces_of_none_raises():
    with pytest.raises(ValueError):
        tg.combine_pieces([])


def test_cs_takes_numpy_arrays():
    array = np.arange(1000, dtype=np.int32).reshape(10, 100)
    assert tg.cs(array) == xxhash.xxh3_128_digest(array.tobytes())


def test_hasher_empty_gives_the_empty_vector():
    assert tg.Hasher().digest().hex() == EMPTY


def feed(data: memoryview, cuts: list[int]) -> bytes:
    hasher = tg.Hasher()
    start = 0
    for cut in [*cuts, len(data)]:
        hasher.update(data[start:cut])
        start = cut
    return hasher.digest()


@pytest.mark.parametrize("chunk", [4097, 1 << 24])
def test_hasher_in_chunks_gives_the_two_piece_vector(zeros, chunk):
    assert feed(zeros, list(range(chunk, len(zeros), chunk))).hex() == TWO_PIECES


@pytest.mark.parametrize("split", [P - 1, P, P + 1])
def test_hasher_split_near_the_piece_boundary_gives_the_two_piece_vector(zeros, split):
    assert feed(zeros, [split]).hex() == TWO_PIECES


def test_hasher_on_exactly_one_piece_gives_the_one_piece_vector(zeros):
    data = zeros[:P]
    assert feed(data, list(range(1 << 24, P, 1 << 24))).hex() == ONE_PIECE


def test_hasher_byte_by_byte_is_cs():
    data = random_bytes(10_000, 1)
    hasher = tg.Hasher()
    for i in range(len(data)):
        hasher.update(data[i : i + 1])
    assert hasher.digest() == xxhash.xxh3_128_digest(data)


def test_hasher_digest_midway_does_not_end_the_stream():
    data = random_bytes(100_000, 2)
    hasher = tg.Hasher()
    hasher.update(data[:30_000])
    assert hasher.digest() == xxhash.xxh3_128_digest(data[:30_000])
    hasher.update(data[30_000:])
    assert hasher.digest() == xxhash.xxh3_128_digest(data)


def test_hasher_digest_midway_across_pieces(zeros):
    hasher = tg.Hasher()
    hasher.update(zeros[:P])
    assert hasher.digest().hex() == ONE_PIECE
    hasher.update(zeros[P:])
    assert hasher.digest().hex() == TWO_PIECES


def test_lohi_gives_the_gguf_pair():
    lo, hi = tg.lohi(bytes.fromhex(TTIOM))
    assert f"{hi:016x}{lo:016x}" == TTIOM
    assert tg.cs_lohi(b"ttiom") == tg.lohi(tg.cs(b"ttiom"))


def test_cs_file_whole_and_ranges(tmp_path):
    data = random_bytes(50_000, 3)
    path = tmp_path / "f.bin"
    path.write_bytes(data)
    assert tg.cs_file(path) == xxhash.xxh3_128_digest(data)
    assert tg.cs_file(path, 1000, 20_000) == xxhash.xxh3_128_digest(data[1000:21_000])
    assert tg.cs_file(path, 7777) == xxhash.xxh3_128_digest(data[7777:])
    assert tg.cs_file(path, len(data), 0) == xxhash.xxh3_128_digest(b"")


def test_cs_file_sparse_two_pieces(tmp_path):
    path = tmp_path / "sparse.bin"
    with open(path, "wb") as f:
        f.truncate(P + 1)
    assert tg.cs_file(path).hex() == TWO_PIECES


@pytest.mark.parametrize(("offset", "size"), [(0, 101), (50, 51), (101, None), (200, 0)])
def test_cs_file_past_the_end_raises_naming_the_path(tmp_path, offset, size):
    path = tmp_path / "short.bin"
    path.write_bytes(bytes(100))
    with pytest.raises(ValueError, match="short.bin"):
        tg.cs_file(path, offset, size)


# Header.


@pytest.fixture
def header(tmp_path):
    path = tmp_path / "h.gguf"
    offsets = tg.write_header(path, ARCH, D, KVS, TENSORS)
    return path, offsets


def test_write_header_data_offset_is_d(header):
    path, _ = header
    assert gguf.GGUFReader(path).data_offset == D


def test_write_header_keys_in_order(header):
    path, _ = header
    reader = gguf.GGUFReader(path)
    assert user_keys(reader) == [
        "general.architecture",
        "general.alignment",
        *[kv[0] for kv in KVS],
        "tst.header_pad",
    ]
    assert reader.get_field("general.architecture").contents() == ARCH
    assert reader.get_field("general.alignment").contents() == 4096
    assert reader.get_field("tst.name").contents() == "fixture"
    assert reader.get_field("tst.flags").contents() == [1, 2, 3]
    assert reader.get_field("tst.labels").contents() == ["a", "bc"]
    assert reader.get_field("tst.empty").contents() == []
    assert set(reader.get_field("tst.header_pad").contents()) == {" "}


def test_write_header_tensors_and_offsets(header):
    path, offsets = header
    reader = gguf.GGUFReader(path)
    assert [t.name for t in reader.tensors] == [t[0] for t in TENSORS]
    assert [t.tensor_type for t in reader.tensors] == [t[1] for t in TENSORS]
    assert [[int(n) for n in t.shape] for t in reader.tensors] == [t[2] for t in TENSORS]
    assert [int(t.n_bytes) for t in reader.tensors] == [t[3] for t in TENSORS]
    assert [int(t.data_offset) for t in reader.tensors] == offsets == OFFSETS
    assert path.stat().st_size == SIZE


def test_write_header_leaves_the_data_zero(header):
    path, _ = header
    data = path.read_bytes()
    assert len(data) == SIZE
    assert data[D:] == bytes(SIZE - D)


def test_header_size_excludes_the_filler_record(header):
    path, _ = header
    pad = gguf.GGUFReader(path).get_field("tst.header_pad")
    record = sum(int(part.nbytes) for part in pad.parts)
    assert tg.header_size(ARCH, KVS, TENSORS) == D - record


def numbers(message: str) -> set[int]:
    return {int(n) for n in re.findall(r"\d+", message.replace(",", ""))}


def test_write_header_raises_when_the_header_needs_more_than_d(tmp_path):
    path = tmp_path / "h.gguf"
    with pytest.raises(ValueError) as error:
        tg.write_header(path, ARCH, 4096, [*KVS, ("tst.big", VT.STRING, "x" * 5000)], TENSORS)
    found = numbers(str(error.value).replace(str(path), ""))
    assert 4096 in found
    assert any(n > 5000 for n in found)  # the size the header needs


def test_write_header_raises_when_d_is_not_aligned(tmp_path):
    with pytest.raises(ValueError, match=str(D + 512)):
        tg.write_header(tmp_path / "h.gguf", ARCH, D + 512, KVS, TENSORS)


def test_write_header_raises_for_a_wrong_nbytes(tmp_path):
    tensors = [*TENSORS[:2], ("blk.0.c", QT.F32, [33], 133)]
    with pytest.raises(ValueError, match="blk.0.c"):
        tg.write_header(tmp_path / "h.gguf", ARCH, D, KVS, tensors)


# Patch.


def element_span(path, key: str) -> range:
    """The element bytes of an array field, located from GGUFReader alone."""
    field = gguf.GGUFReader(path).get_field(key)
    end = field.offset + sum(int(part.nbytes) for part in field.parts)
    elements = sum(int(field.parts[i].nbytes) for i in field.data)
    return range(end - elements, end)


def test_patch_array_changes_only_the_elements(header):
    path, _ = header
    before = path.read_bytes()
    checksums = [1, 2**64 - 1, 3, 4, 5, 2**63]
    tg.patch_array(path, "tst.checksums", checksums)
    tg.patch_array(path, "tst.flags", [9, 255, 0])
    after = path.read_bytes()

    reader = gguf.GGUFReader(path)
    assert reader.get_field("tst.checksums").contents() == checksums
    assert reader.get_field("tst.flags").contents() == [9, 255, 0]
    assert len(after) == len(before)
    allowed = set(element_span(path, "tst.checksums")) | set(element_span(path, "tst.flags"))
    changed = {i for i in range(len(before)) if before[i] != after[i]}
    assert changed and changed <= allowed


@pytest.mark.parametrize(
    ("key", "values"),
    [
        ("tst.missing", [0]),
        ("tst.count", [0]),
        ("tst.labels", ["x", "y"]),
        ("tst.checksums", [0] * 5),
        ("tst.flags", [1, 256, 3]),
    ],
)
def test_patch_array_raises(header, key, values):
    path, _ = header
    before = path.read_bytes()
    with pytest.raises(ValueError, match=re.escape(key)):
        tg.patch_array(path, key, values)
    assert path.read_bytes() == before


# write_fixed_d.


def test_write_fixed_d_writes_payloads_and_checksums(tmp_path):
    path = tmp_path / "f.gguf"
    payloads = [random_bytes(nbytes, 10 + i) for i, (*_, nbytes) in enumerate(TENSORS)]
    tensors = [(name, ttype, ne, p) for (name, ttype, ne, _), p in zip(TENSORS, payloads, strict=True)]
    offsets = tg.write_fixed_d(path, ARCH, D, KVS, tensors, "tst.checksums")

    data = path.read_bytes()
    reader = gguf.GGUFReader(path)
    assert offsets == OFFSETS == [int(t.data_offset) for t in reader.tensors]
    for offset, payload in zip(offsets, payloads, strict=True):
        assert data[offset : offset + len(payload)] == payload
    expected = []
    for payload in payloads:
        digest = xxhash.xxh3_128_digest(payload)
        expected += [int.from_bytes(digest[8:], "big"), int.from_bytes(digest[:8], "big")]
    assert reader.get_field("tst.checksums").contents() == expected
    assert len(data) == SIZE
