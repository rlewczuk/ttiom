# SPDX-License-Identifier: Apache-2.0
import ast
import struct
import sys

import numpy as np
import pytest

from ttiom.ref import traces, usage_profile
from ttiom.ref.traces import TraceWriter

from .formats_doc import reading_example

doc_read_trace = reading_example()
QUIET_NAN = 0x7FC00000


def _routing(layers, tokens, k=6, seed=0):
    """Distinct experts per row and random weights, [layers, tokens, k]."""
    rng = np.random.default_rng(seed)
    experts = np.argsort(rng.random((layers, tokens, 384)), axis=-1)[..., :k].astype(np.int64)
    weights = rng.random((layers, tokens, k))  # float64: the writer casts
    return experts, weights


def _write(path, documents, layers=2, **kw):
    with TraceWriter(path, layers, **kw) as w:
        for doc in documents:
            w.document(*doc)


def _record_offsets(data):
    off, offsets = 128, []
    while off < len(data):
        offsets.append(off)
        off += struct.unpack_from("<I", data, off)[0]
    return offsets


def test_writer_cuts_a_document_into_phase_segments_then_layers(tmp_path):
    experts, weights = _routing(2, 10)
    path = tmp_path / "t.rt"
    _write(path, [(7, experts, weights, [(3, 5), (5, 7)])])
    records = list(doc_read_trace(path))
    got = [(h["pos"], h["layer"], h["phase"], h["tokens"]) for _, h, *_ in records]
    assert got == [(0, 0, 0, 3), (0, 1, 0, 3), (3, 0, 1, 4), (3, 1, 1, 4), (7, 0, 0, 3), (7, 1, 0, 3)]
    for kind, h, e, w, on, rows in records:
        assert kind == "step" and h["type"] == 1 and on is None and rows is None
        assert (h["flags"], h["session"], h["k"]) == (0, 7, 6)
        assert h["size"] == (40 + 36 * h["tokens"] + 7) // 8 * 8
        rows = slice(h["pos"], h["pos"] + h["tokens"])
        assert e.tobytes() == experts[h["layer"], rows].astype("<i2").tobytes()
        assert w.tobytes() == weights[h["layer"], rows].astype("<f4").tobytes()
    data = path.read_bytes()
    offsets = _record_offsets(data)
    assert len(offsets) == 6
    for off in offsets:
        assert struct.unpack_from("<3I", data, off + 28) == (QUIET_NAN,) * 3
        size, tokens = struct.unpack_from("<I", data, off)[0], struct.unpack_from("<I", data, off + 20)[0]
        assert data[off + 40 + 36 * tokens : off + size] == bytes(size - 40 - 36 * tokens)


def test_writer_header(tmp_path):
    path = tmp_path / "t.rt"
    _write(path, [], layers=40)
    data = path.read_bytes()
    assert len(data) == 128
    assert data[:8] == b"TTIOM-RT"
    assert struct.unpack_from("<HHIQHHI", data, 8) == (1, 0, 128, 0, 40, 384, 0)
    assert data[32:64] == b"DeepSeek-V4.1-Flash-1017".ljust(32, b"\0")
    assert data[64:128] == b"ttiom.ref calibration".ljust(64, b"\0")
    assert traces.read_header(path) == {
        "version": (1, 0),
        "header_bytes": 128,
        "start_unix_ns": 0,
        "layers": 40,
        "experts": 384,
        "model": "DeepSeek-V4.1-Flash-1017",
        "writer": "ttiom.ref calibration",
    }


def test_writer_takes_a_sequence_of_layer_arrays(tmp_path):
    experts, weights = _routing(2, 5)
    _write(tmp_path / "a.rt", [(0, experts, weights, [(4, 5)])])
    _write(tmp_path / "b.rt", [(0, list(experts.astype(np.int16)), tuple(weights.astype(np.float32)), [(4, 5)])])
    assert (tmp_path / "a.rt").read_bytes() == (tmp_path / "b.rt").read_bytes()


def test_writer_output_is_a_function_of_its_inputs(tmp_path):
    documents = [(0, *_routing(2, 9, seed=1), [(2, 4), (6, 9)]), (1, *_routing(2, 4, seed=2), [])]
    _write(tmp_path / "a.rt", documents)
    (tmp_path / "b.rt").write_bytes(b"old contents, replaced")
    _write(tmp_path / "b.rt", documents)
    assert (tmp_path / "a.rt").read_bytes() == (tmp_path / "b.rt").read_bytes()


def test_writer_strings_fill_their_field_and_no_more(tmp_path):
    _write(tmp_path / "t.rt", [], model="m" * 32, writer="w" * 64)
    assert traces.read_header(tmp_path / "t.rt")["model"] == "m" * 32
    assert traces.read_header(tmp_path / "t.rt")["writer"] == "w" * 64
    with pytest.raises(ValueError, match="model"):
        TraceWriter(tmp_path / "m.rt", 2, model="m" * 31 + "é")
    with pytest.raises(ValueError, match="writer"):
        TraceWriter(tmp_path / "w.rt", 2, writer="w" * 65)


def _bad_documents():
    experts, weights = _routing(2, 10)
    yield "layer count", (0, experts[:1], weights[:1], [])
    yield "shape between layers", (0, [experts[0], experts[1, :9]], [weights[0], weights[1, :9]], [])
    yield "experts vs weights", (0, experts, weights[:, :, :5], [])
    yield "T = 0", (0, experts[:, :0], weights[:, :0], [])
    yield "not 2-D per layer", (0, experts[:, :, 0], weights[:, :, 0], [])
    yield "unsorted spans", (0, experts, weights, [(5, 7), (1, 3)])
    yield "overlapping spans", (0, experts, weights, [(1, 4), (3, 6)])
    yield "span past T", (0, experts, weights, [(8, 11)])
    yield "span before 0", (0, experts, weights, [(-1, 2)])
    yield "reversed span", (0, experts, weights, [(4, 2)])


@pytest.mark.parametrize(("case", "doc"), list(_bad_documents()), ids=[c for c, _ in _bad_documents()])
def test_document_refuses(tmp_path, case, doc):
    with TraceWriter(tmp_path / "t.rt", 2) as w, pytest.raises(ValueError):
        w.document(*doc)


def test_zero_length_spans_are_ignored(tmp_path):
    experts, weights = _routing(2, 10)
    _write(tmp_path / "a.rt", [(0, experts, weights, [(0, 0), (3, 7), (7, 7), (10, 10)])])
    _write(tmp_path / "b.rt", [(0, experts, weights, [(3, 7)])])
    assert (tmp_path / "a.rt").read_bytes() == (tmp_path / "b.rt").read_bytes()


def _writer_file(path):
    """Three documents with prefill and decode segments: 2 layers, records of several sizes."""
    _write(
        path,
        [
            (0, *_routing(2, 10, seed=3), [(3, 5), (5, 7)]),
            (1, *_routing(2, 1, seed=4), [(0, 1)]),
            (2, *_routing(2, 33, seed=5), [(1, 2), (20, 33)]),
        ],
    )
    return path


def _assert_same_records(path, count=None):
    got, want = list(traces.read_trace(path)), list(doc_read_trace(path))
    np.testing.assert_equal(got, want)
    assert [r[0] for r in got] == [r[0] for r in want]
    for record in got:
        assert all(type(v) in (int, float) for v in record[1].values())
        for array in record[2:]:
            assert array is None or not array.flags.writeable
    if count is not None:
        assert len(got) == count
    return got


def test_read_trace_reads_the_writers_file_as_the_doc_does(tmp_path):
    records = _assert_same_records(_writer_file(tmp_path / "t.rt"), count=2 * 3 + 2 * 1 + 2 * 4)
    assert {h["phase"] for _, h, *_ in records} == {0, 1}
    assert {h["session"] for _, h, *_ in records} == {0, 1, 2}
    assert all(r[5] is None for r in records)  # a 1.0 file: no per-row arrays
    assert traces.read_header(tmp_path / "t.rt")["version"] == (1, 0)


def test_read_trace_drops_a_truncated_last_record(tmp_path):
    data = _writer_file(tmp_path / "t.rt").read_bytes()
    last = _record_offsets(data)[-1]
    for cut in (last + 4, last + 8, last + 40, len(data) - 1):
        path = tmp_path / f"cut{cut}.rt"
        path.write_bytes(data[:cut])
        _assert_same_records(path, count=15)


def test_read_trace_stops_at_a_zero_filled_tail(tmp_path):
    path = _writer_file(tmp_path / "t.rt")
    path.write_bytes(path.read_bytes() + bytes(64))
    _assert_same_records(path, count=16)


@pytest.mark.parametrize("bad_size", ["unaligned", "past the end"])
def test_read_trace_stops_at_a_corrupt_size(tmp_path, bad_size):
    data = bytearray(_writer_file(tmp_path / "t.rt").read_bytes())
    offsets = _record_offsets(data)
    off = offsets[5]
    size = struct.unpack_from("<I", data, off)[0] + 4 if bad_size == "unaligned" else len(data) - off + 8
    struct.pack_into("<I", data, off, size)
    (tmp_path / "bad.rt").write_bytes(data)
    _assert_same_records(tmp_path / "bad.rt", count=5)


def _file_header(major=1, minor=0, header_bytes=128, layers=2):
    head = struct.pack("<8sHHIQHHI32s64s", b"TTIOM-RT", major, minor, header_bytes, 123, layers, 384, 0, b"m", b"w")
    return head + bytes(header_bytes - 128)


def _engine_step(pos, layer, experts, weights, on_device):
    """A step record with on_device and timings (flags 3), as the engine writes it."""
    tokens, k = experts.shape
    n = tokens * k
    size = (40 + 7 * n + 7) // 8 * 8
    fixed = struct.pack("<IHBBQIIHHfff", size, 1, 1, 3, pos, 9, tokens, layer, k, 1.5, 2.5, 0.25)
    body = weights.astype("<f4").tobytes() + experts.astype("<i2").tobytes() + on_device.astype("u1").tobytes()
    return (fixed + body).ljust(size, b"\0")


def _engine_rows_step(layer, experts, weights, on_device, rows):
    """A 2.0 step record with flag bit 2, laid out by docs/formats.md § Step record: the arrays, padding to 8,
    then u64 pos[T], u32 session[T], u8 phase[T] and padding to 8. `rows` is [(pos, session, phase)] per row."""
    tokens, k = experts.shape
    n = tokens * k
    flags = 6 | (on_device is not None)
    body = weights.astype("<f4").tobytes() + experts.astype("<i2").tobytes()
    if on_device is not None:
        body += on_device.astype("u1").tobytes()
    arrays = (40 + len(body) + 7) // 8 * 8
    size = (arrays + 13 * tokens + 7) // 8 * 8
    pos0, session0, phase0 = rows[0]
    fixed = struct.pack("<IHBBQIIHHfff", size, 1, phase0, flags, pos0, session0, tokens, layer, k, 0.5, 1.0, 2.0)
    per_row = b"".join(struct.pack("<Q", r[0]) for r in rows) + b"".join(struct.pack("<I", r[1]) for r in rows)
    per_row += bytes(r[2] for r in rows)
    assert len(fixed + body) <= arrays and n == len(experts.ravel())
    return ((fixed + body).ljust(arrays, b"\0") + per_row).ljust(size, b"\0")


def _tick(results, promotions):
    """A tick record: Results (bytes, id, queue_ms, read_ms, upload_ms, status) and Promotions (id, layer,
    expert, replaces), with no hints, evictions, prefetches or cancellations."""
    size = (40 + 32 * len(results) + 12 * len(promotions) + 7) // 8 * 8
    fixed = struct.pack("<IHBBQIIHHHHHHI", size, 2, 1, 0, 5_000_000, 9, 1, len(results), len(promotions), 0, 0, 0, 0, 0)
    body = b"".join(struct.pack("<QIfffB7x", *r) for r in results)
    body += b"".join(struct.pack("<IHhh2x", *p) for p in promotions)
    return (fixed + body).ljust(size, b"\0")


def _hand_built():
    experts = np.array([[1, 2, 3, 4, 5, 6]], np.int16)
    weights = np.array([[0.5, 0.25, 0.125, 0.0625, 0.03125, 1.0]], np.float32)
    return [
        _engine_step(100, 0, experts, weights, np.array([[1, 0, 1, 1, 0, 0]])),
        _engine_step(100, 1, experts[:, ::-1], weights, np.array([[0, 0, 0, 0, 0, 1]])),
        _tick([(26_738_688, 41, 0.5, 3.25, 1.75, 0)], [(42, 1, 17, -1)]),
        struct.pack("<IH10x", 16, 7),  # an unknown type, skipped
        _engine_step(101, 0, experts, weights, np.array([[1, 1, 1, 1, 1, 1]])),
    ]


def test_read_trace_reads_engine_records_and_skips_unknown_types_as_the_doc_does(tmp_path):
    path = tmp_path / "t.rt"
    path.write_bytes(_file_header() + b"".join(_hand_built()))
    records = _assert_same_records(path, count=4)
    assert [r[0] for r in records] == ["step", "step", "tick", "step"]
    _, h, e, w, on, rows = records[0]
    assert rows is None
    assert (h["flags"], h["cpu_ms"], h["layer_ms"]) == (3, 1.5, 0.25)
    np.testing.assert_array_equal(on, [[1, 0, 1, 1, 0, 0]])
    _, h, results, promotions = records[2]
    assert (h["t_ns"], h["n_results"], h["n_promote"]) == (5_000_000, 1, 1)
    assert results[0]["bytes"] == 26_738_688 and results[0]["read_ms"] == 3.25
    assert promotions.tolist() == [(42, 1, 17, -1)]


@pytest.mark.parametrize("tail", [b"", bytes(64)], ids=["at-end", "zeros-after"])
@pytest.mark.parametrize("record_type", [1, 2])
def test_read_trace_stops_at_a_known_record_too_small_for_its_fixed_part(tmp_path, record_type, tail):
    path = tmp_path / f"short{record_type}-{len(tail)}.rt"
    path.write_bytes(_file_header() + _hand_built()[0] + struct.pack("<IH10x", 16, record_type) + tail)
    records = _assert_same_records(path, count=1)
    assert [r[0] for r in records] == ["step"]


@pytest.mark.parametrize(("data", "match"), [(b"TTIOM-RX" + bytes(120), "magic"), (_file_header(major=3), "major")])
def test_read_trace_refuses_a_bad_file_header_at_the_call(tmp_path, data, match):
    (tmp_path / "t.rt").write_bytes(data)
    with pytest.raises(ValueError, match=match):
        traces.read_trace(tmp_path / "t.rt")
    with pytest.raises(ValueError, match=match):
        traces.read_header(tmp_path / "t.rt")


def test_read_trace_reads_minor_1_with_a_longer_header(tmp_path):
    records = b"".join(_hand_built())
    (tmp_path / "v10.rt").write_bytes(_file_header() + records)
    (tmp_path / "v11.rt").write_bytes(_file_header(minor=1, header_bytes=136) + records)
    got = _assert_same_records(tmp_path / "v11.rt", count=4)
    np.testing.assert_equal(got, list(traces.read_trace(tmp_path / "v10.rt")))
    assert traces.read_header(tmp_path / "v11.rt")["version"] == (1, 1)
    assert traces.read_header(tmp_path / "v11.rt")["header_bytes"] == 136


def test_read_trace_reads_engine_2_0_per_row_arrays_as_the_doc_does(tmp_path):
    rng = np.random.default_rng(7)
    experts = rng.integers(0, 384, (32, 6)).astype(np.int16)
    weights = rng.random((32, 6)).astype(np.float32)
    on_device = rng.integers(0, 2, (32, 6))
    # 16 score rows of request 4, 14 prefill rows of request 5, 2 decode rows of requests 6 and 7.
    rows = [(300 + r, 4, 2) for r in range(16)] + [(r, 5, 0) for r in range(14)] + [(90, 6, 1), (41, 7, 1)]
    path = tmp_path / "t.rt"
    path.write_bytes(
        _file_header(major=2)
        + _engine_rows_step(0, experts, weights, on_device, rows)
        + _engine_rows_step(1, experts[:5], weights[:5], None, rows[:5])  # T = 5: 65 B of per-row arrays
        + _tick([], [])
        + _engine_step(100, 0, experts[:1], weights[:1], on_device[:1])  # no bit 2 in a 2.0 file
    )
    records = _assert_same_records(path, count=4)
    _, h, e, w, on, got = records[0]
    assert (h["flags"], h["size"], h["session"], h["phase"]) == (7, 1800, 4, 2)
    np.testing.assert_array_equal(e, experts)
    np.testing.assert_array_equal(on, on_device)
    assert got.dtype == traces.ROW
    assert got.tolist() == rows
    _, h, _, _, on, got = records[1]
    assert (h["flags"], on, got.tolist()) == (6, None, rows[:5])
    assert records[3][5] is None

    data = bytearray(path.read_bytes())
    second = _record_offsets(data)[1]
    size = struct.unpack_from("<I", data, second)[0]
    struct.pack_into("<I", data, second, size - 8)  # the per-row arrays one byte past the record
    short = tmp_path / "short.rt"
    short.write_bytes(bytes(data[: second + size - 8]))
    assert len(_assert_same_records(short, count=1)) == 1


def _with_tiers(step):
    """A 2.0 step record as 2.1 writes it: flag bit 3 and a u8[T][k] tier array after its arrays, padded to 8."""
    size, flags, tokens, k = *struct.unpack_from("<I", step), step[7], *struct.unpack_from("<IHH", step, 20)[::2]
    n = tokens * k
    tiers = bytes((i * 7) % 4 for i in range(n))  # device, host, offline, skipped
    new = (size + n + 7) // 8 * 8
    out = bytearray((step + tiers).ljust(new, b"\0"))
    struct.pack_into("<I", out, 0, new)
    out[7] = flags | 8
    return bytes(out)


def _host_tick(drives=(1.5e9,), prefetch_ids=(), refs=((3, 1), (4, 2), (5, 3))):
    """A Host tick record (type 3) of docs/formats.md § Host tick record: drives, prefetch ids, then transients,
    admit, host_evict, release, tail_set and tail_clear, here `refs` as transients and release."""
    lists = [refs, (), (), refs, (), ()]
    counts = [len(x) for x in lists]
    body = b"".join(struct.pack("<d", r) for r in drives) + b"".join(struct.pack("<I", i) for i in prefetch_ids)
    body += b"".join(struct.pack("<Hh", *r) for x in lists for r in x)
    size = (48 + len(body) + 7) // 8 * 8
    fixed = struct.pack("<IHHQQQ8H", size, 3, len(drives), 7, 8, 9, *counts[:4], len(prefetch_ids), *counts[4:], 0)
    return (fixed + body).ljust(size, b"\0")


def _without(header, *keys):
    return {k: v for k, v in header.items() if k not in keys}


def test_read_trace_reads_a_2_1_file_as_its_2_0_file(tmp_path):
    rng = np.random.default_rng(11)
    experts = rng.integers(0, 384, (5, 6)).astype(np.int16)
    weights = rng.random((5, 6)).astype(np.float32)
    on_device = rng.integers(0, 2, (5, 6))
    rows = [(r, 4, 0) for r in range(3)] + [(77, 5, 1), (41, 6, 1)]
    steps = [
        _engine_step(100, 0, experts[:1], weights[:1], on_device[:1]),
        _engine_rows_step(1, experts, weights, on_device, rows),
    ]
    tick = _tick([(26_738_688, 41, 0.5, 3.25, 1.75, 0)], [(42, 1, 17, -1)])
    (tmp_path / "v20.rt").write_bytes(_file_header(major=2) + b"".join(steps) + tick)
    (tmp_path / "v21.rt").write_bytes(
        _file_header(major=2, minor=1) + b"".join(_with_tiers(s) for s in steps) + tick + _host_tick()
    )
    v20 = _assert_same_records(tmp_path / "v20.rt", count=3)
    v21 = _assert_same_records(tmp_path / "v21.rt", count=3)
    assert traces.read_header(tmp_path / "v21.rt")["version"] == (2, 1)
    for a, b in zip(v20, v21, strict=True):
        assert a[0] == b[0]
        if a[0] == "step":
            assert _without(a[1], "size", "flags") == _without(b[1], "size", "flags")
            assert b[1]["flags"] == a[1]["flags"] | 8
        else:
            assert a[1] == b[1]
        np.testing.assert_equal(a[2:], b[2:])

    data = bytearray((tmp_path / "v21.rt").read_bytes())
    first = _record_offsets(data)[0]
    struct.pack_into("<I", data, first, struct.unpack_from("<I", data, first)[0] - 8)  # the tiers past the record
    (tmp_path / "short.rt").write_bytes(bytes(data[: first + struct.unpack_from("<I", data, first)[0]]))
    assert list(traces.read_trace(tmp_path / "short.rt")) == []


@pytest.mark.parametrize("module", [traces, usage_profile], ids=lambda m: m.__name__)
def test_codecs_import_only_numpy_and_the_standard_library(module):
    """tools/golden and CONVERT import them without torch or the rest of ttiom."""
    allowed = sys.stdlib_module_names | {"numpy", "__future__"}
    tree = ast.parse(open(module.__file__, encoding="utf-8").read())
    imported = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, f"relative import of {node.module!r}"
            imported.append(node.module)
    assert imported and {name.split(".")[0] for name in imported} <= allowed, imported
