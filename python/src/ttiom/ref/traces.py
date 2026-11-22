# SPDX-License-Identifier: Apache-2.0
"""Write REF routing traces and read any routing trace, as docs/formats.md § Routing trace defines them.

Imports numpy and the standard library only: tools/golden uses it without the rest of ttiom.
"""

import os
import struct
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np

MAGIC = b"TTIOM-RT"
VERSION_MAJOR, VERSION_MINOR = 1, 0  # what TraceWriter writes: REF traces stay 1.0, byte for byte
# 2.0 adds the per-row arrays (step flag bit 2), a 1.x file reads as 2.0 without them; 2.1 adds the tier array (flag
# bit 3, ignored) and the Host tick record (type 3, skipped), so a 2.1 file reads as 2.0.
READABLE_MAJORS = (1, 2)
HEADER_BYTES = 128
STEP_TYPE, TICK_TYPE = 1, 2
PREFILL, DECODE = 0, 1
# magic, major, minor, header_bytes, start_unix_ns, layers, experts, reserved, model, writer
_FILE_HEADER = struct.Struct("<8sHHIQHHI32s64s")
# size, type, phase, flags, pos, session, tokens, layer, k, then the three timings as raw bits
_STEP_FIXED = struct.Struct("<IHBBQIIHH3I")
_QUIET_NAN_BITS = 0x7FC00000  # "timings absent" (flags bit 1 clear)
assert _FILE_HEADER.size == HEADER_BYTES and _STEP_FIXED.size == 40


def _dt(names: str, formats: str, **kw) -> np.dtype:
    return np.dtype({"names": names.split(), "formats": formats.split(), **kw})


# The doc's dtypes and field names, so that headers compare equal to its reading example's.
STEP = _dt(
    "size type phase flags pos session tokens layer k   cpu_ms device_ms layer_ms",
    "<u4  <u2  u1    u1    <u8 <u4     <u4    <u2   <u2 <f4    <f4       <f4",
)
TICK = _dt(
    "size type phase _r t_ns session tokens n_results n_promote n_evict n_prefetch n_cancel n_hints",
    "<u4  <u2  u1    u1 <u8  <u4     <u4    <u2       <u2       <u2     <u2        <u2      <u2",
)
RESULT = _dt("bytes id queue_ms read_ms upload_ms status", "<u8 <u4 <f4 <f4 <f4 u1", itemsize=32)
PROMOTION = _dt("id layer expert replaces", "<u4 <u2 <i2 <i2", itemsize=12)
ROW = _dt("pos session phase", "<u8 <u4 u1")  # a step's per-row arrays, one entry per row
_FIXED_BYTES = 40  # both known record types


def _encode(text: str, width: int, name: str) -> bytes:
    data = text.encode("utf-8")
    if len(data) > width:
        raise ValueError(f"{name} {text!r} is {len(data)} bytes in UTF-8, over its {width}-byte field")
    return data


def _segments(decode_spans, tokens: int) -> list[tuple[int, int, int]]:
    """[start, end, phase] runs covering [0, tokens): maximal runs of one phase."""
    spans = [(int(s), int(e)) for s, e in decode_spans if int(s) != int(e)]
    prev_end = 0
    for start, end in spans:
        if not (0 <= start < end <= tokens) or start < prev_end:
            raise ValueError(f"decode_spans {spans} are not sorted, disjoint spans within [0, {tokens})")
        prev_end = end
    cuts, pos = [], 0
    for start, end in spans:
        if start > pos:
            cuts.append([pos, start, PREFILL])
        if cuts and cuts[-1][2] == DECODE and cuts[-1][1] == start:
            cuts[-1][1] = end  # adjacent spans make one segment
        else:
            cuts.append([start, end, DECODE])
        pos = end
    if pos < tokens:
        cuts.append([pos, tokens, PREFILL])
    return [tuple(c) for c in cuts]


class TraceWriter:
    """A REF routing trace: step records with flags 0 (no on_device, no timings) and start_unix_ns 0, so the
    file is a function of the calls alone. The caller owns writing through a .tmp and renaming."""

    def __init__(
        self,
        path,
        layers: int,
        *,
        writer: str = "ttiom.ref calibration",
        experts: int = 384,
        model: str = "DeepSeek-V4.1-Flash-1017",
    ):
        self.layers = int(layers)
        header = _FILE_HEADER.pack(
            MAGIC,
            VERSION_MAJOR,
            VERSION_MINOR,
            HEADER_BYTES,
            0,
            self.layers,
            int(experts),
            0,
            _encode(model, 32, "model"),
            _encode(writer, 64, "writer"),
        )
        self._file = open(path, "wb")
        self._file.write(header)

    def document(self, session: int, experts, weights, decode_spans: Sequence) -> None:
        """One document's records: each phase segment in position order, layers 0..L-1 within it.

        experts and weights are L arrays [T, k] or one array [L, T, k]; positions inside decode_spans
        ([start, end) pairs, sorted and disjoint) are decode, all others prefill."""
        e = [np.ascontiguousarray(x, "<i2") for x in experts]
        w = [np.ascontiguousarray(x, "<f4") for x in weights]
        if len(e) != self.layers or len(w) != self.layers:
            raise ValueError(f"{len(e)} expert and {len(w)} weight layers, not {self.layers}")
        shape = e[0].shape
        if len(shape) != 2 or any(x.shape != shape for x in e + w):
            raise ValueError(f"experts and weights must all be [T, k], got {[x.shape for x in e + w]}")
        tokens, k = shape
        if tokens == 0:
            raise ValueError("a document of 0 tokens")
        for start, end, phase in _segments(decode_spans, tokens):
            n = (end - start) * k
            size = (_FIXED_BYTES + 6 * n + 7) // 8 * 8
            padding = bytes(size - _FIXED_BYTES - 6 * n)
            for layer in range(self.layers):
                fixed = _STEP_FIXED.pack(
                    size, STEP_TYPE, phase, 0, start, session, end - start, layer, k, *(_QUIET_NAN_BITS,) * 3
                )
                self._file.write(b"".join((fixed, w[layer][start:end].data, e[layer][start:end].data, padding)))

    def close(self) -> None:
        """Flush and fsync the file."""
        if not self._file.closed:
            self._file.flush()
            os.fsync(self._file.fileno())
            self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _check_file_header(data: bytes, path) -> int:
    """The header_bytes of a routing trace whose first bytes are `data`."""
    if len(data) < 16 or data[:8] != MAGIC:
        raise ValueError(f"{path}: not a routing trace (bad magic)")
    major, _minor, header_bytes = struct.unpack_from("<HHI", data, 8)
    if major not in READABLE_MAJORS:
        raise ValueError(f"{path}: unknown major version {major}")
    return header_bytes


def read_header(path) -> dict:
    """The file header: version (major, minor), header_bytes, start_unix_ns, layers, experts, model, writer."""
    with open(path, "rb") as f:
        data = f.read(HEADER_BYTES)
    _check_file_header(data, path)
    if len(data) < HEADER_BYTES:
        raise ValueError(f"{path}: {len(data)} bytes, shorter than the {HEADER_BYTES}-byte header")
    _, major, minor, header_bytes, start_unix_ns, layers, experts, _, model, writer = _FILE_HEADER.unpack(data)
    return {
        "version": (major, minor),
        "header_bytes": header_bytes,
        "start_unix_ns": start_unix_ns,
        "layers": layers,
        "experts": experts,
        "model": model.rstrip(b"\0").decode("utf-8"),
        "writer": writer.rstrip(b"\0").decode("utf-8"),
    }


def _fixed(data: bytes, dtype: np.dtype, off: int) -> dict:
    return dict(zip(dtype.names, np.frombuffer(data, dtype, 1, off)[0].item(), strict=True))  # Python ints, floats


def _rows(data: bytes, at: int, tokens: int) -> np.ndarray:
    """The per-row arrays at `at` (u64 pos[T], u32 session[T], u8 phase[T]) as one read-only structured array."""
    rows = np.empty(tokens, ROW)
    rows["pos"] = np.frombuffer(data, "<u8", tokens, at)
    rows["session"] = np.frombuffer(data, "<u4", tokens, at + 8 * tokens)
    rows["phase"] = np.frombuffer(data, "u1", tokens, at + 12 * tokens)
    rows.flags.writeable = False
    return rows


def _records(data: bytes, off: int, major: int) -> Iterator[tuple]:
    end = len(data)
    while off + 8 <= end:
        size, record_type = struct.unpack_from("<IH", data, off)
        if size < 8 or size % 8 or size > end - off:
            return
        if record_type in (STEP_TYPE, TICK_TYPE) and size < _FIXED_BYTES:
            return  # too small for its fixed part: never read past the record
        if record_type == STEP_TYPE:
            h = _fixed(data, STEP, off)
            k = h["k"]
            n = h["tokens"] * k
            arrays_end = _FIXED_BYTES + 6 * n + n * (h["flags"] & 1)
            per_row = major >= 2 and h["flags"] & 4
            rows_at = (arrays_end + 7) // 8 * 8
            tiers_at = (rows_at + 13 * h["tokens"] + 7) // 8 * 8 if per_row else rows_at  # 2.1, flag bit 3: B
            if size < arrays_end or (per_row and size < rows_at + 13 * h["tokens"]):
                return
            if major >= 2 and h["flags"] & 8 and size < tiers_at + n:
                return  # the tier array (ignored here) runs past the record
            arrays = off + _FIXED_BYTES
            w = np.frombuffer(data, "<f4", n, arrays).reshape(-1, k)
            e = np.frombuffer(data, "<i2", n, arrays + 4 * n).reshape(-1, k)
            on = np.frombuffer(data, "u1", n, arrays + 6 * n).reshape(-1, k) if h["flags"] & 1 else None
            rows = _rows(data, off + rows_at, h["tokens"]) if per_row else None
            yield "step", h, e, w, on, rows
        elif record_type == TICK_TYPE:
            h = _fixed(data, TICK, off)
            promotions = off + _FIXED_BYTES + 32 * h["n_results"] + 24 * h["n_hints"]  # after Results and Hints
            tail = 12 * h["n_promote"] + 4 * (h["n_evict"] + h["n_prefetch"] + h["n_cancel"])
            if off + size < promotions + tail:
                return
            results = np.frombuffer(data, RESULT, h["n_results"], off + _FIXED_BYTES)
            yield "tick", h, results, np.frombuffer(data, PROMOTION, h["n_promote"], promotions)
        off += size  # unknown record types are skipped


def read_trace(path) -> Iterator[tuple]:
    """The records of `path` in file order: ("step", header, experts, weights, on_device, rows) and
    ("tick", header, results, promotions), as docs/formats.md § Python reading example yields them.

    The file header is checked at the call (ValueError); the records stop at the first invalid one. Headers are
    dicts of Python ints and floats, arrays read-only views of the file's bytes, on_device None when absent,
    rows (a read-only ROW array: pos, session, phase) None without step flag bit 2 or in a 1.x file."""
    data = Path(path).read_bytes()
    header_bytes = _check_file_header(data, path)
    return _records(data, header_bytes, struct.unpack_from("<H", data, 8)[0])
