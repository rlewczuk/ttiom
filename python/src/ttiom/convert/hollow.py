# SPDX-License-Identifier: Apache-2.0
"""Hollow files, for tests and test fixtures only (ttiom.convert.testing re-exports them): a fixed-D GGUF whose
<arch>.header_pad value is left as a file hole (NUL bytes, never written). Readers never look at the filler's bytes,
so every check runs as on the real file, at D, for a few KiB of writes. The writer reaches into gguf-py's GGUFWriter
(kv_data, _pack_val, fout, state), so it lives here, outside the converter's modules; a module of its own, so the
fixture generators import it without testing.py's torch."""

import os
from pathlib import Path

import gguf
from gguf.gguf_writer import WriterState

from ttiom.convert.gguf import ALIGNMENT, _size, _writer


class _HollowFile:
    """A binary file that writes everything but the bytes [start, start + length), which it skips with a seek."""

    def __init__(self, path: Path | str, start: int, length: int):
        self.f, self.start, self.end, self.pos = open(path, "wb"), start, start + length, 0

    def write(self, data) -> int:
        view = memoryview(data).cast("B")
        lo, hi = self.pos, self.pos + len(view)
        for a, b in ((lo, min(hi, self.start)), (max(lo, self.end), hi)):
            if a < b:
                self.f.seek(a)
                self.f.write(view[a - lo : b - lo])
        self.pos = hi
        return len(view)

    def flush(self) -> None:
        self.f.flush()

    def close(self) -> None:
        self.f.close()


def write_hollow_header(path: Path | str, arch: str, d: int, kvs, tensors) -> list[int]:
    """write_header with the filler's value as a hole: the same bytes but there, and the same
    offsets."""
    writer = _writer(path, arch, kvs, tensors)
    pad_key = f"{arch}.header_pad"
    need = _size(writer) + 8 + len(pad_key.encode()) + 4 + 8
    if need > d:
        raise ValueError(f"{path}: the header needs {need} bytes, more than D = {d}")
    writer.add_key_value(pad_key, " " * (d - need), gguf.GGUFValueType.STRING)
    start = 4 + 4 + 8 + 8
    for key, value in writer.kv_data[0].items():
        if key == pad_key:
            start += 8 + len(key.encode()) + 4 + 8
            break
        start += len(writer._pack_val(key, gguf.GGUFValueType.STRING, add_vtype=False))
        start += len(writer._pack_val(value.value, value.type, add_vtype=True, sub_type=value.sub_type))
    writer.fout, writer.state = [_HollowFile(path, start, d - need)], WriterState.EMPTY
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    writer.close()
    offsets, end = [], d
    for *_, nbytes in tensors:
        offsets.append(end)
        end += -(-nbytes // ALIGNMENT) * ALIGNMENT
    os.truncate(path, end)
    return offsets


def filler_range(path: Path | str, arch: str) -> tuple[int, int]:
    """[start, end) of the <arch>.header_pad value in the GGUF at path."""
    key = f"{arch}.header_pad"
    field = gguf.GGUFReader(path).get_field(key)
    if field is None:
        raise ValueError(f"{path}: no key {key}")
    start = field.offset + 8 + len(key.encode()) + 4 + 8
    return start, start + len(field.parts[-1])
