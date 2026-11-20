# SPDX-License-Identifier: Apache-2.0
"""The build journal `.ttiom-convert.journal` (NAME, build's default) and host-pack's `.ttiom-host-pack.journal`
(host.JOURNAL): text lines, the plan hash first, then one line per finished header, tensor or copy. Every function takes
the journal's path. The grammar and the torn-tail rule are BUILD's spec § Journal; build.py and host.py decide what a
line means against their plans. The parent process is the only writer."""

import dataclasses
import os
import re
import time
from pathlib import Path

NAME = ".ttiom-convert.journal"
TMP = NAME + ".tmp"
MAGIC = "ttiom-convert-journal"
VERSION = 1
SYNC_SECONDS = 1.0


class JournalError(ValueError):
    """The journal cannot be read: names the file and the line."""


@dataclasses.dataclass(frozen=True)
class Header:
    file: str

    @property
    def key(self) -> tuple:
        return ("header", self.file)

    def text(self) -> str:
        return f"header {self.file}"


@dataclasses.dataclass(frozen=True)
class Tensor:
    file: str
    index: int  # in the file's tensor-info order
    name: str
    digest: bytes

    @property
    def key(self) -> tuple:
        return ("tensor", self.file, self.name)

    def text(self) -> str:
        return f"tensor {self.file} {self.index} {self.name} {self.digest.hex()}"


@dataclasses.dataclass(frozen=True)
class Copy:
    name: str
    digest: bytes

    @property
    def key(self) -> tuple:
        return ("copy", self.name)

    def text(self) -> str:
        return f"copy {self.name} {self.digest.hex()}"


Line = Header | Tensor | Copy

_WORD = r"[^\s]+"
_HEX = r"[0-9a-f]{32}"
_PATTERNS = (
    (re.compile(rf"header ({_WORD})"), lambda m: Header(m[1])),
    (
        re.compile(rf"tensor ({_WORD}) (\d+) ({_WORD}) ({_HEX})"),
        lambda m: Tensor(m[1], int(m[2]), m[3], bytes.fromhex(m[4])),
    ),
    (re.compile(rf"copy ({_WORD}) ({_HEX})"), lambda m: Copy(m[1], bytes.fromhex(m[2]))),
)
_FIRST = re.compile(rf"{MAGIC} (\d+) ({_HEX})")


def _parse(text: str) -> Line | None:
    for pattern, make in _PATTERNS:
        if m := pattern.fullmatch(text):
            return make(m)
    return None


@dataclasses.dataclass(frozen=True)
class Journal:
    plan_hash: str
    lines: list[Line]  # the item lines after line 1, the torn tail left out
    torn: bool  # a torn last line follows them
    good_bytes: int  # where the last good line ends


def _decode(raw: bytes) -> str | None:
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return None


def read(path: Path | str) -> Journal:
    """The journal in `path`. A last line without its newline, or that does not parse, is torn and left out; any
    other bad line, a wrong first line or a duplicate item raises JournalError naming its line number."""
    name = Path(path).name
    *complete, tail = Path(path).read_bytes().split(b"\n")
    raws = [(raw, True) for raw in complete] + ([(tail, False)] if tail else [])
    first = _decode(raws[0][0]) if raws and raws[0][1] else None
    m = _FIRST.fullmatch(first) if first is not None else None
    if not m:
        found = raws[0][0][:80] if raws else b""
        raise JournalError(f"{name}: line 1: expected '{MAGIC} {VERSION} <plan hash>', found {found!r}")
    if int(m[1]) != VERSION:
        raise JournalError(f"{name}: line 1: version {m[1]}, this converter knows {VERSION}")
    lines, keys, good = [], set(), len(raws[0][0]) + 1
    for number, (raw, newline) in enumerate(raws[1:], start=2):
        text = _decode(raw)
        line = _parse(text) if text is not None else None
        if line is None or not newline:
            if number == len(raws):
                return Journal(m[2], lines, True, good)
            raise JournalError(f"{name}: line {number}: cannot parse {raw[:120]!r}")
        if line.key in keys:
            raise JournalError(f"{name}: line {number}: a second line for {' '.join(map(str, line.key))}")
        keys.add(line.key)
        lines.append(line)
        good += len(raw) + 1
    return Journal(m[2], lines, False, good)


def cut_torn(path: Path | str, journal: Journal) -> None:
    """Truncates `path` to the end of its last good line, durably."""
    os.truncate(path, journal.good_bytes)
    fd = os.open(path, os.O_WRONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def sync_dir(dir: Path | str) -> None:
    fd = os.open(dir, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def rewrite(path: Path | str, plan_hash: str, lines: list[Line]) -> None:
    """Replaces `path` atomically by line 1 and `lines`: written to `<path>.tmp` beside it, fsync'd, renamed, the
    directory fsync'd. A kill leaves the old journal or the new one."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    text = "".join(f"{x}\n" for x in (f"{MAGIC} {VERSION} {plan_hash}", *(line.text() for line in lines)))
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        os.write(fd, text.encode())
        os.fsync(fd)
    finally:
        os.close(fd)
    os.rename(tmp, path)
    sync_dir(path.parent)


class Writer:
    """Appends lines to an existing journal, one os.write per line on an O_APPEND descriptor, so a kill tears at
    most the last line. fsync at most once per SYNC_SECONDS, and on sync(force=True)."""

    def __init__(self, path: Path | str):
        self.name = Path(path).name
        self.fd = os.open(path, os.O_WRONLY | os.O_APPEND)
        self.last_sync = time.monotonic()
        self.dirty = False

    def append(self, line: Line) -> None:
        data = f"{line.text()}\n".encode()
        if os.write(self.fd, data) != len(data):
            raise OSError(f"{self.name}: short write of a {len(data)}-B line")
        self.dirty = True
        self.sync()

    def sync(self, force: bool = False) -> None:
        if self.dirty and (force or time.monotonic() - self.last_sync >= SYNC_SECONDS):
            os.fsync(self.fd)
            self.last_sync, self.dirty = time.monotonic(), False

    def close(self) -> None:
        if self.fd >= 0:
            try:
                self.sync(force=True)
            finally:
                os.close(self.fd)
                self.fd = -1

    def __enter__(self) -> "Writer":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
