# SPDX-License-Identifier: Apache-2.0
"""The full check's direct reads (verify._Reader) on the disk temp dir.

Under ctest, pytest_host's tmp_path is on tmpfs (TTIOM_TEST_TMP_DIR), which takes O_DIRECT but not its alignment rule
(Linux >= 6.6), so there an alignment bug in _Reader would go unseen. This one writes into $TTIOM_TMP_DIR/<checkout>
(a real disk) instead (002-ENGINE/QUICKCHECK-OVER-BUDGET).
"""

import errno
import fcntl
import os
import tempfile
from pathlib import Path

import pytest
import xxhash

from ttiom.convert import verify

CHECKOUT = Path(__file__).resolve().parents[3].name


@pytest.fixture
def disk_file():
    base = os.environ.get("TTIOM_TMP_DIR")
    if not base:
        pytest.skip("TTIOM_TMP_DIR is not set: no disk temp dir")
    dir = Path(base).expanduser() / CHECKOUT
    dir.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix="direct-read-", dir=dir)
    path = Path(name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(os.urandom(5 * 4096 + 123))
        try:
            os.close(os.open(path, os.O_RDONLY | os.O_DIRECT))
        except OSError as e:
            if e.errno != errno.EINVAL:
                raise
            pytest.skip(f"{dir} is on a file system without O_DIRECT")
        yield path
    finally:
        path.unlink(missing_ok=True)


def test_the_full_checks_reader_reads_the_disk_with_o_direct_and_gets_the_files_bytes(disk_file):
    data = disk_file.read_bytes()
    reader = verify._Reader()
    try:
        # An unaligned range across pages, and the whole file with its short last page.
        assert reader.hash(disk_file, 100, 3 * 4096 + 7) == xxhash.xxh3_128(data[100 : 100 + 3 * 4096 + 7]).digest()
        assert reader.hash(disk_file, 0, len(data)) == xxhash.xxh3_128(data).digest()
        assert fcntl.fcntl(reader.fd(disk_file), fcntl.F_GETFL) & os.O_DIRECT
        # Past the end: the offset where the file ended.
        assert reader.hash(disk_file, 0, len(data) + 1) == len(data)
    finally:
        reader.close()
