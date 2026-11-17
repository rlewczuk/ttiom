# SPDX-License-Identifier: Apache-2.0
"""short_unix_addresses: the forkserver's listener binds whatever the length of the checkout's TMPDIR."""

import multiprocessing.connection
import os
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

from .mp_addresses import short_unix_addresses

SUN_PATH_MAX = 107  # sizeof(sockaddr_un.sun_path) - 1 on Linux


def long_dir(base: Path) -> Path:
    """A directory under `base` whose path is at least 100 characters long."""
    path = base / ("d" * max(1, 100 - len(str(base)) - 1))
    path.mkdir()
    assert len(str(path)) >= 100
    return path


def test_unix_addresses_are_short_bind_and_stay_under_the_temp_dir(tmp_path, monkeypatch):
    long = long_dir(tmp_path)
    monkeypatch.setattr(tempfile, "tempdir", str(long))
    original = multiprocessing.connection.arbitrary_address
    with short_unix_addresses():
        address = multiprocessing.connection.arbitrary_address("AF_UNIX")
        assert len(os.fsencode(address)) <= SUN_PATH_MAX
        assert multiprocessing.connection.arbitrary_address("AF_INET") == ("localhost", 0)
        with socket.socket(socket.AF_UNIX) as listener:
            listener.bind(address)
            assert Path(os.path.realpath(address)).is_relative_to(long)
        os.unlink(address)
        link = Path(address).parent
    assert not os.path.lexists(link)
    assert list(long.iterdir()) == []
    assert multiprocessing.connection.arbitrary_address is original


def test_a_forkserver_pool_starts_under_a_long_tmpdir(tmp_path):
    # Without the helper: "OSError: AF_UNIX path too long" in ForkServer.ensure_running.
    long = long_dir(tmp_path)
    code = (
        "import concurrent.futures, multiprocessing, multiprocessing.forkserver, os\n"
        "from tests.convert.mp_addresses import short_unix_addresses\n"
        "with short_unix_addresses():\n"
        "    ctx = multiprocessing.get_context('forkserver')\n"
        "    with concurrent.futures.ProcessPoolExecutor(1, mp_context=ctx) as pool:\n"
        "        assert pool.submit(os.getpid).result() != os.getpid()\n"
        "    multiprocessing.forkserver._forkserver._stop()\n"
    )
    root = Path(__file__).parents[2]  # python/, where `tests` is a package
    env = {**os.environ, "TMPDIR": str(long), "PYTHONPATH": str(root)}
    subprocess.run([sys.executable, "-c", code], cwd=root, env=env, check=True, timeout=60)
    assert list(long.iterdir()) == []
