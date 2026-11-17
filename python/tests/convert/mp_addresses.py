# SPDX-License-Identifier: Apache-2.0
"""Short AF_UNIX addresses for multiprocessing's listeners (the forkserver's), without torch, so that a subprocess
test can import it cheaply."""

import contextlib
import multiprocessing.connection
import os
import shutil
import tempfile
from collections.abc import Iterator


@contextlib.contextmanager
def short_unix_addresses() -> Iterator[None]:
    """While active, multiprocessing.connection.arbitrary_address('AF_UNIX') gives a path through a short link
    /tmp/ttiom-mp-<random> to a new directory under the current temp dir, so the socket file stays in the checkout's
    temp dir but its address stays ~40 bytes. The default, $TMPDIR/pymp-<8>/listener-<8>, is len(TMPDIR) + 32 bytes,
    and bind() refuses over 107 (sun_path): a checkout temp dir /dev/shm/ttiom-tests/<name> with a name over ~54
    characters failed. Falls back to the default address when /tmp takes no link. The listeners made inside must be
    closed and unlinked (forkserver._forkserver._stop()) before leaving."""
    target = tempfile.mkdtemp(prefix="mp-")
    link = None
    for _ in range(100):
        candidate = tempfile.mktemp(prefix="ttiom-mp-", dir="/tmp")
        try:
            os.symlink(target, candidate)
        except FileExistsError:
            continue
        except OSError:
            break
        link = candidate
        break
    original = multiprocessing.connection.arbitrary_address

    def arbitrary_address(family):
        if family == "AF_UNIX":
            return tempfile.mktemp(prefix="listener-", dir=link)
        return original(family)

    if link:
        multiprocessing.connection.arbitrary_address = arbitrary_address
    try:
        yield
    finally:
        multiprocessing.connection.arbitrary_address = original
        if link:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(link)
        shutil.rmtree(target, ignore_errors=True)
