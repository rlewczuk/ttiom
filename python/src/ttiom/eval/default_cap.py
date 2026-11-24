# SPDX-License-Identifier: Apache-2.0
"""ttiom-eval --cap-gib default, inside device-run's job: `python -P -m ttiom.eval.default_cap --unit=U -- CMD...`
reads the cap after device-run's locks are held (scope.default_cap_bytes, the engine's own "auto" rule), writes one
plain-text line to stderr (scope.STARTED_LINE, which Session.engine takes the run's cap_bytes from) and execs
`systemd-run --user --scope ... -p MemoryMax=<cap> -- CMD...`. An error is a `ttiom-eval: ...` line and exit 3, and
CMD never starts."""

import os
import resource
import sys
from pathlib import Path

from ttiom.client import scope_argv
from ttiom.eval import host, scope
from ttiom.eval.errors import RunError

USAGE = "--cap-gib default: usage: python -m ttiom.eval.default_cap --unit=UNIT -- CMD..."


def main(
    argv: list[str],
    *,
    proc: Path | None = None,
    getrlimit=resource.getrlimit,
    execvp=os.execvp,
) -> int:
    # TTIOM_EVAL_PROC_DIR: a test hook only (a fixture meminfo), as device-run's TTIOM_DEVICE_RUN_SECOND_MS.
    proc = proc or Path(os.environ.get("TTIOM_EVAL_PROC_DIR", "/proc"))
    try:
        if len(argv) < 3 or not argv[0].startswith("--unit=") or argv[1] != "--" or argv[0] == "--unit=":
            raise RunError(USAGE)
        unit, cmd = argv[0].removeprefix("--unit="), argv[2:]
        memlock = getrlimit(resource.RLIMIT_MEMLOCK)[0]
        available = (host.meminfo(proc) or {}).get("MemAvailable")
        cap = scope.default_cap_bytes(memlock, available)
    except RunError as e:
        print(f"ttiom-eval: {e}", file=sys.stderr, flush=True)
        return 3
    shown = "infinity" if memlock == resource.RLIM_INFINITY else memlock
    print(scope.STARTED_LINE.format(cap=cap, memlock=shown, available=available), file=sys.stderr, flush=True)
    new = scope_argv(unit, cap) + cmd
    execvp(new[0], new)
    return 0  # only an injected execvp returns


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
