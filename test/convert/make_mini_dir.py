# SPDX-License-Identifier: Apache-2.0
"""Writes the mini sources and the Model Directory ttiom-convert build makes of them into OUT (OUT/model), and
OUT/model_shape.json, the ModelShape of the mini sources.

    uv run --project python --frozen python -B test/convert/make_mini_dir.py OUT

OUT is deleted first.
"""

import json
import shutil
import sys
from pathlib import Path

from ttiom.convert import testing


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    out = Path(argv[0])
    shutil.rmtree(out, ignore_errors=True)
    mini = testing.build_mini_dir(out)
    (out / "model_shape.json").write_text(json.dumps(mini.model_shape, indent=2) + "\n")
    return 0


# The build's workers are spawned: they import this file as __mp_main__, which must not build again.
if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
