# SPDX-License-Identifier: Apache-2.0
"""Writes the loader's synthetic test files into OUT, and OUT/record.json describing them.

    uv run --project python --frozen python -B test/loader/make_fixtures.py OUT [--layers N --experts N
        --hidden N --intermediate N --only-pack --coded]

Each part (fixtures/<part>.py) writes its files and sets record["<part>"]; see the module docstrings.
--only-pack writes the Device Pack alone, without its variants (the Expert Cache's tests). --coded adds the part
coded (the Coded Pack), after modeldir, or after pack with --only-pack.
"""

import json
import sys

from fixtures import (
    coded,
    common,
    engram,
    generic,
    ista,
    modeldir,
    pack,
)

PARTS = [
    generic,
    engram,
    pack,
    ista,
    modeldir,
]


def main(argv: list[str] | None = None) -> None:
    args = common.parse_args(argv)
    common.check_cs()
    common.prepare_out(args.out)
    record = {
        "shape": {
            "layers": args.layers,
            "experts": args.experts,
            "hidden": args.hidden,
            "intermediate": args.intermediate,
        }
    }
    parts = [pack] if args.only_pack else PARTS
    if args.coded:
        parts = [*parts, coded]
    for part in parts:
        part.write(args, record)
    (args.out / "record.json").write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
