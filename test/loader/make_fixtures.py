# SPDX-License-Identifier: Apache-2.0
"""Writes the loader's synthetic test files into OUT, and OUT/record.json describing them.

    uv run --project python --frozen python -B test/loader/make_fixtures.py OUT [--layers N --experts N
        --hidden N --intermediate N --only-pack --coded]

Each part (fixtures/<part>.py) writes its files and sets record["<part>"]; see the module docstrings.
--only-pack writes the Device Pack alone, without its variants (the Expert Cache's tests); --coded, valid only with
it, adds the Coded Pack beside it. The full set always holds the Coded Pack.
"""

import json
import sys

from fixtures import (
    coded,
    common,
    engram,
    generic,
    host,
    ista,
    modeldir,
    pack,
)

PARTS = [
    generic,
    engram,
    pack,
    ista,
    coded,
    host,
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
    parts = ([pack, coded] if args.coded else [pack]) if args.only_pack else PARTS
    for part in parts:
        part.write(args, record)
    (args.out / "record.json").write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
