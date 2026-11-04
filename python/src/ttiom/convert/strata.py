# SPDX-License-Identifier: Apache-2.0
"""ttiom-convert strata-profile: Strata's raw u32 profile into a Usage Profile (docs/formats.md § Usage Profile).

Imports numpy, the standard library and ttiom.ref.usage_profile only: not ttiom.ref.profile, REF's profile pipeline.
"""

import argparse
from pathlib import Path

import numpy as np

from ttiom.ref import usage_profile

ROWS, EXPERTS, BACKBONE = 43, 384, 40
BYTES = 4 * ROWS * EXPERTS
K = 6
# Fixed whatever IN's path is: the committed file must not depend on where Strata is checked out.
SOURCE = "strata:data/dsv41/profile-2.25.bin"
MODEL = "DeepSeek-V4.1-Flash-1017"


def convert(src, dst) -> usage_profile.UsageProfile:
    """Check Strata's profile `src` and write its Backbone rows to `dst` as a Usage Profile. A refusal raises
    ValueError naming `src` and writes nothing."""
    data = Path(src).read_bytes()
    if len(data) != BYTES:
        raise ValueError(f"{src}: {len(data)} bytes, not {BYTES} (raw u32, {ROWS} x {EXPERTS})")
    rows = np.frombuffer(data, "<u4").reshape(ROWS, EXPERTS)
    for r in range(BACKBONE, ROWS):
        if rows[r].any():
            raise ValueError(f"{src}: row {r} (a Drafter row) is not all zero")
    sums = rows[:BACKBONE].sum(axis=1, dtype=np.uint64)
    for r in np.flatnonzero(sums != sums[0]):
        raise ValueError(f"{src}: row {r} sums to {int(sums[r])}, row 0 to {int(sums[0])}")
    if int(sums[0]) % K:
        raise ValueError(f"{src}: row 0 sums to {int(sums[0])}, not a multiple of k = {K}")
    profile = usage_profile.UsageProfile(rows[:BACKBONE].astype(np.uint64), K, int(sums[0]) // K, SOURCE, MODEL)
    usage_profile.write(dst, profile)
    return profile


def add_parser(subparsers) -> argparse.ArgumentParser:
    text = "Strata's profile-2.25.bin into a Usage Profile"
    parser = subparsers.add_parser("strata-profile", help=text, description=text)
    parser.add_argument("src", metavar="IN", type=Path, help=f"Strata's raw u32 profile, {ROWS} x {EXPERTS}")
    parser.add_argument("dst", metavar="OUT", type=Path, help="the Usage Profile to write; its directory must exist")
    return parser


def run(args: argparse.Namespace) -> int:
    convert(args.src, args.dst)
    return 0
