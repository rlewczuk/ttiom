# SPDX-License-Identifier: Apache-2.0
"""ttiom-convert: builds the Model Directory's files from their sources."""

import argparse
import sys

from ttiom import paths
from ttiom.convert import build, coded_pack, strata, verify

# Each module has add_parser(subparsers) -> ArgumentParser and run(args) -> int.
COMMANDS = (build, coded_pack, strata, verify)
DEFAULT = "build"


def main(argv: list[str] | None = None) -> int:
    """Exit codes: 0 success, 1 failure, 2 usage error."""
    parser = argparse.ArgumentParser(prog="ttiom-convert", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")
    for module in COMMANDS:
        module.add_parser(sub).set_defaults(run=module.run)
    argv = list(sys.argv[1:] if argv is None else argv)
    # build is assumed unless a subcommand is named; -h first keeps the list of subcommands.
    if not argv or (argv[0] not in sub.choices and argv[0] not in ("-h", "--help")):
        argv.insert(0, DEFAULT)
    try:
        args = parser.parse_args(argv)
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else 2
    try:
        return args.run(args)
    except (ValueError, OSError, paths.PathNotSet) as e:
        print(f"ttiom-convert: error: {e}", file=sys.stderr)
        return 1
