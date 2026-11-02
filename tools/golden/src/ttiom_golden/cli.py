# SPDX-License-Identifier: Apache-2.0
"""ttiom-golden env | kernels [--force] [--check] | prompts [--force] | verify.

Run it through scripts/golden (docs/REFDATA.md)."""

import argparse
import json
import sys

from ttiom_golden import REPO, store


def _kernel_py():
    from ttiom_golden import upstream

    store.require_sm120()
    return upstream.load(["kernel"])["kernel"]


def _env(args) -> int:
    store.require_sm120()
    print(json.dumps(store.provenance(), indent=2))
    return 0


def _kernels(args) -> int:
    from ttiom.ref import golden

    from ttiom_golden import kernels

    root = store.root_dir()
    if args.check:
        K = _kernel_py()
        n = 0
        for set_name in kernels.SETS:
            set_dir = root / "kernels" / set_name
            n += kernels.check(K, set_name, lambda case, d=set_dir: golden.read(d / f"{case}.safetensors")[0])
        print(f"kernels --check: {n} cases rerun bitwise equal, no NaN")
        return 0
    if store.golden_tree_dirty():
        print("ttiom-golden: tools/golden has uncommitted changes; commit before a capture", file=sys.stderr)
        return 1
    K = _kernel_py()
    provenance = store.provenance()
    for set_name in kernels.SETS:
        rel = f"kernels/{set_name}"
        if (root / rel).exists() and not args.force:
            print(f"{rel}: exists, skipped (--force replaces it)")
            continue
        files, manifest = kernels.capture(K, set_name)
        store.write_set(rel, files, manifest | {"provenance": provenance}, force=args.force)
        print(f"{rel}: written, {len(files)} cases")
    store.write_readme((REPO / "docs" / "REFDATA.md").read_text())
    return 0


def _prompts(args) -> int:
    from ttiom_golden import prompts

    if store.golden_tree_dirty():
        print("ttiom-golden: tools/golden has uncommitted changes; commit before a capture", file=sys.stderr)
        return 1
    try:
        prompts.write(force=args.force)
    except FileExistsError as e:
        print(e)
        return 1
    print(f"{prompts.REL}: written, {len(prompts.NAMES)} prompts")
    store.write_readme((REPO / "docs" / "REFDATA.md").read_text())
    return 0


def _verify(args) -> int:
    try:
        n = store.verify()
    except store.IntegrityError as e:
        print(f"verify: FAIL {e}", file=sys.stderr)
        return 1
    print(f"verify: OK, {n} files in {store.root_dir()}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ttiom-golden", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("env", help="print the provenance JSON; fails without CUDA or an sm_120 GPU").set_defaults(run=_env)
    kernels = sub.add_parser("kernels", help="capture refdata/kernels/ from kernel.py on the GPU")
    kernels.add_argument("--force", action="store_true", help="replace sets that exist")
    kernels.add_argument("--check", action="store_true", help="rerun the stored inputs, compare bitwise; write nothing")
    kernels.set_defaults(run=_kernels)
    prompts = sub.add_parser("prompts", help="build the golden prompts' ids into refdata/model/prompts.json (CPU)")
    prompts.add_argument("--force", action="store_true", help="replace the file if it exists")
    prompts.set_defaults(run=_prompts)
    sub.add_parser("verify", help="check refdata/SHA256SUMS and the read-only bits").set_defaults(run=_verify)
    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
