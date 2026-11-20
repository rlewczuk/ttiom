# SPDX-License-Identifier: Apache-2.0
"""The mini sources shared by the convert host tests, written once per machine while ttiom's Python stays the same
(cached_dir: otherwise ~45 MB and the shards per run). Tests that change files copy them first."""

import pytest

from ttiom.convert import testing


@pytest.fixture(scope="session")
def mini_checkpoint(cached_dir):
    return cached_dir("mini_checkpoint", testing.write_mini_checkpoint)


@pytest.fixture(scope="session")
def mini_ista(mini_checkpoint, cached_dir):
    return cached_dir("mini_ista", lambda out: testing.write_mini_ista(out, mini_checkpoint))


@pytest.fixture(scope="session")
def mini_plan(mini_checkpoint, mini_ista):
    """The plan of the default mini sources, with the committed Usage Profile."""
    from ttiom.convert.plan import make_plan
    from ttiom.convert.sources import Checkpoint, Ista

    return make_plan(Checkpoint(mini_checkpoint), Ista(mini_ista))


@pytest.fixture(scope="session")
def coded_base(cached_dir):
    """build_mini_dir at test_build.py's shape, without its Host Pack: base/checkpoint, base/ista, base/profile and
    base/model, the base of test_coded_pack.py and of test_host.py's host-result. The converter names the commit and so
    enters the manifest and the plan hash."""
    from ttiom.convert import plan

    shape = testing.MiniShape(experts=2, hidden=256, hc_mult=1)
    return cached_dir(
        "coded-base",
        lambda out: testing.build_mini_dir(out, shape, host_pack=False),
        extra=f"{shape!r} {plan.converter()}",
    )
