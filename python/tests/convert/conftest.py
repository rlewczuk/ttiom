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
