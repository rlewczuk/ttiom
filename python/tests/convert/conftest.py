# SPDX-License-Identifier: Apache-2.0
"""The mini sources shared by the convert host tests, built once per session. Tests that change files copy them
first."""

import pytest

from ttiom.convert import testing


@pytest.fixture(scope="session")
def mini_checkpoint(tmp_path_factory):
    return testing.write_mini_checkpoint(tmp_path_factory.mktemp("mini_checkpoint"))


@pytest.fixture(scope="session")
def mini_ista(mini_checkpoint, tmp_path_factory):
    return testing.write_mini_ista(tmp_path_factory.mktemp("mini_ista"), mini_checkpoint)


@pytest.fixture(scope="session")
def mini_plan(mini_checkpoint, mini_ista):
    """The plan of the default mini sources, with the committed Usage Profile."""
    from ttiom.convert.plan import make_plan
    from ttiom.convert.sources import Checkpoint, Ista

    return make_plan(Checkpoint(mini_checkpoint), Ista(mini_ista))
