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
