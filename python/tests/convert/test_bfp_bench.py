# SPDX-License-Identifier: Apache-2.0
# bfp_bench reports a failing worker instead of waiting for it.
import pytest

from ttiom.convert import bfp_bench


def test_a_worker_failing_before_the_barrier_is_reported_not_waited_for():
    # chunk 0 makes pack raise in every worker's warm-up, before barrier.wait().
    with pytest.raises(RuntimeError, match=r"exited with \[1"):
        bfp_bench.run(2, 0.1, chunk=0)
