# SPDX-License-Identifier: Apache-2.0
import pytest

from ttiom.ref.testing import write_checkpoint
from ttiom.ref.weights import ModelArgs

# acceptance.md's config: model.py's ModelArgs defaults (5 layers, compress ratios 0, 2, 2, 1, 1, KV sources 1 and 3)
# plus index sources, a candidate source with active filtering, YaRN, a route scale and the SwiGLU clamp.
CONFIG = ModelArgs(
    index_source_layers=(1, 3, 4),
    candidate_source_layer=3,
    candidate_topk_blocks=16,
    candidate_block_size=8,
    original_seq_len=256,
    route_scale=1.5,
    swiglu_limit=10.0,
)


@pytest.fixture(scope="session")
def config_checkpoint(tmp_path_factory):
    """The config's checkpoint from write_checkpoint(seed=0), written once per session."""
    return write_checkpoint(tmp_path_factory.mktemp("config"), CONFIG, seed=0)
