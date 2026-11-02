# SPDX-License-Identifier: Apache-2.0
import dataclasses

import pytest

from ttiom import paths
from ttiom.ref.engram import EngramLayout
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


@pytest.fixture(scope="session")
def tools_checkpoint(config_checkpoint, tmp_path_factory):
    """config_checkpoint with the real checkpoint's tokenizer.json and encoding/, all linked into a new directory,
    so that the CLI and the prompts run on it; tests using it need TTIOM_CHECKPOINT_DIR."""
    real, root = paths.checkpoint_dir(), tmp_path_factory.mktemp("tools")
    for entry in config_checkpoint.iterdir():
        (root / entry.name).symlink_to(entry)
    for entry in ("tokenizer.json", "encoding"):
        (root / entry).symlink_to(real / entry)
    return root


@pytest.fixture
def at_tools_checkpoint(tools_checkpoint, monkeypatch):
    """TTIOM_CHECKPOINT_DIR set to tools_checkpoint for one test."""
    monkeypatch.setenv("TTIOM_CHECKPOINT_DIR", str(tools_checkpoint))
    return tools_checkpoint


class CachedSource:
    """A WeightSource that reads each tensor of `source` once and keeps it, so tests can build many Models fast."""

    def __init__(self, source):
        self.source, self._tensors, self._experts = source, {}, {}

    def config(self):
        return self.source.config()

    def tensor(self, name):
        if name not in self._tensors:
            self._tensors[name] = self.source.tensor(name)
        return self._tensors[name]

    def expert(self, layer, e):
        if (layer, e) not in self._experts:
            self._experts[layer, e] = self.source.expert(layer, e)
        return self._experts[layer, e]

    def engram_rows(self, layer, rows):
        return self.source.engram_rows(layer, rows)


def _with_engram(args: ModelArgs) -> ModelArgs:
    """args with acceptance.md's Engram fields; each layer's table holds its primes' rows, from REF's copy of
    EngramLayout so that collection imports no checkpoint code."""
    args = dataclasses.replace(
        args,
        engram_layer_ids=(1, 3),
        engram_max_ngram_size=4,
        engram_n_heads=8,
        engram_head_dim=64,
        engram_vocab_size=1000,
        engram_compressed_vocab_size=99092,
        engram_pad_id=2,
    )
    primes = EngramLayout.from_args(args).primes
    return dataclasses.replace(args, engram_num_embeddings=tuple(sum(map(sum, layer)) for layer in primes))


# The Engram config: CONFIG with Engram before blocks 1 and 3.
ENGRAM_CONFIG = _with_engram(CONFIG)


@pytest.fixture(scope="session")
def engram_checkpoint(tmp_path_factory):
    """The Engram config's checkpoint from write_checkpoint(seed=0), written once per session."""
    return write_checkpoint(tmp_path_factory.mktemp("engram"), ENGRAM_CONFIG, seed=0)


def scratch_checkpoint(tmp_path, monkeypatch, changed: str, old: bytes, new: bytes):
    """A checkpoint dir whose entries link to the real checkpoint's, except `changed`: a copy with `old` → `new`."""
    real = paths.checkpoint_dir()
    for entry in ("inference", "encoding", "tokenizer.json", "model.safetensors.index.json"):
        if entry == changed.split("/")[0]:
            continue
        (tmp_path / entry).symlink_to(real / entry)
    target = tmp_path / changed
    target.parent.mkdir(parents=True, exist_ok=True)
    data = (real / changed).read_bytes()
    assert len(old) == len(new) and old in data
    target.write_bytes(data.replace(old, new, 1))
    if "/" in changed:  # the changed file's siblings
        for sibling in (real / changed).parent.iterdir():
            if sibling.name != target.name:
                (target.parent / sibling.name).symlink_to(sibling)
    monkeypatch.setenv("TTIOM_CHECKPOINT_DIR", str(tmp_path))
    return real / changed, target
