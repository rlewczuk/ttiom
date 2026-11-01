# SPDX-License-Identifier: Apache-2.0
"""The checkpoint's tokenizer through HF `tokenizers`, with the parts of transformers' PreTrainedTokenizerFast that
engram.py and TOOLS use."""

from pathlib import Path

import tokenizers

from ttiom import paths


class Tokenizer:
    def __init__(self, backend: tokenizers.Tokenizer, path: Path | None = None):
        self.backend_tokenizer, self.path = backend, path

    def __len__(self) -> int:
        """PreTrainedTokenizerFast.__len__: the vocab with the added tokens, 129,280 for the checkpoint (its ids 0-2
        are both BPE and added tokens)."""
        return self.backend_tokenizer.get_vocab_size(with_added_tokens=True)

    def encode(self, text: str) -> list[int]:
        return self.backend_tokenizer.encode(text, add_special_tokens=False).ids

    def decode(self, ids: list[int]) -> str:
        return self.backend_tokenizer.decode(ids, skip_special_tokens=False)


def load(path: Path | str | None = None) -> Tokenizer:
    """The tokenizer of `path` (default: $TTIOM_CHECKPOINT_DIR/tokenizer.json)."""
    path = Path(path) if path is not None else paths.checkpoint_dir() / "tokenizer.json"
    return Tokenizer(tokenizers.Tokenizer.from_file(str(path)), path)
