# SPDX-License-Identifier: Apache-2.0
"""The committed sample that test/test_ref_dump.cpp reads: one small tensor per dtype of the dump files, plus an empty
one, with values from index formulas that the C++ test recomputes (i is the flat index).

Regenerate: uv run --project python python python/tests/ref/ref_dump_sample.py test/data/ref_dump_sample.safetensors
"""

import sys

import torch

from ttiom.ref.dump import write


def _index(*shape: int) -> torch.Tensor:
    n = 1
    for d in shape:
        n *= d
    return torch.arange(n, dtype=torch.int64).reshape(shape)


def _tensors() -> dict[str, torch.Tensor]:
    i = _index(2, 3, 4)
    bf16 = ((i - 12).double() / 8).to(torch.bfloat16)  # -1.5 .. 1.375 in steps of 1/8
    i = _index(3, 5)
    f32 = ((i * 7 - 50).double() / 64).float()  # -50/64 .. 48/64
    i = _index(2, 3)
    i64 = (i - 3) * (1 << 33) + i  # beyond +-2^31
    i = _index(4, 3)
    i32 = torch.where(i % 4 == 3, -1, i * 1000 - 5000).to(torch.int32)  # -1 slots, as in attn.topk
    i = _index(2, 5)
    u8 = ((i * 37) % 256).to(torch.uint8)
    i = _index(3, 4)
    bool_ = i % 3 == 0
    empty = torch.zeros(0, 8, dtype=torch.bfloat16)
    return {"bf16": bf16, "f32": f32, "i64": i64, "i32": i32, "u8": u8, "bool": bool_, "empty": empty}


TENSORS = _tensors()
METADATA = {
    "fixture": "sample",
    "prompt": "p0",
    "phase": "decode",
    "step": "1",
    "start_pos": "17",
    "first_pos": "17",
    "layer": "3",
    "rounding": "linear+indexer",
    "commit": "0123456789abcdef0123456789abcdef01234567-dirty",
}


def main(path) -> None:
    write(path, TENSORS, METADATA)


if __name__ == "__main__":
    main(sys.argv[1])
