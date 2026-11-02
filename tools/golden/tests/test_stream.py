# SPDX-License-Identifier: Apache-2.0
"""The head's row chunks (stream.full_logits): GOLDEN-EXTRA's l1-inject runs its 1,024-row head in 64-row chunks."""

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from ttiom_golden import stream


class _Head(nn.Module):
    """ParallelHead's forward (model.py L1010-1015, world size 1), recording each call's rows."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(50, 16, generator=torch.Generator().manual_seed(0)))
        self.rows: list[int] = []

    def forward(self, x, full_logits=False):
        if not full_logits:
            x = x[:, -1]
        self.rows.append(x.size(1))
        return F.linear(x.float(), self.weight)


@pytest.mark.parametrize(("t", "rows"), [(200, [8, 64, 64, 64]), (1024, [64] * 16), (64, [64]), (5, [5]), (1, [1])])
def test_the_chunked_head_runs_end_aligned_chunks_and_concatenates_one_output(t, rows):
    head = _Head()
    stream.full_logits(head, 64)
    x = torch.randn(1, t, 16, generator=torch.Generator().manual_seed(1)).bfloat16()
    outputs = []
    head.register_forward_hook(lambda m, a, out: outputs.append(out))

    logits = head(x)

    assert head.rows == rows and len(outputs) == 1  # one module call: the capture's head hook fires once
    assert logits.shape == (1, t, 50)
    assert torch.equal(logits[:, -min(t, 64) :], F.linear(x[:, -64:].float(), head.weight))  # l1's last-64 call
    ends = torch.tensor(rows).cumsum(0).tolist()
    for a, b in zip([0, *ends], ends, strict=False):
        assert torch.equal(logits[:, a:b], F.linear(x[:, a:b].float(), head.weight))


def test_without_chunks_the_head_is_one_full_logits_call():
    head = _Head()
    stream.full_logits(head)
    x = torch.randn(1, 200, 16).bfloat16()

    assert torch.equal(head(x), F.linear(x.float(), head.weight)) and head.rows == [200]
