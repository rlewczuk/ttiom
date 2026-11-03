# SPDX-License-Identifier: Apache-2.0
"""DeepSeek's model.py, run two ways (Epic § Golden data): `Whole`, its Transformer as generate.py builds it (the
small configs), and `Streamed`, the same loop one Block at a time on the real checkpoint, with each layer's weights
loaded before it runs and freed after (the adaptations that change no value).

Both take the model.py module as an argument: `model_py()` imports it with kernel.py, or with REF's CPU shim for
the GPU-free tests (testing._model_py).
"""

import contextlib
import dataclasses
import functools
import json
import math
import mmap
import re
import struct
import types
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from torch import nn
from torch.overrides import TorchFunctionMode
from ttiom.ref.engram import EngramLayout as _RefEngramLayout
from ttiom.ref.weights import ModelArgs as RefArgs


def _with_engram(args: RefArgs) -> RefArgs:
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
    primes = _RefEngramLayout.from_args(args).primes
    return dataclasses.replace(args, engram_num_embeddings=tuple(sum(map(sum, layer)) for layer in primes))


# python/tests/ref/conftest.py's CONFIG (MODEL's acceptance config) and ENGRAM_CONFIG, copied: REF's tests are not
# importable from here.
_CONFIG = RefArgs(
    index_source_layers=(1, 3, 4),
    candidate_source_layer=3,
    candidate_topk_blocks=16,
    candidate_block_size=8,
    original_seq_len=256,
    route_scale=1.5,
    swiglu_limit=10.0,
)
SMALL: dict[str, RefArgs] = {"noengram": _CONFIG, "engram": _with_engram(_CONFIG)}


def model_py(*, shim: bool = False):
    """inference/model.py: with kernel.py after the pins check, or with REF's kernel shim (CPU tests only)."""
    if shim:
        from ttiom.ref import testing

        return testing._model_py()
    from ttiom_golden import upstream

    return upstream.load(["model"])["model"]


def model_args(mp, fields: dict | RefArgs, *, max_seq_len: int | None = None):
    """model.py's ModelArgs from config.json's fields (generate.py L127) or a REF config, with temperature 0 (greedy;
    sample() then draws no random numbers) and max_seq_len raised when given (Decision 9: only cache sizes change)."""
    if isinstance(fields, RefArgs):
        fields = dataclasses.asdict(fields)
    fields = dict(fields) | {"temperature": 0}
    if max_seq_len is not None:
        fields["max_seq_len"] = max(fields.get("max_seq_len", 4096), max_seq_len)
    return mp.ModelArgs(**fields)


def max_seq_len(n_tokens: int, n_decode: int) -> int:
    """max(4,096, T + n_decode rounded up to 1,024)."""
    return max(4096, math.ceil((n_tokens + n_decode) / 1024) * 1024)


@contextlib.contextmanager
def runtime(device: torch.device):
    """generate.py L118-123 and L131: bf16 default dtype and `device` as the default device."""
    before = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device(device):
            yield
    finally:
        torch.set_default_dtype(before)


def _check_mp1_names(names, mapping: dict):
    """convert.py L104-120 with MP = 1 renames nothing in this checkpoint: its names are model.py's already."""
    for name in names:
        new = name.removeprefix("model.").replace("self_attn", "attn")
        if not new.startswith("vision."):
            new = new.replace("mlp", "ffn")
        new = new.replace("weight_scale_inv", "scale").replace("e_score_correction_bias", "bias")
        no_weight = any(x in new for x in ["hc", "attn_sink", "tie2eid", "tid2eid", "ape", "image_"])
        key = new.split(".")[-1] if no_weight else new.split(".")[-2]
        new = new.replace(key, mapping.get(key, (key, None))[0])
        if new != name:
            raise ValueError(f"convert.py maps {name} to {new}; the streamed loader assumes MP = 1 renames nothing")


class Checkpoint:
    """A checkpoint directory's tensors under model.py's state-dict names, converted as convert.py does for MP = 1 and
    expert_dtype fp4: `wo_a` dequantized to bf16, Routed Expert I8 viewed as float4_e2m1fn_x2. Host tensors; the
    dequantized `wo_a` of each layer is kept (8192 x 4096 bf16) since decode reloads it every step."""

    def __init__(self, dir: Path | str):
        from ttiom_golden import upstream

        self.dir = Path(dir)
        self.weight_map: dict[str, str] = json.loads((self.dir / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        convert = upstream.load(["convert"])["convert"]
        _check_mp1_names([n for n in self.weight_map if not n.startswith(("vision.", "aligner."))], convert.mapping)
        self._files: dict[str, object] = {}
        self._wo_a: dict[str, torch.Tensor] = {}

    def _stored(self, name: str) -> torch.Tensor:
        """At most two shards stay open (their maps would keep the pages a layer touched resident)."""
        shard = self.weight_map[name]
        if shard in self._files:
            self._files[shard] = self._files.pop(shard)
        else:
            if len(self._files) == 2:
                del self._files[next(iter(self._files))]
            self._files[shard] = safe_open(self.dir / shard, "pt")
        return self._files[shard].get_tensor(name)

    def tensor(self, name: str) -> torch.Tensor:
        if name.endswith("wo_a.weight"):
            if name not in self._wo_a:
                self._wo_a[name] = _dequant_wo_a(self._stored(name), self._stored(name.replace("weight", "scale")))
            return self._wo_a[name]
        t = self._stored(name)
        if "experts" in name and t.dtype == torch.int8:  # convert.py L181
            t = t.view(torch.float4_e2m1fn_x2)
        return t


def _dequant_wo_a(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    # convert.py L160-173, MIT, sha256 0350283404...614d76 (THIRD_PARTY_NOTICES.md); inline in its main()
    assert weight.size(0) % scale.size(0) == 0
    assert weight.size(1) % scale.size(1) == 0
    out_block_size = weight.size(0) // scale.size(0)
    in_block_size = weight.size(1) // scale.size(1)
    assert (out_block_size, in_block_size) in ((32, 32), (128, 128)), (weight.shape, scale.shape)
    weight = (
        weight.unflatten(0, (-1, out_block_size)).unflatten(-1, (-1, in_block_size)).float()
        * scale[:, None, :, None].float()
    )
    return weight.flatten(2, 3).flatten(0, 1).bfloat16()


def full_logits(head, chunk: int | None = None):
    """testing.DeepSeekReference's patch: the head returns every position's logits, not the last one's. With chunk,
    it runs on chunks of that many rows aligned to the end (the first one shorter) and concatenates them: cuBLAS
    picks its kernel by M, so a chunk's rows equal a head call on just those rows."""
    forward = functools.partial(type(head).forward, head, full_logits=True)
    if chunk is None:
        head.forward = forward
        return

    def chunked(x):
        t = x.size(1)
        bounds = [0, *range(t % chunk or chunk, t + 1, chunk)] if t > chunk else [0, t]
        return torch.cat([forward(x[:, a:b]) for a, b in zip(bounds, bounds[1:], strict=False)], dim=1)

    head.forward = chunked


class Whole:
    """model.py's Transformer on `device`, built as generate.py builds it (bf16 default dtype, under the device) and
    loaded from a checkpoint through `Checkpoint` with load_state_dict's copy (strict). The head gives full logits."""

    def __init__(self, mp, checkpoint_dir: Path | str, args, tokenizer=None, device: str | torch.device = "cpu"):
        self.mp, self.device = mp, torch.device(device)
        with runtime(self.device):
            self.model = mp.Transformer(args, tokenizer)
        ckpt = Checkpoint(checkpoint_dir)
        self.model.load_state_dict({n: ckpt.tensor(n) for n in self.model.state_dict()}, strict=True)
        full_logits(self.model.head)

    def __call__(self, ids: torch.Tensor, start_pos: int = 0, logits_rows: int | None = None) -> torch.Tensor:
        """fp32 logits [B, T, V] of one call; every position (logits_rows must be None)."""
        if logits_rows is not None:
            raise ValueError("Whole gives the logits of every position")
        with runtime(self.device):
            _, logits, _ = self.model(ids.to(self.device), start_pos)
        return logits


def whole_driver(mp, checkpoint_dir: Path | str, config, tokenizer=None, device: str | torch.device = "cuda"):
    """sets.capture_into's driver for a small config: Whole with model_args(config)."""

    def build(n_tokens: int, plan):
        args = model_args(mp, config)
        whole = Whole(mp, checkpoint_dir, args, tokenizer, device)
        return whole.model, whole, args

    return build


def streamed_driver(mp, checkpoint_dir: Path | str, config: dict, tokenizer=None, device: str | torch.device = "cuda"):
    """sets.capture_into's driver for the real checkpoint: Streamed with max_seq_len covering the prompt."""

    def build(n_tokens: int, plan):
        args = model_args(mp, config, max_seq_len=max_seq_len(n_tokens, plan.n_decode))
        model = Streamed(mp, checkpoint_dir, args, tokenizer, device, head_rows=plan.head_rows)
        return model, model, args

    return build


class EngramRows:
    """Rows of the checkpoint's Engram tables by byte range, never the whole table (101.5 GB per layer):
    ttiom.ref.weights.CheckpointSource._engram_table's method, copied since it is private."""

    def __init__(self, checkpoint: Checkpoint):
        self.checkpoint = checkpoint
        self._tables: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def table(self, layer: int) -> tuple[np.ndarray, np.ndarray]:
        """u8 views of the layer's table and scales over a read-only map of their shard, opened on first use.
        MADV_RANDOM: each lookup faults in only the pages of its rows."""
        if layer not in self._tables:
            stem = f"layers.{layer}.engram.embed"
            path = self.checkpoint.dir / self.checkpoint.weight_map[f"{stem}.weight"]
            with open(path, "rb") as f:
                (length,) = struct.unpack("<Q", f.read(8))
                header = json.loads(f.read(length))
                mapped = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            mapped.madvise(mmap.MADV_RANDOM)

            def view(name):
                begin, end = header[name]["data_offsets"]
                return np.frombuffer(mapped, np.uint8, end - begin, 8 + length + begin).reshape(header[name]["shape"])

            self._tables[layer] = view(f"{stem}.weight"), view(f"{stem}.scale")
        return self._tables[layer]


class GatheredEngramEmbedding(nn.Module):
    """ParallelEngramEmbedding (model.py L296-325) over only the rows a call looks up: they are gathered on the host,
    then ParallelEngramEmbedding.forward itself dequantizes them, on a table of just those rows with the indices
    renumbered. The gather and the per-element formula are exact, so the values equal the full table's."""

    def __init__(self, mp, rows: EngramRows, layer: int, num_embeddings: int):
        super().__init__()
        self.mp, self.rows, self.layer, self.num_embeddings = mp, rows, layer, num_embeddings

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        unique, inverse = torch.unique(indices, return_inverse=True)  # ascending: the reads walk the file forwards
        u = unique.cpu().numpy()
        if u.size and (u[0] < 0 or u[-1] >= self.num_embeddings):
            raise IndexError(f"Engram rows of layer {self.layer} must be in [0, {self.num_embeddings})")
        weight, scale = self.rows.table(self.layer)
        table = types.SimpleNamespace(
            vocab_start_idx=0,
            vocab_end_idx=u.size,
            block_size=self.mp.fp8_block_size,
            weight=torch.from_numpy(weight[u]).view(torch.float8_e4m3fn).to(indices.device),
            scale=torch.from_numpy(scale[u]).view(torch.float8_e8m0fnu).to(indices.device),
        )
        return self.mp.ParallelEngramEmbedding.forward(table, inverse)


class _Placeholders(TorchFunctionMode):
    """torch.empty gives a one-element tensor expanded to the requested shape. model.py allocates every Parameter
    with torch.empty except RMSNorm's and Engram's q/k weights (torch.ones), and no buffer of a Block, so Blocks are
    built without their weights (one layer is 7.4 GB, an Engram table 101.5 GB); the loader replaces `.data`."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.empty:
            meta = func(*args, **{**kwargs, "device": "meta"})
            return torch.empty(1, dtype=meta.dtype, device=kwargs.get("device")).expand(meta.shape)
        return func(*args, **kwargs)


_ROUTED = re.compile(r"(^|\.)experts\.\d+\.")


class Streamed(nn.Module):
    """model.py's Transformer.forward loop (L1240-1272) over Blocks that hold weights only while they run.

    Every Block, with its caches, lives on `device` from the start; a call loads each layer's weights from the
    checkpoint just before the layer runs (Routed Experts in a Gate hook, the picked ones only: MoE.forward skips
    the rest, L898) and frees them after it. Parameters keep their objects (only `.data` changes), so
    `Linear.weight.scale` keeps aliasing `Linear.scale` and hooks keyed by id see checkpoint names. The Engram tables
    are gathered (GatheredEngramEmbedding). Not built: vision, DSpark/MTP. Call it as model(ids, start_pos); the
    head gives the logits of the last `logits_rows` positions (all when None), in chunks of `head_rows` when given."""

    def __init__(
        self,
        mp,
        checkpoint_dir: Path | str,
        args,
        tokenizer=None,
        device: str | torch.device = "cpu",
        *,
        head_rows: int | None = None,
    ):
        super().__init__()
        self.mp, self.args, self.device = mp, args, torch.device(device)
        self.checkpoint = Checkpoint(checkpoint_dir)
        # the module globals Transformer.__init__ sets (L1197-1201)
        mp.world_size, mp.rank = 1, 0
        mp.default_dtype = torch.float8_e4m3fn if args.dtype == "fp8" else torch.bfloat16
        self.hc_mult = args.hc_mult
        with runtime(self.device):
            layout = mp.EngramLayout.from_args(args)
            self.engram_hash = mp.NgramHashState(args, layout, tokenizer) if layout is not None else None
            with _Placeholders():
                self.embed = mp.ParallelEmbedding(args.vocab_size, args.dim)
                self.layers = nn.ModuleList(mp.Block(i, args, layout) for i in range(args.n_layers))
                self.norm = mp.RMSNorm(args.dim, args.norm_eps)
                self.head = mp.ParallelHead(args.vocab_size, args.dim, args.norm_eps, args.hc_eps)
        rows = EngramRows(self.checkpoint)
        for block in self.layers:
            if block.engram is not None:
                n = block.engram.embed.num_embeddings
                block.engram.embed = GatheredEngramEmbedding(mp, rows, block.layer_id, n)
            block.ffn.gate.register_forward_hook(lambda m, a, out, block=block: self._load_experts(block, out[1]))
        full_logits(self.head, head_rows)
        self._routed: dict[int, set[int]] = {}  # layer id -> the Routed Experts loaded since the layer was
        self._free(self)

    def checkpoint_names(self) -> set[str]:
        """Every checkpoint tensor a call can load: the parameters, and the Engram tables the gather reads."""
        names = {name for name, _ in self.named_parameters()}
        for block in self.layers:
            if block.engram is not None:
                names |= {f"layers.{block.layer_id}.engram.embed.{t}" for t in ("weight", "scale")}
        return names

    def _load(self, module: nn.Module, prefix: str, *, routed: bool = False):
        for name, p in module.named_parameters():
            if not routed and _ROUTED.search(name):
                continue
            t = self.checkpoint.tensor(prefix + name)
            if t.shape != p.shape:
                raise ValueError(f"{prefix + name}: checkpoint shape {tuple(t.shape)}, model.py {tuple(p.shape)}")
            # load_state_dict's copy into a fresh allocation: the head and the ratio-2 compressor are fp32 in
            # model.py, bf16 stored (exact), and a CPU gemv's bits depend on the weight's alignment, which a tensor
            # read from a shard does not share with a fresh one
            p.data = torch.empty(p.shape, dtype=p.dtype, device=self.device).copy_(t)

    def _free(self, module: nn.Module):
        for p in module.parameters():
            p.data = torch.empty(1, dtype=p.dtype, device=self.device).expand(p.shape)

    def _load_experts(self, block, indices: torch.Tensor):
        """The picked experts not loaded since the layer was (the same bytes in a fresh allocation, so a reload
        changes no value): a trace batch reads each (layer, expert) once for all its documents."""
        loaded = self._routed.setdefault(block.layer_id, set())
        for e in torch.unique(indices).tolist():
            if e not in loaded:
                self._load(block.ffn.experts[e], f"layers.{block.layer_id}.ffn.experts.{e}.", routed=True)
                loaded.add(e)

    @contextlib.contextmanager
    def _loaded(self, module: nn.Module, prefix: str):
        self._load(module, prefix)
        try:
            yield
        finally:
            self._free(module)
            if isinstance(module, self.mp.Block):
                self._routed.pop(module.layer_id, None)

    @torch.inference_mode()
    def forward(self, input_ids: torch.Tensor, start_pos: int = 0, logits_rows: int | None = None) -> torch.Tensor:
        """fp32 logits [B, logits_rows or T, V] of one call; model.py's L1240-1272 without vision and DSpark."""
        with runtime(self.device):
            ids = input_ids.to(self.device)
            hashes = self.engram_hash(ids, start_pos, None) if self.engram_hash is not None else None
            with self._loaded(self.embed, "embed."):
                h = self.embed(ids)
            h = h.unsqueeze(2).repeat(1, 1, self.hc_mult, 1)
            pre_mix = self.mp.make_identity_pre_mix(h, self.hc_mult)
            for i, layer in enumerate(self.layers):
                with self._loaded(layer, f"layers.{i}."):
                    if layer.engram is not None:
                        h = layer.engram(h, hashes[:, :, layer.engram.layer_hash_index, :], None)
                    h, pre_mix = layer(h, start_pos, pre_mix, None)
            h = layer.hc_pre(h, pre_mix)
            with self._loaded(self.norm, "norm."), self._loaded(self.head, "head."):
                x = self.norm(h)
                return self.head(x if logits_rows is None else x[:, -logits_rows:])
