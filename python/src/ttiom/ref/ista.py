# SPDX-License-Identifier: Apache-2.0
# NAME_MAP follows llama.cpp conversion/deepseek.py _map_dsv4_tensor_name (L806-866), and quantize_q8_k ports
#   ggml/src/ggml-quants.c quantize_row_q8_K_ref (L2769-2806) with nearest_int (L621-626), at llama.cpp commit
#   8642541b, MIT. See THIRD_PARTY_NOTICES.md.
"""REF's weights from ISTA's GSQ-RCO GGUF (IstaSource), and the Q8_K rounding ggml applies to activations.

Each file's tensor index is parsed once with gguf-py's GGUFReader, and the reader is dropped. Every tensor, Routed
Expert or Engram row is then read with os.pread at its byte offset and dequantized with gguf.quants.dequantize, so no
file stays mapped.
"""

import dataclasses
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from gguf import GGMLQuantizationType, GGUFReader, quants
from gguf.constants import GGML_QUANT_SIZES

from ttiom import paths
from ttiom.ref import weights
from ttiom.ref.weights import ModelArgs

Q = GGMLQuantizationType

ENGRAM_FILE = "DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf"
N_SHARDS = 4


def shard_files(build: str) -> list[str]:
    return [f"DeepSeek-V4.1-Flash-1017-GSQ-RCO-{build}-{i:05d}-of-{N_SHARDS:05d}.gguf" for i in range(1, N_SHARDS + 1)]


# GGUF name -> REF (checkpoint) name; `L` is the layer, `E` a Routed Expert of the stacked *_exps tensor.
NAME_MAP: dict[str, str] = {
    "token_embd.weight": "embed.weight",
    "output.weight": "head.weight",
    "output_norm.weight": "norm.weight",
    "blk.L.attn_norm.weight": "layers.L.attn_norm.weight",
    "blk.L.ffn_norm.weight": "layers.L.ffn_norm.weight",
    **{f"blk.L.hc_{p}_{t}.weight": f"layers.L.hc_{p}_{t}" for p in ("attn", "ffn") for t in ("fn", "base", "scale")},
    "blk.L.attn_sinks.weight": "layers.L.attn.attn_sink",
    "blk.L.attn_q_a.weight": "layers.L.attn.wq_a.weight",
    "blk.L.attn_q_b.weight": "layers.L.attn.wq_b.weight",
    "blk.L.attn_q_a_norm.weight": "layers.L.attn.q_norm.weight",
    "blk.L.attn_kv.weight": "layers.L.attn.wkv.weight",
    "blk.L.attn_kv_a_norm.weight": "layers.L.attn.kv_norm.weight",
    "blk.L.attn_output_a.weight": "layers.L.attn.wo_a.weight",
    "blk.L.attn_output_b.weight": "layers.L.attn.wo_b.weight",
    "blk.L.attn_compressor_kv.weight": "layers.L.attn.compressor.wkv.weight",
    "blk.L.attn_compressor_gate.weight": "layers.L.attn.compressor.wgate.weight",
    "blk.L.attn_compressor_norm.weight": "layers.L.attn.compressor.norm.weight",
    "blk.L.indexer.attn_q_b.weight": "layers.L.attn.indexer.wq_b.weight",
    "blk.L.indexer.proj.weight": "layers.L.attn.indexer.weights_proj.weight",
    "blk.L.indexer.attn_k.weight": "layers.L.attn.indexer.wk.weight",
    "blk.L.indexer.k_norm.weight": "layers.L.attn.indexer.k_norm.weight",
    "blk.L.ffn_gate_inp.weight": "layers.L.ffn.gate.weight",
    "blk.L.exp_probs_b.bias": "layers.L.ffn.gate.bias",
    "blk.L.ffn_gate_shexp.weight": "layers.L.ffn.shared_experts.w1.weight",
    "blk.L.ffn_down_shexp.weight": "layers.L.ffn.shared_experts.w2.weight",
    "blk.L.ffn_up_shexp.weight": "layers.L.ffn.shared_experts.w3.weight",
    "blk.L.ffn_gate_exps.weight": "layers.L.ffn.experts.E.w1.weight",
    "blk.L.ffn_down_exps.weight": "layers.L.ffn.experts.E.w2.weight",
    "blk.L.ffn_up_exps.weight": "layers.L.ffn.experts.E.w3.weight",
    "blk.L.engram_wkv.weight": "layers.L.engram.wkv.weight",
    "blk.L.engram_q.weight": "layers.L.engram.q_weight",
    "blk.L.engram_k.weight": "layers.L.engram.k_weight",
    "blk.L.engram_embd.weight": "layers.L.engram.embed.weight",
}

# The Engram hash tables: REF builds its own (engram.py); these are only compared against them.
IGNORED = ("engram_token_map.weight", "engram_primes.weight", "engram_offsets.weight", "engram_multipliers.weight")

_INVERSE = {ref: gguf for gguf, ref in NAME_MAP.items()}
# GGUF stores wo_a as [o_groups, o_lora_rank, in] (outer first); model.py's weight is [o_groups * o_lora_rank, in]
_FLATTEN_GROUPS = "layers.L.attn.wo_a.weight"
_CHUNK_BYTES = 64 << 20  # raw bytes dequantized at once, which bounds gguf-py's temporaries
_POOL = ThreadPoolExecutor(3, thread_name_prefix="ista-expert")


def gguf_name(name: str) -> tuple[str, int | None]:
    """The GGUF tensor holding REF tensor `name`, and the Routed Expert index within it (None if not stacked).
    KeyError for a name outside the map."""
    m = re.match(r"layers\.(\d+)\.(.+)$", name)
    layer, rest = (m.group(1), m.group(2)) if m else (None, name)
    expert = None
    if rest is not None and (e := re.match(r"ffn\.experts\.(\d+)\.(.+)$", rest)):
        expert, rest = int(e.group(1)), f"ffn.experts.E.{e.group(2)}"
    pattern = name if layer is None else f"layers.L.{rest}"
    if pattern not in _INVERSE:
        raise KeyError(f"{name} has no tensor in the ISTA GGUF")
    out = _INVERSE[pattern]
    return (out if layer is None else out.replace("blk.L.", f"blk.{layer}.")), expert


def _pattern(ref_name: str) -> str:
    return re.sub(r"\.experts\.\d+\.", ".experts.E.", re.sub(r"^layers\.\d+\.", "layers.L.", ref_name))


@dataclasses.dataclass(frozen=True)
class GgufTensor:
    file: Path
    offset: int  # absolute, in bytes
    nbytes: int
    type: GGMLQuantizationType
    shape: tuple[int, ...]  # GGUF order: ne0 (innermost) first

    @property
    def row_bytes(self) -> int:
        block, size = GGML_QUANT_SIZES[self.type]
        return self.shape[0] // block * size

    @property
    def n_rows(self) -> int:
        return int(np.prod(self.shape[1:], dtype=np.int64))


def data_offset(path: Path) -> int:
    """Where a GGUF file's tensor data starts: everything before it is the header."""
    return int(GGUFReader(path).data_offset)


def _metadata(reader: GGUFReader) -> dict:
    """Scalar and short array fields; the tokenizer's long lists are left out."""
    out = {}
    for key, field in reader.fields.items():
        if len(field.data) > 4096:
            continue
        try:
            out[key] = field.contents()
        except Exception:  # a field type gguf-py cannot decode is not needed here
            continue
    return out


def _pread(path: Path, offset: int, n: int) -> np.ndarray:
    buf = np.empty(n, np.uint8)
    view, got = memoryview(buf), 0
    fd = os.open(path, os.O_RDONLY)
    try:
        while got < n:
            k = os.preadv(fd, [view[got:]], offset + got)
            if k == 0:
                raise EOFError(f"{path}: {n - got} bytes missing at {offset + got}")
            got += k
    finally:
        os.close(fd)
    return buf


def decode(raw: np.ndarray, qtype: GGMLQuantizationType, row_values: int) -> torch.Tensor:
    """Raw bytes of whole rows -> [rows, row_values]: BF16 as bf16, F32 and every quantized type as fp32, I32 and I64
    as integers."""
    if qtype == Q.BF16:
        return torch.from_numpy(raw.view(np.int16).copy()).view(torch.bfloat16).reshape(-1, row_values)
    if qtype in (Q.F32, Q.I32, Q.I64):
        dtype = {Q.F32: np.float32, Q.I32: np.int32, Q.I64: np.int64}[qtype]
        return torch.from_numpy(raw.view(dtype).copy()).reshape(-1, row_values)
    block, size = GGML_QUANT_SIZES[qtype]
    row_bytes = row_values // block * size
    rows = raw.reshape(-1, row_bytes)
    out = np.empty((rows.shape[0], row_values), np.float32)
    step = max(1, _CHUNK_BYTES // row_bytes)
    for i in range(0, rows.shape[0], step):
        out[i : i + step] = quants.dequantize(rows[i : i + step], qtype)
    return torch.from_numpy(out)


class IstaSource:
    """A WeightSource over ISTA's GGUF of one build: the 4 shards and the Engram IQ4_NL file in `dir` (default
    $TTIOM_ISTA_DIR). The config is the original checkpoint's (default $TTIOM_CHECKPOINT_DIR), since the GGUF has no
    config.json. tensor() returns BF16-stored tensors as bf16 and every other as fp32; Model._read casts them."""

    def __init__(self, dir: Path | str | None = None, build: str = "IQ2_XS", checkpoint_dir: Path | str | None = None):
        self.dir = Path(dir) if dir is not None else paths.ista_dir()
        self.build = build
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir is not None else paths.checkpoint_dir()
        self.files = [self.dir / f for f in (*shard_files(build), ENGRAM_FILE)]
        missing = [f.name for f in self.files if not f.is_file()]
        if missing:
            raise FileNotFoundError(f"{self.dir}: missing {', '.join(missing)}")
        self.index: dict[str, GgufTensor] = {}
        self.metadata: dict = {}
        for path in self.files:
            reader = GGUFReader(path)
            if path == self.files[0]:
                self.metadata = _metadata(reader)
            for t in reader.tensors:
                if t.name in self.index:
                    raise ValueError(f"{t.name} is in both {self.index[t.name].file.name} and {path.name}")
                shape = tuple(int(d) for d in t.shape)
                self.index[t.name] = GgufTensor(path, int(t.data_offset), int(t.n_bytes), t.tensor_type, shape)
            del reader  # drops its memmap
        self._config: ModelArgs | None = None

    def config(self) -> ModelArgs:
        if self._config is None:
            self._config = weights.config(self.checkpoint_dir)
        return self._config

    def _entry(self, name: str) -> tuple[str, GgufTensor, int | None]:
        gname, expert = gguf_name(name)
        if gname not in self.index:
            raise KeyError(f"{name}: {gname} is not in the ISTA GGUF")
        return gname, self.index[gname], expert

    def logical_shape(self, name: str) -> tuple[int, ...]:
        """model.py's shape of REF tensor `name`, from the GGUF shape (no data is read)."""
        _, t, expert = self._entry(name)
        shape = tuple(reversed(t.shape))
        if expert is not None:
            shape = shape[1:]
        if _pattern(name) == _FLATTEN_GROUPS:
            shape = (shape[0] * shape[1], *shape[2:])
        return shape

    def rows(self, gname: str, first: int, n: int) -> torch.Tensor:
        """Rows first … first + n - 1 of GGUF tensor `gname` over its flattened outer dimensions, decoded."""
        t = self.index[gname]
        if first < 0 or n < 0 or first + n > t.n_rows:
            raise IndexError(f"{gname}: rows {first}..{first + n} outside {t.n_rows}")
        raw = _pread(t.file, t.offset + first * t.row_bytes, n * t.row_bytes)
        return decode(raw, t.type, t.shape[0])

    def tensor(self, name: str) -> torch.Tensor:
        if name.endswith("engram.embed.weight"):
            raise KeyError(f"{name}: read Engram rows with engram_rows()")
        gname, _, expert = self._entry(name)
        shape = self.logical_shape(name)
        per = int(np.prod(shape[:-1], dtype=np.int64)) if len(shape) > 1 else 1
        first = 0 if expert is None else expert * per
        return self.rows(gname, first, per).reshape(shape)

    def expert(self, layer: int, e: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Only expert e's blocks are read: the stacked tensor is expert-outermost. The three matrices are dequantized
        in parallel threads (numpy releases the GIL), 2.4x faster than one after the other."""
        names = [f"layers.{layer}.ffn.experts.{e}.{w}.weight" for w in ("w1", "w2", "w3")]
        w1, w2, w3 = _POOL.map(self.tensor, names)
        return w1, w2, w3

    def engram_rows(self, layer: int, rows: torch.Tensor) -> torch.Tensor:
        gname = f"blk.{layer}.engram_embd.weight"
        if gname not in self.index:
            raise KeyError(f"layer {layer} has no Engram table")
        t = self.index[gname]
        flat = rows.reshape(-1).numpy()
        if flat.size and (flat.min() < 0 or flat.max() >= t.n_rows):
            raise IndexError(f"Engram rows of layer {layer} must be in [0, {t.n_rows})")
        unique, inverse = np.unique(flat, return_inverse=True)  # ascending: the reads walk the file forwards
        raw = np.empty((unique.size, t.row_bytes), np.uint8)
        fd = os.open(t.file, os.O_RDONLY)
        try:
            for i, r in enumerate(unique.tolist()):
                got = os.preadv(fd, [memoryview(raw[i])], t.offset + r * t.row_bytes)
                if got != t.row_bytes:
                    raise EOFError(f"{t.file}: Engram row {r} is short")
        finally:
            os.close(fd)
        values = decode(raw.reshape(-1), t.type, t.shape[0]).bfloat16()
        return values[torch.from_numpy(inverse)].reshape(*rows.shape, t.shape[0])

    def array(self, gname: str) -> np.ndarray:
        """A whole unquantized GGUF tensor (e.g. the Engram hash tables) as numpy, in model order (outer first)."""
        t = self.index[gname]
        values = decode(_pread(t.file, t.offset, t.nbytes), t.type, t.shape[0])
        return values.reshape(tuple(reversed(t.shape))).numpy()


# Q8_K


QK_K = 256


def quantize_q8_k(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """ggml's quantize_row_q8_K_ref over the blocks of 256 values of x's last dim, in row-major order, in float32:
    (qs int8 [n, 256], d f32 [n]). max is the first value of largest magnitude, iscale = -127 / max,
    q = min(127, round half to even of iscale * x), d = 1 / iscale; an all-zero block gives d = 0 and zero codes."""
    if x.shape[-1] % QK_K:
        raise ValueError(f"the last dim {x.shape[-1]} is not a multiple of {QK_K}")
    blocks = x.float().reshape(-1, QK_K)
    first = blocks.abs().argmax(-1, keepdim=True)  # torch returns the first maximum, as ggml's strict >
    peak = blocks.gather(-1, first)
    zero = peak == 0
    iscale = torch.where(zero, 0.0, torch.tensor(-127.0) / torch.where(zero, 1.0, peak))
    # torch.round is half to even, as nearest_int's 1.5 * 2^23 add
    qs = torch.round(iscale * blocks).clamp(max=127).to(torch.int8)
    d = torch.where(zero, 0.0, torch.tensor(1.0) / torch.where(zero, 1.0, iscale)).squeeze(-1)
    return qs, d


def dequantize_q8_k(qs: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """fp32 d * q per block, as dequantize_row_q8_K: [n, 256]."""
    return qs.float() * d.unsqueeze(-1)


def q8_k(x: torch.Tensor) -> torch.Tensor:
    """x rounded through Q8_K and back, in x's shape, fp32."""
    return dequantize_q8_k(*quantize_q8_k(x)).reshape(x.shape)
