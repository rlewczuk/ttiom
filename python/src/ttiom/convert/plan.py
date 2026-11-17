# SPDX-License-Identifier: Apache-2.0
"""The converter's plan, from the sources' headers alone: every Device Pack and Engram File tensor (name, format,
orientation, shapes, sources, offset, size), both files' keys, the copies, the free-space check, the plan hash and
the converter string. docs/formats.md § Device Pack and § Engram File define what is planned; this module restates
none of it beyond one rule row per row of § Mapping from the checkpoint."""

import dataclasses
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
from enum import Enum, IntEnum
from pathlib import Path

from gguf import GGMLQuantizationType, GGUFValueType

from ttiom.convert import gguf as ttgguf
from ttiom.convert.sources import Checkpoint, Ista, TensorInfo
from ttiom.ref.weights import checkpoint_dtype

PACK_FILE = "device-pack.gguf"
ENGRAM_FILE = "engram.gguf"
PROFILE_FILE = "usage-profile.shipped"

TILE = (32, 32, 16, 16)
ROW_MAJOR = (0, 0, 0, 0)
ALIGNMENT = ttgguf.ALIGNMENT
PACK_ARCH = "ttiom-pack"
PACK_D = 16 << 20
ENGRAM_ARCH = "ttiom-engram"
ENGRAM_D = 64 << 10
MODEL_NAME = "DeepSeek-V4.1-Flash-1017"


class PlanError(ValueError):
    """The sources cannot be planned: names the tensor, key or file and the found and expected values."""


class Format(IntEnum):
    """ttiom-pack.tensor.format; .name is BFP's fmt string."""

    bf16 = 0
    fp32 = 1
    bfp8_b = 2
    bfp4_b = 3


class Orientation(IntEnum):
    nk = 0
    kn = 1


@dataclasses.dataclass(frozen=True)
class Entry:
    index: int  # tensor-info index in its file
    name: str
    ggml_type: GGMLQuantizationType
    ne: tuple[int, ...]  # GGUF order
    bytes: int  # the payload, exactly the GGUF size of ne
    offset: int  # absolute, in the file
    sources: tuple[str, ...]  # weight then scale, or the ISTA tensor
    source_file: int  # index into the file's source.files
    format: Format | None = None  # Pack only
    orientation: Orientation | None = None
    tile: tuple[int, int, int, int] | None = None
    shape: tuple[int, int, int] | None = None  # B, R, C
    padded_shape: tuple[int, int, int] | None = None
    rows: int | None = None  # Engram row tables only


@dataclasses.dataclass(frozen=True)
class Copy:
    name: str  # in the Model Directory
    path: Path  # the source
    size: int


@dataclasses.dataclass(frozen=True)
class Plan:
    pack: tuple[Entry, ...]
    engram: tuple[Entry, ...]
    pack_kvs: list[tuple]
    engram_kvs: list[tuple]
    copies: tuple[Copy, ...]
    converter: str
    shape: dict
    pack_bytes: int
    engram_bytes: int
    total_bytes: int
    pack_header: int
    engram_header: int
    excluded: tuple[str, ...]


def converter() -> str:
    """`ttiom-convert <version>+g<commit>` of this checkout."""
    try:
        version = importlib.metadata.version("ttiom")
    except importlib.metadata.PackageNotFoundError as e:
        raise PlanError(f"converter: the ttiom package is not installed: {e}") from e
    here = Path(__file__).resolve().parent
    try:
        git = subprocess.run(["git", "-C", str(here), "rev-parse", "--short=7", "HEAD"], capture_output=True, text=True)
    except FileNotFoundError as e:
        raise PlanError(f"converter: no git to name the commit of {here}: {e}") from e
    commit = git.stdout.strip()
    if git.returncode or not commit:
        raise PlanError(f"converter: git finds no commit for {here}: {git.stderr.strip()}")
    return f"ttiom-convert {version}+g{commit}"


Q = GGMLQuantizationType
NK, KN = Orientation.nk, Orientation.kn

# docs/formats.md § Mapping from the checkpoint, first table: pattern -> (orientation, row-major), one per row.
_RULES: dict[str, tuple[Orientation, bool]] = {
    **{f"layers.L.ffn.experts.E.{w}.weight": (NK, False) for w in ("w1", "w3", "w2")},
    "layers.L.attn.attn_sink": (NK, False),
    "layers.L.attn.kv_norm.weight": (NK, False),
    "layers.L.attn.q_norm.weight": (NK, False),
    **{f"layers.L.attn.{w}.weight": (KN, False) for w in ("wkv", "wo_a", "wo_b", "wq_a", "wq_b")},
    "layers.L.attn_norm.weight": (NK, False),
    "layers.L.ffn.gate.bias": (NK, False),
    "layers.L.ffn.gate.weight": (KN, False),
    **{f"layers.L.ffn.shared_experts.{w}.weight": (KN, False) for w in ("w1", "w2", "w3")},
    "layers.L.ffn_norm.weight": (NK, False),
    **{f"layers.L.hc_{part}_base": (NK, False) for part in ("attn", "ffn")},
    **{f"layers.L.hc_{part}_fn": (KN, False) for part in ("attn", "ffn")},
    **{f"layers.L.hc_{part}_scale": (NK, False) for part in ("attn", "ffn")},
    "layers.L.attn.compressor.norm.weight": (NK, False),
    "layers.L.attn.compressor.wgate.weight": (KN, False),
    "layers.L.attn.compressor.wkv.weight": (KN, False),
    "layers.L.attn.indexer.k_norm.weight": (NK, False),
    "layers.L.attn.indexer.weights_proj.weight": (KN, False),
    "layers.L.attn.indexer.wk.weight": (KN, False),
    "layers.L.attn.indexer.wq_b.weight": (KN, False),
    "layers.L.engram.wkv.weight": (KN, False),
    "layers.L.engram.q_weight": (NK, False),
    "layers.L.engram.k_weight": (NK, False),
    "head.weight": (KN, False),
    "norm.weight": (NK, False),
    "embed.weight": (NK, True),
}
_TAIL = ("head.weight", "norm.weight", "embed.weight")  # § Tensor order and names, after the layers
# § Mapping, second table
_EXCLUDED_PREFIXES = ("mtp.", "vision.", "aligner.")
_EXCLUDED_NAMES = frozenset({"image_start", "image_end", "image_newline"})
_EXCLUDED_PATTERNS = frozenset({"layers.L.ffn.gate.bias_vl"})
_ENGRAM_ROWS = ("layers.L.engram.embed.weight", "layers.L.engram.embed.scale")

_W_ORDER = {"w1": 0, "w3": 1, "w2": 2}  # gate, up, down
_W_MATRIX = {"w1": "gate", "w3": "up", "w2": "down"}  # ISTA's blk.L.ffn_<matrix>_exps.weight
# The Device Variant rule (docs/adr/002-engine.md "IQ2_XXS Device Variants stay bfp4_b")
_VARIANT = {Q.IQ2_XXS: Format.bfp4_b, Q.IQ2_XS: Format.bfp8_b, Q.IQ2_S: Format.bfp8_b, Q.IQ3_XXS: Format.bfp8_b}
_DTYPE_FORMAT = {"F8_E4M3": Format.bf16, "BF16": Format.bf16, "F32": Format.fp32}
_SCALED = ("F8_E4M3", "I8")
_TILE_BYTES = {Format.bf16: 2048, Format.fp32: 4096, Format.bfp8_b: 1088, Format.bfp4_b: 576}  # § Tile byte layout
_ELEMENT_BYTES = {Format.bf16: 2, Format.fp32: 4}

_LAYER = re.compile(r"layers\.(\d+)\.(.*)")
_EXPERT = re.compile(r"ffn\.experts\.(\d+)\.(w[123])\.(weight|scale)")


def _pad(n: int) -> int:
    return -(-n // ALIGNMENT) * ALIGNMENT


def _blocks32(n: int) -> int:
    return -(-n // 32)


def _split(name: str) -> tuple[str, int | None, int | None, str | None]:
    """(pattern with L and E, layer, expert, w) of a checkpoint name."""
    m = _LAYER.fullmatch(name)
    if not m:
        return name, None, None, None
    layer, rest = int(m.group(1)), m.group(2)
    e = _EXPERT.fullmatch(rest)
    if e:
        return f"layers.L.ffn.experts.E.{e.group(2)}.{e.group(3)}", layer, int(e.group(1)), e.group(2)
    return f"layers.L.{rest}", layer, None, None


def _shape(info: TensorInfo) -> list[int]:
    return list(info.shape)


@dataclasses.dataclass
class _Classes:
    weights: dict[str, tuple[str, int | None, int | None, str | None]]  # Pack tensor -> _split
    excluded: list[str]


def _classify(checkpoint: Checkpoint) -> _Classes:
    """Every checkpoint name in exactly one class (spec § Tensor set); anything else raises."""
    args = checkpoint.args
    weights, scales, excluded = {}, [], []
    for name in checkpoint.tensors:
        if name.startswith(_EXCLUDED_PREFIXES) or name in _EXCLUDED_NAMES:
            excluded.append(name)
            continue
        split = pattern, layer, expert, _ = _split(name)
        if layer is not None and layer >= args.n_layers:
            raise PlanError(f"{name}: layer {layer}, but the config has n_layers {args.n_layers}")
        if expert is not None and expert >= args.n_routed_experts:
            raise PlanError(f"{name}: expert {expert}, but the config has n_routed_experts {args.n_routed_experts}")
        if pattern in _EXCLUDED_PATTERNS:
            excluded.append(name)
        elif pattern in _ENGRAM_ROWS:
            if layer not in args.engram_layer_ids:
                raise PlanError(f"{name}: an Engram row source of layer {layer}, not in {list(args.engram_layer_ids)}")
        elif pattern.endswith(".scale"):
            scales.append(name)
        elif pattern in _RULES:
            weights[name] = split
        else:
            raise PlanError(f"{name}: no Device Pack class, Engram row source or exclusion of docs/formats.md")
    for name in scales:
        weight = name.removesuffix(".scale") + ".weight"
        if weight not in weights:
            raise PlanError(f"{name}: a scale without its Pack weight {weight}")
    return _Classes(weights, sorted(excluded))


def _check_dtype(checkpoint: Checkpoint, name: str) -> str:
    dtype, want = checkpoint.tensors[name].dtype, checkpoint_dtype(name)
    if dtype != want:
        raise PlanError(f"{name}: stored as {dtype}, expected {want}")
    return dtype


def _check_scale(checkpoint: Checkpoint, name: str, dtype: str, shape: list[int]) -> str | None:
    """The scale folded into `name`, checked against the weight's dtype, logical shape [R, C] and shard."""
    scale = name.removesuffix(".weight") + ".scale"
    has = scale in checkpoint.tensors
    if (dtype in _SCALED) != has:
        what = "has no scale" if not has else "has a scale"
        raise PlanError(f"{name}: {dtype} {what} {scale}; scales go with {' and '.join(_SCALED)} only")
    if not has:
        return None
    _check_dtype(checkpoint, scale)
    w, s = checkpoint.tensors[name], checkpoint.tensors[scale]
    if len(shape) != 2:
        raise PlanError(f"{name}: {dtype} {shape} with a scale is not 2-D")
    r, c = shape
    if dtype == "I8":
        if c % 32:
            raise PlanError(f"{name}: FP4 K = {c} is not a multiple of 32")
        want = [r, c // 32]
    else:
        want = [_blocks32(r), _blocks32(c)]
    if _shape(s) != want:
        raise PlanError(f"{scale}: shape {_shape(s)}, expected {want} for {dtype} {name} {shape}")
    if s.file != w.file:
        raise PlanError(f"{scale}: in {s.file}, but its weight {name} is in {w.file}")
    return scale


def _stored(name: str, shape: list[int], orientation: Orientation, groups: int) -> tuple[int, int, int]:
    """The stored shape B, R, C (docs/formats.md § Layout, § Small and odd tensors)."""
    if len(shape) == 1:
        if orientation != NK:
            raise PlanError(f"{name}: a 1-D tensor {shape} cannot be stored {orientation.name}")
        return 1, 1, shape[0]
    if len(shape) != 2:
        raise PlanError(f"{name}: shape {shape} is neither 1-D nor 2-D")
    n, k = shape
    if n % groups:
        raise PlanError(f"{name}: o_groups {groups} does not divide its {n} rows")
    n //= groups
    return (groups, n, k) if orientation == NK else (groups, k, n)


def _expert_format(ista: Ista, layer: int, w: str, n: int, k: int, experts: int) -> Format:
    """The Device Variant rule for matrix w of `layer`, whose checkpoint matrix is [n, k]."""
    tensor = f"blk.{layer}.ffn_{_W_MATRIX[w]}_exps.weight"
    info = ista.tensors.get(tensor)
    if info is None:
        raise PlanError(f"{tensor}: missing in ISTA")
    if info.type not in _VARIANT:
        allowed = ", ".join(t.name for t in _VARIANT)
        raise PlanError(f"{tensor}: type {info.type.name}, expected one of {allowed}")
    if list(info.ne) != [k, n, experts]:
        raise PlanError(f"{tensor}: ne {list(info.ne)}, expected {[k, n, experts]} of the checkpoint matrix")
    return _VARIANT[info.type]


def _pack_specs(checkpoint: Checkpoint, ista: Ista, classes: _Classes) -> list[dict]:
    """The Pack entries' fields but index and offset, in file order (§ Tensor order and names)."""
    args = checkpoint.args
    file_index = {f: i for i, f in enumerate(checkpoint.files)}
    experts, dense, tail = [], [], {}
    for name, (pattern, layer, expert, w) in classes.weights.items():
        dtype = _check_dtype(checkpoint, name)
        info = checkpoint.tensors[name]
        shape = _shape(info)
        if dtype == "I8":
            shape[-1] *= 2  # two FP4 values per byte
        scale = _check_scale(checkpoint, name, dtype, shape)
        orientation, row_major = _RULES[pattern]
        if dtype == "I8":
            fmt = _expert_format(ista, layer, w, *shape, args.n_routed_experts)
        else:
            fmt = _DTYPE_FORMAT[dtype]
        groups = args.o_groups if pattern == "layers.L.attn.wo_a.weight" else 1
        b, r, c = _stored(name, shape, orientation, groups)
        if row_major:
            if b != 1:
                raise PlanError(f"{name}: a row-major tensor of {b} matrices")
            eb = _ELEMENT_BYTES[fmt]
            tile, padded, size, ne = ROW_MAJOR, (b, r, c), r * c * eb, (c * eb, r)
        else:
            tiles, tb = b * _blocks32(r) * _blocks32(c), _TILE_BYTES[fmt]
            tile, padded, size, ne = TILE, (b, _blocks32(r) * 32, _blocks32(c) * 32), tiles * tb, (tb, tiles)
        spec = {
            "name": name,
            "ggml_type": Q.I8,
            "ne": ne,
            "bytes": size,
            "sources": (name, scale) if scale else (name,),
            "source_file": file_index[info.file],
            "format": fmt,
            "orientation": orientation,
            "tile": tile,
            "shape": (b, r, c),
            "padded_shape": padded,
        }
        if expert is not None:
            experts.append(((layer, expert, _W_ORDER[w]), spec))
        elif layer is not None:
            dense.append(((layer, name.encode()), spec))
        else:
            tail[name] = spec
    want = {(layer, e, w) for layer in range(args.n_layers) for e in range(args.n_routed_experts) for w in range(3)}
    missing = sorted(want - {key for key, _ in experts})
    if missing:
        layer, e, w = missing[0]
        name = f"layers.{layer}.ffn.experts.{e}.{list(_W_ORDER)[w]}.weight"
        raise PlanError(f"{name}: missing, with {len(missing)} expert matrices in all")
    absent = [name for name in _TAIL if name not in tail]
    if absent:
        raise PlanError(f"{absent[0]}: missing in the checkpoint")
    return (
        [s for _, s in sorted(experts, key=lambda x: x[0])]
        + [s for _, s in sorted(dense, key=lambda x: x[0])]
        + [tail[name] for name in _TAIL]
    )


def _entries(specs: list[dict], d: int) -> tuple[tuple[Entry, ...], int]:
    """Entries at offsets D + Σ pad4096(bytes) (§ Byte order and GGUF rules), and the file size."""
    out, offset = [], d
    for index, spec in enumerate(specs):
        out.append(Entry(index=index, offset=offset, **spec))
        offset += _pad(spec["bytes"])
    return tuple(out), offset


V = GGUFValueType

# docs/formats.md § Engram File § Keys: (ttiom-engram key, ISTA key, ModelArgs field)
_ENGRAM_MODEL_KEYS = (
    ("layer_ids", "deepseek41.engram.layer_ids", "engram_layer_ids"),
    ("num_embeddings", "deepseek41.engram.num_embeddings", "engram_num_embeddings"),
    ("n_heads", "deepseek41.engram_n_heads", "engram_n_heads"),
    ("head_dim", "deepseek41.engram_head_dim", "engram_head_dim"),
    ("max_ngram_size", "deepseek41.engram_max_ngram_size", "engram_max_ngram_size"),
    ("vocab_size", "deepseek41.engram_vocab_size", "engram_vocab_size"),
    ("compressed_vocab_size", "deepseek41.engram_compressed_vocab_size", "engram_compressed_vocab_size"),
    ("pad_token_id", "deepseek41.engram_pad_token_id", "engram_pad_id"),
)
# § Engram File § Tensors, after the row tables
_HASH_TABLES = ("engram_token_map.weight", "engram_primes.weight", "engram_offsets.weight", "engram_multipliers.weight")
# § Rows and blocks: a row is 256 FP8 bytes and 8 E8M0 scales, 15 rows per 4 KiB block
_ROW_VALUES, _ROW_SCALES, ROW_BYTES, ROWS_PER_BLOCK, BLOCK_BYTES = 256, 8, 264, 15, 4096


def _engram_specs(checkpoint: Checkpoint, ista: Ista) -> tuple[list[dict], list[str]]:
    """The Engram File entries' fields but index and offset, in file order, and its source.files."""
    args = checkpoint.args
    rows, files = [], []
    for layer, n in zip(args.engram_layer_ids, args.engram_num_embeddings, strict=True):
        stem = f"layers.{layer}.engram.embed"
        weight, scale = f"{stem}.weight", f"{stem}.scale"
        for name, width in ((weight, _ROW_VALUES), (scale, _ROW_SCALES)):
            if name not in checkpoint.tensors:
                raise PlanError(f"{name}: missing, but layer {layer} is in engram_layer_ids")
            _check_dtype(checkpoint, name)
            if _shape(checkpoint.tensors[name]) != [n, width]:
                raise PlanError(f"{name}: shape {_shape(checkpoint.tensors[name])}, expected {[n, width]}")
        w_file, s_file = checkpoint.tensors[weight].file, checkpoint.tensors[scale].file
        if w_file != s_file:
            raise PlanError(f"{scale}: in {s_file}, but its weight {weight} is in {w_file}")
        if w_file not in files:
            files.append(w_file)
        blocks = -(-n // ROWS_PER_BLOCK)
        rows.append(
            {
                "name": f"layers.{layer}.engram.rows",
                "ggml_type": Q.I8,
                "ne": (BLOCK_BYTES, blocks),
                "bytes": BLOCK_BYTES * blocks,
                "sources": (weight, scale),
                "source_file": files.index(w_file),
                "rows": n,
            }
        )
    ista_file = len(files)
    files.append(ista.files[0])
    tables = []
    for name in _HASH_TABLES:
        info = ista.tensors.get(name)
        if info is None or info.shard != 0:
            where = "missing" if info is None else f"in {ista.files[info.shard]}"
            raise PlanError(f"{name}: {where}, expected in {ista.files[0]}")
        tables.append(
            {
                "name": name,
                "ggml_type": info.type,
                "ne": tuple(info.ne),
                "bytes": info.nbytes,
                "sources": (name,),
                "source_file": ista_file,
            }
        )
    return rows + tables, files


def _engram_model_kvs(checkpoint: Checkpoint, ista: Ista) -> list[tuple]:
    """The 8 model keys with ISTA's types and values, each compared with the checkpoint's config."""
    out = []
    for key, ista_key, field in _ENGRAM_MODEL_KEYS:
        kv = ista.engram_keys.get(ista_key)
        if kv is None:
            raise PlanError(f"{ista_key}: missing in {ista.files[0]}")
        want = getattr(checkpoint.args, field)
        array = kv.type == V.ARRAY
        value = list(kv.value) if array else kv.value
        if value != (list(want) if array else want):
            raise PlanError(f"{ista_key}: {value} in {ista.files[0]}, but the config's {field} is {want}")
        out.append(
            (f"{ENGRAM_ARCH}.{key}", kv.type, value, kv.sub_type) if array else (f"{ENGRAM_ARCH}.{key}", kv.type, value)
        )
    return out


def _engram_kvs(model: list[tuple], files: list[str], engram: tuple[Entry, ...], conv: str) -> list[tuple]:
    """§ Engram File § Keys without general.architecture, general.alignment and the filler."""
    a = ENGRAM_ARCH
    return [
        ("general.name", V.STRING, MODEL_NAME),
        (f"{a}.version_major", V.UINT32, 1),
        (f"{a}.version_minor", V.UINT32, 0),
        (f"{a}.converter", V.STRING, conv),
        *model,
        (f"{a}.row_bytes", V.UINT32, ROW_BYTES),
        (f"{a}.rows_per_block", V.UINT32, ROWS_PER_BLOCK),
        (f"{a}.block_bytes", V.UINT32, BLOCK_BYTES),
        (f"{a}.source.files", V.ARRAY, list(files), V.STRING),
        (f"{a}.tensor.source", V.ARRAY, [",".join(e.sources) for e in engram], V.STRING),
        (f"{a}.tensor.source_file", V.ARRAY, [e.source_file for e in engram], V.UINT16),
        (f"{a}.tensor.checksum", V.ARRAY, [0] * (2 * len(engram)), V.UINT64),
    ]


def _pack_kvs(checkpoint: Checkpoint, pack: tuple[Entry, ...], conv: str) -> list[tuple]:
    """§ Device Pack § Keys without general.architecture, general.alignment and the filler."""
    a, args = PACK_ARCH, checkpoint.args
    return [
        ("general.name", V.STRING, MODEL_NAME),
        (f"{a}.version_major", V.UINT32, 1),
        (f"{a}.version_minor", V.UINT32, 0),
        (f"{a}.converter", V.STRING, conv),
        (f"{a}.config.hf", V.STRING, checkpoint.config_hf),
        (f"{a}.config.inference", V.STRING, checkpoint.config_inference),
        (f"{a}.expert.layers", V.UINT32, args.n_layers),
        (f"{a}.expert.count", V.UINT32, args.n_routed_experts),
        (f"{a}.source.files", V.ARRAY, list(checkpoint.files), V.STRING),
        (f"{a}.tensor.format", V.ARRAY, [int(e.format) for e in pack], V.UINT8),
        (f"{a}.tensor.orientation", V.ARRAY, [int(e.orientation) for e in pack], V.UINT8),
        (f"{a}.tensor.tile", V.ARRAY, [v for e in pack for v in e.tile], V.UINT8),
        (f"{a}.tensor.shape", V.ARRAY, [v for e in pack for v in e.shape], V.UINT32),
        (f"{a}.tensor.padded_shape", V.ARRAY, [v for e in pack for v in e.padded_shape], V.UINT32),
        (f"{a}.tensor.source", V.ARRAY, [",".join(e.sources) for e in pack], V.STRING),
        (f"{a}.tensor.source_file", V.ARRAY, [e.source_file for e in pack], V.UINT16),
        (f"{a}.tensor.checksum", V.ARRAY, [0] * (2 * len(pack)), V.UINT64),
    ]


def _header(arch: str, d: int, kvs: list[tuple], entries: tuple[Entry, ...]) -> int:
    """The header's bytes without the filler key, as GGUF's write_header measures it; it must fit D with the
    filler record (key, type, empty string)."""
    try:
        size = ttgguf.header_size(arch, kvs, [(e.name, e.ggml_type, e.ne, e.bytes) for e in entries])
    except ValueError as e:
        raise PlanError(f"{arch}: {e}") from e
    need = size + 8 + len(f"{arch}.header_pad".encode()) + 4 + 8
    if need > d:
        raise PlanError(f"{arch}: the header needs {need} bytes with its filler, more than D = {d}")
    return size


def _default_profile() -> Path:
    import ttiom

    return Path(ttiom.__file__).resolve().parents[3] / "data" / "usage-profile" / PROFILE_FILE


def _copies(ista: Ista, profile: Path | str | None) -> tuple[Copy, ...]:
    """The 4 ISTA shards, then the Usage Profile."""
    path = Path(profile) if profile is not None else _default_profile()
    if not path.is_file():
        raise PlanError(f"{path}: no Usage Profile file to copy as {PROFILE_FILE}")
    shards = [Copy(name, ista.dir / name, size) for name, size, _ in ista.stat()]
    return (*shards, Copy(PROFILE_FILE, path, path.stat().st_size))


def make_plan(checkpoint: Checkpoint, ista: Ista, profile: Path | str | None = None) -> Plan:
    """The plan of the Model Directory from `checkpoint` and `ista`; `profile` is the Usage Profile to copy (None:
    the committed data/usage-profile/usage-profile.shipped)."""
    classes = _classify(checkpoint)
    pack, pack_bytes = _entries(_pack_specs(checkpoint, ista, classes), PACK_D)
    engram_specs, engram_files = _engram_specs(checkpoint, ista)
    engram, engram_bytes = _entries(engram_specs, ENGRAM_D)
    conv = converter()
    engram_kvs = _engram_kvs(_engram_model_kvs(checkpoint, ista), engram_files, engram, conv)
    pack_kvs = _pack_kvs(checkpoint, pack, conv)
    copies = _copies(ista, profile)
    args = checkpoint.args
    return Plan(
        pack=pack,
        engram=engram,
        pack_kvs=pack_kvs,
        engram_kvs=engram_kvs,
        copies=copies,
        converter=conv,
        shape={
            "layers": args.n_layers,
            "experts": args.n_routed_experts,
            "hidden": args.dim,
            "intermediate": args.moe_inter_dim,
            "ista_tensors": ista.tensor_count,
        },
        pack_bytes=pack_bytes,
        engram_bytes=engram_bytes,
        total_bytes=pack_bytes + engram_bytes + sum(c.size for c in copies),
        pack_header=_header(PACK_ARCH, PACK_D, pack_kvs, pack),
        engram_header=_header(ENGRAM_ARCH, ENGRAM_D, engram_kvs, engram),
        excluded=tuple(classes.excluded),
    )


_RESERVE = 1 << 20  # the manifest and the journal


def check_free_space(plan: Plan, model_dir: Path | str) -> None:
    """Raises PlanError unless the filesystem of `model_dir` (or of its nearest existing ancestor) has room for the
    planned outputs not yet in it. Creates nothing."""
    planned = {PACK_FILE: plan.pack_bytes, ENGRAM_FILE: plan.engram_bytes, **{c.name: c.size for c in plan.copies}}
    check_room(planned, model_dir)


def check_room(planned: dict[str, int], model_dir: Path | str) -> None:
    """check_free_space for the outputs `planned` (name -> bytes) and the reserve for the manifest and journal."""
    model_dir = Path(model_dir).absolute()
    present = 0
    for name, size in planned.items():
        path = model_dir / name
        if path.is_file():
            present += min(path.stat().st_blocks * 512, size)
    needed = sum(planned.values()) + _RESERVE - present
    where = next(p for p in (model_dir, *model_dir.parents) if p.exists())
    free = shutil.disk_usage(where).free
    if needed > free:
        raise PlanError(
            f"{model_dir}: needs {needed} B ({needed / 1e9:.2f} GB), "
            f"but {where} has {free} B ({free / 1e9:.2f} GB) free"
        )


def _jsonable(x):
    """x with enums by name (IntEnums too, which json.dumps would write as ints), dataclasses as dicts, tuples
    as lists."""
    if isinstance(x, Enum):
        return x.name
    if dataclasses.is_dataclass(x):
        return {f.name: _jsonable(getattr(x, f.name)) for f in dataclasses.fields(x)}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    return x


def plan_hash(plan: Plan, checkpoint: Checkpoint, ista: Ista) -> str:
    """The cs_hex over the plan, the converter, the sources' names, sizes and mtimes and ISTA's headers: what a
    resumed build must find unchanged."""
    profile = next(Path(c.path) for c in plan.copies if c.name == PROFILE_FILE)
    st = os.stat(profile)
    doc = {
        "converter": plan.converter,
        "pack": plan.pack,
        "engram": plan.engram,
        "pack_kvs": plan.pack_kvs,
        "engram_kvs": plan.engram_kvs,
        "copies": [(c.name, c.size) for c in plan.copies],
        "sources": {
            "checkpoint": checkpoint.stat(),
            "ista": ista.stat(),
            "profile": (profile.name, st.st_size, st.st_mtime_ns),
        },
        "ista_headers": [ttgguf.cs_hex(ista.header_bytes(i)) for i in range(len(ista.files))],
    }
    text = json.dumps(_jsonable(doc), sort_keys=True, separators=(",", ":"))
    return ttgguf.cs_hex(text.encode("utf-8"))
