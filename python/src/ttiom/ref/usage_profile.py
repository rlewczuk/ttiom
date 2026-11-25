# SPDX-License-Identifier: Apache-2.0
"""Read and write the Usage Profile of docs/formats.md § Usage Profile.

Imports numpy and the standard library only: tools/golden and CONVERT use it without the rest of ttiom.
"""

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MAGIC = b"TTIOM-UP"
VERSION_MAJOR, VERSION_MINOR = 1, 0
HEADER_BYTES = 128
COUNT_TYPE_U64 = 1
# magic, major, minor, header_bytes, layers, experts, count type, k, tokens, source, model
_HEADER = struct.Struct("<8sHHIIIIIQ56s32s")
assert _HEADER.size == HEADER_BYTES


@dataclass(eq=False)
class UsageProfile:
    """Picks per (layer, expert) over `tokens` tokens, k picks per token per layer."""

    counts: np.ndarray  # u64 [layers, experts], C-contiguous
    k: int
    tokens: int
    source: str
    model: str

    def __post_init__(self):
        self.counts = np.ascontiguousarray(self.counts, np.uint64)
        self.k, self.tokens = int(self.k), int(self.tokens)


def _encode(text: str, width: int, name: str) -> bytes:
    data = text.encode("utf-8")
    if len(data) > width:
        raise ValueError(f"{name} {text!r} is {len(data)} bytes in UTF-8, over its {width}-byte field")
    return data


def _check_sums(profile: UsageProfile, layers: int) -> None:
    """Layer 0 sums to k * tokens, every later layer to a multiple of k of at most that: prefill.layer_skip's
    skipped rows count no picks past the skip source (docs/formats.md § Usage Profile)."""
    want = profile.k * profile.tokens
    sums = profile.counts[:layers].sum(axis=1, dtype=np.uint64)
    if layers > 0 and int(sums[0]) != want:
        raise ValueError(f"layer 0 sums to {int(sums[0])}, not k * tokens = {want}")
    for layer in range(1, layers):
        got = int(sums[layer])
        if got > want or got % max(profile.k, 1) != 0:
            raise ValueError(f"layer {layer} sums to {got}, not a multiple of k = {profile.k} of at most {want}")


def write(path, profile: UsageProfile) -> None:
    """Write `profile` to `path` as v1.0 (header_bytes 128, u64 counts). A refusal leaves no file."""
    if profile.counts.ndim != 2:
        raise ValueError(f"counts must be 2-D [layers, experts], not of shape {profile.counts.shape}")
    _check_sums(profile, len(profile.counts))
    layers, experts = profile.counts.shape
    header = _HEADER.pack(
        MAGIC,
        VERSION_MAJOR,
        VERSION_MINOR,
        HEADER_BYTES,
        layers,
        experts,
        COUNT_TYPE_U64,
        profile.k,
        profile.tokens,
        _encode(profile.source, 56, "source"),
        _encode(profile.model, 32, "model"),
    )
    Path(path).write_bytes(header + profile.counts.astype("<u8", copy=False).tobytes())


def read(path) -> UsageProfile:
    """The profile in `path`, for any layer and expert count. It does not check the sums."""
    data = Path(path).read_bytes()
    if len(data) < 16 or data[:8] != MAGIC:
        raise ValueError(f"{path}: not a Usage Profile (bad magic)")
    major, _minor, header_bytes = struct.unpack_from("<HHI", data, 8)
    if major != VERSION_MAJOR:
        raise ValueError(f"{path}: unknown major version {major}")
    if header_bytes < HEADER_BYTES:
        raise ValueError(f"{path}: header_bytes {header_bytes} is below {HEADER_BYTES}")
    if len(data) < HEADER_BYTES:
        raise ValueError(f"{path}: {len(data)} bytes, shorter than the header")
    _, _, _, _, layers, experts, count_type, k, tokens, source, model = _HEADER.unpack_from(data)
    if count_type != COUNT_TYPE_U64:
        raise ValueError(f"{path}: unknown count type {count_type}")
    if len(data) != header_bytes + 8 * layers * experts:
        raise ValueError(
            f"{path}: {len(data)} bytes, not header_bytes + 8 * {layers} layers * {experts} experts"
            f" = {header_bytes + 8 * layers * experts}"
        )
    counts = np.frombuffer(data, "<u8", layers * experts, header_bytes).reshape(layers, experts)
    return UsageProfile(
        counts.astype(np.uint64),  # a writable copy
        k,
        tokens,
        source.rstrip(b"\0").decode("utf-8"),
        model.rstrip(b"\0").decode("utf-8"),
    )


def check(path, layers: int = 40, experts: int = 384) -> UsageProfile:
    """`read`, plus this model's check: at least `layers` rows of `experts` experts, row 0 summing to k * tokens
    and rows 1..layers-1 to multiples of k of at most that. Extra rows (the Drafter's) pass and are returned."""
    profile = read(path)
    got_layers, got_experts = profile.counts.shape
    if got_layers < layers:
        raise ValueError(f"{path}: {got_layers} layers, fewer than {layers}")
    if got_experts != experts:
        raise ValueError(f"{path}: {got_experts} experts per layer, not {experts}")
    _check_sums(profile, layers)
    return profile
