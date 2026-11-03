# SPDX-License-Identifier: Apache-2.0
"""The refdata layout: write-once sets, SHA256SUMS, provenance (docs/REFDATA.md).

A set is a directory with manifest.json and safetensors files, nested or not. It is written as <dir>.tmp/, renamed,
and made read-only (files 0444, directories 0555). SHA256SUMS lists every file under refdata/ except itself,
sorted, in sha256sum's format, so `sha256sum -c SHA256SUMS` also checks it.
"""

import datetime
import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file
from ttiom import paths

from ttiom_golden import REPO

SUMS = "SHA256SUMS"
README = "README.md"
MANIFEST = "manifest.json"
# Stored as raw U8 bytes with the metadata key dtype.<name> (ttiom.ref.golden.read restores them).
RAW_DTYPES = (torch.float8_e4m3fn, torch.float8_e8m0fnu, torch.float4_e2m1fn_x2)
SM120 = (12, 0)


class IntegrityError(RuntimeError):
    pass


def root_dir() -> Path:
    return paths.data_dir() / "refdata"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_sums(root: Path) -> dict[str, str]:
    sums = root / SUMS
    if not sums.exists():
        return {}
    entries = {}
    for line in sums.read_text().splitlines():
        digest, name = line.split("  ", 1)
        entries[name] = digest
    return entries


def _write_sums(root: Path, entries: dict[str, str]):
    tmp = root / f"{SUMS}.tmp"
    tmp.write_text("".join(f"{entries[name]}  {name}\n" for name in sorted(entries)))
    os.replace(tmp, root / SUMS)


def _walk(path: Path):
    """Every directory and file under path, path included."""
    yield path
    for dirpath, dirnames, filenames in os.walk(path):
        for name in dirnames + filenames:
            yield Path(dirpath) / name


def _make_writable(path: Path):
    for p in _walk(path):
        os.chmod(p, 0o755 if p.is_dir() else 0o644)


def _encode(tensors: dict[str, torch.Tensor], metadata: dict[str, str]):
    out, meta = {}, {**metadata, "source": "golden"}
    for name, t in tensors.items():
        t = t.detach().cpu().contiguous()
        if t.dtype in RAW_DTYPES:
            meta[f"dtype.{name}"] = str(t.dtype).removeprefix("torch.")
            t = t.view(torch.uint8)
        out[name] = t
    return out, meta


class SetWriter:
    """Writes the set rel_dir (e.g. "model/real/s2") file by file into <dir>.tmp/; finish() renames it, makes it
    read-only (files 0444, directories 0555) and lists every file in SHA256SUMS. An existing set raises
    FileExistsError unless force, and is replaced only by finish(). A leftover <dir>.tmp/ is removed."""

    def __init__(self, rel_dir: str, *, force: bool = False, root: Path | None = None):
        self.root = root or root_dir()
        self.rel_dir, self.force = rel_dir, force
        self.final = self.root / rel_dir
        if self.final.exists() and not force:
            raise FileExistsError(f"{self.final} exists; --force replaces it")
        self.dir = self.final.with_name(self.final.name + ".tmp")
        if self.dir.exists():  # left over from a crash
            _make_writable(self.dir)
            shutil.rmtree(self.dir)
        self.dir.mkdir(parents=True)

    def add(self, relpath: str, tensors: dict[str, torch.Tensor], metadata: dict[str, str]):
        """One safetensors file at relpath, with source=golden and raw FP8/FP4/E8M0 bytes (RAW_DTYPES)."""
        path = self.dir / relpath
        path.parent.mkdir(parents=True, exist_ok=True)
        encoded, meta = _encode(tensors, metadata)
        save_file(encoded, path, metadata=meta)

    def add_json(self, relpath: str, obj):
        path = self.dir / relpath
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(obj, indent=2) + "\n")

    def finish(self, manifest: dict):
        self.add_json(MANIFEST, manifest)
        entries = {k: v for k, v in _read_sums(self.root).items() if not k.startswith(f"{self.rel_dir}/")}
        if self.final.exists():
            if not self.force:
                raise FileExistsError(f"{self.final} exists; --force replaces it")
            _write_sums(self.root, entries)
            _make_writable(self.final)
            shutil.rmtree(self.final)
        os.rename(self.dir, self.final)
        for p in sorted(_walk(self.final), reverse=True):  # a directory after its contents
            if p.is_dir():
                os.chmod(p, 0o555)
            else:
                os.chmod(p, 0o444)
                entries[p.relative_to(self.root).as_posix()] = _sha256(p)
        _write_sums(self.root, entries)

    def abort(self):
        """Removes <dir>.tmp/: a failed capture writes nothing."""
        if self.dir.exists():
            _make_writable(self.dir)
            shutil.rmtree(self.dir)


def interrupted_adopt(rel_dir: str, *, root: Path | None = None) -> bool:
    """Whether root/rel_dir is a set whose adopt was interrupted after the rename: its directory is still
    writable and holds its own manifest.json (set == rel_dir), which adopt's src carries. A writable directory
    without it, such as refdata/model/ or refdata/traces/, is not one."""
    final = (root or root_dir()) / rel_dir
    if not (final.is_dir() and final.stat().st_mode & 0o200 and (final / MANIFEST).is_file()):
        return False
    try:
        return json.loads((final / MANIFEST).read_text()).get("set") == rel_dir
    except (ValueError, AttributeError):
        return False


def adopt(src: Path, rel_dir: str, *, root: Path | None = None):
    """Make the finished directory src (on root's filesystem, outside it, with its manifest.json naming
    rel_dir) the set rel_dir: rename it to root/rel_dir, make its files 0444 and subdirectories 0555, list them in
    SHA256SUMS, copy the README, then make the set's own directory 0555. That last chmod marks it complete: a
    rerun with src gone resumes after the rename when interrupted_adopt(rel_dir). FileExistsError for an existing
    set, FileNotFoundError when src is gone and nothing is to resume."""
    root = root or root_dir()
    final = root / rel_dir
    if Path(src).exists():
        if final.exists():
            raise FileExistsError(f"{final} exists")
        final.parent.mkdir(parents=True, exist_ok=True)
        os.rename(src, final)
    elif not interrupted_adopt(rel_dir, root=root):
        raise FileNotFoundError(f"{src} is missing and {final} is not an interrupted adopt")
    entries = {k: v for k, v in _read_sums(root).items() if not k.startswith(f"{rel_dir}/")}
    for p in sorted(_walk(final), reverse=True):  # a directory after its contents
        if p == final:
            continue
        if p.is_dir():
            os.chmod(p, 0o555)
        else:
            os.chmod(p, 0o444)
            entries[p.relative_to(root).as_posix()] = _sha256(p)
    _write_sums(root, entries)
    write_readme((REPO / "docs" / "REFDATA.md").read_text(), root=root)
    os.chmod(final, 0o555)


def write_set(
    rel_dir: str,
    files: dict[str, tuple[dict[str, torch.Tensor], dict[str, str]]],
    manifest: dict,
    *,
    force: bool = False,
    root: Path | None = None,
):
    """Write the set rel_dir (e.g. "kernels/gemm"): files maps a case name to (tensors, metadata), stored as
    <name>.safetensors with source=golden. An existing set raises FileExistsError unless force replaces it."""
    writer = SetWriter(rel_dir, force=force, root=root)
    for name, (tensors, metadata) in files.items():
        writer.add(f"{name}.safetensors", tensors, metadata)
    writer.finish(manifest)


def write_file(rel: str, data: bytes, *, force: bool = False, root: Path | None = None):
    """Write the single file rel (e.g. "model/prompts.json") read-only (0444) and list it in SHA256SUMS. An
    existing file raises FileExistsError unless force replaces it. Its directory stays writable."""
    root = root or root_dir()
    final = root / rel
    if final.exists() and not force:
        raise FileExistsError(f"{rel}: exists; --force replaces it")
    final.parent.mkdir(parents=True, exist_ok=True)
    tmp = final.with_name(final.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, final)
    os.chmod(final, 0o444)
    entries = _read_sums(root)
    entries[rel] = _sha256(final)
    _write_sums(root, entries)


def read_file(rel: str, root: Path | None = None) -> bytes:
    """The bytes of rel, after checking them against its SHA256SUMS line (IntegrityError otherwise)."""
    root = root or root_dir()
    expected = _read_sums(root).get(rel)
    if expected is None:
        raise IntegrityError(f"{rel}: not listed in {root / SUMS}")
    data = (root / rel).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise IntegrityError(f"{rel}: sha256 differs from {root / SUMS}")
    return data


def write_readme(text: str, *, root: Path | None = None):
    """refdata/README.md (docs/REFDATA.md as of the capture), with its SHA256SUMS line replaced."""
    root = root or root_dir()
    root.mkdir(parents=True, exist_ok=True)
    (root / README).write_text(text)
    entries = _read_sums(root)
    entries[README] = _sha256(root / README)
    _write_sums(root, entries)


def verify(root: Path | None = None) -> int:
    """Check SHA256SUMS against the files under root, and that sets are read-only. Raises IntegrityError naming
    every bad path: a hash mismatch, a missing or unlisted file (a leftover *.tmp/ too), or a write bit on a set's
    file or directory. Returns the number of files checked."""
    root = Path(root) if root is not None else root_dir()
    if not (root / SUMS).is_file():
        raise IntegrityError(f"{root / SUMS} is missing")
    entries = _read_sums(root)
    problems = []
    present = set()
    for p in _walk(root):
        rel = p.relative_to(root).as_posix()
        if p.is_dir():
            if p.name.endswith(".tmp"):
                problems.append(f"{rel}/: leftover of an interrupted write")
        elif rel != SUMS:
            present.add(rel)
    for rel in sorted(present - entries.keys()):
        problems.append(f"{rel}: not listed in {SUMS}")
    for rel in sorted(entries):
        if rel not in present:
            problems.append(f"{rel}: missing")
        elif _sha256(root / rel) != entries[rel]:
            problems.append(f"{rel}: sha256 differs from {SUMS}")
    for manifest in sorted(root.rglob(MANIFEST)):
        for p in _walk(manifest.parent):
            if p.stat().st_mode & 0o222:
                problems.append(f"{p.relative_to(root).as_posix()}: writable")
    if problems:
        raise IntegrityError(f"{root}:\n  " + "\n  ".join(problems))
    return len(entries)


def _run(*cmd: str, cwd: Path | None = None) -> str:
    return subprocess.run(cmd, cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def commit(repo: Path = REPO) -> str:
    """git HEAD of repo, with -dirty when the working tree has changes."""
    head = _run("git", "-C", str(repo), "rev-parse", "HEAD")
    dirty = _run("git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no")
    return head + ("-dirty" if dirty else "")


def golden_tree_dirty(repo: Path = REPO) -> bool:
    """The capture's sources have uncommitted changes (untracked files included): tools/golden/, and
    python/src/ttiom/, whose ttiom.ref decides the sites, the shapes and the weights a capture reads."""
    return bool(_run("git", "-C", str(repo), "status", "--porcelain", "--", "tools/golden", "python/src/ttiom"))


def _libcuda() -> str:
    """The realpath of the libcuda.so.1 this process mapped (CUDA must be initialised)."""
    for line in Path("/proc/self/maps").read_text().splitlines():
        if "libcuda.so" in line:
            return os.path.realpath(line.split(maxsplit=5)[-1])
    raise RuntimeError("libcuda is not mapped; initialise CUDA first")


def provenance(deviations: list[str] | None = None) -> dict:
    """Epic § Golden data's provenance fields. Needs CUDA."""
    from ttiom_golden import upstream

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    torch.zeros(1, device="cuda")
    nvcc = _run(os.path.join(os.environ.get("CUDA_HOME", "/usr/local/cuda"), "bin", "nvcc"), "--version")
    module = Path("/proc/driver/nvidia/version").read_text().splitlines()[0]
    return {
        "upstream_sha256": upstream.check(),
        "tilelang": importlib.metadata.version("tilelang"),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "nvcc": re.search(r"release [^\n]*", nvcc).group(0),
        "gpu": torch.cuda.get_device_name(0),
        "compute_capability": list(torch.cuda.get_device_capability(0)),
        "nvidia_kernel_module": re.search(r"Kernel Module.*?(\d+\.\d+\.\d+)", module).group(1),
        "nvidia_kernel_module_line": module,
        "libcuda": (libcuda := _libcuda()),
        "libcuda_version": libcuda.rpartition(".so.")[2],
        "uv_lock_sha256": _sha256(REPO / "tools" / "golden" / "uv.lock"),
        "ttiom_commit": commit(),
        "tools_golden_tree": _run("git", "-C", str(REPO), "rev-parse", "HEAD:tools/golden"),
        "command": " ".join(["ttiom-golden", *sys.argv[1:]]),
        "utc": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "deviations": deviations or [],
    }


def require_sm120():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    cap = torch.cuda.get_device_capability(0)
    if cap != SM120:
        raise RuntimeError(f"needs an sm_120 GPU (RTX 5090), found {torch.cuda.get_device_name(0)} {cap}")
