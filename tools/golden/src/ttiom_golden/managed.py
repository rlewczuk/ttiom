# SPDX-License-Identifier: Apache-2.0
"""torch's CUDA allocations through cudaMallocManaged, so a prompt over the card's 32 GB spills to host RAM
(GOLDEN-MODEL spec § Capture, Prompts over VRAM; the user's decision of 2026-11-02). The same kernels run on the same
data, so no value changes; the self-check compares a prefill under both allocators.

The allocator is a few lines of CUDA C, built once with $CUDA_HOME/bin/nvcc into <repo>/.cswd/venv/golden-managed/
(named by the source's sha256) and installed with torch's CUDAPluggableAllocator before CUDA is first used. It
counts the bytes it holds, so the manifest gets the peak. Every allocation and free goes to the driver (no caching),
and cudaFree synchronizes: slow, but only the prompts that need it use it.
"""

import ctypes
import hashlib
import os
import subprocess
from pathlib import Path

import torch

from ttiom_golden import REPO

SOURCE = r"""
#include <cuda_runtime_api.h>
#include <sys/types.h>

static size_t current, peak;

extern "C" {
void* ttiom_managed_malloc(ssize_t size, int device, cudaStream_t stream) {
    void* p = NULL;
    if (size <= 0) return NULL;
    if (cudaMallocManaged(&p, (size_t)size, cudaMemAttachGlobal) != cudaSuccess) {
        cudaGetLastError();
        return NULL;
    }
    size_t now = __atomic_add_fetch(&current, (size_t)size, __ATOMIC_RELAXED);
    size_t old = __atomic_load_n(&peak, __ATOMIC_RELAXED);
    while (now > old && !__atomic_compare_exchange_n(&peak, &old, now, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
    }
    return p;
}

void ttiom_managed_free(void* p, ssize_t size, int device, cudaStream_t stream) {
    if (p == NULL) return;
    cudaFree(p);
    __atomic_sub_fetch(&current, (size_t)size, __ATOMIC_RELAXED);
}

size_t ttiom_managed_peak(void) { return __atomic_load_n(&peak, __ATOMIC_RELAXED); }
void ttiom_managed_reset_peak(void) {
    __atomic_store_n(&peak, __atomic_load_n(&current, __ATOMIC_RELAXED), __ATOMIC_RELAXED);
}
}
"""

_LIB: ctypes.CDLL | None = None


def build(out_dir: Path | None = None) -> Path:
    """The allocator's shared library, compiled on first use."""
    out_dir = out_dir or REPO / ".cswd" / "venv" / "golden-managed"
    digest = hashlib.sha256(SOURCE.encode()).hexdigest()
    so = out_dir / f"{digest}.so"
    if not so.exists():
        out_dir.mkdir(parents=True, exist_ok=True)
        src = out_dir / f"{digest}.cu"
        src.write_text(SOURCE)
        nvcc = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda")) / "bin" / "nvcc"
        tmp = so.with_suffix(".so.tmp")
        subprocess.run([str(nvcc), "-shared", "-Xcompiler", "-fPIC", "-o", str(tmp), str(src)], check=True)
        os.replace(tmp, so)
    return so


def install():
    """Makes cudaMallocManaged torch's CUDA allocator; RuntimeError once CUDA has been initialised."""
    global _LIB
    if torch.cuda.is_initialized():
        raise RuntimeError("the managed allocator must be installed before CUDA is first used")
    so = build()
    allocator = torch.cuda.memory.CUDAPluggableAllocator(str(so), "ttiom_managed_malloc", "ttiom_managed_free")
    torch.cuda.memory.change_current_allocator(allocator)
    _LIB = ctypes.CDLL(str(so))  # the same handle as the allocator's dlopen: one set of counters
    _LIB.ttiom_managed_peak.restype = ctypes.c_size_t
    _LIB.ttiom_managed_reset_peak.restype = None


def installed() -> bool:
    return _LIB is not None


def peak_bytes() -> int:
    """The most bytes the managed allocator held at once since install() or reset_peak()."""
    if _LIB is None:
        raise RuntimeError("the managed allocator is not installed")
    return int(_LIB.ttiom_managed_peak())


def reset_peak():
    """Starts a new high-water mark at the bytes held now."""
    if _LIB is None:
        raise RuntimeError("the managed allocator is not installed")
    _LIB.ttiom_managed_reset_peak()
