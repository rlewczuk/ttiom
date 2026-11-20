// SPDX-License-Identifier: Apache-2.0

#pragma once

// The instruction sets the Host Variant kernels are compiled with, read with cpuid.
// Built at the baseline, so the check runs on any x86-64 CPU.

namespace ttiom::host::detail {

struct CpuFeatures {
    bool avx2 = false;
    bool fma = false;
    bool f16c = false;
    bool avx512f = false;
    bool avx512bw = false;
    bool avx512dq = false;
    bool avx512vl = false;
    bool avx512vnni = false;
    bool avx512vpopcntdq = false;
    bool avx512bf16 = false;
};

CpuFeatures detect_cpu_features();  // cpuid and xgetbv (the OS must save the registers)
CpuFeatures cpu_features();         // the fake of a live ScopedCpuFeatures, else detect_cpu_features()

// The name of the first required feature f lacks (e.g. "AVX512_VNNI"), or null.
const char* missing_cpu_feature(const CpuFeatures& f);

// Throws std::runtime_error naming the missing feature when cpu_features() lacks one.
void require_cpu_features(const char* who);

// The MXFP4 kernel's set (AVX-512 F, BW, DQ, VL and AVX512_BF16): the name of the first f lacks, or null.
const char* missing_mxfp4_cpu_feature(const CpuFeatures& f);
void require_mxfp4_cpu_features(const char* who);

// Tests only: cpu_features() returns fake while this object lives. Not thread-safe.
class ScopedCpuFeatures {
public:
    explicit ScopedCpuFeatures(const CpuFeatures& fake);
    ~ScopedCpuFeatures();
    ScopedCpuFeatures(const ScopedCpuFeatures&) = delete;
    ScopedCpuFeatures& operator=(const ScopedCpuFeatures&) = delete;

private:
    const CpuFeatures* previous_;
    CpuFeatures fake_;
};

}  // namespace ttiom::host::detail
