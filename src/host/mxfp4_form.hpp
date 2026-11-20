// SPDX-License-Identifier: Apache-2.0

#pragma once

// The MXFP4 Host Form's kernel over Coded Form records (docs/architecture.md § 10.5), from plain layout data: the
// Coded Pack fills it in make_host_form, tests from synthetic records.

#include <cstddef>
#include <memory>

#include "ttiom/host/host_form.hpp"
#include "ttiom/host/thread_pool.hpp"

namespace ttiom {
class CodedPack;
}

namespace ttiom::host::detail {

// Every record is an expert's Coded Pack region: gate and up W [2,304, 5,120], then down W [5,120, 2,304], each
// 6,266,880 B of pages, back to back.
struct Mxfp4Layout {
    int layers = 0;
    int experts = 0;            // per layer
    int expert_used_count = 0;  // picks per row, at most
    float limit = 0;            // swiglu_limit
};

inline constexpr std::size_t mxfp4_matrix_bytes = 6266880;
inline constexpr std::size_t mxfp4_record_bytes = 3 * mxfp4_matrix_bytes;

// The Expert FFN per pick (mxfp4_ffn as devexp::pick_outputs emulates it): x to bf16, then act_quant; gate and up to
// bf16; h = bf16(weight · silu(min(g, limit)) · clamp(u, ±limit)), then act_quant; down in fp32. Each row sums its
// experts in ascending id from +0 on the ordered sweep (host/sweep.hpp): quantize per 4 rows, gate + up per (expert,
// 64 columns), down per (expert, 32 outputs). Each row takes the same instruction sequence in every call, so y depends
// neither on the pool nor on the other rows. Throws std::runtime_error for the CPU (require_mxfp4_cpu_features) and
// std::invalid_argument for max_rows < 1, no experts, or max_rows × expert_used_count overflowing int.
std::unique_ptr<HostKernel> make_mxfp4_kernel(const Mxfp4Layout& layout, ThreadPool& pool, int max_rows);

// What make_mxfp4_kernel(layout, pool, max_rows) allocates at most, whatever the pool: x and h in the kernel's
// activation form, the pick table, and 64 KiB for the kernel object, its sweep and small vectors.
std::size_t mxfp4_scratch_bytes(const Mxfp4Layout& layout, int max_rows);

// The MXFP4 form over the Coded Pack's expert regions (make_host_form's choice); it refers into pack. Throws
// std::runtime_error naming the first missing feature of require_mxfp4_cpu_features, and std::invalid_argument when
// the pack's config.inference lacks swiglu_limit or n_activated_experts. Its make_kernel throws std::invalid_argument
// unless every expert's gate and up are [2,304, 5,120] and its down [5,120, 2,304], back to back in its region.
std::unique_ptr<HostForm> make_mxfp4_form(const CodedPack& pack);

}  // namespace ttiom::host::detail
