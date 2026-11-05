// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ttnn/operations/core/compute_kernel/compute_kernel_config.hpp>

namespace ttiom::dense {

// docs/architecture.md § 3.9: every matmul accumulates in fp32 (fp32_dest_acc_en; false loses the partial sums to
// bf16), without approximate math; the fidelity is the matmul class's (LoFi for FP8 dense, HiFi4 for BF16 dense).
inline ttnn::ComputeKernelConfig matmul_config(tt::tt_metal::MathFidelity fidelity) {
    return ttnn::ComputeKernelConfig{
        .math_fidelity = fidelity, .math_approx_mode = false, .fp32_dest_acc_en = true, .packer_l1_acc = true};
}

}  // namespace ttiom::dense
