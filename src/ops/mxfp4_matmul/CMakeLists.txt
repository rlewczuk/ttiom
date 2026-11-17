# SPDX-License-Identifier: Apache-2.0

# The fused Coded Form decode and matmul op, part of libttiom; an edit of a kernel file reconfigures and rebuilds.
ttiom_embed_kernels(mxfp4_matmul NAMESPACE ttiom::ops::mxfp4_matmul_kernels KERNELS reader compute writer)

target_sources(libttiom
    PRIVATE
        mxfp4_matmul.cpp
        partition.cpp
        partition.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/ops/mxfp4_matmul.hpp
)
