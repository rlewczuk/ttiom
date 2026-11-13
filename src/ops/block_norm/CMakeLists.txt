# SPDX-License-Identifier: Apache-2.0

# The block norm op, part of libttiom; an edit of a kernel file reconfigures and rebuilds.
ttiom_embed_kernels(block_norm NAMESPACE ttiom::ops::block_norm_kernels KERNELS reader writer compute)

target_sources(libttiom
    PRIVATE
        block_norm.cpp
        block_norm_detail.hpp
        partition.cpp
        partition.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/ops/block_norm.hpp
)
