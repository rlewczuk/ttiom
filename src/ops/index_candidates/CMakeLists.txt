# SPDX-License-Identifier: Apache-2.0

# The indexer's candidate ops, part of libttiom; an edit of a kernel file reconfigures and rebuilds.
ttiom_embed_kernels(index_candidates NAMESPACE ttiom::ops::index_candidates_kernels KERNELS block_maxima mask_blocks block_maxima_ranges mask_blocks_ranges)

target_sources(libttiom
    PRIVATE
        index_candidates.cpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/ops/index_candidates.hpp
)
