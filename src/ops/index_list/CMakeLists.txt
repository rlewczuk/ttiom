# SPDX-License-Identifier: Apache-2.0

# The index list op, part of libttiom; an edit of a kernel file reconfigures and rebuilds.
ttiom_embed_kernels(index_list NAMESPACE ttiom::ops::index_list_kernels KERNELS index_list)

target_sources(libttiom
    PRIVATE
        index_list.cpp
        index_list_detail.hpp
        partition.cpp
        partition.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/ops/index_list.hpp
)
