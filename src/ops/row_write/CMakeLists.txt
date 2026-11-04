# SPDX-License-Identifier: Apache-2.0

# The row write op, part of libttiom; an edit of a kernel file reconfigures and rebuilds.
ttiom_embed_kernels(row_write NAMESPACE ttiom::ops::row_write_kernels KERNELS row_write)

target_sources(libttiom
    PRIVATE
        row_write.cpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/ops/row_write.hpp
)
