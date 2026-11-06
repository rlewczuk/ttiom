# SPDX-License-Identifier: Apache-2.0

# The TILE row write op, part of libttiom; an edit of a kernel file reconfigures and rebuilds.
ttiom_embed_kernels(tile_row_write NAMESPACE ttiom::ops::tile_row_write_kernels KERNELS tile_row_write)

target_sources(libttiom
    PRIVATE
        tile_row_write.cpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/ops/tile_row_write.hpp
)
