# SPDX-License-Identifier: Apache-2.0

# The Sinkhorn split op, part of libttiom; an edit of a kernel file reconfigures and rebuilds.
ttiom_embed_kernels(sinkhorn NAMESPACE ttiom::ops::sinkhorn_kernels KERNELS reader writer compute)

target_sources(libttiom
    PRIVATE
        partition.cpp
        partition.hpp
        sinkhorn.cpp
        sinkhorn_detail.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/ops/sinkhorn.hpp
)
