# SPDX-License-Identifier: Apache-2.0

# The HC mixes op, part of libttiom; an edit of a kernel file reconfigures and rebuilds.
ttiom_embed_kernels(hc_mixes NAMESPACE ttiom::ops::hc_mixes_kernels KERNELS reader writer compute)

target_sources(libttiom
    PRIVATE
        hc_mixes.cpp
        hc_mixes_detail.hpp
        partition.cpp
        partition.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/ops/hc_mixes.hpp
)
