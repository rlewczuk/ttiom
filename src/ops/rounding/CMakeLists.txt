# SPDX-License-Identifier: Apache-2.0

# The rounding ops, part of libttiom; an edit of a kernel file reconfigures and rebuilds.
ttiom_embed_kernels(rounding NAMESPACE ttiom::ops::kernel_sources KERNELS reader writer compute)

target_sources(libttiom
    PRIVATE
        rounding.cpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/ops/rounding.hpp
)
