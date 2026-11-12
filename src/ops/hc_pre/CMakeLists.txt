# SPDX-License-Identifier: Apache-2.0

# HC's pre-mix as one op, part of libttiom; an edit of a kernel file reconfigures and rebuilds.
ttiom_embed_kernels(hc_pre NAMESPACE ttiom::ops::hc_pre_kernels KERNELS reader writer compute)

target_sources(libttiom
    PRIVATE
        hc_pre.cpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/ops/hc_pre.hpp
)
