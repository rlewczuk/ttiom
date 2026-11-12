# SPDX-License-Identifier: Apache-2.0

# HC's post step as one op, part of libttiom; an edit of a kernel file reconfigures and rebuilds.
ttiom_embed_kernels(hc_post NAMESPACE ttiom::ops::hc_post_kernels KERNELS reader writer compute)

target_sources(libttiom
    PRIVATE
        hc_post.cpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/ops/hc_post.hpp
)
