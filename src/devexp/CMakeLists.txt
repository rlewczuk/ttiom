# SPDX-License-Identifier: Apache-2.0

# The Hot Experts' FFN on the device (002-ENGINE/DEVEXP), on Coded Form, part of libttiom.
target_sources(libttiom
    PRIVATE
        hot_expert_ffn.cpp
        tables.cpp
        tables.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/devexp/hot_expert_ffn.hpp
)
