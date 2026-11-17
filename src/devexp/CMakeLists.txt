# SPDX-License-Identifier: Apache-2.0

# The Hot Experts' FFN on the device (002-ENGINE/DEVEXP), Native and Coded Form, part of libttiom.
target_sources(libttiom
    PRIVATE
        coded_hot_expert_ffn.cpp
        hot_expert_ffn.cpp
        hot_ffn_core.cpp
        hot_ffn_core.hpp
        tables.cpp
        tables.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/devexp/coded_hot_expert_ffn.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/devexp/hot_expert_ffn.hpp
)
