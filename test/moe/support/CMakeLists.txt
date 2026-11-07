# SPDX-License-Identifier: Apache-2.0

# MOE's test kit (002-ENGINE/MOE/DEVICE): a MoeStep from the Model Directory and a LayerStack opened on it, for
# moe_device and the model campaigns. Its header includes public headers only; src/dense/testing.hpp stays private.
add_library(ttiom_moe_testkit STATIC
        moe_stack.cpp
        moe_stack.hpp
)

target_include_directories(ttiom_moe_testkit
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

# ttiom_dense_test_support: RefMoeHook (LayerForwardHook), and device(), the alloc and transients checks for users.
target_link_libraries(ttiom_moe_testkit
    PUBLIC
        libttiom
        ttiom_dense_test_support
)
