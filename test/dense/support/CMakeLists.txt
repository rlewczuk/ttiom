# SPDX-License-Identifier: Apache-2.0

# What DENSE's test binaries share: list_threads (threads.hpp) and the device
# fixture (device_fixture.hpp).

add_library(ttiom_dense_test_support STATIC
        device_fixture.cpp
        device_fixture.hpp
        threads.cpp
        threads.hpp
)

target_include_directories(ttiom_dense_test_support
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(ttiom_dense_test_support
    PUBLIC
        libttiom
        ttiom_test_main
)
