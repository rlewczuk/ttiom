# SPDX-License-Identifier: Apache-2.0

# What DENSE's test binaries share: list_threads (threads.hpp), the device
# fixture (device_fixture.hpp), TRACE's allocation and replay checks
# (alloc_check.hpp, replay_check.hpp), the indexer candidate chain's composite reference
# (candidates_reference.hpp), CAPTURE-ALLOC-GUARD's transients check
# (transients.hpp), HARNESS's golden hooks and drivers
# (ref_hooks.hpp, drivers.hpp) over TESTKIT's readers, BLOCKS-ENTRY's
# padding hooks (padding_hooks.hpp), the model benchmarks' 40-layer stack
# (model_stack.hpp), ROWS' plans over several Sessions and their runs alone
# (sessions.hpp), and the Prefill Sweep's fake hooks (sweep_hooks.hpp).

add_library(ttiom_dense_test_support STATIC
        alloc_check.cpp
        alloc_check.hpp
        candidates_reference.cpp
        candidates_reference.hpp
        device_fixture.cpp
        device_fixture.hpp
        drivers.cpp
        drivers.hpp
        model_stack.cpp
        model_stack.hpp
        padding_hooks.cpp
        padding_hooks.hpp
        ref_hooks.cpp
        ref_hooks.hpp
        replay_check.cpp
        replay_check.hpp
        sessions.cpp
        sessions.hpp
        sweep_hooks.cpp
        sweep_hooks.hpp
        threads.cpp
        threads.hpp
        transients.cpp
        transients.hpp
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
        ttiom_dense_testkit
        ttiom_test_main
)
