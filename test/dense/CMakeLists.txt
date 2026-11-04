# SPDX-License-Identifier: Apache-2.0

# DENSE's tests. Device tests open the device through ttiom_dense_test_support's
# fixture (device_fixture.hpp), except dense_device_threads, which opens its own.

add_subdirectory(support)

add_executable(test_dense_device_host
        test_dense_device_host.cpp
)

# The host tests reach the mask code behind open_device (src/dense/cpu_mask.hpp).
target_include_directories(test_dense_device_host
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_dense_device_host
    PRIVATE
        ttiom_dense_test_support
)

ttiom_add_test(NAME dense_device_host COMMAND test_dense_device_host LABEL host)

add_executable(test_dense_device_fixture
        test_dense_device_fixture.cpp
)

target_link_libraries(test_dense_device_fixture
    PRIVATE
        ttiom_dense_test_support
)

ttiom_add_test(NAME dense_device_fixture COMMAND test_dense_device_fixture LABEL device)

add_executable(test_dense_device_threads
        test_dense_device_threads.cpp
)

target_link_libraries(test_dense_device_threads
    PRIVATE
        ttiom_dense_test_support
)

ttiom_add_test(NAME dense_device_threads COMMAND test_dense_device_threads LABEL device)

# TABLES: the layer table, the step tables and the state writes (src/dense/), on the host and on the device.
add_executable(test_dense_tables_host
        test_dense_tables_host.cpp
)

target_include_directories(test_dense_tables_host
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_dense_tables_host
    PRIVATE
        libttiom
        ttiom_test_main
)

ttiom_add_test(NAME host_dense_tables COMMAND test_dense_tables_host LABEL host)

add_executable(test_dense_tables
        test_dense_tables.cpp
)

target_include_directories(test_dense_tables
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_dense_tables
    PRIVATE
        ttiom_dense_test_support
)

ttiom_add_test(NAME device_dense_tables COMMAND test_dense_tables LABEL device)

# TESTKIT: the host support library's own tests; the golden half reads the real sets.
foreach(area dense_testkit dense_testkit_golden)
  add_executable(test_${area}
          test_${area}.cpp
  )
  target_link_libraries(test_${area}
      PRIVATE
          ttiom_dense_testkit
  )
  target_compile_definitions(test_${area}
      PRIVATE
          TTIOM_DENSE_TESTKIT_EXPECTED="${PROJECT_SOURCE_DIR}/test/data/dense_testkit_expected.safetensors"
  )
endforeach()

ttiom_add_test(NAME host_dense_testkit COMMAND test_dense_testkit LABEL host)
ttiom_add_test(NAME host_dense_testkit_golden COMMAND test_dense_testkit_golden LABEL host NEEDS TTIOM_DATA_DIR)
