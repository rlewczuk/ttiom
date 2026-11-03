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
