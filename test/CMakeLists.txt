# SPDX-License-Identifier: Apache-2.0

# One doctest executable per area: target test_<area>, built from
# test_<area>.cpp, linked with ttiom_test_main and registered once as
# <label>_<area>.

add_executable(test_add
        test_add.cpp
)

target_link_libraries(test_add
    PRIVATE
        ttiom_test_main
        libttiom
)

ttiom_add_test(NAME device_add COMMAND test_add LABEL device)

add_executable(test_ref_dump
        test_ref_dump.cpp
)

target_link_libraries(test_ref_dump
    PRIVATE
        ttiom_test_main
)

target_compile_definitions(test_ref_dump
    PRIVATE
        TTIOM_REF_DUMP_SAMPLE="${PROJECT_SOURCE_DIR}/test/data/ref_dump_sample.safetensors"
)

ttiom_add_test(NAME host_ref_dump COMMAND test_ref_dump LABEL host)

add_subdirectory(dense)

# pytest over python/tests, one test per label. An empty selection passes.
find_program(UV_EXECUTABLE uv)
if(UV_EXECUTABLE)
  set(pytest ${UV_EXECUTABLE} run --project python --frozen pytest)
  ttiom_add_test(NAME pytest_host COMMAND ${pytest} -m "not device and not model"
                 LABEL host TIMEOUT 300 WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
  # Small tensors: torch's all-core threads triple the CPU time and starve under parallel agents.
  set_property(TEST pytest_host APPEND PROPERTY ENVIRONMENT_MODIFICATION OMP_NUM_THREADS=set:4)
  ttiom_add_test(NAME pytest_device COMMAND ${pytest} -m "device and not model"
                 LABEL device WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
  ttiom_add_test(NAME pytest_model COMMAND ${pytest} -m model
                 LABEL model WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
else()
  message(STATUS "uv not found: pytest_host, pytest_device and pytest_model are not registered")
endif()

add_subdirectory(convert)
add_subdirectory(host)
add_subdirectory(loader)
add_subdirectory(placement)
add_subdirectory(tokenizer)
add_subdirectory(ops)
