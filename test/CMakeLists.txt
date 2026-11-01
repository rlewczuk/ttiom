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

# pytest over python/tests, one test per label. An empty selection passes.
find_program(UV_EXECUTABLE uv)
if(UV_EXECUTABLE)
  set(pytest ${UV_EXECUTABLE} run --project python --frozen pytest)
  ttiom_add_test(NAME pytest_host COMMAND ${pytest} -m "not device and not model"
                 LABEL host TIMEOUT 300 WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
  ttiom_add_test(NAME pytest_device COMMAND ${pytest} -m "device and not model"
                 LABEL device WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
  ttiom_add_test(NAME pytest_model COMMAND ${pytest} -m model
                 LABEL model WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
else()
  message(STATUS "uv not found: pytest_host, pytest_device and pytest_model are not registered")
endif()
