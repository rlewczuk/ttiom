# SPDX-License-Identifier: Apache-2.0

# CONVERT's C++ checks, one executable test_convert: make_mini_dir.py builds the mini
# Model Directory with ttiom-convert build, and LOADER's ModelDir checks it.
if(NOT UV_EXECUTABLE)
  message(STATUS "uv not found: the convert tests are not registered")
  return()
endif()

set(mini_dir ${CMAKE_CURRENT_BINARY_DIR}/mini)

# OUTPUT: ~181 MiB, a generated input in the machine-wide cache: the mini sources and the Model Directory built from
# them, its Device Pack, Coded Pack and Host Pack at least D (16 MiB) each (the Coded Pack ~22 MiB).
ttiom_add_test(NAME convert_mini_dir
               COMMAND ${UV_EXECUTABLE} run --project python --frozen python -B test/convert/make_mini_dir.py ${mini_dir}
               LABEL host TIMEOUT 450 WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
               OUTPUT ${mini_dir} INPUTS ${CMAKE_CURRENT_SOURCE_DIR}/make_mini_dir.py ${TTIOM_PYTHON_INPUTS})
set_tests_properties(convert_mini_dir PROPERTIES FIXTURES_SETUP convert_mini_dir)

add_executable(test_convert
        test_model_dir.cpp
)

target_link_libraries(test_convert
    PRIVATE
        ttiom_test_main
        libttiom
)

target_compile_definitions(test_convert
    PRIVATE
        TTIOM_CONVERT_MINI_DIR="${mini_dir}"
)

ttiom_add_test(NAME host_convert_modeldir COMMAND test_convert --test-suite=host LABEL host)
set_tests_properties(host_convert_modeldir PROPERTIES FIXTURES_REQUIRED convert_mini_dir)
