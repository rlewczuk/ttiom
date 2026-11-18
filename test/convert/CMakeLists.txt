# SPDX-License-Identifier: Apache-2.0

# CONVERT's C++ checks, one executable test_convert. Suite bfp: bfp_cases.py writes
# the packer's cases into the build tree as a ctest fixture setup, and test_convert
# compares them with tt-metal's host packer. Suite host: make_mini_dir.py builds the
# mini Model Directory with ttiom-convert build, and LOADER's ModelDir checks it.
if(NOT UV_EXECUTABLE)
  message(STATUS "uv not found: the convert tests are not registered")
  return()
endif()

set(bfp_cases ${CMAKE_CURRENT_BINARY_DIR}/bfp-cases)

# OUTPUT (here and below): ~140 and ~150 MiB, generated inputs in the machine-wide cache, written again only when
# ttiom's Python or the script change. That large because the BFP cases are the Spec's 10,240 tiles, each as input, packed
# pages and unpacked values in every format, and the mini Model Directory is a full build (its Pack at least D, 16 MiB).
ttiom_add_test(NAME convert_bfp_cases
               COMMAND ${UV_EXECUTABLE} run --project python --frozen python -B -m ttiom.convert.bfp_cases ${bfp_cases}
               LABEL host WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
               OUTPUT ${bfp_cases} INPUTS ${TTIOM_PYTHON_INPUTS})
set_tests_properties(convert_bfp_cases PROPERTIES FIXTURES_SETUP convert_bfp_cases)

set(mini_dir ${CMAKE_CURRENT_BINARY_DIR}/mini)

# OUTPUT: ~171 MiB, a generated input in the machine-wide cache: the mini sources and the Model Directory built from
# them, its Device Pack and Coded Pack at least D (16 MiB) each (the Coded Pack ~22 MiB).
ttiom_add_test(NAME convert_mini_dir
               COMMAND ${UV_EXECUTABLE} run --project python --frozen python -B test/convert/make_mini_dir.py ${mini_dir}
               LABEL host TIMEOUT 450 WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
               OUTPUT ${mini_dir} INPUTS ${CMAKE_CURRENT_SOURCE_DIR}/make_mini_dir.py ${TTIOM_PYTHON_INPUTS})
set_tests_properties(convert_mini_dir PROPERTIES FIXTURES_SETUP convert_mini_dir)

add_executable(test_convert
        test_bfp_pack.cpp
        test_model_dir.cpp
)

target_link_libraries(test_convert
    PRIVATE
        ttiom_test_main
        libttiom
        TT::Metalium
)

target_compile_definitions(test_convert
    PRIVATE
        TTIOM_CONVERT_BFP_CASES="${bfp_cases}"
        TTIOM_CONVERT_MINI_DIR="${mini_dir}"
)

# The packers read the L1 alignment from MetalContext, which opens the cluster. A
# mock cluster keeps the test host-only: TT_METAL_MOCK_CLUSTER_DESC_PATH names the
# vendored descriptor. experimental::configure_mock_mode() does not work on the
# installed packages: it looks for blackhole_P150.yaml under
# $TT_METAL_HOME/tt_metal/third_party/, which they do not ship.
ttiom_add_test(NAME host_convert_bfp_pack COMMAND test_convert --test-suite=bfp LABEL host)
set_tests_properties(host_convert_bfp_pack PROPERTIES
    FIXTURES_REQUIRED convert_bfp_cases
    ENVIRONMENT TT_METAL_MOCK_CLUSTER_DESC_PATH=${PROJECT_SOURCE_DIR}/test/data/convert/blackhole_P150.yaml
)

ttiom_add_test(NAME host_convert_modeldir COMMAND test_convert --test-suite=host LABEL host)
set_tests_properties(host_convert_modeldir PROPERTIES FIXTURES_REQUIRED convert_mini_dir)
