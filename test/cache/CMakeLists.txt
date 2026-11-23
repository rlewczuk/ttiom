# SPDX-License-Identifier: Apache-2.0

# The Expert Cache's tests (002-ENGINE/CACHE). cache_fixtures writes the synthetic Device
# Pack (4 layers x 32 experts' shape, no Routed Experts) and the synthetic Coded Pack beside it
# with LOADER's generator.
if(NOT UV_EXECUTABLE)
  message(STATUS "uv not found: the cache tests are not registered")
  return()
endif()

# OUTPUT: ~61 MiB (the Device Pack ~19, the Coded Pack ~42), a generated input in the machine-wide cache
# (docs/TESTING_MANUAL.md § Test disk writes), written again only when the generator or ttiom's Python change.
set(fixtures ${CMAKE_CURRENT_BINARY_DIR}/fixtures)
set(loader ${PROJECT_SOURCE_DIR}/test/loader)
ttiom_add_test(NAME cache_fixtures
               COMMAND ${UV_EXECUTABLE} run --project python --frozen python -B test/loader/make_fixtures.py ${fixtures}
                       --layers 4 --experts 32 --only-pack --coded
               LABEL host WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
               OUTPUT ${fixtures} INPUTS ${loader}/make_fixtures.py ${loader}/fixtures ${TTIOM_PYTHON_INPUTS})
set_tests_properties(cache_fixtures PROPERTIES FIXTURES_SETUP cache_fixtures)
# The wide fixture: 3 layers x 4 experts whose matrices are 256 pages (4 Promotion units of 69,632 B), for the
# several-parts cases. OUTPUT: ~47 MiB (the Device Pack ~22, the Coded Pack ~26), a generated input like the above.
set(fixtures_wide ${CMAKE_CURRENT_BINARY_DIR}/fixtures-wide)
ttiom_add_test(NAME cache_fixtures_wide
               COMMAND ${UV_EXECUTABLE} run --project python --frozen python -B test/loader/make_fixtures.py
                       ${fixtures_wide} --layers 3 --experts 4 --hidden 1024 --intermediate 512 --only-pack --coded
               LABEL host WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
               OUTPUT ${fixtures_wide} INPUTS ${loader}/make_fixtures.py ${loader}/fixtures ${TTIOM_PYTHON_INPUTS})
set_tests_properties(cache_fixtures_wide PROPERTIES FIXTURES_SETUP cache_fixtures_wide)

add_executable(test_cache
        cache_test.hpp
        test_cache.cpp
        test_cache_copy.cpp
        test_cache_device.cpp
        test_cache_model.cpp
        test_cache_parts.cpp
        test_cache_perf.cpp
        test_cache_upload.cpp
)

target_link_libraries(test_cache
    PRIVATE
        ttiom_test_main
        libttiom
        ttiom_placement
        ttiom_dense_test_support
)

# placement_test.hpp: the Usage Profile writer; src/: cache/pipeline.hpp, for the staging ring's allocated bytes.
target_include_directories(test_cache PRIVATE ${PROJECT_SOURCE_DIR}/test/placement ${PROJECT_SOURCE_DIR}/src)

target_compile_definitions(test_cache
    PRIVATE
        TTIOM_CACHE_FIXTURES="${fixtures}"
        TTIOM_CACHE_FIXTURES_WIDE="${fixtures_wide}"
        TTIOM_PLACEMENT_SCRATCH="${CMAKE_CURRENT_BINARY_DIR}/scratch"
        TTIOM_TEST_TIMEOUT_FACTOR=${TTIOM_TEST_TIMEOUT_FACTOR}
)

ttiom_add_test(NAME host_cache COMMAND test_cache --test-suite=host LABEL host)
set_tests_properties(host_cache PROPERTIES FIXTURES_REQUIRED "cache_fixtures;cache_fixtures_wide")
# The 1 ms p99 bound is checked only in a release build without sanitizers, with factor 1.
ttiom_add_test(NAME host_cache_perf COMMAND test_cache --test-suite=perf LABEL host)
set_tests_properties(host_cache_perf PROPERTIES FIXTURES_REQUIRED cache_fixtures RUN_SERIAL TRUE)  # alone under -j
ttiom_add_test(NAME device_cache COMMAND test_cache --test-suite=device LABEL device)
set_tests_properties(device_cache PROPERTIES FIXTURES_REQUIRED cache_fixtures)
# Two processes, one after the other, each open the device once (~1 s each).
ttiom_add_test(NAME device_cache_repeat COMMAND test_cache --test-suite=repeat LABEL device)
set_tests_properties(device_cache_repeat PROPERTIES FIXTURES_REQUIRED cache_fixtures)

# The real Coded Pack ($TTIOM_MODEL_DIR); each exits 77 while it has no manifest.json. Opt-in (~14 s and
# ~15 s, reading 14 GB and 11 GB from the SSD) and timing-sensitive, so they take both locks.
# model_cache_promotion's bounds (2% step slowdown, 80% of the SSD's rate) held at load 3 (1.4%, 97-101%) and
# once at load 13-17 (1.35%), failed once at load 14 (3.6%), and fail beside another job on CPU 1, where a gate
# close waits for a preempted write call (8.8 ms per step: 13%):
#   scripts/device-run --device --ram -- ctest --preset model -R 'cache_model|cache_promotion'
ttiom_add_test(NAME model_cache_model_pack COMMAND test_cache --test-suite=model --test-case=model*
               LABEL model TIMEOUT 2700 LOCKS device ram NEEDS TTIOM_MODEL_DIR)
ttiom_add_test(NAME model_cache_promotion COMMAND test_cache --test-suite=model --test-case=promotion*
               LABEL model TIMEOUT 2700 LOCKS device ram NEEDS TTIOM_MODEL_DIR)
