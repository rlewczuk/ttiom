# SPDX-License-Identifier: Apache-2.0

# The loader's tests: make_fixtures.py writes the synthetic files into the build
# tree as a ctest fixture setup, and test_loader reads them.
if(NOT UV_EXECUTABLE)
  message(STATUS "uv not found: the loader tests are not registered")
  return()
endif()

set(fixtures ${CMAKE_CURRENT_BINARY_DIR}/fixtures)
set(generate ${UV_EXECUTABLE} run --project python --frozen python -B test/loader/make_fixtures.py)

# OUTPUT (here and in the next test): ~378 MiB each, a generated input in the machine-wide cache, written again only
# when the generator or ttiom's Python change. That large because the loader reads every format it must handle: the
# Pack and Coded Pack variants of at least D (16 MiB, fixed by the format) each (~223 and ~67 MiB), the ISTA shards and
# the Model Directory (its Coded Pack 22 MiB, its Host Pack 20 MiB). The 19 Host Pack variants are hollow (their filler
# and records file holes): 156 KiB on disk.
set(generator_inputs ${CMAKE_CURRENT_SOURCE_DIR}/make_fixtures.py ${CMAKE_CURRENT_SOURCE_DIR}/fixtures
    ${TTIOM_PYTHON_INPUTS})
ttiom_add_test(NAME loader_fixtures
               COMMAND ${generate} ${fixtures}
               LABEL host TIMEOUT 450 WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
               OUTPUT ${fixtures} INPUTS ${generator_inputs})
set_tests_properties(loader_fixtures PROPERTIES FIXTURES_SETUP loader_fixtures)

# A second run gives the same bytes as loader_fixtures' run. Its key also covers ${fixtures}' contents (read, ~380 MiB
# hashed, nothing written), so a fixtures/ written again, e.g. after it was lost, is compared again. The determinism is
# sampled once per change of the generator, ttiom's Python or fixtures/, not in every run. Its entry is left empty once
# compared: it only marks the check as done, so the cache keeps no second copy.
list(JOIN generate " " generate_line)
set(compare "diff -r ${fixtures} ${fixtures}-again && find ${fixtures}-again -mindepth 1 -delete")
ttiom_add_test(NAME loader_fixtures_deterministic
               COMMAND sh -c "${generate_line} ${fixtures}-again && ${compare}"
               LABEL host TIMEOUT 450 WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
               OUTPUT ${fixtures}-again INPUTS ${generator_inputs} ${fixtures})
set_tests_properties(loader_fixtures_deterministic PROPERTIES FIXTURES_REQUIRED loader_fixtures)

# Shapes ISTA cannot be split into are refused. The argparse message (always exit
# 2) shows the refusal, which a bare WILL_FAIL would confuse with any failure.
ttiom_add_test(NAME loader_fixtures_rejects_layers
               COMMAND ${generate} ${fixtures}-rejected --layers 2
               LABEL host WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
set_tests_properties(loader_fixtures_rejects_layers PROPERTIES PASS_REGULAR_EXPRESSION "--layers must be at least 3")
ttiom_add_test(NAME loader_fixtures_rejects_hidden
               COMMAND ${generate} ${fixtures}-rejected --hidden 500
               LABEL host WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
set_tests_properties(loader_fixtures_rejects_hidden PROPERTIES PASS_REGULAR_EXPRESSION "--hidden must be a positive multiple of 256")

add_executable(test_loader
        loader_test.hpp
        test_engram_file.cpp
        test_gguf.cpp
        test_io.cpp
        test_checksum.cpp
        test_coded_pack.cpp
        test_host_pack.cpp
        test_device_pack.cpp
        test_ista.cpp
        test_model_dir.cpp
)

target_link_libraries(test_loader
    PRIVATE
        ttiom_test_main
        libttiom
)

target_compile_definitions(test_loader
    PRIVATE
        TTIOM_LOADER_FIXTURES="${fixtures}"
)

# ~2 s quiet, ~8 s under a bulk write to /v/data2: its many-read cases read /dev/shm copies (shm_copy, loader_test.hpp).
ttiom_add_test(NAME host_loader COMMAND test_loader --test-suite=host LABEL host)
set_tests_properties(host_loader PROPERTIES FIXTURES_REQUIRED loader_fixtures)

# The model cases on $TTIOM_ISTA_DIR; the [ram] case locks ≈148 GB.
ttiom_add_test(NAME model_loader_ista
               COMMAND test_loader --test-suite=model --test-case=ista:* --test-case-exclude=*]
               LABEL model NEEDS TTIOM_ISTA_DIR)
ttiom_add_test(NAME model_loader_ista_lock
               COMMAND test_loader --test-suite=model --test-case=ista:*[ram]
               LABEL model LOCKS ram NEEDS TTIOM_ISTA_DIR)

# The model cases on $TTIOM_MODEL_DIR; each exits 77 while it has no manifest.json
# (002-ENGINE/CONVERT builds it). The [full] case reads all 787 GB.
ttiom_add_test(NAME model_loader_modeldir
               COMMAND test_loader --test-suite=model --test-case=modeldir:* --test-case-exclude=*]
               LABEL model NEEDS TTIOM_MODEL_DIR TTIOM_ISTA_DIR TTIOM_CHECKPOINT_DIR)
# The real Host Pack: open, example 2, 8 records against their ISTA slices; ≤ 60 s, writes nothing. Exits 77 while the
# manifest lists no host-pack.gguf (ttiom-convert host-pack adds it).
ttiom_add_test(NAME model_loader_host_pack
               COMMAND test_loader --test-suite=model --test-case=hostpack:model*
               LABEL model NEEDS TTIOM_MODEL_DIR)
ttiom_add_test(NAME model_loader_modeldir_full
               COMMAND test_loader --test-suite=model --test-case=modeldir:*[full]
               LABEL model TIMEOUT 10800 NEEDS TTIOM_MODEL_DIR)
