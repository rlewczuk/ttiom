# SPDX-License-Identifier: Apache-2.0

# The synthetic records (RecordModel, Mxfp4Records) and FFN fixture with what they need, for test_hostexp and MOE's
# test_moe_waves_kernel.
add_library(ttiom_host_records OBJECT
        ffn_fixture.cpp
        ffn_fixture.hpp
        meta_gguf.hpp
        mxfp4_fixture.cpp
        mxfp4_fixture.hpp
        ggml/ref_mxfp4.c
        ggml/ref_mxfp4.h
        record_fixture.cpp
        record_fixture.hpp
        synthetic.hpp
        sweep_harness.hpp
        ggml/ref_dequant.c
        ggml/ref_dequant.h
        oracle.cpp
        oracle.hpp
)
target_include_directories(ttiom_host_records
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${PROJECT_SOURCE_DIR}/src
)
target_link_libraries(ttiom_host_records
    PUBLIC
        ttiom_devexp_testkit
        libttiom
)

# HOSTEXP's tests: test_hostexp, one ctest entry per suite so ctest can run them in
# parallel. The kernel suites exit 77 on a CPU without the kernels' instruction sets
# (main.cpp).
add_executable(test_hostexp
        main.cpp
        alloc_hook.cpp
        alloc_hook.hpp
        test_determinism.cpp
        test_ffn.cpp
        test_hostform.cpp
        test_hostform_mini.cpp
        test_ista.cpp
        host_test.hpp
        test_kernels.cpp
        test_mxfp4.cpp
        test_mxfp4_model.cpp
        test_thread_pool.cpp
)

# The oracle's copied dequantizers and the MXFP4 check's reference use src/host/ggml's ggml-common.h and shim.
set_source_files_properties(ggml/ref_dequant.c ggml/ref_mxfp4.c
    PROPERTIES INCLUDE_DIRECTORIES ${PROJECT_SOURCE_DIR}/src/host/ggml
)

# The kernel and FFN tests reach the internal seams in src/host/.
target_include_directories(test_hostexp
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_hostexp
    PRIVATE
        ttiom_host_records
        ttiom_test_main
        ttiom_devexp_testkit
        libttiom
)

# No ISA TU of src/host may have a dynamic initializer (cmake/check-no-static-init.cmake).
get_property(ttiom_host_isa_sources GLOBAL PROPERTY ttiom_host_isa_sources)
list(JOIN ttiom_host_isa_sources "|" ttiom_host_isa_sources)
ttiom_add_test(NAME host_isa_static_init
    COMMAND ${CMAKE_COMMAND} -DNM=${CMAKE_NM} "-DOBJECTS=$<TARGET_OBJECTS:libttiom>"
        "-DSOURCES=${ttiom_host_isa_sources}" -P ${PROJECT_SOURCE_DIR}/cmake/check-no-static-init.cmake
    LABEL host)
ttiom_add_test(NAME host_hostexp_pool COMMAND test_hostexp --test-suite=pool LABEL host)
ttiom_add_test(NAME host_hostexp_kernels COMMAND test_hostexp --test-suite=kernels LABEL host)
# ffn and determinism take ~10 and ~8 s, ~10x that under TSan; 300 x fullcheck tsan's
# factor 3 = 900 s.
ttiom_add_test(NAME host_hostexp_ffn COMMAND test_hostexp --test-suite=ffn LABEL host TIMEOUT 300)
ttiom_add_test(NAME host_hostexp_determinism COMMAND test_hostexp --test-suite=determinism LABEL host TIMEOUT 300)
ttiom_add_test(NAME host_hostexp_hostform COMMAND test_hostexp --test-suite=hostform LABEL host TIMEOUT 300)
ttiom_add_test(NAME host_hostexp_mxfp4 COMMAND test_hostexp --test-suite=mxfp4 LABEL host TIMEOUT 300)
# Under the Quickcheck's ctest -j these run alone (RUN_SERIAL). The big pools' many short jobs (each a phase barrier and
# a wake) beside the pytest entries took hostform's two longest cases from 5.3 and 2.3 s to 10-15 s, and ffn's
# "batch: 512 rows" from 3.1 s to 10-38 s, at load 17-31 (003-SERVER/QUICKCHECK-SLOW-UNDER-CPU-LOAD-19); the pool
# suite has a 10 ms bound on a return without tasks.
set_tests_properties(host_hostexp_ffn host_hostexp_determinism host_hostexp_hostform host_hostexp_mxfp4
                     host_hostexp_pool PROPERTIES RUN_SERIAL TRUE)
# The IQ2_XS form on the mini Model Directory's Host Pack: test/convert's fixture, which it registers only with uv
# (if(TEST) does not see another directory's tests).
target_compile_definitions(test_hostexp PRIVATE TTIOM_CONVERT_MINI_DIR="${PROJECT_BINARY_DIR}/test/convert/mini")
if(UV_EXECUTABLE)
  ttiom_add_test(NAME host_hostexp_hostform_mini COMMAND test_hostexp --test-suite=hostform_mini LABEL host)
  set_tests_properties(host_hostexp_hostform_mini PROPERTIES FIXTURES_REQUIRED convert_mini_dir)
endif()

# REF-ISTA's Host Variant dumps against the IQ2_XS kernel on the real Host Pack's records (mapped, read through the
# page cache). fast: 5.9 s warm (load 26.9 -> 9.9, 2026-11-21), 14.9 s cold (load 5.0, io 1.1 -> 14.5; on the ISTA
# mapping 8.7 s); full: 68.7 s (load 7.7 -> 14.5, io 14.5 -> 52.4; on the ISTA mapping 74.5 s at io 5 -> 48).
ttiom_add_test(NAME hostexp_ista_fast COMMAND test_hostexp --test-suite=ista --test-case=*fast*
               LABEL model LOCKS ram NEEDS TTIOM_MODEL_DIR TTIOM_DATA_DIR)
ttiom_add_test(NAME hostexp_ista_full COMMAND test_hostexp --test-suite=ista --test-case=*all*
               LABEL model LOCKS ram NEEDS TTIOM_MODEL_DIR TTIOM_DATA_DIR)

# The MXFP4 kernel on 24 real Coded Pack records (451,215,360 B read by O_DIRECT, 0 B written; ≈ 4 GB of RAM):
#   set -a; . .cswd/machine.env; set +a
#   scripts/device-run --ram --timeout 600 -- ctest --test-dir build -R hostexp_mxfp4_model --output-on-failure
ttiom_add_test(NAME hostexp_mxfp4_model COMMAND test_hostexp --test-suite=mxfp4_model
               LABEL model TIMEOUT 600 LOCKS ram NEEDS TTIOM_MODEL_DIR)

# The throughput benchmark (docs/PERF.md § Host kernels): built, not registered.
add_executable(hostexp_bench
        hostexp_bench.cpp
)
target_include_directories(hostexp_bench
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)
target_link_libraries(hostexp_bench
    PRIVATE
        libttiom
)
