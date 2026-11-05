# SPDX-License-Identifier: Apache-2.0

# HOSTEXP's tests: test_hostexp, one ctest entry per suite so ctest can run them in
# parallel. The kernel suites exit 77 on a CPU without the kernels' instruction sets
# (main.cpp).
add_executable(test_hostexp
        main.cpp
        alloc_hook.cpp
        alloc_hook.hpp
        ffn_fixture.cpp
        ffn_fixture.hpp
        meta_gguf.hpp
        test_determinism.cpp
        test_ffn.cpp
        test_ista.cpp
        host_test.hpp
        ggml/ref_dequant.c
        ggml/ref_dequant.h
        oracle.cpp
        oracle.hpp
        synthetic.hpp
        test_kernels.cpp
        test_thread_pool.cpp
)

# The oracle's copied dequantizers use src/host/ggml's ggml-common.h and shim.
set_source_files_properties(ggml/ref_dequant.c
    PROPERTIES INCLUDE_DIRECTORIES ${PROJECT_SOURCE_DIR}/src/host/ggml
)

# The kernel and FFN tests reach the internal seams in src/host/.
target_include_directories(test_hostexp
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(test_hostexp
    PRIVATE
        ttiom_test_main
        libttiom
)

ttiom_add_test(NAME host_hostexp_pool COMMAND test_hostexp --test-suite=pool LABEL host)
ttiom_add_test(NAME host_hostexp_kernels COMMAND test_hostexp --test-suite=kernels LABEL host)
# ffn and determinism take ~10 and ~8 s, ~10x that under TSan (fullcheck tsan, which has no
# TIMEOUT factor): the TIMEOUT is for that build.
ttiom_add_test(NAME host_hostexp_ffn COMMAND test_hostexp --test-suite=ffn LABEL host TIMEOUT 900)
ttiom_add_test(NAME host_hostexp_determinism COMMAND test_hostexp --test-suite=determinism LABEL host TIMEOUT 900)

# REF-ISTA's Host Variant dumps on the real shards (mapped, read through the page cache).
ttiom_add_test(NAME hostexp_ista_fast COMMAND test_hostexp --test-suite=ista --test-case=*fast*
               LABEL model LOCKS ram NEEDS TTIOM_ISTA_DIR TTIOM_DATA_DIR)
ttiom_add_test(NAME hostexp_ista_full COMMAND test_hostexp --test-suite=ista --test-case=*all*
               LABEL model LOCKS ram NEEDS TTIOM_ISTA_DIR TTIOM_DATA_DIR)

# The throughput benchmark (findings.md of 002-ENGINE/HOSTEXP): built, not registered.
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
