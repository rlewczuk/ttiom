# SPDX-License-Identifier: Apache-2.0

# The Host Variant kernels (ttiom::host), part of libttiom: the copied ggml code in
# ggml/, ttiom's AVX-512 rows (iq_avx512.cpp) and ttiom's thread pool, Cold Expert FFN, the ordered sweep and the Host Forms.
target_sources(libttiom
    PRIVATE
        cold_expert_ffn.cpp
        cpu_features.cpp
        cpu_features.hpp
        kernels.cpp
        expert_weights.hpp
        host_form.cpp
        iq_avx512.cpp
        iq_avx512.hpp
        iq2xs_form.cpp
        iq2xs_form.hpp
        kernels.hpp
        mxfp4_form.cpp
        mxfp4_form.hpp
        mxfp4_kernels.cpp
        mxfp4_kernels.hpp
        sweep.cpp
        sweep.hpp
        thread_pool.cpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/host/cold_expert_ffn.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/host/host_form.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/host/thread_pool.hpp
        ggml/ggml-common.h
        ggml/ggml-shim.h
        ggml/iq_vec_dot.c
        ggml/iq_vec_dot.h
        ggml/tiled.cpp
        ggml/tiled.h
        ggml/tiled-kernel.cpp
        ggml/tiled-kernel.h
)

# Only the kernel TUs get the ISA flags; the rest of src/host builds at the baseline,
# so the CPU check throws instead of raising SIGILL (and the pool runs under valgrind).
# No FMA contraction: the scalar float code (e.g. quantize_row_q8_K_ref) keeps ggml's
# rounding, whatever the C dialect.
set(ttiom_host_isa -mavx2 -mfma -mf16c -mavx512f -mavx512bw -mavx512dq -mavx512vl -mavx512vnni -ffp-contract=off)
set(ttiom_host_kernel_sources
    ${CMAKE_CURRENT_SOURCE_DIR}/ggml/iq_vec_dot.c
    ${CMAKE_CURRENT_SOURCE_DIR}/ggml/tiled.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/ggml/tiled-kernel.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/kernels.cpp
)
set_source_files_properties(${ttiom_host_kernel_sources}
    TARGET_DIRECTORY libttiom
    PROPERTIES COMPILE_OPTIONS "${ttiom_host_isa}"
)

# ttiom's own rows also use AVX512_VPOPCNTDQ (cpu_features.cpp checks it); the copied ggml
# code keeps the flags above.
set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/iq_avx512.cpp
    TARGET_DIRECTORY libttiom
    PROPERTIES COMPILE_OPTIONS "${ttiom_host_isa};-mavx512vpopcntdq"
)

# The MXFP4 kernel (K-BF16) needs AVX512_BF16 and no VNNI; cpu_features.cpp checks its set.
set(ttiom_host_mxfp4_isa -mavx512f -mavx512bw -mavx512dq -mavx512vl -mavx512bf16 -ffp-contract=off)
set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/mxfp4_kernels.cpp
    TARGET_DIRECTORY libttiom
    PROPERTIES COMPILE_OPTIONS "${ttiom_host_mxfp4_isa}"
)

# Every TU above with ISA flags; test host_isa_static_init checks that none has a dynamic
# initializer (it would run that ISA's code before main, ahead of the CPU check).
set_property(GLOBAL PROPERTY ttiom_host_isa_sources
    ${ttiom_host_kernel_sources}
    ${CMAKE_CURRENT_SOURCE_DIR}/iq_avx512.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mxfp4_kernels.cpp
)
