// SPDX-License-Identifier: Apache-2.0

#pragma once

// ttiom's AVX-512 IQ × Q8_K rows: the vec_dot path of matmul_rows (experts with fewer
// than tiled_min_rows rows). Each 64-value chunk of a weight row is decoded once for
// up to 8 activation rows, and every output float equals ggml_vec_dot_<type>_q8_K's
// (src/host/ggml/iq_vec_dot.c) bit for bit. iq_avx512.cpp is compiled with AVX-512
// and AVX512_VPOPCNTDQ: call it only after require_cpu_features().

#include "host/kernels.hpp"

namespace ttiom::host::detail {

// y = W[c0:c1] · x for every row of m (m.tiled and m.workspace are ignored), the
// results stored or, with accumulate, added as out + s. Returns false on a type other
// than the type_* ids, before touching y.
bool iq512_rows(const MatmulRows& m);

}  // namespace ttiom::host::detail
