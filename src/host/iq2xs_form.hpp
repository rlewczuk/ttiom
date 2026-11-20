// SPDX-License-Identifier: Apache-2.0

#pragma once

// The IQ2_XS Host Form's kernel over Host Pack records (docs/architecture.md § 10.5), from plain layout data: the Host
// Pack fills it in make_host_form, tests from synthetic records.

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

#include "ttiom/host/host_form.hpp"
#include "ttiom/host/thread_pool.hpp"
#include "ttiom/loader/gguf.hpp"

namespace ttiom {
class HostPack;
}

namespace ttiom::host::detail {

struct RecordLayer {
    std::array<gguf::Type, 3> types{};     // gate, up, down
    float clamp = 0;                       // swiglu_clamp_exp
    std::uint64_t rec = 0;                 // the record's bytes: gate | up | down, back to back
    std::array<std::uint64_t, 3> bytes{};  // of gate, up, down
};

struct RecordLayout {
    std::vector<RecordLayer> layers;
    int experts = 0;            // per layer
    int expert_used_count = 0;  // picks per row, at most
};

// ColdExpertFfn's computation on records: the same units, matmul_rows calls, Q8_K, clamp and weight, so y equals
// ColdExpertFfn's bit for bit on the same bytes, summed by the ordered sweep (host/sweep.hpp). Throws as
// ColdExpertFfn's constructor (std::runtime_error for the CPU, std::invalid_argument for types, max_rows), and
// std::invalid_argument for a layer whose matrices are not 5,120 × 2,304 (gate, up) and 2,304 × 5,120 (down) or
// whose rec is not their sum.
std::unique_ptr<HostKernel> make_iq2xs_kernel(const RecordLayout& layout, ThreadPool& pool, int max_rows);

// The IQ2_XS form over the Host Pack's records (make_host_form's choice); it refers into pack.
std::unique_ptr<HostForm> make_iq2xs_form(const HostPack& pack);

}  // namespace ttiom::host::detail
