// SPDX-License-Identifier: Apache-2.0

// The Hot Experts' FFN of one layer on the device (002-ENGINE/DEVEXP): for each row, the gate-weighted sum of its
// Hot picks' expert outputs, computed from the Expert Cache's Coded Form slot tensors, its GEMMs
// ttiom::ops::mxfp4_matmul over the Coded Pack's pages (004-IQUANTS/CODED-FFN). A host part writes the pick tables
// (MoE route) and a device part enqueues the FFN (MoE hot); docs/architecture.md §§ 1.5, 3.4, 4.3, 5.2, 5.4.

#pragma once

#include <cstdint>
#include <memory>
#include <span>

#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "ttiom/cache/expert_cache.hpp"

namespace ttiom {

struct HotPick {
    std::int32_t row;
    std::int16_t expert;
    std::int16_t slot;
    float weight;
};

class HotExpertFfn {
public:
    // Fixed buffers for the 32-row shape and for max_rows rows with 6 picks each (max_rows:
    // dense::Config::chunk_tokens, DENSE's prefill rows; a multiple of 32).
    HotExpertFfn(ttnn::MeshDevice& device, int max_rows);
    HotExpertFfn(const HotExpertFfn&) = delete;
    HotExpertFfn& operator=(const HotExpertFfn&) = delete;
    ~HotExpertFfn();

    // Bytes allocate_scan() takes for a largest layer of `slots` slots (1,097,728 B per slot at 32 rows); MOE sizes
    // the Expert Cache budget with it before Policy::initial() settles (ARCH § 4.3).
    static std::uint64_t scan_bytes(int slots);
    // The DRAM one set of the prefill shape's flat pick tables takes for a largest layer of `slots` slots, in the
    // Expert Cache budget's unit (free bytes per bank × banks); 0 at max_rows 32 or 0 slots. A Prefill Sweep's
    // W_max − 1 extra sets come out of the budget with the scan outputs (ARCH §§ 4.3, 4.4).
    std::uint64_t prefill_table_bytes(int slots) const;
    // After Policy::initial(), before the ExpertCache constructor, once: the scan outputs for the largest slots[l],
    // the per-layer pick tables and `prefill_sets` sets of the prefill shape's flat tables (one per Prefill Sweep
    // chunk), zero-filled.
    void allocate_scan(std::span<const std::uint16_t> slots, int prefill_sets = 1);

    // Host part (MoE route): writes layer's pick tables on CQ0; R = 32 or max_rows. Each pick's slot is below the
    // layer's slots, each (row, slot) at most once, rows below R, and at R = max_rows at most 6 picks per row;
    // otherwise std::invalid_argument, before any table changes. At max_rows the picks go into table set `set`, and
    // its prefill groups are also kept on the host for the next enqueue() of the layer from that set; at R = 32 only
    // set 0 exists. A set outside the allocated ones is std::out_of_range. Returns the number of host → device writes
    // it made (at R = 32 one per table, mask and weights, whose bytes differ from its last write, 0 to 2; 4 or 0 at
    // max_rows; 0 for a layer without slots).
    int write_picks(int layer, int R, std::span<const HotPick> picks, int set = 0);
    // Device part (MoE hot): only enqueues device work, on the calling (step) thread; at R = 32 the same ops on the
    // same buffers whatever the picks, so DENSE captures it in segment B_L.
    // slots: Coded Form, [1, count, 5760, 272] UINT32 ROW_MAJOR per matrix.
    // x_fp8: bf16 [1, 1, R, 5120] TILE, already FP8-rounded.
    // out: fp32 [1, 1, R, 5120] TILE, preallocated by the caller and overwritten:
    //      row r = sum over r's picks of weight * FFN_slot(x_fp8[r]), in ascending slot order; rows without picks
    //      are 0.
    // set: the table set write_picks wrote (max_rows only; std::out_of_range as there).
    void enqueue(int layer, const SlotTensors& slots, const ttnn::Tensor& x_fp8, ttnn::Tensor& out, int set = 0);
    // write_picks + enqueue, for tests and eager callers.
    void run(
        int layer,
        const SlotTensors& slots,
        const ttnn::Tensor& x_fp8,
        std::span<const HotPick> picks,
        ttnn::Tensor& out);

private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace ttiom
