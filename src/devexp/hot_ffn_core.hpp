// SPDX-License-Identifier: Apache-2.0

// What HotExpertFfn (Native Form) and CodedHotExpertFfn (Coded Form) share (docs/architecture.md § 5.5): the
// buffers and their views, the pick tables, the prefill passes with their gather and back-scatter, the elementwise
// chain between the GEMMs and the slot sum. Each class gives its GEMMs through FfnGemms and checks its form itself.

#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>

#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "ttiom/cache/expert_cache.hpp"
#include "ttiom/devexp/hot_expert_ffn.hpp"

namespace ttiom::devexp {

// The FFN's buffers seen at one pass's shape [1, n, M, ...] (the 32-row shape: n = S, M = 32): gate and up as the
// gate and up GEMMs write them and the elementwise ops read them; gate32 and up32, their fp32 copies, over y's first
// pages, which the down GEMM writes only after they are consumed; h; y. gate_out and up_out are Native Form's: the
// same memory as gate and up at sparse_matmul's scan output shape [1, 1, 1, S, 32, 2304] (in grouped passes, gate
// and up themselves).
struct FfnViews {
    ttnn::Tensor gate_out, up_out, gate, up, gate32, up32, h, y;
};

// One form's GEMMs of the chain. Scan mode (no indices): every slot of slots against all of x, the mask [1, 1, 1, S]
// bf16 selecting the active ones; inactive slots' places must come out exactly +0. Grouped mode: group g of x
// [1, n, Mg, K] against slot indices[g] ([1, 1, 1, n] UINT16). group_rows is Mg, 32 in scan mode.
class FfnGemms {
public:
    virtual ~FfnGemms() = default;
    // x [1, 1, 32, 5120] (scan) or [1, n, Mg, 5120] (grouped) into v.gate and v.up, bf16.
    virtual void gate_up(
        const FfnViews& v,
        const SlotTensors& slots,
        const ttnn::Tensor& mask,
        const ttnn::Tensor& x,
        const std::optional<ttnn::Tensor>& indices,
        std::uint32_t group_rows) = 0;
    // v.h, per slot or group, into v.y, fp32.
    virtual void down(
        const FfnViews& v,
        const SlotTensors& slots,
        const ttnn::Tensor& mask,
        const std::optional<ttnn::Tensor>& indices,
        std::uint32_t group_rows) = 0;
};

// HotExpertFfn's contract (include/ttiom/devexp/hot_expert_ffn.hpp) but the form check, with gemms' GEMMs; errors
// name `name`, the public class. gemms outlives the core.
class HotFfnCore {
public:
    HotFfnCore(ttnn::MeshDevice& device, int max_rows, std::string name, FfnGemms& gemms);
    HotFfnCore(const HotFfnCore&) = delete;
    HotFfnCore& operator=(const HotFfnCore&) = delete;
    ~HotFfnCore();

    // 1,097,728 B per slot: gate, up and h bf16 and y fp32, [1, slots, 32, N] each.
    static std::uint64_t scan_bytes(int slots, std::string_view name);
    void allocate_scan(std::span<const std::uint16_t> slots);
    int write_picks(int layer, int R, std::span<const HotPick> picks);
    void enqueue(int layer, const SlotTensors& slots, const ttnn::Tensor& x_fp8, ttnn::Tensor& out);

private:
    struct State;
    std::unique_ptr<State> state_;
};

// x_fp8's row count R for write_picks in run(): its dim 2, or 0 for a tensor not of rank 4 (enqueue then refuses it).
int rows_of(const ttnn::Tensor& x_fp8);

}  // namespace ttiom::devexp
