// SPDX-License-Identifier: Apache-2.0

#include "ttiom/devexp/hot_expert_ffn.hpp"

#include <algorithm>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

#include <ttnn/operations/core/compute_kernel/compute_kernel_config.hpp>
#include <ttnn/operations/matmul/matmul.hpp>

#include "devexp/hot_ffn_core.hpp"

namespace ttiom {

namespace {

namespace mt = tt::tt_metal;
using ttnn::DataType;
using ttnn::operations::matmul::MatmulMultiCoreReuseMultiCast1DProgramConfig;
using ttnn::operations::matmul::MatmulProgramConfig;

constexpr std::uint32_t kDim = 5120;
constexpr std::uint32_t kInter = 2304;
constexpr std::uint32_t kTile = 32;
constexpr const char* kName = "HotExpertFfn";

// E2's program config for M = m_tiles tile rows and an output of n_tiles tile columns, per_core_n per core.
MatmulProgramConfig program_config(
    const ttnn::MeshDevice& device, std::uint32_t m_tiles, std::uint32_t n_tiles, std::uint32_t per_core_n) {
    const std::uint32_t cores = n_tiles / per_core_n;
    std::uint32_t cy = std::min(10U, cores);
    while (cores % cy != 0 || cores / cy > 11) {
        --cy;
    }
    const auto grid = device.compute_with_storage_grid_size();
    if (cores / cy > grid.x || cy > grid.y) {
        throw std::runtime_error("HotExpertFfn: the device's core grid is too small for the program config");
    }
    return MatmulMultiCoreReuseMultiCast1DProgramConfig{
        .compute_with_storage_grid_size = mt::CoreCoord(cores / cy, cy),
        .in0_block_w = 8,
        .out_subblock_h = 1,
        .out_subblock_w = 1,
        .out_block_h = 1,
        .out_block_w = per_core_n,
        .per_core_M = m_tiles,
        .per_core_N = per_core_n,
        .fuse_batch = false,
        .fused_activation = std::nullopt,
        .mcast_in0 = true,
        .hop_cores = {}};
}

// The one sparse_matmul call: C++ has no keyword arguments, and transpose_b is its last parameter. The slot tensors
// are W [N, K] (nk), read as the transposed in1 (ARCH § 5.2). A given output is zero-filled by the op before the
// active places are written, so an inactive slot's place is exactly 0 (research/probes.md, probe 1).
void sparse_matmul(
    const ttnn::Tensor& a,
    const ttnn::Tensor& b,
    const ttnn::Tensor& sparsity,
    const MatmulProgramConfig& config,
    bool a_sparse,
    DataType dtype,
    const ttnn::DeviceComputeKernelConfig& compute,
    const ttnn::Tensor& out,
    const std::optional<ttnn::Tensor>& indices = std::nullopt) {
    (void)ttnn::sparse_matmul(
        a,
        b,
        sparsity,
        config,
        /*nnz=*/std::nullopt,
        a_sparse,
        /*is_input_b_sparse=*/true,
        /*memory_config=*/std::nullopt,
        dtype,
        compute,
        /*core_grid=*/std::nullopt,
        /*output_tile=*/std::nullopt,
        out,
        /*global_cb=*/std::nullopt,
        /*sub_device_id=*/std::nullopt,
        indices,
        /*bias=*/std::nullopt,
        /*prefetcher_pipes=*/{},
        /*transpose_b=*/true);
}

// Native Form's GEMMs: sparse_matmul over the TILE slot tensors, E2's program configs per group rows (32 in scan
// mode), LoFi with fp32 accumulation and l1_acc.
class NativeGemms final : public devexp::FfnGemms {
public:
    explicit NativeGemms(ttnn::MeshDevice& d) :
        device_(d),
        compute_(ttnn::init_device_compute_kernel_config(
            d.arch(),
            std::nullopt,
            mt::MathFidelity::LoFi,
            /*default_approx_mode=*/false,
            /*default_fp32_acc=*/true,
            /*default_l1_acc=*/true)) {
        (void)configs(kTile);  // the 32-row configs, so that a too small core grid fails at construction
    }

    void gate_up(
        const devexp::FfnViews& v,
        const SlotTensors& slots,
        const ttnn::Tensor& mask,
        const ttnn::Tensor& x,
        const std::optional<ttnn::Tensor>& indices,
        std::uint32_t group_rows) override {
        const MatmulProgramConfig& config = configs(group_rows).first;
        const bool grouped = indices.has_value();
        sparse_matmul(x, slots.gate, mask, config, grouped, DataType::BFLOAT16, compute_, v.gate_out, indices);
        sparse_matmul(x, slots.up, mask, config, grouped, DataType::BFLOAT16, compute_, v.up_out, indices);
    }

    void down(
        const devexp::FfnViews& v,
        const SlotTensors& slots,
        const ttnn::Tensor& mask,
        const std::optional<ttnn::Tensor>& indices,
        std::uint32_t group_rows) override {
        sparse_matmul(
            v.h, slots.down, mask, configs(group_rows).second, true, DataType::FLOAT32, compute_, v.y, indices);
    }

private:
    // gate/up and down, per group rows.
    const std::pair<MatmulProgramConfig, MatmulProgramConfig>& configs(std::uint32_t group_rows) {
        auto it = configs_.find(group_rows);
        if (it == configs_.end()) {
            it = configs_
                     .emplace(
                         group_rows,
                         std::pair(
                             program_config(device_, group_rows / kTile, kInter / kTile, 1),
                             program_config(device_, group_rows / kTile, kDim / kTile, 2)))
                     .first;
        }
        return it->second;
    }

    ttnn::MeshDevice& device_;
    ttnn::DeviceComputeKernelConfig compute_;
    std::map<std::uint32_t, std::pair<MatmulProgramConfig, MatmulProgramConfig>> configs_;
};

}  // namespace

struct HotExpertFfn::State {
    NativeGemms gemms;
    devexp::HotFfnCore core;

    State(ttnn::MeshDevice& device, int max_rows) : gemms(device), core(device, max_rows, kName, gemms) {}
};

HotExpertFfn::HotExpertFfn(ttnn::MeshDevice& device, int max_rows) :
    state_(std::make_unique<State>(device, max_rows)) {}

HotExpertFfn::~HotExpertFfn() = default;

std::uint64_t HotExpertFfn::scan_bytes(int slots) { return devexp::HotFfnCore::scan_bytes(slots, kName); }

void HotExpertFfn::allocate_scan(std::span<const std::uint16_t> slots) { state_->core.allocate_scan(slots); }

int HotExpertFfn::write_picks(int layer, int R, std::span<const HotPick> picks) {
    return state_->core.write_picks(layer, R, picks);
}

void HotExpertFfn::enqueue(int layer, const SlotTensors& slots, const ttnn::Tensor& x_fp8, ttnn::Tensor& out) {
    if (slots.form != ExpertForm::native) {
        throw std::invalid_argument(
            "HotExpertFfn: layer " + std::to_string(layer) +
            ": slot tensors in Coded Form; HotExpertFfn reads Native Form");
    }
    state_->core.enqueue(layer, slots, x_fp8, out);
}

void HotExpertFfn::run(
    int layer, const SlotTensors& slots, const ttnn::Tensor& x_fp8, std::span<const HotPick> picks, ttnn::Tensor& out) {
    write_picks(layer, devexp::rows_of(x_fp8), picks);
    enqueue(layer, slots, x_fp8, out);
}

}  // namespace ttiom
