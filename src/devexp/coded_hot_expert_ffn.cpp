// SPDX-License-Identifier: Apache-2.0

#include "ttiom/devexp/coded_hot_expert_ffn.hpp"

#include <optional>
#include <stdexcept>
#include <string>

#include "devexp/hot_ffn_core.hpp"
#include "ttiom/ops/mxfp4_matmul.hpp"

namespace ttiom {

namespace {

constexpr const char* kName = "CodedHotExpertFfn";

// Coded Form's GEMMs: mxfp4_matmul over the UINT32 page tensors. Scan selects the active slots by the layer's mask
// (inactive places +0 on every call); grouped mode by the pass's group indices, padding groups included (their zero
// rows and weights make their rows 0). mxfp4_matmul's config is fixed, so group_rows is not needed.
class CodedGemms final : public devexp::FfnGemms {
public:
    void gate_up(
        const devexp::FfnViews& v,
        const SlotTensors& slots,
        const ttnn::Tensor& mask,
        const ttnn::Tensor& x,
        const std::optional<ttnn::Tensor>& indices,
        std::uint32_t /*group_rows*/) override {
        const ops::Mxfp4Mode mode = indices ? ops::Mxfp4Mode::grouped : ops::Mxfp4Mode::scan;
        const ttnn::Tensor& select = indices ? *indices : mask;
        ops::mxfp4_matmul(mode, x, slots.gate, select, v.gate);
        ops::mxfp4_matmul(mode, x, slots.up, select, v.up);
    }

    void down(
        const devexp::FfnViews& v,
        const SlotTensors& slots,
        const ttnn::Tensor& mask,
        const std::optional<ttnn::Tensor>& indices,
        std::uint32_t /*group_rows*/) override {
        ops::mxfp4_matmul(
            indices ? ops::Mxfp4Mode::grouped : ops::Mxfp4Mode::scan, v.h, slots.down, indices ? *indices : mask, v.y);
    }
};

}  // namespace

struct CodedHotExpertFfn::State {
    CodedGemms gemms;
    devexp::HotFfnCore core;

    State(ttnn::MeshDevice& device, int max_rows) : core(device, max_rows, kName, gemms) {}
};

CodedHotExpertFfn::CodedHotExpertFfn(ttnn::MeshDevice& device, int max_rows) :
    state_(std::make_unique<State>(device, max_rows)) {}

CodedHotExpertFfn::~CodedHotExpertFfn() = default;

std::uint64_t CodedHotExpertFfn::scan_bytes(int slots) { return devexp::HotFfnCore::scan_bytes(slots, kName); }

void CodedHotExpertFfn::allocate_scan(std::span<const std::uint16_t> slots) { state_->core.allocate_scan(slots); }

int CodedHotExpertFfn::write_picks(int layer, int R, std::span<const HotPick> picks) {
    return state_->core.write_picks(layer, R, picks);
}

void CodedHotExpertFfn::enqueue(int layer, const SlotTensors& slots, const ttnn::Tensor& x_fp8, ttnn::Tensor& out) {
    if (slots.form != ExpertForm::coded) {
        throw std::invalid_argument(
            "CodedHotExpertFfn: layer " + std::to_string(layer) +
            ": slot tensors in Native Form; CodedHotExpertFfn reads Coded Form");
    }
    state_->core.enqueue(layer, slots, x_fp8, out);
}

void CodedHotExpertFfn::run(
    int layer, const SlotTensors& slots, const ttnn::Tensor& x_fp8, std::span<const HotPick> picks, ttnn::Tensor& out) {
    write_picks(layer, devexp::rows_of(x_fp8), picks);
    enqueue(layer, slots, x_fp8, out);
}

}  // namespace ttiom
