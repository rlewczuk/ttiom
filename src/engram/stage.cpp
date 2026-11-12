// SPDX-License-Identifier: Apache-2.0

#include "engram/stage.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/buffer.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/concat/concat.hpp>
#include <ttnn/operations/data_movement/copy/copy.hpp>
#include <ttnn/operations/data_movement/slice/slice.hpp>
#include <ttnn/operations/data_movement/tilize_with_val_padding/tilize_with_val_padding.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/operations/eltwise/ternary/ternary.hpp>
#include <ttnn/operations/eltwise/unary/unary.hpp>
#include <ttnn/operations/matmul/matmul.hpp>
#include <ttnn/operations/reduction/generic/generic_reductions.hpp>
#include <ttnn/tensor/tensor_ops.hpp>

#include "dense/embedding.hpp"
#include "dense/model_args.hpp"
#include "dense/stages/compute_config.hpp"
#include "dense/step_tables.hpp"
#include "engram/lookup_source.hpp"
#include "ttiom/loader/device_pack.hpp"
#include "ttiom/loader/model_dir.hpp"
#include "ttiom/ops/rounding.hpp"

namespace ttiom::engram {

namespace {

constexpr std::uint32_t kRowWidth = 6144;  // (max_ngram_size − 1) · n_heads · head_dim: 24 rows of 256
constexpr std::size_t kRowBytes = std::size_t{kRowWidth} * sizeof(bfloat16);
constexpr std::uint32_t kStreams = 4;  // hc_mult
constexpr std::uint32_t kDim = 5120;
constexpr std::uint32_t kKvWidth = (kStreams + 1) * kDim;
constexpr float kClamp = 1e-6f;  // model.py's clamp_value

ttnn::Tensor zeros(
    ttnn::MeshDevice& device, std::uint32_t R, std::uint32_t width, ttnn::DataType dtype, ttnn::Layout layout) {
    return ttnn::zeros(ttnn::Shape({1, 1, R, width}), dtype, layout, std::ref(device), tt::tt_metal::MemoryConfig{});
}

// Columns [c, c + width) of t [1,1,R,W]: a transient copy.
ttnn::Tensor columns(const ttnn::Tensor& t, std::uint32_t c, std::uint32_t width) {
    const auto R = t.logical_shape()[-2];
    return ttnn::slice(
        t,
        ttsl::SmallVector<std::uint32_t>{0, 0, 0, c},
        ttsl::SmallVector<std::uint32_t>{1, 1, R, c + width},
        ttsl::SmallVector<std::uint32_t>{1, 1, 1, 1});
}

// Row r of t [1,1,H,W].
ttnn::Tensor row(const ttnn::Tensor& t, std::uint32_t r) {
    const auto W = t.logical_shape()[-1];
    return ttnn::slice(
        t,
        ttsl::SmallVector<std::uint32_t>{0, 0, r, 0},
        ttsl::SmallVector<std::uint32_t>{1, 1, r + 1, W},
        ttsl::SmallVector<std::uint32_t>{1, 1, 1, 1});
}

std::vector<float> to_floats(const ttnn::Tensor& t) {
    const std::vector<bfloat16> v = t.to_vector<bfloat16>();
    std::vector<float> out(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) {
        out[i] = static_cast<float>(v[i]);
    }
    return out;
}

}  // namespace

namespace detail {

Shape& State::shape(int R) { return const_cast<Shape&>(std::as_const(*this).shape(R)); }

const Shape& State::shape(int R) const {
    for (const auto& s : shapes) {
        if (s->R == R) {
            return *s;
        }
    }
    throw std::out_of_range("EngramStage: no buffers for a shape of " + std::to_string(R) + " rows");
}

}  // namespace detail

EngramStage::EngramStage(RowSource& source) : source_(source), state_(std::make_unique<detail::State>()) {}

namespace {
std::unique_ptr<detail::LookupSource> lookup_source(const EngramFile& file, const Config& config) {
    return std::make_unique<detail::LookupSource>(file, config);
}
}  // namespace

EngramStage::EngramStage(const EngramFile& file, const Config& config) :
    owned_(lookup_source(file, config)),
    source_(*owned_),
    lookup_(&static_cast<detail::LookupSource&>(*owned_).lookup()),
    state_(std::make_unique<detail::State>()) {
    state_->breakdown = config.breakdown;
}

const Timings& EngramStage::timings() const {
    static const Timings kZero{};
    return lookup_ != nullptr ? lookup_->timings() : kZero;
}

EngramStage::~EngramStage() = default;

void EngramStage::prepare(const ttiom::dense::Context& ctx) {
    detail::State& st = *state_;
    const auto args = ttiom::dense::ModelArgs::parse(
        ctx.model_dir.device_pack().metadata().get<std::string>("ttiom-pack.config.inference"));
    if (args.dim != static_cast<int>(kDim) || args.hc_mult != static_cast<int>(kStreams)) {
        throw std::invalid_argument("EngramStage: a model other than dim 5120 with 4 streams");
    }
    st.device = &ctx.device;
    st.chunk_tokens = ctx.chunk_tokens;
    st.eps = static_cast<float>(args.norm_eps);
    for (const int L : args.engram_layer_ids) {
        const std::string prefix = "layers." + std::to_string(L) + ".engram.";
        detail::Weights w{.wkv = ctx.upload(prefix + "wkv.weight"), .qk = ttnn::Tensor()};
        // bf16 × bf16 is exact in fp32, so the product does not depend on the device's multiply fidelity.
        const std::vector<float> q = to_floats(ctx.upload(prefix + "q_weight"));
        const std::vector<float> k = to_floats(ctx.upload(prefix + "k_weight"));
        if (q.size() != std::size_t{kStreams} * kDim || k.size() != q.size()) {
            throw std::invalid_argument("EngramStage: " + prefix + "q_weight or k_weight is not [4, 5120]");
        }
        std::vector<float> qk(q.size());
        for (std::size_t i = 0; i < q.size(); ++i) {
            qk[i] = q[i] * k[i];
        }
        const tt::tt_metal::TensorSpec spec(
            ttnn::Shape({1, 1, kStreams, kDim}),
            tt::tt_metal::TensorLayout(
                ttnn::DataType::FLOAT32, tt::tt_metal::PageConfig(ttnn::Layout::TILE), tt::tt_metal::MemoryConfig{}));
        w.qk = ttnn::Tensor::from_vector(std::move(qk), spec, &ctx.device);
        st.layers.emplace(L, std::move(w));
    }
    for (const int R : {ctx.decode_rows, ctx.chunk_tokens}) {
        if (!st.shapes.empty() && st.shapes.back()->R == R) {
            continue;
        }
        auto s = std::make_unique<detail::Shape>();
        s->R = R;
        const auto r = static_cast<std::uint32_t>(R);
        for (const auto& [L, w] : st.layers) {
            s->staging.emplace(L, zeros(ctx.device, r, kRowWidth, ttnn::DataType::BFLOAT16, ttnn::Layout::ROW_MAJOR));
            s->staged_rows.emplace(L, 0);
        }
        s->kv = zeros(ctx.device, r, kKvWidth, ttnn::DataType::BFLOAT16, ttnn::Layout::TILE);
        s->gate = zeros(ctx.device, r, kStreams, ttnn::DataType::FLOAT32, ttnn::Layout::TILE);
        s->k32 = zeros(ctx.device, r, kDim, ttnn::DataType::FLOAT32, ttnn::Layout::TILE);
        s->product = zeros(ctx.device, r, kDim, ttnn::DataType::FLOAT32, ttnn::Layout::TILE);
        st.shapes.push_back(std::move(s));
    }
    st.zeros.assign(static_cast<std::size_t>(std::max(ctx.decode_rows, ctx.chunk_tokens)) * kRowBytes, std::byte{0});
}

void EngramStage::begin(const ttiom::dense::Step& step) {
    const perf::Scope s(state_->breakdown, perf::Part::engram);
    source_.begin(step);
}

void EngramStage::upload(const ttiom::dense::Step& step, int layer) {
    detail::State& st = *state_;
    const int rows = static_cast<int>(step.tokens.size());
    detail::Shape& s = st.shape(ttiom::dense::step_shape(rows, st.chunk_tokens));  // the R add gets
    ttnn::Tensor& staging = s.staging.at(layer);
    const std::span<const bfloat16> src = [&] {
        const perf::Scope wait(st.breakdown, perf::Part::engram);
        return source_.wait(layer);
    }();
    if (src.size() != static_cast<std::size_t>(rows) * kRowWidth) {
        throw std::invalid_argument(
            "EngramStage::upload: layer " + std::to_string(layer) + " rows hold " + std::to_string(src.size()) +
            " values, not " + std::to_string(rows) + " × 6144");
    }
    // The writes copy their bytes into CQ0's issue queue; the stack's blocking staging readback after segment A_L
    // comes before the next begin in any case, so `src` outlives them.
    auto& queue = st.device->mesh_command_queue(0);
    const auto* bytes = reinterpret_cast<const std::byte*>(src.data());
    int& staged = s.staged_rows.at(layer);
    const perf::Scope write(st.breakdown, perf::Part::sync);
    const std::vector<ttiom::dense::E0Region> regions = ttiom::dense::e0_regions(staged, rows);
    perf::count_writes(st.breakdown, perf::Write::e, regions.size());
    for (const ttiom::dense::E0Region& r : regions) {
        const std::byte* from = r.zero ? st.zeros.data() : bytes + (static_cast<std::size_t>(r.first_row) * kRowBytes);
        ttnn::copy_to_device(
            queue,
            from,
            staging,
            tt::tt_metal::BufferRegion(r.first_row * kRowBytes, static_cast<std::size_t>(r.rows) * kRowBytes));
    }
    staged = rows;
}

void EngramStage::add(int layer, ttnn::Tensor& streams) {
    detail::State& st = *state_;
    const auto R = static_cast<int>(streams.logical_shape()[-2]);
    detail::Shape& s = st.shape(R);
    const detail::Weights& w = st.layers.at(layer);

    // Every op that takes an output tensor gets a preallocated one (ARCH § 4.3); the transients are the outputs of
    // the ops that take none: the tilize, slices, the per-stream sums (then worked on in place) and the concat.
    {
        const ttnn::Tensor x = ttnn::tilize_with_zero_padding(s.staging.at(layer));
        ttiom::ops::round_fp8_e4m3(x, x);
        ttnn::linear(
            x,
            w.wkv,
            std::nullopt,
            false,
            false,
            std::nullopt,
            ttnn::DataType::BFLOAT16,
            std::nullopt,
            std::nullopt,
            ttiom::dense::matmul_config(tt::tt_metal::MathFidelity::LoFi),
            std::nullopt,
            std::nullopt,
            s.kv);
    }

    // model.py 355-360, per (row, stream), in fp32: every binary op has fp32 operands only (a bf16 operand next to
    // an fp32 one makes the fp32 one TF32, ffn_add.cpp's note), so key and value are cast first.
    const ttnn::Tensor& k = s.k32;
    const ttnn::Tensor& p = s.product;
    // rsqrt(sum / 5120 + eps) in place, as hc::rms_scale computes it.
    const auto rms_scale = [&](const ttnn::Tensor& ss) {
        ttnn::multiply(ss, 1.0f / static_cast<float>(kDim), std::nullopt, std::nullopt, ss);
        ttnn::add(ss, st.eps, std::nullopt, std::nullopt, ss);
        ttnn::rsqrt(ss, false, std::nullopt, ss);
    };
    const float inv_sqrt_dim = 1.0f / std::sqrt(static_cast<float>(kDim));
    std::vector<ttnn::Tensor> h;  // the streams' slices, turned into the outputs in place
    std::vector<ttnn::Tensor> gates;
    h.reserve(kStreams);
    gates.reserve(kStreams);
    for (std::uint32_t j = 0; j < kStreams; ++j) {
        h.push_back(columns(streams, j * kDim, kDim));
        ttnn::typecast(columns(s.kv, j * kDim, kDim), ttnn::DataType::FLOAT32, std::nullopt, k);
        ttnn::multiply(h[j], k, std::nullopt, std::nullopt, p);
        ttnn::multiply(p, row(w.qk, j), std::nullopt, std::nullopt, p);
        const ttnn::Tensor d = ttnn::sum(p, -1, true);
        ttnn::multiply(h[j], h[j], std::nullopt, std::nullopt, p);
        const ttnn::Tensor sh = ttnn::sum(p, -1, true);
        ttnn::multiply(k, k, std::nullopt, std::nullopt, p);
        const ttnn::Tensor sk = ttnn::sum(p, -1, true);
        rms_scale(sh);
        rms_scale(sk);
        ttnn::multiply(d, sh, std::nullopt, std::nullopt, d);
        ttnn::multiply(d, sk, std::nullopt, std::nullopt, d);
        ttnn::multiply(d, inv_sqrt_dim, std::nullopt, std::nullopt, d);
        // sigmoid(copysign(sqrt(max(|d|, 1e-6)), d)); sign(0) = 0 gives sigmoid(0) at d = 0 exactly.
        ttnn::abs(d, std::nullopt, sh);
        ttnn::relu_min(sh, kClamp, std::nullopt, sh);
        ttnn::sqrt(sh, false, std::nullopt, sh);
        ttnn::sign(d, std::nullopt, d);
        ttnn::multiply(d, sh, std::nullopt, std::nullopt, d);
        ttnn::sigmoid(
            d,
            static_cast<int>(ttnn::operations::unary::VecMode::RC),
            ttnn::operations::unary::SigmoidMode::ACCURATE,
            std::nullopt,
            d);
        gates.push_back(d);
    }
    ttnn::copy(ttnn::concat(gates, -1), s.gate);

    ttnn::typecast(columns(s.kv, kStreams * kDim, kDim), ttnn::DataType::FLOAT32, std::nullopt, k);
    for (std::uint32_t j = 0; j < kStreams; ++j) {
        ttnn::addcmul(h[j], k, gates[j], 1.0f, std::nullopt, h[j]);
    }
    gates.clear();
    ttnn::copy(ttnn::concat(h, -1), streams);

    if (st.on_add) {
        if (st.device->mesh_command_queue(0).trace_id().has_value()) {
            throw std::logic_error("EngramStage::add: testing::on_add is set while a trace is being captured");
        }
        st.on_add(layer, R);
    }
}

}  // namespace ttiom::engram
