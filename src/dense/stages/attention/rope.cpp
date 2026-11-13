// SPDX-License-Identifier: Apache-2.0

#include "dense/stages/attention/rope.hpp"

#include <algorithm>
#include <functional>
#include <utility>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <string>

#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/slice/slice.hpp>
#include <ttnn/operations/embedding/embedding.hpp>
#include <ttnn/operations/experimental/slice_write/slice_write.hpp>
#include <ttnn/operations/experimental/transformer/rotary_embedding_llama/rotary_embedding_llama.hpp>

#include "dense/hc.hpp"
#include "dense/stages/attention/common.hpp"

namespace ttiom::dense::attn {

std::array<float, kRopeDim / 2> rope_freqs(const ModelArgs& args, RopeKind kind) {
    const bool yarn = kind == RopeKind::Compressed;
    const double base = yarn ? args.compress_rope_theta : args.rope_theta;
    constexpr int dim = kRopeDim;
    std::array<float, dim / 2> freqs{};
    for (int i = 0; i < dim / 2; ++i) {
        // torch: base ** (arange(0, dim, 2, fp32) / dim) in fp32, then 1.0 / it.
        const float exponent = static_cast<float>(2 * i) / static_cast<float>(dim);
        const auto power = static_cast<float>(std::pow(base, static_cast<double>(exponent)));
        freqs[i] = 1.0f / power;
    }
    if (!yarn) {
        return freqs;
    }
    // The YaRN band from dim `low` to `high`, computed in double as model.py's Python floats.
    const auto corrected = [&](double rotations) {
        return dim * std::log(args.original_seq_len / (rotations * 2 * std::numbers::pi)) / (2 * std::log(base));
    };
    const double low = std::max(std::floor(corrected(args.beta_fast)), 0.0);
    const double high = std::min(std::ceil(corrected(args.beta_slow)), static_cast<double>(dim - 1));
    const auto span = static_cast<float>(std::max(high - low, 1e-3));
    const auto factor = static_cast<float>(args.rope_factor);
    for (int i = 0; i < dim / 2; ++i) {
        const float ramp = std::clamp((static_cast<float>(i) - static_cast<float>(low)) / span, 0.0f, 1.0f);
        const float smooth = 1.0f - ramp;
        freqs[i] = (freqs[i] / factor * (1.0f - smooth)) + (freqs[i] * smooth);
    }
    return freqs;
}

std::vector<bfloat16> rope_table(
    const ModelArgs& args, RopeKind kind, bool sine, std::int64_t first_pos, std::int64_t count) {
    const auto freqs = rope_freqs(args, kind);
    std::vector<bfloat16> table(static_cast<std::size_t>(count) * kRopeDim);
    for (std::int64_t r = 0; r < count; ++r) {
        const auto pos = static_cast<float>(first_pos + r);  // exact below 2^24
        bfloat16* row = &table[static_cast<std::size_t>(r) * kRopeDim];
        for (std::size_t i = 0; i < kRopeDim / 2; ++i) {
            const auto angle = static_cast<double>(pos * freqs[i]);  // torch.outer in fp32
            const auto v = static_cast<float>(sine ? std::sin(angle) : std::cos(angle));
            row[2 * i] = row[(2 * i) + 1] = bfloat16(v);  // bfloat16(float) rounds to nearest even
        }
    }
    return table;
}

namespace {

ttnn::Tensor& shared(StageEnv& env, const std::string& name, const std::function<ttnn::Tensor()>& make) {
    auto it = env.shared.find(name);
    if (it == env.shared.end()) {
        it = env.shared.emplace(name, make()).first;
    }
    return it->second;
}

}  // namespace

RopeTables rope_tables(StageEnv& env, RopeKind kind) {
    const std::string prefix = kind == RopeKind::Window ? "attn.rope.window." : "attn.rope.compressed.";
    const std::int64_t n = env.layers.context_length();
    const ttnn::Shape shape({static_cast<std::uint32_t>(n), kRopeDim});
    const auto table = [&](bool sine) {
        return [&, sine] {
            return upload(env.device, rope_table(env.args, kind, sine, 0, n), shape, ttnn::DataType::BFLOAT16);
        };
    };
    return {.cos = shared(env, prefix + "cos", table(false)), .sin = shared(env, prefix + "sin", table(true))};
}

std::vector<bfloat16> trans_matrix(bool inverse) {
    constexpr int n = 32;
    std::vector<bfloat16> m(std::size_t{n} * n, bfloat16(0.0f));
    for (int i = 0; i < n; i += 2) {
        const float sign = inverse ? -1.0f : 1.0f;
        m[(static_cast<std::size_t>(i) * n) + i + 1] = bfloat16(sign);
        m[(static_cast<std::size_t>(i + 1) * n) + i] = bfloat16(-sign);
    }
    return m;
}

ttnn::Tensor trans_mat(StageEnv& env, bool inverse) {
    return shared(env, inverse ? "attn.rope.trans_mat_inv" : "attn.rope.trans_mat", [&] {
        return upload(
            env.device,
            trans_matrix(inverse),
            ttnn::Shape({1, 1, 32, 32}),
            ttnn::DataType::BFLOAT16,
            ttnn::Layout::TILE);
    });
}

void gather_cos_sin(const RopeTables& tables, const ttnn::Tensor& pos, ttnn::Tensor& cos, ttnn::Tensor& sin) {
    for (auto [table, out] : {std::pair{&tables.cos, &cos}, std::pair{&tables.sin, &sin}}) {
        ttnn::embedding(
            pos,
            *table,
            std::nullopt,
            ttnn::Layout::TILE,
            ttnn::prim::EmbeddingsType::GENERIC,
            std::nullopt,
            std::nullopt,
            *out);
    }
}

RopeScratch rope_scratch(ttnn::MeshDevice& device, std::uint32_t heads, std::uint32_t R) {
    if (R == 32) {
        return {};
    }
    return {
        .rot = ttnn::zeros(
            ttnn::Shape({1, heads, R, kRopeDim}),
            ttnn::DataType::BFLOAT16,
            ttnn::Layout::TILE,
            std::ref(device),
            tt::tt_metal::MemoryConfig{})};
}

void rope(
    const ttnn::Tensor& x,
    const ttnn::Tensor& cos,
    const ttnn::Tensor& sin,
    const ttnn::Tensor& trans_mat,
    const RopeScratch& scratch) {
    constexpr std::uint32_t kRow = 1024;  // bf16 values per 2,048-B page: one tile
    const auto& shape = x.logical_shape();
    const std::uint32_t groups = shape[1] * shape[2] / 32;  // tile rows
    const std::uint32_t tiles = shape[3] / 32;              // tile columns per head
    constexpr std::uint32_t rope_tiles = kRopeDim / 32;
    const auto rows = [&](const ttnn::Tensor& t, std::uint32_t n) {
        return hc::page_view(t, ttnn::Shape({1, groups, n, kRow}), 0, ttnn::Layout::ROW_MAJOR);
    };
    const ttsl::SmallVector<std::uint32_t> begin{0, 0, tiles - rope_tiles, 0}, end{1, groups, tiles, kRow};
    const ttsl::SmallVector<std::uint32_t> step{1, 1, 1, 1};
    ttnn::Tensor rot, rot_rows;  // rot_rows: the transient slice, which rot views
    if (scratch.rot) {
        ttnn::slice(rows(x, tiles), begin, end, step, std::nullopt, rows(*scratch.rot, rope_tiles));
        rot = *scratch.rot;
    } else {  // a fresh interleaved tensor in x's memory (DRAM or L1): its page 0 is in bank 0, as page_view needs
        rot_rows = ttnn::slice(rows(x, tiles), begin, end, step);
        rot = hc::page_view(rot_rows, ttnn::Shape({1, shape[1], shape[2], kRopeDim}));
    }
    const ttnn::Tensor rotated = ttnn::experimental::rotary_embedding_llama(
        rot, cos, sin, trans_mat, false, std::nullopt, compute_config(tt::tt_metal::MathFidelity::HiFi4));
    ttnn::Tensor out = rows(x, tiles);
    ttnn::experimental::slice_write(rows(rotated, rope_tiles), out, begin, end, step);
}

}  // namespace ttiom::dense::attn
