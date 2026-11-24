// SPDX-License-Identifier: Apache-2.0

#include "sweep_hooks.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <functional>
#include <optional>
#include <stdexcept>

#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>

namespace ttiom::test::dense {

namespace {

using ttiom::dense::MoeDeviceInput;
using ttiom::dense::MoeInput;
using ttiom::dense::Step;

constexpr std::size_t kWidth = kDim;

ttnn::Tensor fp32_zeros(ttnn::MeshDevice& device, std::uint32_t R, std::uint32_t width) {
    return ttnn::zeros(
        ttnn::Shape({1, 1, R, width}),
        ttnn::DataType::FLOAT32,
        ttnn::Layout::TILE,
        std::ref(device),
        tt::tt_metal::MemoryConfig{});
}

std::int64_t position(const Step& step, int row) {
    return step.positions.empty() ? step.start_pos + row : step.positions[static_cast<std::size_t>(row)];
}

std::uint32_t shape_of(std::size_t rows, int chunk_tokens) {
    return rows <= 32 ? 32 : static_cast<std::uint32_t>(chunk_tokens);
}

std::uint64_t fnv(std::span<const bfloat16> row) {
    std::uint64_t h = 1469598103934665603ULL;
    for (const bfloat16 v : row) {
        std::uint16_t b = 0;
        std::memcpy(&b, &v, sizeof b);
        h = (h ^ b) * 1099511628211ULL;
    }
    return h;
}

}  // namespace

std::string to_string(const SweepCall& c) {
    return std::string(1, c.hook) + " " + c.phase + " L" + std::to_string(c.layer) + " chunk " +
           std::to_string(c.chunk) + "/" + std::to_string(c.chunks) + " first_row " + std::to_string(c.first_row) +
           " rows " + std::to_string(c.rows);
}

std::vector<SweepCall> expected_sweep_calls(int n, int R) {
    constexpr int kLayers = 40;
    const int W = (n + R - 1) / R;
    const auto rows_of = [&](int c) { return std::min(R, n - (c * R)); };
    std::vector<SweepCall> out{{'E', "begin"}, {'M', "begin"}};
    const auto host = [&](const char* phase, int layer, int c) {
        out.push_back({'M', phase, layer, c, W, c * R, rows_of(c)});
    };
    const auto device = [&](const char* phase, int layer, int c) { out.push_back({'M', phase, layer, c, 1, 0, -1}); };
    for (int L = 0; L < kLayers; ++L) {
        if (W == 1) {
            if (is_engram_layer(L)) {
                out.push_back({'E', "upload", L, 0, 1, 0, n});
            }
            if (L > 0) {
                device("combine", L - 1, 0);
            }
            if (is_engram_layer(L)) {
                out.push_back({'E', "add", L, 0, 1, 0, -1});
            }
            host("route", L, 0);
            device("hot", L, 0);
            host("cold", L, 0);
            continue;
        }
        for (int c = 0; c < W; ++c) {
            if (L > 0) {
                host("cold_sum", L - 1, c);
            }
            if (is_engram_layer(L)) {
                out.push_back({'E', "upload_rows", L, 0, 1, c * R, rows_of(c)});
            }
            if (L > 0) {
                device("combine", L - 1, c);
            }
            if (is_engram_layer(L)) {
                out.push_back({'E', "add", L, 0, 1, 0, -1});
            }
            host("route", L, c);
        }
        for (int c = 0; c < W; ++c) {
            device("hot", L, c);
        }
        host("cold", L, W - 1);
    }
    if (W > 1) {
        host("cold_sum", kLayers - 1, W - 1);
    }
    device("combine", kLayers - 1, W - 1);
    out.push_back({'E', "end"});
    out.push_back({'M', "end"});
    return out;
}

std::string first_call_difference(std::span<const SweepCall> got, std::span<const SweepCall> want) {
    const std::size_t n = std::min(got.size(), want.size());
    for (std::size_t i = 0; i < n; ++i) {
        if (!(got[i] == want[i])) {
            return "call " + std::to_string(i) + ": got " + to_string(got[i]) + ", want " + to_string(want[i]);
        }
    }
    if (got.size() != want.size()) {
        return std::to_string(got.size()) + " calls, want " + std::to_string(want.size()) +
               "; first extra or missing: " + to_string(got.size() > n ? got[n] : want[n]);
    }
    return "";
}

void SweepMoeHook::prepare(const ttiom::dense::Context& ctx) {
    chunk_tokens_ = ctx.chunk_tokens;
    sweep_tokens = ctx.sweep_tokens;
    const int chunks = std::max(1, ctx.sweep_tokens / ctx.chunk_tokens);
    for (const int R : {ctx.decode_rows, ctx.chunk_tokens}) {
        const auto r = static_cast<std::uint32_t>(R);
        if (hot_.contains(r)) {
            continue;
        }
        for (int c = 0; c < (R == ctx.chunk_tokens ? chunks : 1); ++c) {
            hot_[r].push_back(fp32_zeros(ctx.device, r, kWidth));
        }
    }
    cold_ = per_shape(ctx, kDim);
    cold_rows_.assign(static_cast<std::size_t>(chunks), {});
}

void SweepMoeHook::begin(const Step& step) {
    calls.push_back({'M', "begin"});
    R_ = shape_of(step.tokens.size(), chunk_tokens_);
}

void SweepMoeHook::end(const Step&) { calls.push_back({'M', "end"}); }

void SweepMoeHook::route(const MoeInput& in) {
    calls.push_back({'M', "route", in.layer, in.chunk, in.chunks, in.first_row, in.rows});
    const std::span<const bfloat16> x = in.x_host();
    std::vector<float>& cold = cold_rows_.at(static_cast<std::size_t>(in.chunk));
    cold.resize(static_cast<std::size_t>(in.rows) * kWidth);
    for (int r = 0; r < in.rows; ++r) {
        const auto row = x.subspan(static_cast<std::size_t>(r) * kWidth, kWidth);
        const int at = in.first_row + r;
        const int session = in.step.sessions.empty() ? 0 : in.step.sessions[static_cast<std::size_t>(at)];
        x_hashes[{in.layer, session, position(in.step, at)}] = fnv(row);
        for (std::size_t j = 0; j < kWidth; ++j) {
            cold[(static_cast<std::size_t>(r) * kWidth) + j] = 0.125f * static_cast<float>(row[j]);
        }
    }
}

void SweepMoeHook::hot(const MoeDeviceInput& in) {
    calls.push_back({'M', "hot", in.layer, in.chunk, 1, 0, -1});
    const std::uint32_t R = in.x_fp8.logical_shape()[-2];
    ttnn::typecast(in.x_fp8, ttnn::DataType::FLOAT32, std::nullopt, hot_.at(R).at(static_cast<std::size_t>(in.chunk)));
}

void SweepMoeHook::write_cold(int chunk, int rows) {
    std::vector<float> host = cold_rows_.at(static_cast<std::size_t>(chunk));
    host.resize(static_cast<std::size_t>(rows) * kWidth);
    write_rows(cold_.at(R_), keep_, std::move(host));
}

void SweepMoeHook::cold(const MoeInput& in) {
    calls.push_back({'M', "cold", in.layer, in.chunk, in.chunks, in.first_row, in.rows});
    if (in.chunks == 1) {
        write_cold(0, in.rows);
    }
}

void SweepMoeHook::cold_sum(const MoeInput& in) {
    calls.push_back({'M', "cold_sum", in.layer, in.chunk, in.chunks, in.first_row, in.rows});
    if (!in.picks.empty() || in.x_host) {
        throw std::logic_error("SweepMoeHook::cold_sum: DENSE passed picks or x rows");
    }
    write_cold(in.chunk, in.rows);
}

void SweepMoeHook::combine(const MoeDeviceInput& in, ttnn::Tensor& out) {
    calls.push_back({'M', "combine", in.layer, in.chunk, 1, 0, -1});
    const std::uint32_t R = out.logical_shape()[-2];
    ttnn::add(hot_.at(R).at(static_cast<std::size_t>(in.chunk)), cold_.at(R).tensor, std::nullopt, std::nullopt, out);
}

void SweepEngramHook::prepare(const ttiom::dense::Context& ctx) {
    chunk_tokens_ = ctx.chunk_tokens;
    delta_ = per_shape(ctx, kHc * kDim);
}

void SweepEngramHook::begin(const Step&) {
    if (log != nullptr) {
        log->push_back({'E', "begin"});
    }
}

void SweepEngramHook::end(const Step&) {
    if (log != nullptr) {
        log->push_back({'E', "end"});
    }
}

void SweepEngramHook::upload(const Step& step, int layer) {
    const auto n = static_cast<int>(step.tokens.size());
    if (log != nullptr) {
        log->push_back({'E', "upload", layer, 0, 1, 0, n});
    }
    write(step, layer, 0, n);
}

void SweepEngramHook::upload_rows(const Step& step, int layer, int first_row, int rows) {
    if (log != nullptr) {
        log->push_back({'E', "upload_rows", layer, 0, 1, first_row, rows});
    }
    write(step, layer, first_row, rows);
}

// Row r's delta: a function of (layer, position, column) only, small against the streams, exact in fp32.
void SweepEngramHook::write(const Step& step, int layer, int first_row, int rows) {
    const std::size_t width = std::size_t{kHc} * kDim;
    std::vector<float> host(static_cast<std::size_t>(rows) * width);
    for (int r = 0; r < rows; ++r) {
        const std::int64_t p = position(step, first_row + r);
        for (std::size_t j = 0; j < width; ++j) {
            const auto v =
                static_cast<int>(((p * 131) + (static_cast<std::int64_t>(j) * 7) + (std::int64_t{layer} * 17)) % 251);
            host[(static_cast<std::size_t>(r) * width) + j] = static_cast<float>(v - 125) / 1'024.0f;
        }
    }
    write_rows(delta_.at(shape_of(step.tokens.size(), chunk_tokens_)), keep_, std::move(host));
}

void SweepEngramHook::add(int layer, ttnn::Tensor& streams) {
    if (log != nullptr) {
        log->push_back({'E', "add", layer, 0, 1, 0, -1});
    }
    ttnn::add(streams, delta_.at(streams.logical_shape()[-2]).tensor, std::nullopt, std::nullopt, streams);
}

}  // namespace ttiom::test::dense
