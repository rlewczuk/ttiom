// SPDX-License-Identifier: Apache-2.0

#include "padding_hooks.hpp"

#include <ttnn/operations/eltwise/binary/binary.hpp>

#include <optional>
#include <utility>

namespace ttiom::test::dense {

namespace {

using ttiom::dense::Context;
using ttiom::dense::MoeDeviceInput;
using ttiom::dense::MoeInput;

ttnn::Tensor& junk_of(std::map<std::uint32_t, HostRows>& junk, std::uint32_t R) { return junk.at(R).tensor; }

// x - x: +0 for every finite x, in place, so the captured adds keep their buffer.
void zero(std::map<std::uint32_t, HostRows>& junk) {
    for (auto& [R, rows] : junk) {
        ttnn::subtract(rows.tensor, rows.tensor, std::nullopt, std::nullopt, rows.tensor);
    }
}

}  // namespace

PaddingMoeHook::PaddingMoeHook(CallLog& log, ttiom::dense::MoeHook& inner) : RecordingMoeHook(log, &inner) {}

void PaddingMoeHook::prepare(const Context& ctx) {
    RecordingMoeHook::prepare(ctx);
    junk_ = per_shape(ctx, kDim);
}

void PaddingMoeHook::route(const MoeInput& in) {
    if (on_route_) {
        on_route_(in);
    }
    RecordingMoeHook::route(in);
}

void PaddingMoeHook::combine(const MoeDeviceInput& in, ttnn::Tensor& out) {
    RecordingMoeHook::combine(in, out);
    ttnn::add(out, junk_of(junk_, out.logical_shape()[-2]), std::nullopt, std::nullopt, out);
}

ttnn::Tensor& PaddingMoeHook::junk(int R) { return junk_of(junk_, static_cast<std::uint32_t>(R)); }

void PaddingMoeHook::on_route(std::function<void(const MoeInput&)> f) { on_route_ = std::move(f); }

void PaddingMoeHook::clear() {
    zero(junk_);
    on_route_ = nullptr;
}

PaddingEngramHook::PaddingEngramHook(CallLog& log, ttiom::dense::EngramHook& inner) :
    RecordingEngramHook(log, &inner) {}

void PaddingEngramHook::prepare(const Context& ctx) {
    RecordingEngramHook::prepare(ctx);
    junk_ = per_shape(ctx, kHc * kDim);
}

void PaddingEngramHook::add(int layer, ttnn::Tensor& streams) {
    RecordingEngramHook::add(layer, streams);
    ttnn::add(streams, junk_of(junk_, streams.logical_shape()[-2]), std::nullopt, std::nullopt, streams);
}

ttnn::Tensor& PaddingEngramHook::junk(int R) { return junk_of(junk_, static_cast<std::uint32_t>(R)); }

void PaddingEngramHook::clear() { zero(junk_); }

}  // namespace ttiom::test::dense
