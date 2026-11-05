// SPDX-License-Identifier: Apache-2.0

// What DEVEXP's device and model tests share: device tensors of x and out, HotPick to emulation picks, and the
// comparison of a call's output with the emulation's.

#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include <ttnn/tensor/tensor.hpp>

#include "emulation.hpp"
#include "ttiom/devexp/hot_expert_ffn.hpp"

namespace ttiom::test::devexp {

// x [rows, 5120] (bf16-exact values) in a [1, 1, R, 5120] bf16 TILE device tensor, rows past x.size() zero.
ttnn::Tensor device_x(std::span<const float> x, int R);
// A [1, 1, R, 5120] fp32 TILE device tensor holding 7.0 everywhere, so that a test sees what a call overwrote.
ttnn::Tensor device_out(int R);
std::vector<float> to_host(const ttnn::Tensor& t);

// The emulation's picks for HotPicks whose slot s holds experts[s].
std::vector<Pick> emulation_picks(std::span<const HotPick> picks, std::span<const Expert> experts);

struct Compared {
    double pcc = 0, rel_l2 = 0;
};
// Over all values; want's norm must be positive.
Compared compare(std::span<const float> got, std::span<const float> want);
double rel_l2(std::span<const float> got, std::span<const float> want);

}  // namespace ttiom::test::devexp
