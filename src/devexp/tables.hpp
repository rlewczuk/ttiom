// SPDX-License-Identifier: Apache-2.0

// The host side of HotExpertFfn's pick tables: checks and table contents, without the device.

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "ttiom/devexp/hot_expert_ffn.hpp"

namespace ttiom::devexp {

inline constexpr int kScanRows = 32;

// Throws std::invalid_argument unless every pick has 0 <= row < R and 0 <= slot < slots, a finite weight, and each
// (row, slot) appears once.
void check_picks(int slots, int R, std::span<const HotPick> picks);

// The 32-row shape's tables of a layer with `slots` slots (ARCH § 3.4): the slot mask, 1 where a pick uses the slot,
// else 0, and per (slot, row) the weight of the row's pick in the slot, else 0, as [slots, 32] (the weight tensor
// [1, slots, 32, 1] broadcasts it over the columns). Checks the picks first.
struct ScanTables {
    std::vector<float> mask;     // [slots]
    std::vector<float> weights;  // [slots, 32]
};
ScanTables scan_tables(int slots, std::span<const HotPick> picks);

// One layer's scan tables as the device holds them, for HotExpertFfn's writes: the mask as bf16 bits, the weights as
// the bytes of the [1, slots, 32, 1] fp32 TILE tensor (per slot one 32 x 32 tile of 16 x 16 faces, the rows'
// weights in column 0, the rest 0). They start as the zero-filled allocation. update() stages the picks' tables and
// says which of the two differ, bit for bit, from what was staged before: only those need a write.
class ScanStage {
public:
    struct Changed {
        bool mask = false, weights = false;
        bool operator==(const Changed&) const = default;
    };
    explicit ScanStage(int slots);
    Changed update(std::span<const HotPick> picks);  // checks the picks first (scan_tables)
    const std::vector<std::uint16_t>& mask_bits() const { return mask_bits_; }
    const std::vector<float>& weight_tiles() const { return tiles_; }

private:
    ScanTables last_;
    std::vector<std::uint16_t> mask_bits_;
    std::vector<float> tiles_;
};

// The prefill shape's grouped rows (ARCH § 5.2): each picked slot's rows, ascending, in groups of at most
// kMaxGroupRows (larger groups split: the GEMM's per-core M stays small), the groups in ascending slot order,
// cut into passes greedily. A pass of n groups pads them to n' x Mg rows: Mg the power of two in [32, 128] that
// holds its largest group, n' the power of two >= n but at most min(slots, 2R / Mg), so a pass holds at most ARCH's
// 2R grouped rows and the programs stay few. mxfp4_matmul's grouped mode takes any group count but reads group g
// from slot select[g], which must be below `slots` (higher indices read outside the slot range): padding groups
// repeat a real group's slot. The n' <= slots bound is kept as the grouping rule, not required by the op.
inline constexpr int kMaxGroupRows = 128;
inline constexpr int kMaxRowPicks = 6;  // per row in the prefill shape: the tables hold that many

struct PrefillPass {
    int groups = 0;      // n', padding groups included
    int group_rows = 0;  // Mg
    // Per grouped row (n' x Mg, group by group): the x row it gathers (0 for padding rows) and its routing weight
    // (0 for padding rows, so their outputs are exactly 0).
    std::vector<std::uint32_t> gather;
    std::vector<float> weights;
    std::vector<std::uint16_t> slots;  // per group; padding groups repeat group 0's slot
    // Per rank k: per grouped row, the out row it adds to when its pick is the row's k-th in this pass by ascending
    // slot, else ops::skip_row. Adding rank 0, 1, ... of pass 0, 1, ... adds each row's picks in ascending slot order.
    std::vector<std::vector<std::uint32_t>> targets;

    int rows() const { return groups * group_rows; }
};
// Checks the picks first, and throws std::invalid_argument for a row with more than kMaxRowPicks picks.
std::vector<PrefillPass> prefill_passes(int slots, int R, std::span<const HotPick> picks);
// The most grouped rows prefill_passes() returns over all passes for R rows of at most kMaxRowPicks picks each: the
// table capacity (n' doubles at most n groups of at most 128 rows: 2 * 128 * (slots + 6R / 128 + 1)).
std::size_t max_prefill_rows(int slots, int R);

}  // namespace ttiom::devexp
