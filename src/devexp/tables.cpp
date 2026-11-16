// SPDX-License-Identifier: Apache-2.0

#include "devexp/tables.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>

#include <cmath>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

#include "ttiom/ops/row_write.hpp"

namespace ttiom::devexp {

void check_picks(int slots, int R, std::span<const HotPick> picks) {
    std::set<std::pair<std::int32_t, std::int16_t>> seen;
    for (const HotPick& p : picks) {
        if (p.row < 0 || p.row >= R) {
            throw std::invalid_argument(
                "HotExpertFfn: pick row " + std::to_string(p.row) + " outside [0, " + std::to_string(R) + ")");
        }
        if (p.slot < 0 || p.slot >= slots) {
            throw std::invalid_argument(
                "HotExpertFfn: pick slot " + std::to_string(p.slot) + " outside [0, " + std::to_string(slots) + ")");
        }
        if (!std::isfinite(p.weight)) {
            throw std::invalid_argument("HotExpertFfn: a pick weight is not finite");
        }
        if (!seen.emplace(p.row, p.slot).second) {
            throw std::invalid_argument(
                "HotExpertFfn: row " + std::to_string(p.row) + " picks slot " + std::to_string(p.slot) + " twice");
        }
    }
}

ScanTables scan_tables(int slots, std::span<const HotPick> picks) {
    check_picks(slots, kScanRows, picks);
    ScanTables t{
        std::vector<float>(slots, 0.0F), std::vector<float>(static_cast<std::size_t>(slots) * kScanRows, 0.0F)};
    for (const HotPick& p : picks) {
        t.mask[p.slot] = 1.0F;
        t.weights[static_cast<std::size_t>(p.slot) * kScanRows + p.row] = p.weight;
    }
    return t;
}

namespace {

constexpr std::size_t kTileElems = std::size_t{32} * 32;

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

}  // namespace

ScanStage::ScanStage(int slots) :
    last_(scan_tables(slots, {})),
    mask_bits_(static_cast<std::size_t>(slots), 0),
    tiles_(static_cast<std::size_t>(slots) * kTileElems, 0.0F) {}

ScanStage::Changed ScanStage::update(std::span<const HotPick> picks) {
    ScanTables next = scan_tables(static_cast<int>(mask_bits_.size()), picks);
    const Changed c{.mask = !same_bits(last_.mask, next.mask), .weights = !same_bits(last_.weights, next.weights)};
    if (c.mask) {
        for (std::size_t s = 0; s < mask_bits_.size(); ++s) {
            mask_bits_[s] = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(next.mask[s]) >> 16);  // 0 or 1
        }
    }
    if (c.weights) {
        for (std::size_t s = 0; s < mask_bits_.size(); ++s) {
            for (std::size_t r = 0; r < std::size_t{kScanRows}; ++r) {
                // Rows 0-15 in face 0, 16-31 in face 2 (below it), 16 entries per face row.
                const std::size_t at = (s * kTileElems) + (r < 16 ? 0 : 512) + ((r % 16) * 16);
                tiles_[at] = next.weights[(s * kScanRows) + r];
            }
        }
    }
    last_ = std::move(next);
    return c;
}

namespace {

struct Group {
    std::uint16_t slot;
    std::vector<const HotPick*> picks;  // ascending row
};

int pow2_ceil(int v) { return static_cast<int>(std::bit_ceil(static_cast<unsigned>(v))); }

int group_rows_for(int largest) { return pow2_ceil(std::max(largest, kScanRows)); }

int group_cap(int slots, int R, int group_rows) { return std::min(slots, 2 * R / group_rows); }

PrefillPass make_pass(int slots, int R, const std::vector<const Group*>& groups, int largest) {
    PrefillPass p;
    p.group_rows = group_rows_for(largest);
    const int n = static_cast<int>(groups.size());
    p.groups = std::min(pow2_ceil(n), group_cap(slots, R, p.group_rows));
    const auto rows = static_cast<std::size_t>(p.rows());
    p.gather.assign(rows, 0);
    p.weights.assign(rows, 0.0F);
    p.slots.assign(static_cast<std::size_t>(p.groups), groups.front()->slot);
    std::map<std::int32_t, int> rank;  // the row's picks so far in this pass
    for (int g = 0; g < n; ++g) {
        p.slots[g] = groups[g]->slot;
        for (std::size_t i = 0; i < groups[g]->picks.size(); ++i) {
            const HotPick& pick = *groups[g]->picks[i];
            const std::size_t at = static_cast<std::size_t>(g) * p.group_rows + i;
            p.gather[at] = static_cast<std::uint32_t>(pick.row);
            p.weights[at] = pick.weight;
            const int k = rank[pick.row]++;
            if (k == static_cast<int>(p.targets.size())) {
                p.targets.emplace_back(rows, ops::skip_row);
            }
            p.targets[k][at] = static_cast<std::uint32_t>(pick.row);
        }
    }
    return p;
}

}  // namespace

std::vector<PrefillPass> prefill_passes(int slots, int R, std::span<const HotPick> picks) {
    check_picks(slots, R, picks);
    std::map<std::int16_t, std::vector<const HotPick*>> by_slot;
    std::map<std::int32_t, int> per_row;
    for (const HotPick& p : picks) {
        if (++per_row[p.row] > kMaxRowPicks) {
            throw std::invalid_argument(
                "HotExpertFfn: row " + std::to_string(p.row) + " has more than " + std::to_string(kMaxRowPicks) +
                " picks in the prefill shape");
        }
        by_slot[p.slot].push_back(&p);
    }
    std::vector<Group> groups;
    for (auto& [slot, list] : by_slot) {
        std::sort(list.begin(), list.end(), [](const HotPick* a, const HotPick* b) { return a->row < b->row; });
        for (std::size_t at = 0; at < list.size(); at += kMaxGroupRows) {
            const auto first = list.begin() + static_cast<std::ptrdiff_t>(at);
            const auto last = list.begin() + static_cast<std::ptrdiff_t>(std::min(list.size(), at + kMaxGroupRows));
            groups.push_back({static_cast<std::uint16_t>(slot), {first, last}});
        }
    }
    std::vector<PrefillPass> passes;
    std::vector<const Group*> current;
    int largest = 0;
    for (const Group& g : groups) {
        const int size = static_cast<int>(g.picks.size());
        const int with = std::max(largest, size);
        if (!current.empty() && static_cast<int>(current.size()) + 1 > group_cap(slots, R, group_rows_for(with))) {
            passes.push_back(make_pass(slots, R, current, largest));
            current.clear();
            largest = 0;
        }
        current.push_back(&g);
        largest = std::max(largest, size);
    }
    if (!current.empty()) {
        passes.push_back(make_pass(slots, R, current, largest));
    }
    return passes;
}

std::size_t max_prefill_rows(int slots, int R) {
    return std::size_t{2} * kMaxGroupRows *
           (static_cast<std::size_t>(slots) + kMaxRowPicks * static_cast<std::size_t>(R) / kMaxGroupRows + 1);
}

}  // namespace ttiom::devexp
