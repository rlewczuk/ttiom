// SPDX-License-Identifier: Apache-2.0

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "ttiom/engram/lookup.hpp"

namespace ttiom::engram {

namespace {
constexpr int kNgram = 4;  // max n-gram size: the token and 3 lookbacks
constexpr int kHeads = kColumns / (kNgram - 1);
}  // namespace

Hasher::Hasher(const HashTables& tables) : tables_(tables) {}

std::vector<std::uint32_t> Hasher::hash(const dense::Step& step) {
    std::vector<std::uint32_t> ids(step.tokens.size() * kTables * kColumns);
    hash(step, ids);
    return ids;
}

void Hasher::hash(const dense::Step& step, std::span<std::uint32_t> ids) {
    if (ids.size() != step.tokens.size() * kTables * kColumns) {
        throw std::invalid_argument("Hasher::hash: ids must hold tokens × 2 × 24 values");
    }
    if (step.start_pos != 0 && step.start_pos != next_pos_) {
        throw std::invalid_argument(
            "Hasher::hash: start_pos " + std::to_string(step.start_pos) + ", but the sequence is at " +
            std::to_string(next_pos_));
    }
    const auto& map = tables_.token_map;
    for (const std::int32_t token : step.tokens) {
        if (token < 0 || static_cast<std::size_t>(token) >= map.size()) {
            throw std::out_of_range(
                "Hasher::hash: token " + std::to_string(token) + " outside the token map's " +
                std::to_string(map.size()));
        }
    }
    if (step.start_pos == 0) {
        tail_ = {kDead, kDead, kDead};
    }
    const auto pad = static_cast<std::uint64_t>(tables_.pad_id);
    std::uint32_t* out = ids.data();
    for (const std::int32_t token : step.tokens) {
        const std::int64_t current = map[static_cast<std::size_t>(token)];
        // Once a lookback passes the sequence start, it and every longer one take the pad id (engram.py 175-178).
        std::uint64_t grams[kNgram];
        bool blocked = false;
        for (int j = 0; j < kNgram; ++j) {
            const std::int64_t id = j == 0 ? current : tail_[j - 1];
            blocked = blocked || id == kDead;
            grams[j] = blocked ? pad : static_cast<std::uint64_t>(id);
        }
        for (const auto& t : tables_.tables) {
            // Unsigned wraparound equals engram.py's int64 products: its multipliers keep them below 2^63.
            std::uint64_t h = grams[0] * static_cast<std::uint64_t>(t.multipliers[0]);
            for (int j = 1; j < kNgram; ++j) {
                h ^= grams[j] * static_cast<std::uint64_t>(t.multipliers[j]);
                for (int head = 0; head < kHeads; ++head) {
                    const int c = (j - 1) * kHeads + head;
                    *out++ = static_cast<std::uint32_t>(
                        h % static_cast<std::uint64_t>(t.primes[c]) + static_cast<std::uint64_t>(t.offsets[c]));
                }
            }
        }
        tail_ = {current, tail_[0], tail_[1]};
    }
    next_pos_ = step.start_pos + static_cast<std::int64_t>(step.tokens.size());
}

}  // namespace ttiom::engram
