// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <span>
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
    check(step.start_pos, step.tokens);
    run(step.start_pos, step.tokens, ids);
}

void Hasher::check(std::int64_t start_pos, std::span<const std::int32_t> tokens) const {
    if (start_pos != 0 && start_pos != next_pos_) {
        throw std::invalid_argument(
            "Hasher::hash: start_pos " + std::to_string(start_pos) + ", but the sequence is at " +
            std::to_string(next_pos_));
    }
    const auto& map = tables_.token_map;
    for (const std::int32_t token : tokens) {
        if (token < 0 || static_cast<std::size_t>(token) >= map.size()) {
            throw std::out_of_range(
                "Hasher::hash: token " + std::to_string(token) + " outside the token map's " +
                std::to_string(map.size()));
        }
    }
}

void Hasher::reset() {
    tail_ = {kDead, kDead, kDead};
    next_pos_ = 0;
}

void Hasher::seed(std::int64_t R, std::span<const std::int32_t> tail) {
    if (R < 0 || static_cast<std::int64_t>(tail.size()) != std::min<std::int64_t>(3, R)) {
        throw std::invalid_argument(
            "Hasher::seed: R " + std::to_string(R) + " with " + std::to_string(tail.size()) +
            " tail ids, not min(3, R)");
    }
    check(0, tail);  // the ids only
    std::array<std::int64_t, 3> seeded{kDead, kDead, kDead};
    for (std::size_t i = 0; i < tail.size(); ++i) {  // newest first
        seeded[i] = tables_.token_map[static_cast<std::size_t>(tail[tail.size() - 1 - i])];
    }
    tail_ = seeded;
    next_pos_ = R;
}

void Hasher::run(std::int64_t start_pos, std::span<const std::int32_t> tokens, std::span<std::uint32_t> ids) {
    if (start_pos == 0) {
        tail_ = {kDead, kDead, kDead};
    }
    const auto& map = tables_.token_map;
    const auto pad = static_cast<std::uint64_t>(tables_.pad_id);
    std::uint32_t* out = ids.data();
    for (const std::int32_t token : tokens) {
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
    next_pos_ = start_pos + static_cast<std::int64_t>(tokens.size());
}

SessionHashers::SessionHashers(const HashTables& tables) {
    hashers_.reserve(kSessions);
    for (int s = 0; s < kSessions; ++s) {
        hashers_.emplace_back(tables);
    }
}

std::vector<std::uint32_t> SessionHashers::hash(const dense::Step& step) {
    std::vector<std::uint32_t> ids(step.tokens.size() * kTables * kColumns);
    hash(step, ids);
    return ids;
}

void SessionHashers::hash(const dense::Step& step, std::span<std::uint32_t> ids) {
    if (step.sessions.empty() && step.positions.empty() && step.modes.empty()) {
        hashers_[0].hash(step, ids);
        return;
    }
    const std::size_t n = step.tokens.size();
    if (ids.size() != n * kTables * kColumns) {
        throw std::invalid_argument("SessionHashers::hash: ids must hold tokens × 2 × 24 values");
    }
    if (step.sessions.size() != n || step.positions.size() != n || step.modes.size() != n) {
        throw std::invalid_argument(
            "SessionHashers::hash: sessions, positions and modes must have the step's " + std::to_string(n) + " rows");
    }
    // Pass 1, every check before any change: each Session's rows are one run (so at most kSessions runs).
    struct Run {
        int session;
        std::size_t first, rows;
    };
    std::array<Run, kSessions> runs{};
    std::size_t count = 0;
    std::array<bool, kSessions> seen{};
    // Built only where it is thrown: a step allocates nothing.
    const auto session = [](int s) { return "SessionHashers::hash: session " + std::to_string(s); };
    for (std::size_t r = 0; r < n; ++r) {
        const int s = step.sessions[r];
        const std::int64_t p = step.positions[r];
        if (s < 0 || s >= kSessions) {
            throw std::out_of_range(
                "SessionHashers::hash: row " + std::to_string(r) + "'s session " + std::to_string(s) +
                " outside 0 .. " + std::to_string(kSessions - 1));
        }
        if (r > 0 && step.sessions[r - 1] == s) {
            if (p != step.positions[r - 1] + 1) {
                throw std::invalid_argument(
                    session(s) + ": position " + std::to_string(p) + ", expected " +
                    std::to_string(step.positions[r - 1] + 1));
            }
            ++runs[count - 1].rows;
            continue;
        }
        if (seen[s]) {
            throw std::invalid_argument(session(s) + ": rows not contiguous (again at row " + std::to_string(r) + ")");
        }
        seen[s] = true;
        const std::int64_t next = hashers_[s].next_position();
        if (p != 0 && p != next) {
            throw std::invalid_argument(
                session(s) + ": position " + std::to_string(p) + ", expected " + std::to_string(next) + " or 0");
        }
        runs[count++] = Run{s, r, 1};
    }
    for (std::size_t i = 0; i < count; ++i) {
        const Run& run = runs[i];
        hashers_[run.session].check(step.positions[run.first], step.tokens.subspan(run.first, run.rows));
    }
    // Pass 2: each run is one Hasher pass, straight into its rows' ids.
    for (std::size_t i = 0; i < count; ++i) {
        const Run& run = runs[i];
        hashers_[run.session].run(
            step.positions[run.first],
            step.tokens.subspan(run.first, run.rows),
            ids.subspan(run.first * kTables * kColumns, run.rows * kTables * kColumns));
    }
}

void SessionHashers::reset(int session) {
    if (session < 0 || session >= kSessions) {
        throw std::out_of_range(
            "SessionHashers::reset: session " + std::to_string(session) + " outside 0 .. " +
            std::to_string(kSessions - 1));
    }
    hashers_[static_cast<std::size_t>(session)].reset();
}

void SessionHashers::seed(int session, std::int64_t R, std::span<const std::int32_t> tail) {
    if (session < 0 || session >= kSessions) {
        throw std::out_of_range(
            "SessionHashers::seed: session " + std::to_string(session) + " outside 0 .. " +
            std::to_string(kSessions - 1));
    }
    hashers_[static_cast<std::size_t>(session)].seed(R, tail);
}

}  // namespace ttiom::engram
