// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "ttiom/engine/backend.hpp"

// The step choice of the request loop (docs/architecture.md § 8.2.5): pure host functions over the running
// requests as lanes, with no Backend.
namespace ttiom::engine::detail {

inline constexpr std::size_t step_rows = 32;  // a 32-row step's rows, and a short prompt's at most

// A prompt's calls (rule 5): its chunks in order, then a short-prompt part of `part` rows (0: none). At
// sessions = 1 every prompt goes in chunks (v1); above, ⌊P / chunk⌋ full chunks, then the tail as a chunk if over
// 32 rows, else as a part. A function of the configuration only (rule 6).
struct PromptSplit {
    std::vector<std::int64_t> chunks;
    std::int64_t part = 0;
};
PromptSplit split_prompt(std::int64_t tokens, std::int64_t chunk_tokens, std::int32_t sessions);

// The lowest free session (rule 3); -1 when every one is used.
std::int32_t lowest_free(const std::vector<bool>& used);

struct ReadyPart {
    PartKind kind;
    std::size_t rows;     // decode 1, score <= 16, prompt <= 32
    std::uint64_t since;  // the step count at which the part became ready
};

// A running request as the chooser sees it: prefilling (its next chunk's length), with a part ready, or neither.
struct Lane {
    std::uint64_t admission;  // increasing in admission order
    std::int64_t chunk = 0;   // > 0: prefilling
    std::optional<ReadyPart> part{};
};

struct StepChoice {
    std::optional<std::size_t> chunk;  // the lane whose chunk runs, or
    std::vector<std::size_t> parts;    // the lanes of a 32-row step, in row order
    bool empty() const { return !chunk && parts.empty(); }
};

// Chooses each next step (rules 1 and 2). Rule 1: while a lane has a part ready and another is prefilling, chunks
// and 32-row steps alternate (a 32-row step first); chunk turns go round-robin in admission order, one chunk a
// turn. Rule 2: parts oldest-ready first (ties in admission order) while their rows fit in 32, stopping at the
// first that does not fit; rows placed score, then prompt, then decode parts, each in admission order.
class StepChooser {
public:
    StepChoice next(std::span<const Lane> lanes);

private:
    enum class Ran : std::uint8_t { nothing, chunk, window };
    Ran last_ = Ran::nothing;
    std::optional<std::uint64_t> last_chunk_;  // the admission of the last chunk's lane
};

}  // namespace ttiom::engine::detail
