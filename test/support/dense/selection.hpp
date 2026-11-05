// SPDX-License-Identifier: Apache-2.0
//
// The golden selections dense-fast, dense-full and dense-long: descriptors of what
// the dense tests run (sets, modes, layers, step schedules); nothing is run here.

#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace ttiom::test::dense {

// Step shapes: a prefill chunk (chunk_tokens rows), Prefill of 32 rows, Score of 16, Decode of 1.
enum class Shape : std::uint8_t { Chunk, Rows32, Score16, Decode };
// REF's modes `per-layer` and `forced` (docs/REFDATA.md § The modes).
enum class RefMode : std::uint8_t { PerLayer, Forced };
std::string_view name(RefMode);

// Positions [begin, end) run in steps of one shape.
struct Segment {
    Shape shape;
    std::int64_t begin, end;
};
struct PlannedStep {
    Shape shape;
    std::int64_t start, rows;
};
// Segments contiguous from 0; positions >= compare_from are compared.
struct Schedule {
    std::vector<Segment> segments;
    std::int64_t compare_from;
    std::vector<PlannedStep> steps(int chunk_tokens = 2048) const;
    // The shape of the segment holding position `pos`; throws std::out_of_range outside [0, segments.back().end).
    Shape shape_at(std::int64_t pos) const;
};
// One golden set in one mode; ref_set names the set whose REF report gives the floor.
// golden_routed: the set holds the routed output at every layer and position.
struct Run {
    std::string set, ref_set;
    RefMode mode;
    std::vector<int> layers;
    std::vector<Schedule> schedules;
    bool golden_routed;
};
// label: the ctest label of the tests that run it.
struct Selection {
    std::string name, label;
    std::vector<Run> runs;
};

const Selection& dense_fast();
const Selection& dense_full();
const Selection& dense_long();
// "dense-fast", "dense-full" or "dense-long"; throws std::runtime_error otherwise.
const Selection& selection(std::string_view name);

}  // namespace ttiom::test::dense
