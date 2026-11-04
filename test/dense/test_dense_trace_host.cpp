// SPDX-License-Identifier: Apache-2.0

// TRACE on the host: the segment names and order, the replay rule at the shape boundary (R from check_step),
// and TraceStats' sum and print. Expected values come from TRACE's Spec, never from the code under test.

#include <doctest/doctest.h>

#include <cstddef>
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

#include "dense/step_tables.hpp"
#include "dense/trace.hpp"

using ttiom::dense::check_step;
using ttiom::dense::Config;
using ttiom::dense::Logits;
using ttiom::dense::Mode;
using ttiom::dense::replays;
using ttiom::dense::segment_order;
using ttiom::dense::SegmentId;
using ttiom::dense::Step;
using ttiom::dense::TraceStats;

namespace {

constexpr int kVocab = 129'280;
const Config kConfig{.context_length = 4'096, .chunk_tokens = 2'048};

// The shape R check_step gives a step of `rows` rows in `mode` from position 0.
int shape_of(Mode mode, int rows) {
    const std::vector<std::int32_t> tokens(rows, 1);
    return check_step(Step{.mode = mode, .tokens = tokens, .start_pos = 0, .logits = Logits::Last}, 0, kConfig, kVocab);
}

}  // namespace

TEST_CASE("segment_order lists A_0, B_0, …, A_39, B_39, H with those names") {
    std::vector<std::string> expected;
    for (int L = 0; L < 40; ++L) {
        expected.push_back("A_" + std::to_string(L));
        expected.push_back("B_" + std::to_string(L));
    }
    expected.emplace_back("H");
    std::vector<std::string> names;
    for (const SegmentId id : segment_order()) {
        names.push_back(ttiom::dense::name(id));
    }
    CHECK(names == expected);
    CHECK(segment_order().back().kind == SegmentId::Kind::H);
    CHECK(segment_order()[2 * 7 + 1].layer == 7);
}

TEST_CASE("replays: exactly at R = 32 with replay on and no eager mode set") {
    CHECK(replays(shape_of(Mode::Decode, 1), true, false));
    for (int rows = 1; rows <= 16; ++rows) {
        CAPTURE(rows);
        CHECK(replays(shape_of(Mode::Score, rows), true, false));
    }
    for (int rows = 1; rows <= 32; ++rows) {
        CAPTURE(rows);
        CHECK(replays(shape_of(Mode::Prefill, rows), true, false));
    }
    CHECK_FALSE(replays(shape_of(Mode::Prefill, 33), true, false));
    CHECK_FALSE(replays(shape_of(Mode::Prefill, kConfig.chunk_tokens), true, false));
    CHECK_FALSE(replays(shape_of(Mode::Decode, 1), false, false));
    CHECK_FALSE(replays(shape_of(Mode::Decode, 1), true, true));
}

TEST_CASE("TraceStats: total_bytes is the sum; print has one line per segment, the total and the region") {
    TraceStats stats{.bytes = {}, .total_bytes = 0, .region_bytes = std::size_t{128} << 20};
    std::size_t sum = 0;
    for (const SegmentId id : segment_order()) {
        const std::size_t bytes = 4'096 * (static_cast<std::size_t>(id.layer) + 1) + (id.kind == SegmentId::Kind::B);
        stats.add(id, bytes);
        sum += bytes;
    }
    CHECK(stats.bytes.size() == 81);
    CHECK(stats.total_bytes == sum);
    CHECK(ttiom::dense::name(stats.bytes[3].first) == "B_1");

    std::ostringstream out;
    stats.print(out);
    std::vector<std::string> lines;
    std::istringstream in(out.str());
    for (std::string line; std::getline(in, line);) {
        lines.push_back(line);
    }
    REQUIRE(lines.size() == 81 + 2);
    CHECK(lines[0].find("A_0") != std::string::npos);
    CHECK(lines[0].find(" 4096 B") != std::string::npos);
    CHECK(lines[80].find(" H ") != std::string::npos);
    CHECK(lines[81].find("total") != std::string::npos);
    CHECK(lines[81].find(" " + std::to_string(sum) + " B") != std::string::npos);
    CHECK(lines[82].find("region") != std::string::npos);
    CHECK(lines[82].find(" " + std::to_string(std::size_t{128} << 20) + " B") != std::string::npos);

    std::ostringstream summary;
    stats.print_summary(summary);
    CHECK(summary.str().starts_with("dense traces: 81 segments, total " + std::to_string(sum) + " B"));
    CHECK(summary.str().find("largest H " + std::to_string(4'096 * 41) + " B") != std::string::npos);
}
