// SPDX-License-Identifier: Apache-2.0

#include "add_checks.hpp"

#include <doctest/doctest.h>

#include <cstddef>
#include <cstdint>
#include <iostream>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "drivers.hpp"
#include "engram/testing.hpp"
#include "metrics.hpp"

namespace ttiom::test::engram {

namespace {

using ttiom::test::dense::Golden;
using ttiom::test::dense::Schedule;
using ttiom::test::dense::Shape;

constexpr std::size_t kKey = std::size_t{4} * 5120, kValue = 5120, kGate = 4, kStreamsWidth = std::size_t{4} * 5120;

const char* shape_name(Shape s) {
    switch (s) {
        case Shape::Chunk: return "chunk";
        case Shape::Rows32: return "rows32";
        case Shape::Score16: return "score16";
        case Shape::Decode: return "decode";
    }
    return "?";
}

// The device's and the golden rows of one step shape, concatenated in position order.
struct Bucket {
    std::vector<float> key, value, gate, in;
    std::vector<float> want_key, want_value, want_gate, want_in;
};

void append(std::vector<float>& to, const std::vector<float>& from, std::size_t first, std::size_t count) {
    to.insert(
        to.end(),
        from.begin() + static_cast<std::ptrdiff_t>(first),
        from.begin() + static_cast<std::ptrdiff_t>(first + count));
}

}  // namespace

void check_device_add(Engram& e, const Golden& g, int layer, const Schedule& schedule) {
    e.golden_rows.use(g);
    check_device_add(
        AddRig{
            .stack = e.stack,
            .ref_moe = e.ref_moe,
            .ref_engram = e.ref_engram,
            .stage = e.stage,
            .last_step = [&] { return std::pair{e.golden_rows.start(), e.golden_rows.rows()}; }},
        g,
        layer,
        schedule);
}

void check_device_add(const AddRig& e, const Golden& g, int layer, const Schedule& schedule) {
    e.ref_moe.use(g);
    // Each add at `layer` (eager: PerLayer's point sink), read before the next step overwrites the buffers.
    std::vector<std::int64_t> positions;
    std::vector<float> key, value, gate;
    ttiom::engram::testing::on_add(e.stage, [&](int l, int R) {
        if (l != layer) {
            return;
        }
        const auto [start, rows] = e.last_step();
        const ttiom::engram::testing::Readout r = ttiom::engram::testing::read(e.stage, R, rows);
        for (int i = 0; i < r.rows; ++i) {
            positions.push_back(start + i);
        }
        key.insert(key.end(), r.key.begin(), r.key.end());
        value.insert(value.end(), r.value.begin(), r.value.end());
        gate.insert(gate.end(), r.gate.begin(), r.gate.end());
    });
    ttiom::test::dense::PerLayer run(e.stack, e.ref_moe, e.ref_engram, g, layer);
    if (e.before_step) {
        run.before_step(e.before_step);
    }
    const std::vector<ttiom::test::dense::ProbeKey> keys{{layer, "in"}};
    const ttiom::test::dense::ProbeMap probes = ttiom::test::dense::collect(run, schedule, keys);
    ttiom::engram::testing::on_add(e.stage, {});
    const ttiom::test::dense::Probe& in = probes.at({layer, "in"});
    REQUIRE(in.positions == positions);

    const std::int64_t n = static_cast<std::int64_t>(positions.size());
    const std::vector<float> kv = g.rows(layer, "engram.kv", 0, n).data;
    const std::vector<float> want_gate = g.rows(layer, "engram.gate", 0, n).data;
    const std::vector<float> want_in = g.rows(layer, "in", 0, n).data;
    std::map<Shape, Bucket> buckets;
    for (std::size_t i = 0; i < positions.size(); ++i) {
        const std::int64_t p = positions[i];
        REQUIRE(p == static_cast<std::int64_t>(i));
        if (p < schedule.compare_from) {
            continue;
        }
        Bucket& b = buckets[schedule.shape_at(p)];
        append(b.key, key, i * kKey, kKey);
        append(b.value, value, i * kValue, kValue);
        append(b.gate, gate, i * kGate, kGate);
        append(b.in, in.values.data, i * kStreamsWidth, kStreamsWidth);
        append(b.want_key, kv, i * (kKey + kValue), kKey);
        append(b.want_value, kv, (i * (kKey + kValue)) + kKey, kValue);
        append(b.want_gate, want_gate, i * kGate, kGate);
        append(b.want_in, want_in, i * kStreamsWidth, kStreamsWidth);
    }
    REQUIRE_FALSE(buckets.empty());
    for (const auto& [shape, b] : buckets) {
        const std::string where = g.set() + " L" + std::to_string(layer) + " " + shape_name(shape);
        CAPTURE(where);
        const double key_l2 = ttiom::test::dense::rel_l2(b.key, b.want_key);
        const double value_l2 = ttiom::test::dense::rel_l2(b.value, b.want_value);
        const double gate_abs = ttiom::test::dense::max_abs(b.gate, b.want_gate);
        const ttiom::test::dense::Metrics m = ttiom::test::dense::compare(b.in, b.want_in);
        std::clog << "ENGRAM device add, " << where << " (" << b.gate.size() / kGate << " rows): key rel_l2 " << key_l2
                  << ", value rel_l2 " << value_l2 << ", gate max_abs " << gate_abs << ", in pcc " << m.pcc
                  << " rel_l2 " << m.rel_l2 << "\n";
        CHECK(key_l2 <= kKvRelL2);
        CHECK(value_l2 <= kKvRelL2);
        CHECK(gate_abs <= kGateAbs);
        CHECK(m.pcc >= kInPcc);
        CHECK(m.rel_l2 <= kInRelL2);
        CHECK(m.nonfinite_equal);
    }
}

}  // namespace ttiom::test::engram
