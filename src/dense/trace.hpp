// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

#include <ttnn/device.hpp>
#include <ttnn/operations/trace.hpp>

namespace ttiom::dense {

// One Traced Segment of the 32-row step (docs/architecture.md § 6.1): A_L and B_L per layer, then H.
struct SegmentId {
    enum class Kind : std::uint8_t { A, B, H } kind;
    int layer;  // H: kLayers
};

inline constexpr int kLayers = 40;                   // the backbone layers LayerStack opens, two segments each
inline constexpr int kDecodeRows = 32;               // the step shape the segments are traced and replayed at
inline constexpr int kSegments = (2 * kLayers) + 1;  // A_L and B_L per layer, then H

std::string name(SegmentId);                       // "A_0", "B_0", …, "B_39", "H"
std::array<SegmentId, kSegments> segment_order();  // A_0, B_0, A_1, …, B_39, H: the step order

// Whether a step of shape R replays its segments: R == 32, replay on and no eager mode set.
bool replays(int R, bool replay_on, bool eager_set);

struct TraceStats {
    std::vector<std::pair<SegmentId, std::size_t>> bytes;  // capture size per segment, in segment_order()
    std::size_t total_bytes = 0, region_bytes = 0;

    void add(SegmentId, std::size_t bytes);   // appends and adds to total_bytes
    void print(std::ostream&) const;          // one line per segment, then the total and the region
    void print_summary(std::ostream&) const;  // open's line: count, total, region, the largest segment
};

// The 81 captures of a LayerStack, made once by capture() and released by the destructor.
class Traces {
public:
    explicit Traces(ttnn::MeshDevice& device) : device_(device) {}
    Traces(const Traces&) = delete;
    Traces& operator=(const Traces&) = delete;
    ~Traces();  // waits for CQ0, then releases each capture

    // run(id) eagerly for every segment in segment_order(), then again for each inside a capture on CQ0 (all
    // warm-ups before the first capture: docs/architecture.md § 4.3 item 5). A capture
    // past the trace region throws std::runtime_error naming the segment, the sizes and device.trace_region_mib,
    // after releasing every capture made.
    void capture(const std::function<void(SegmentId)>& run);
    void replay(SegmentId);  // execute_trace on CQ0, non-blocking; throws std::out_of_range before capture()
    const TraceStats& stats() const { return stats_; }
    const std::vector<ttnn::MeshTraceId>& ids() const { return ids_; }  // in segment_order()

private:
    void release_all() noexcept;

    ttnn::MeshDevice& device_;
    std::vector<ttnn::MeshTraceId> ids_;  // segment_order() index: A_L 2L, B_L 2L + 1, H 80
    TraceStats stats_;
};

}  // namespace ttiom::dense
