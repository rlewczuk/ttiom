// SPDX-License-Identifier: Apache-2.0

#include "dense/trace.hpp"

#include <algorithm>
#include <exception>
#include <format>
#include <stdexcept>

#include <tt-metalium/distributed.hpp>
#include <tt-metalium/mesh_device.hpp>

#include "dense/memory_report.hpp"

namespace ttiom::dense {

namespace {

const ttnn::QueueId kCq0{0};

double mib(std::size_t bytes) { return static_cast<double>(bytes) / 1048576.0; }

std::size_t index(SegmentId id) {
    switch (id.kind) {
        case SegmentId::Kind::A: return std::size_t{2} * static_cast<std::size_t>(id.layer);
        case SegmentId::Kind::B: return (std::size_t{2} * static_cast<std::size_t>(id.layer)) + 1;
        case SegmentId::Kind::H: return std::size_t{2} * kLayers;
    }
    return 0;
}

}  // namespace

std::string name(SegmentId id) {
    switch (id.kind) {
        case SegmentId::Kind::A: return "A_" + std::to_string(id.layer);
        case SegmentId::Kind::B: return "B_" + std::to_string(id.layer);
        case SegmentId::Kind::H: return "H";
    }
    return {};
}

std::array<SegmentId, kSegments> segment_order() {
    std::array<SegmentId, kSegments> order{};
    for (int L = 0; L < kLayers; ++L) {
        order[index({.kind = SegmentId::Kind::A, .layer = L})] = {.kind = SegmentId::Kind::A, .layer = L};
        order[index({.kind = SegmentId::Kind::B, .layer = L})] = {.kind = SegmentId::Kind::B, .layer = L};
    }
    order[index({.kind = SegmentId::Kind::H, .layer = kLayers})] = {.kind = SegmentId::Kind::H, .layer = kLayers};
    return order;
}

bool replays(int R, bool replay_on, bool eager_set) { return R == kDecodeRows && replay_on && !eager_set; }

void TraceStats::add(SegmentId id, std::size_t n) {
    bytes.emplace_back(id, n);
    total_bytes += n;
}

void TraceStats::print(std::ostream& out) const {
    for (const auto& [id, n] : bytes) {
        out << std::format("dense trace: {:<6} {:>12} B {:>9.3f} MiB\n", name(id), n, mib(n));
    }
    out << std::format("dense trace: {:<6} {:>12} B {:>9.3f} MiB\n", "total", total_bytes, mib(total_bytes));
    out << std::format("dense trace: {:<6} {:>12} B {:>9.3f} MiB\n", "region", region_bytes, mib(region_bytes));
}

void TraceStats::print_summary(std::ostream& out) const {
    const auto largest =
        std::max_element(bytes.begin(), bytes.end(), [](const auto& a, const auto& b) { return a.second < b.second; });
    out << std::format(
        "dense traces: {} segments, total {} B ({:.1f} MiB), region {} B ({:.1f} MiB)",
        bytes.size(),
        total_bytes,
        mib(total_bytes),
        region_bytes,
        mib(region_bytes));
    if (largest != bytes.end()) {
        out << std::format(", largest {} {} B", name(largest->first), largest->second);
    }
    out << '\n';
}

Traces::~Traces() { release_all(); }

void Traces::release_all() noexcept {
    if (ids_.empty()) {
        return;
    }
    // No non-blocking replay may be in flight when its trace buffer goes.
    try {
        tt::tt_metal::distributed::Finish(device_.mesh_command_queue(0));
    } catch (const std::exception&) {  // NOLINT(bugprone-empty-catch): a destructor; the device is reset after
    }
    for (const ttnn::MeshTraceId id : ids_) {
        try {
            ttnn::operations::trace::release_trace(&device_, id);
        } catch (const std::exception&) {  // NOLINT(bugprone-empty-catch): release what can be released
        }
    }
    ids_.clear();
}

void Traces::capture(const std::function<void(SegmentId)>& run) {
    namespace trace = ttnn::operations::trace;
    release_all();
    stats_ = TraceStats{.bytes = {}, .total_bytes = 0, .region_bytes = trace_region_bytes(device_)};
    ids_.reserve(kSegments);
    // Every segment's programs are compiled before the first capture: a program first made after a capture
    // would be allocated after it, and a bottom-up buffer it owns would lie in that capture's transients.
    for (const SegmentId id : segment_order()) {
        run(id);
    }
    for (const SegmentId id : segment_order()) {
        const std::size_t before = device_.get_trace_buffers_size();
        const ttnn::MeshTraceId trace_id = trace::begin_trace_capture(&device_, kCq0);
        try {
            run(id);
        } catch (...) {
            // Leave capture mode if tt-metal still can; the original error is what matters.
            try {
                trace::end_trace_capture(&device_, trace_id, kCq0);
            } catch (const std::exception&) {  // NOLINT(bugprone-empty-catch): rethrown below
            }
            ids_.push_back(trace_id);
            release_all();
            throw;
        }
        try {
            trace::end_trace_capture(&device_, trace_id, kCq0);
        } catch (const std::exception& e) {
            // On a region overflow tt-metal throws after recording the end, so CQ0 has left capture mode and
            // get_trace_buffers_size() already holds this capture.
            const std::size_t total = device_.get_trace_buffers_size();
            ids_.push_back(trace_id);
            release_all();
            if (total <= stats_.region_bytes) {
                throw;  // not the region: tt-metal's own error
            }
            throw std::runtime_error(std::format(
                "LayerStack: the trace of segment {} ({} B) brings the captures to {} B, past the trace region of "
                "{} B; raise device.trace_region_mib ({})",
                name(id),
                total - before,
                total,
                stats_.region_bytes,
                e.what()));
        }
        ids_.push_back(trace_id);
        stats_.add(id, device_.get_trace_buffers_size() - before);
    }
}

void Traces::replay(SegmentId id) {
    ttnn::operations::trace::execute_trace(&device_, ids_.at(index(id)), kCq0, /*blocking=*/false);
}

}  // namespace ttiom::dense
