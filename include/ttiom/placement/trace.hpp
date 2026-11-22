// SPDX-License-Identifier: Apache-2.0

// The routing trace (docs/formats.md § Routing trace): TraceRecorder writes it
// from the engine, TraceReader reads it for tests and tools.

#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "ttiom/placement/config.hpp"
#include "ttiom/placement/policy.hpp"

namespace ttiom::placement {

struct TraceClock {
    std::function<std::uint64_t()> unix_ns;    // the header's start_unix_ns
    std::function<std::uint64_t()> steady_ns;  // tick t_ns, counted from the open
    static TraceClock real();
};

struct TraceDims {  // the header's layers and experts, and the picks per token a step record holds
    std::uint16_t layers, experts, picks;
};

// Buffered: records reach the file at 1 MiB, at flush() and at destruction.
// After a write error it warns once on std::cerr and drops the rest.
class TraceRecorder {
public:
    ~TraceRecorder();
    TraceRecorder(const TraceRecorder&) = delete;
    TraceRecorder& operator=(const TraceRecorder&) = delete;

    // One step and layer. Throws std::invalid_argument unless experts and weights
    // hold tokens x picks values, on_device and tiers as many or none, and the per-row
    // spans tokens values each or none (none: flag bit 2 clear; no tiers: bit 3 clear).
    void step(const LayerStep&, const LayerTiming&);
    // One tick with its Results, hints and decisions; `session` is the request
    // number the tick belongs to (docs/formats.md § Tick record). The Host tick
    // record (type 3) with the rest of the Tick and Decisions follows it.
    void tick(const Tick&, const Decisions&, std::uint32_t session);
    void flush();

private:
    friend std::unique_ptr<TraceRecorder> open_trace(const Config&, TraceDims, TraceClock);
    TraceRecorder(int fd, std::filesystem::path path, TraceDims dims, TraceClock clock);
    void host_tick(const Tick&, const Decisions&);
    void append(const std::vector<std::uint8_t>& record);

    int fd_;
    std::filesystem::path path_;
    TraceDims dims_;
    TraceClock clock_;
    std::uint64_t start_ns_ = 0;
    std::vector<std::uint8_t> buffer_;
    bool failed_ = false;
};

// Creates placement.trace, replacing any old file, and writes its header. Null
// when placement.trace is empty, or with a warning when the file cannot be opened.
std::unique_ptr<TraceRecorder> open_trace(const Config&, TraceDims, TraceClock clock = TraceClock::real());

struct TraceHeader {
    std::uint16_t major, minor;
    std::uint32_t header_bytes;
    std::uint64_t start_unix_ns;
    std::uint16_t layers, experts;
    std::string model, writer;
};

struct StepRecord {  // owns what a LayerStep views
    std::uint32_t session;
    Phase phase;
    std::uint64_t pos;
    std::uint32_t tokens;
    std::uint16_t layer;
    std::uint16_t k;
    std::uint8_t flags;  // bit 0: on_device, bit 1: timings, bit 2: per-row arrays, bit 3: tiers (2.1) present
    LayerTiming timing;  // quiet NaNs when flag bit 1 is clear
    std::vector<Expert> experts;
    std::vector<float> weights;
    std::vector<std::uint8_t> on_device;  // empty when flag bit 0 is clear
    std::vector<std::uint32_t> sessions;  // these three: empty when flag bit 2 is clear
    std::vector<std::uint64_t> positions;
    std::vector<Phase> phases;
    std::vector<Tier> tiers;  // empty when flag bit 3 is clear
    LayerStep view() const;
};

struct TickRecord {  // owns what a Tick views; the Host tick record that follows it is merged in
    Phase phase;
    std::uint64_t t_ns;
    std::uint32_t session;
    std::uint32_t tokens;
    std::vector<Result> results;
    std::vector<Hint> hints;
    Decisions decisions;  // prefetch ids 0 without a Host tick record (2.0)
    bool host = false;    // a Host tick record followed (2.1)
    std::vector<ExpertRef> transients;
    std::array<std::uint64_t, 3> queued{};
    std::vector<double> drive_rate_bps;
    Tick view() const;
};

using TraceRecord = std::variant<StepRecord, TickRecord>;

// Streams a trace record by record. Throws std::runtime_error naming the path
// when the file cannot be opened, or its magic, major version (1 or 2) or header is wrong.
class TraceReader {
public:
    explicit TraceReader(const std::filesystem::path&);
    const TraceHeader& header() const { return header_; }
    // The next step or tick record, skipping unknown types and Host tick records
    // that follow no tick record; nullopt at the end of the file or at the first
    // invalid record. A tick record's invalid Host tick record ends the trace
    // after that tick.
    std::optional<TraceRecord> next();
    // After next() returned nullopt: the trace did not end cleanly (a truncated
    // last record, a zero-filled tail or a corrupt size).
    bool truncated() const { return truncated_; }

private:
    // Reads the Host tick record right after t into it, if one is there. false: it is invalid (truncated, too small
    // for its counts, or a prefetch count other than the tick's).
    bool merge_host(TickRecord& t);

    std::filesystem::path path_;
    std::ifstream in_;
    std::uint64_t size_ = 0;
    std::uint64_t offset_ = 0;
    TraceHeader header_{};
    bool truncated_ = false;
    bool done_ = false;
};

}  // namespace ttiom::placement
