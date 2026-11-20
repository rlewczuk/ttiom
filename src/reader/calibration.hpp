// SPDX-License-Identifier: Apache-2.0

// The reader calibration (docs/architecture.md § 10.4, decision 9; docs/engine.md § Reader calibration): the sweep of
// one drive, the choice of its depth, the latency table, the drive key and the file `.ttiom-reader-calibration.json`.
// Internal; `ttiom --calibrate-reader`, the Reader and the host tests include it.

#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <nlohmann/json.hpp>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "ttiom/loader/io.hpp"
#include "ttiom/reader/reader.hpp"

namespace ttiom {
class ModelDir;
}

namespace ttiom::reader::calibration {

// One MXFP4 record, the smallest and the largest IQ2_XS Host Pack slot (decision 9). kChoiceBytes chooses the depth.
inline constexpr std::array<std::uint64_t, 3> kSizes = {18'800'640, 9'125'888, 11'337'728};
inline constexpr std::array<int, 5> kDepths = {1, 2, 4, 8, 16};
inline constexpr std::uint64_t kChoiceBytes = 18'800'640;
inline constexpr std::string_view kFileName = ".ttiom-reader-calibration.json";

struct Point {
    std::uint64_t bytes = 0;
    int depth = 0;
    double rate_bps = 0, p50_ms = 0, p99_ms = 0;
};

struct Latency {
    std::uint64_t bytes = 0;
    double p50_ms = 0;  // at queue depth 1
};

struct Choice {
    int depth = 0;
    double rate_bps = 0;
    std::vector<Latency> latency;  // ascending bytes
};

struct Key {
    std::string model, serial;
};

struct Entry {
    std::string model, serial, disk;  // disk is informative: entries match by model and serial
    int depth = 0;
    double rate_bps = 0;
    std::vector<Latency> latency;
    std::vector<Point> points;
    double seconds = 0;
    std::string time, ttiom;  // UTC ISO 8601; the `ttiom --version` line
};

// Per size (one larger than the file is skipped) and depth: `depth` threads of back-to-back preads of `bytes` at
// uniform random 4 KiB-aligned offsets for `seconds`; reads ending after the window are dropped. Rate = the kept
// bytes ÷ seconds, p50/p99 nearest-rank over the kept reads' latencies. on_point after each point.
std::vector<Point> sweep(
    const io::DirectReader&,
    std::span<const std::uint64_t> sizes,
    std::span<const int> depths,
    double seconds,
    const std::function<void(const Point&)>& on_point = {});

// The shallowest depth whose rate at key_bytes (else the largest swept size) is >= 90 % of that size's peak, its
// rate, and the p50 of the shallowest depth per size.
Choice choose(std::span<const Point>, std::uint64_t key_bytes = kChoiceBytes);

// Linear between the two nearest sizes, extrapolated linearly past the ends; one size: its p50; none: 0.
double interpolate(std::span<const Latency>, std::uint64_t bytes);

// <disk sysfs dir>/device/model and device/serial, trimmed; nullopt when both are missing or empty.
std::optional<Key> drive_key(const std::filesystem::path& disk_sysfs_dir);

// The first entry with both the key's model and serial; nullptr if none.
const Entry* find(std::span<const Entry>, const Key&);

// An entry as the file holds it (docs/engine.md § Reader calibration).
nlohmann::json to_json(const Entry&);

// <dir>/.ttiom-reader-calibration.json's drives; none without the file. Throws std::runtime_error naming the file
// when it is not valid JSON, lacks a field or has another version.
std::vector<Entry> read_file(const std::filesystem::path& dir);

// Replaces the entry of the same model and serial (another drive's stays) through a synced .tmp and a rename.
// Throws std::runtime_error naming the file; the old file is then unchanged.
void write_entry(const std::filesystem::path& dir, const Entry&);

// The Model Directory's pack copies and engram.gguf, as Reader(const ModelDir&, …) reads them.
ReaderFiles model_files(const ModelDir&);

struct DriveRun {
    std::string disk;
    std::optional<Entry> entry;                // nullopt: skipped, the drive has no model or serial in sysfs
    std::vector<std::filesystem::path> files;  // the calibration files written
};

// Calibrates each whole disk holding a pack copy of `files` (coded and host), one at a time: the sweep over its
// largest copy, the choice, and the entry written into every directory holding a copy on it. Every existing file
// is read first, so a malformed one fails before any sweep. A point that keeps no read throws naming the disk and
// the point, before anything is written for that drive.
std::vector<DriveRun> run(
    const ReaderFiles& files,
    double seconds,
    const std::string& version,
    const std::function<void(const std::string& disk, const Point&)>& on_point = {});

}  // namespace ttiom::reader::calibration
