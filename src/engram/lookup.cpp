// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

#include "engram/testing_lookup.hpp"
#include "ttiom/engram/lookup.hpp"

namespace ttiom::engram {

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

}  // namespace

struct Lookup::State {
    HashTables tables;
    SessionHashers hashers;
    RowReader reader;
    std::vector<std::uint32_t> ids;                             // [rows, kTables, kColumns]
    std::array<std::vector<std::uint32_t>, kTables> layer_ids;  // [rows, kColumns] each
    std::array<std::vector<bfloat16>, kTables> out;             // [rows, kTokenValues] each
    std::array<bool, kTables> in_flight{};
    std::array<std::string, kTables> error;  // a waited layer's read error, until the next begin
    std::array<Clock::time_point, kTables> issued{};
    std::size_t rows = 0;
    bool begun = false;
    Path path = Path::Decode;  // of the last begin's reads
    Timings timings{};

    State(const EngramFile& f, const Config& config) : tables(HashTables::from(f)), hashers(tables), reader(f, config) {
        reserve(kChunkRows);
    }

    // Buffers for n rows; they only grow.
    void reserve(std::size_t n) {
        if (ids.size() >= n * kTables * kColumns) {
            return;
        }
        ids.resize(n * kTables * kColumns);
        for (int t = 0; t < kTables; ++t) {
            layer_ids[t].resize(n * kColumns);
            out[t].resize(n * kTokenValues);
        }
    }

    int index(int layer) const {
        for (int t = 0; t < kTables; ++t) {
            if (tables.tables[t].layer == layer) {
                return t;
            }
        }
        throw std::out_of_range("Lookup::wait: layer " + std::to_string(layer) + " has no Engram table");
    }
};

Lookup::Lookup(const EngramFile& file, const Config& config) : state_(std::make_unique<State>(file, config)) {}

Lookup::~Lookup() {
    // Jobs still in flight write into out: finish them before the buffers go.
    for (int t = 0; t < kTables; ++t) {
        if (state_->in_flight[t]) {
            try {
                state_->reader.wait(t);
            } catch (...) {  // NOLINT(bugprone-empty-catch): the step's errors are no longer anyone's
            }
        }
    }
}

void Lookup::begin(const dense::Step& step) {
    State& s = *state_;
    for (int t = 0; t < kTables; ++t) {
        if (s.in_flight[t]) {
            s.in_flight[t] = false;
            try {
                s.reader.wait(t);
            } catch (...) {  // NOLINT(bugprone-empty-catch): decision 7, one bad step does not poison the next
            }
        }
        s.error[t].clear();
    }
    s.begun = false;
    const std::size_t n = step.tokens.size();
    s.reserve(n);

    const auto t0 = Clock::now();
    s.hashers.hash(step, std::span(s.ids).first(n * kTables * kColumns));
    for (std::size_t r = 0; r < n; ++r) {
        for (int t = 0; t < kTables; ++t) {
            std::copy_n(
                s.ids.begin() + static_cast<std::ptrdiff_t>((r * kTables + t) * kColumns),
                kColumns,
                s.layer_ids[t].begin() + static_cast<std::ptrdiff_t>(r * kColumns));
        }
    }
    s.timings = Timings{};
    s.timings.hash_ms = ms_since(t0);
    s.timings.rows = n * kTables * kColumns;
    s.rows = n;

    // A shared step whose row 0 is a decode row is still a batch of rows (docs/architecture.md § 8.2.4).
    const Path path = n == 1 && step.mode == dense::Mode::Decode ? Path::Decode : Path::Batch;
    s.path = path;
    for (int t = 0; t < kTables; ++t) {
        s.timings.unique_rows += s.reader.issue(
            t,
            s.tables.tables[t].layer,
            std::span(s.layer_ids[t]).first(n * kColumns),
            path,
            std::span(s.out[t]).first(n * kTokenValues));
        s.issued[t] = Clock::time_point(
            std::chrono::duration_cast<Clock::duration>(std::chrono::nanoseconds(s.reader.issued_ns(t))));
        s.in_flight[t] = true;
    }
    s.begun = true;
}

std::span<const bfloat16> Lookup::wait(int layer) {
    State& s = *state_;
    const int t = s.index(layer);
    if (!s.begun) {
        throw std::logic_error("Lookup::wait: no step begun");
    }
    if (s.in_flight[t]) {
        s.in_flight[t] = false;
        const auto t0 = Clock::now();
        try {
            s.reader.wait(t);
        } catch (const std::runtime_error& e) {
            s.error[t] = e.what();
        }
        s.timings.wait_ms[t] = ms_since(t0);
        s.timings.read_ms[t] = static_cast<double>(s.reader.finished_ns(t) - s.reader.issued_ns(t)) / 1e6;
    }
    if (!s.error[t].empty()) {
        throw std::runtime_error(s.error[t]);
    }
    return std::span<const bfloat16>(s.out[t]).first(s.rows * kTokenValues);
}

const Timings& Lookup::timings() const { return state_->timings; }

void Lookup::reset(int session) { state_->hashers.reset(session); }

void Lookup::seed(int session, std::int64_t R, std::span<const std::int32_t> tail) {
    state_->hashers.seed(session, R, tail);
}

void Lookup::reserve(std::size_t rows) { state_->reserve(rows); }

std::array<std::chrono::steady_clock::time_point, kTables> detail::LookupAccess::issued(const Lookup& l) {
    return l.state_->issued;
}

std::vector<cpu_set_t> detail::LookupAccess::reader_masks(const Lookup& l) { return l.state_->reader.masks(); }

Path detail::LookupAccess::last_path(const Lookup& l) { return l.state_->path; }

}  // namespace ttiom::engram
