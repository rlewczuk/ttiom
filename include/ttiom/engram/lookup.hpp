// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <sched.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <variant>
#include <vector>

#include <tt-metalium/bfloat16.hpp>

#include "ttiom/dense/step.hpp"
#include "ttiom/loader/engram_file.hpp"
#include "ttiom/loader/gguf.hpp"
#include "ttiom/perf/breakdown.hpp"

namespace ttiom::engram {

struct Config {
    int decode_readers = 4;  // persistent threads for decode steps
    int batch_readers = 16;  // threads for prefill chunks and score windows
    std::vector<int> cpus;   // reader threads' CPUs; ENGINE maps engram.cpus ("18-31", docs/architecture.md § 2)
    perf::Breakdown* breakdown = nullptr;  // EngramStage's begin and upload time and count into it (Step Thread)
};

struct Timings {  // the last step
    double hash_ms;
    double read_ms[2];         // reads issued → rows dequantized, for layer 1 and layer 14
    double wait_ms[2];         // time upload() waited for those rows
    size_t rows, unique_rows;  // row reads requested, and distinct rows actually read
};

inline constexpr int kTables = 2;                           // Engram layers, in the order of EngramFile::layers()
inline constexpr int kColumns = 24;                         // row ids per token and layer: 3 n-gram sizes × 8 heads
inline constexpr int kRowValues = 256;                      // bf16 values of one row
inline constexpr int kTokenValues = kColumns * kRowValues;  // 6144 per token and layer
inline constexpr int kChunkRows = 2048;  // dense::Config::chunk_tokens' default: buffers' initial size

// The hash tables of both Engram layers (engram.py's NgramHash buffers), as the Engram File or ISTA shard 1 holds them.
struct HashTables {
    struct Table {
        int layer;           // model layer id
        std::uint64_t rows;  // the table's row count
        std::array<std::int64_t, kColumns> primes, offsets;
        std::array<std::int64_t, 4> multipliers;
    };
    std::array<Table, kTables> tables;
    std::vector<std::int32_t> token_map;  // token id → compressed id
    std::int64_t pad_id;                  // compressed

    // Both check every table: primes >= 2, 0 <= offset, offset + prime <= rows < 2^32, compressed ids >= 0, so
    // every row id Hasher gives is in its table. Errors throw std::runtime_error naming the file and the item.
    static HashTables from(const EngramFile&);
    // ISTA shard 1 (IstaGguf::shard_name(0)): its deepseek41.engram* keys and engram_* tensors.
    static HashTables from(const gguf::Reader&);
};

// n-gram hashing (engram.py 160-184, ds4_engram.c 45-85) of one sequence, with the last 3 compressed ids kept
// across steps, so any split of a sequence into steps gives the ids of one pass. Borrows the tables, which must
// outlive it.
class Hasher {
public:
    explicit Hasher(const HashTables&);

    // Row ids [tokens, kTables, kColumns] into ids (exactly that size). start_pos 0 resets the history; another
    // start_pos than the end of the last step throws std::invalid_argument (v1 never rewinds), a token outside the
    // token map std::out_of_range; both before any change.
    void hash(const dense::Step&, std::span<std::uint32_t> ids);
    std::vector<std::uint32_t> hash(const dense::Step&);

    // A fresh sequence: the next row must be at position 0.
    void reset();
    // A sequence resumed at R (a Prompt Cache restore): the next row must be at R (or 0), with `tail` the ids at
    // max(0, R − 3) .. R − 1 as its lookbacks. R < 0 or a tail of another length than min(3, R) throws
    // std::invalid_argument, an id outside the token map std::out_of_range; both before any change.
    void seed(std::int64_t R, std::span<const std::int32_t> tail);
    std::int64_t next_position() const { return next_pos_; }

private:
    friend class SessionHashers;

    // hash's checks of tokens at start_pos, changing nothing.
    void check(std::int64_t start_pos, std::span<const std::int32_t> tokens) const;
    // hash without the checks (precondition: check passed): tokens at start_pos (0 resets the history) into ids
    // [tokens, kTables, kColumns].
    void run(std::int64_t start_pos, std::span<const std::int32_t> tokens, std::span<std::uint32_t> ids);

    static constexpr std::int64_t kDead = -1;  // no id: before the sequence start

    const HashTables& tables_;
    std::array<std::int64_t, 3> tail_{kDead, kDead, kDead};  // the last compressed ids, newest first
    std::int64_t next_pos_ = 0;
};

inline constexpr int kSessions = 32;  // Sessions a step's rows may name (docs/architecture.md § 8.2.4)

// One Hasher per Session over the same tables, for steps whose rows belong to several Sessions. Borrows the tables.
class SessionHashers {
public:
    explicit SessionHashers(const HashTables&);

    // Row ids [tokens, kTables, kColumns] into ids (exactly that size). A step with empty per-row fields is Session
    // 0's v1 step (Hasher::hash). Otherwise each Session's rows must be one contiguous run at consecutive positions,
    // the first at the Session's next position or at 0 (which starts it over), and each run is one Hasher pass.
    // Before any change: per-row spans of another size than tokens, rows of a Session not contiguous and a wrong
    // position throw std::invalid_argument (naming the Session), a session outside 0 .. kSessions-1 and an unknown
    // token std::out_of_range.
    void hash(const dense::Step&, std::span<std::uint32_t> ids);
    std::vector<std::uint32_t> hash(const dense::Step&);
    // That Session starts over: its next row must be at position 0. A session outside 0 .. kSessions-1 throws
    // std::out_of_range.
    void reset(int session);
    // Hasher::seed of that Session (its errors), a session outside 0 .. kSessions-1 std::out_of_range.
    void seed(int session, std::int64_t R, std::span<const std::int32_t> tail);

private:
    std::vector<Hasher> hashers_;  // kSessions
};

// One 264-B row (256 E4M3fn, 8 E8M0 scales, one per 32) → bf16: value × scale in fp32, rounded to nearest even; NaN
// codes and the NaN scale give NaN.
void dequantize_row(std::span<const std::byte, engram_row_bytes> row, std::span<bfloat16, kRowValues> out);

// Which reader pool reads a job: the persistent decode readers or the batch readers.
enum class Path : std::uint8_t { Decode, Batch };

// Row reads from the Engram File: its own fd (POSIX_FADV_RANDOM, no mmap, no O_DIRECT), one pread of 264 B per
// distinct row id, each task's rows first hinted with POSIX_FADV_WILLNEED so that its uncached rows are read from
// the SSD at once, on two persistent pools of blocking threads (Config::decode_readers, batch_readers), each thread
// on all of Config::cpus when not empty. Borrows the file, which must outlive it.
class RowReader {
public:
    // Raw rows (264 B per id) or dequantized ones (kRowValues bf16 per id), in the ids' order.
    using Sink = std::variant<std::span<std::byte>, std::span<bfloat16>>;
    static constexpr int kSlots = 2;  // jobs in flight at once

    // Throws std::invalid_argument for a bad CPU or a pool size < 1, std::system_error when a thread cannot start or
    // be pinned.
    RowReader(const EngramFile&, const Config&);
    ~RowReader();
    RowReader(const RowReader&) = delete;
    RowReader& operator=(const RowReader&) = delete;

    // Sorts and deduplicates ids, then reads them on the path's pool into sink and returns the distinct count at
    // once. The sink must stay valid until wait(slot); ids are copied. slot must be idle (never issued, or waited).
    // An id >= rows(layer) throws std::out_of_range, a sink of the wrong size std::invalid_argument; both before any
    // read.
    std::size_t issue(int slot, int layer, std::span<const std::uint32_t> ids, Path, Sink sink);
    // Blocks until the slot's job is done; returns its distinct ids. A short read or a pread error throws
    // std::runtime_error "<path>: layer L row R: …". The slot is idle afterwards.
    std::size_t wait(int slot);
    // When the slot's last job finished (steady_clock), valid after wait(slot).
    std::int64_t finished_ns(int slot) const;
    // When the slot's last job's reads were queued (steady_clock), valid once issue returns.
    std::int64_t issued_ns(int slot) const;

    // issue + wait, raw rows.
    std::size_t read(int layer, std::span<const std::uint32_t> ids, Path, std::span<std::byte> out);

    // The mask sched_getaffinity gave each thread after pinning: decode readers, then batch readers.
    std::vector<cpu_set_t> masks() const;

private:
    struct State;
    std::unique_ptr<State> state_;
};

namespace detail {
struct LookupAccess;  // src/engram/testing_lookup.hpp
}  // namespace detail

// The CPU half of Engram, per Session (SessionHashers): begin hashes a step and issues both layers' reads,
// wait(layer) returns that layer's dequantized rows. Borrows the file, which must outlive it.
class Lookup {
public:
    Lookup(const EngramFile&, const Config&);
    ~Lookup();
    Lookup(const Lookup&) = delete;
    Lookup& operator=(const Lookup&) = delete;

    // Drains the last step's reads (their errors dropped), hashes (SessionHashers' errors) and issues both layers'
    // reads at once: a one-row Decode step on the decode readers, every other step on the batch readers. Returns
    // before any read is done.
    void begin(const dense::Step&);
    // bf16 [rows, kTokenValues] in token order for model layer id `layer` (another throws std::out_of_range), valid
    // until the next begin; rethrows the layer's read error (std::runtime_error naming the file, layer and row).
    std::span<const bfloat16> wait(int layer);
    const Timings& timings() const;
    // SessionHashers::reset; between steps only.
    void reset(int session);
    // SessionHashers::seed; between steps only.
    void seed(int session, std::int64_t R, std::span<const std::int32_t> tail);
    // Buffers for steps of up to `rows` rows (at first kChunkRows), so begin allocates nothing below them; they only
    // grow. Between steps only.
    void reserve(std::size_t rows);

private:
    friend struct detail::LookupAccess;
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace ttiom::engram
