// SPDX-License-Identifier: Apache-2.0

// The Host-form seam (docs/architecture.md § 10.5): where a run's Host Variants live and the CPU kernel over them.

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

#include "ttiom/host/thread_pool.hpp"
#include "ttiom/loader/io.hpp"
#include "ttiom/reader/reader.hpp"

namespace ttiom {
class ModelDir;
}

namespace ttiom::host {

enum class FormKind : std::uint8_t { iq2_xs, mxfp4 };  // host.form

struct ColdPick {
    std::int32_t row;        // row of x
    std::int32_t expert;     // 0..383
    float weight;            // the gate weight as the router outputs it (normalized, × 1.5)
    std::int32_t group = 0;  // the row's session: compared for equality only; ≥ 0
    // A HostKernel's (ColdExpertFfn ignores both): the expert's record in its Host Cache slot, and its read's landed
    // mark (null: the record is there already). Every pick of one expert carries the same two.
    const std::byte* record = nullptr;
    const std::atomic<bool>* landed = nullptr;
};

// A read into a slot this job frees: a later wave's (§ 10.6 step 5.3) or a stream slot's (§ 10.7).
struct WaveRead {
    std::int32_t after;       // the picked expert computing from the slot; its last down block frees it
    std::int32_t expert;      // the expert read into it next; after < expert; its picks' record is after's, landed mark
    std::atomic<bool>* mark;  // the slot's landed mark
    std::uint64_t token;      // the caller's (e.g. its HostSlot), handed back to submit
};

struct WaveReads {
    std::span<const WaveRead> reads;                       // empty: no slot is reused in this job
    void (*submit)(void* ctx, const WaveRead&) = nullptr;  // on a pool worker, once per read; must not block
    void* ctx = nullptr;
    // A chunk step's stream (docs/architecture.md § 10.7): a worker claims a down unit before a gate + up one, so a
    // slot frees as soon as its expert is done. Off: today's order (gate + up first), as 32-row steps keep it.
    bool downs_first = false;
};

// The form's CPU job over slot memory: start and wait as ColdExpertFfn's. Each row's experts are summed into y in
// ascending id whatever the arrival order (decision 12), so y is the same bits as with every record resident.
class HostKernel {
public:
    virtual ~HostKernel() = default;
    // As ColdExpertFfn::start, plus: every pick needs a record, and the picks of one expert one record and one
    // landed. waves: each after and expert picked, after < expert, an expert or an after at most once, and the
    // expert's picks carry after's record and landed == mark. When after's last down block is done, the job clears
    // *mark, calls submit, and only then may expert's gate + up start, once *mark is set again. Throws
    // std::invalid_argument before y is written; std::logic_error while a job of this kernel is in flight.
    virtual void start(
        int layer,
        std::span<const float> x,
        int n_rows,
        std::span<const ColdPick> picks,
        std::span<float> y,
        int spin_us,
        const WaveReads& waves) = 0;
    virtual JobTimes wait() = 0;
};

class HostForm {
public:
    virtual ~HostForm() = default;
    virtual FormKind kind() const = 0;
    virtual FileRange locate(int layer, int expert) const = 0;          // file: the form's reader::Pack
    virtual std::uint64_t slot_bytes(int layer, int expert) const = 0;  // locate().size rounded up to 4 KiB
    bool slots_hold_coded_form() const {  // a slot holds the expert's Coded Pack region as it is: follows from locate
        return locate(0, 0).file == static_cast<std::uint32_t>(reader::Pack::coded);
    }
    virtual std::uint64_t scratch_bytes(int max_rows) const = 0;  // host RAM beyond the ledger's prefill-window entry
    virtual std::unique_ptr<HostKernel> make_kernel(ThreadPool& pool, int max_rows) const = 0;
};

// The one choice point: host.form, once at startup, right after ModelDir::open. The form refers into dir, which must
// outlive it. Throws std::runtime_error for iq2_xs without the Host Pack, and for mxfp4 on a CPU without the MXFP4
// kernel's set (AVX-512 F, BW, DQ, VL and AVX512_BF16), naming the first missing one.
std::unique_ptr<HostForm> make_host_form(FormKind kind, const ModelDir& dir);

}  // namespace ttiom::host
