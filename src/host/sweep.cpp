// SPDX-License-Identifier: Apache-2.0

#include "host/sweep.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <stdexcept>
#include <vector>

namespace ttiom::host::detail {

namespace {

std::int64_t now_ticks() { return std::chrono::steady_clock::now().time_since_epoch().count(); }
std::chrono::steady_clock::time_point at(std::int64_t ticks) {
    return std::chrono::steady_clock::time_point(std::chrono::steady_clock::duration(ticks));
}

}  // namespace

// Claims: gate + up of active expert a by fetch_add on its next (after its landed mark loads true, acquire, and for a
// wave's expert its submitted flag first); its gu_done counts the units ended (release). Down: one word per block,
// (next active index << 1) | busy. A worker takes a free block whose next expert's gate + up are done by CAS and runs
// down for successive experts while their gate + up are done, then stores the next index (release): the block's
// chain. left counts the units not yet claimed; a claim loop returns once it is 0, and the pool's end covers the
// units still running.
struct Sweep::State {  // NOLINT(clang-analyzer-optin.performance.Padding): atomics on own cache lines
    struct alignas(64) Expert {
        std::atomic<int> next{0};       // gate + up units claimed
        std::atomic<int> gu_done{0};    // gate + up units ended
        std::atomic<int> down_done{0};  // down blocks ended: only for a wave's after
        std::atomic<bool> submitted{false};
        const std::atomic<bool>* landed = nullptr;
        bool gated = false;  // a wave's expert: claimable only once submitted
        int wave = -1;       // the wave this expert is after of
    };

    ThreadPool& pool;
    SweepUnits units;
    int max_active;
    std::vector<Expert> experts;
    std::unique_ptr<std::atomic<std::uint32_t>[]> blocks;

    // The job in flight; written by start before the pool's release.
    int n_active = 0;
    std::span<const SweepWave> waves;
    WaveReads hook;
    bool marks = false;       // some landed is non-null: resident_done is stamped
    int resident_prefix = 0;  // the active experts before the first with a mark
    bool in_flight = false;
    JobTimes times;

    alignas(64) std::atomic<int> gu_low{0};  // no expert below has a gate + up unit left to claim
    alignas(64) std::atomic<int> left{0};
    alignas(64) std::atomic<int> resident_left{0};
    std::atomic<std::int64_t> resident_ns{0};

    State(ThreadPool& p, const SweepUnits& u, int m) :
        pool(p),
        units(u),
        max_active(m),
        experts(static_cast<std::size_t>(std::max(m, 1))),
        blocks(std::make_unique<std::atomic<std::uint32_t>[]>(static_cast<std::size_t>(u.down_blocks))) {}

    void resident_end(int n) {
        if (resident_left.fetch_sub(n, std::memory_order_acq_rel) == n) {
            resident_ns.store(now_ticks(), std::memory_order_relaxed);
        }
    }

    bool try_gate_up(int worker) {
        const int G = units.gate_up_units;
        for (int a = gu_low.load(std::memory_order_relaxed); a < n_active; ++a) {
            Expert& x = experts[static_cast<std::size_t>(a)];
            if (x.next.load(std::memory_order_relaxed) >= G) {
                int low = a;
                gu_low.compare_exchange_strong(low, a + 1, std::memory_order_relaxed);
                continue;
            }
            // submitted first: its release follows the clear of the slot's mark, so a true mark is the new read's
            if (x.gated && !x.submitted.load(std::memory_order_acquire)) {
                continue;
            }
            if (x.landed != nullptr && !x.landed->load(std::memory_order_acquire)) {
                continue;
            }
            const int u = x.next.fetch_add(1, std::memory_order_relaxed);
            if (u >= G) {
                continue;
            }
            left.fetch_sub(1, std::memory_order_relaxed);
            units.gate_up(units.ctx, a, u, worker);
            x.gu_done.fetch_add(1, std::memory_order_release);
            if (marks && x.landed == nullptr) {
                resident_end(1);
            }
            return true;
        }
        return false;
    }

    // The slot of after's wave is free: clear its mark, submit the next read, then let the next expert start.
    void free_slot(const Expert& after) {
        const SweepWave& w = waves[static_cast<std::size_t>(after.wave)];
        w.read->mark->store(false, std::memory_order_relaxed);
        hook.submit(hook.ctx, *w.read);
        experts[static_cast<std::size_t>(w.expert_a)].submitted.store(true, std::memory_order_release);
    }

    bool try_down(int worker) {
        const int G = units.gate_up_units;
        const int B = units.down_blocks;
        for (int c = 0; c < B; ++c) {
            std::atomic<std::uint32_t>& word = blocks[static_cast<std::size_t>(c)];
            std::uint32_t w = word.load(std::memory_order_relaxed);
            if ((w & 1U) != 0) {
                continue;
            }
            int a = static_cast<int>(w >> 1);
            if (a >= n_active || experts[static_cast<std::size_t>(a)].gu_done.load(std::memory_order_acquire) < G) {
                continue;
            }
            // acquire: the previous expert's down of this block
            if (!word.compare_exchange_strong(w, w | 1U, std::memory_order_acquire, std::memory_order_relaxed)) {
                continue;
            }
            int ran = 0;
            do {
                Expert& x = experts[static_cast<std::size_t>(a)];
                units.down(units.ctx, a, c, worker);
                ++ran;
                if (marks && a < resident_prefix) {
                    resident_end(1);
                }
                if (x.wave >= 0 && x.down_done.fetch_add(1, std::memory_order_acq_rel) + 1 == B) {
                    free_slot(x);
                }
                ++a;
            } while (a < n_active && experts[static_cast<std::size_t>(a)].gu_done.load(std::memory_order_acquire) == G);
            word.store(static_cast<std::uint32_t>(a) << 1, std::memory_order_release);
            left.fetch_sub(ran, std::memory_order_relaxed);
            return true;
        }
        return false;
    }

    void claim_loop(int worker) {
        if (marks && resident_ns.load(std::memory_order_relaxed) == 0 &&
            resident_left.load(std::memory_order_relaxed) == 0) {
            std::int64_t zero = 0;  // no resident unit: the first entry, once quantize is done
            resident_ns.compare_exchange_strong(zero, now_ticks(), std::memory_order_relaxed);
        }
        while (left.load(std::memory_order_relaxed) > 0) {
            if (!try_gate_up(worker) && !try_down(worker)) {
                __builtin_ia32_pause();
            }
        }
    }

    static void loop_task(void* ctx, std::size_t /*task*/, int worker) { static_cast<State*>(ctx)->claim_loop(worker); }
};

Sweep::Sweep(ThreadPool& pool, const SweepUnits& units, int max_active) :
    state_(std::make_unique<State>(pool, units, max_active)) {}

Sweep::~Sweep() { wait(); }

bool Sweep::in_flight() const { return state_->in_flight; }

void Sweep::start(const SweepJob& job) {
    State& s = *state_;
    if (s.in_flight) {
        throw std::logic_error("Sweep::start: a job is in flight");
    }
    if (job.n_active < 1 || job.n_active > s.max_active ||
        job.landed.size() != static_cast<std::size_t>(job.n_active)) {
        throw std::invalid_argument("Sweep::start: n_active out of range");
    }
    const int G = s.units.gate_up_units;
    const int B = s.units.down_blocks;
    s.n_active = job.n_active;
    s.waves = job.waves;
    s.hook = job.hook;
    s.marks = false;
    s.resident_prefix = job.n_active;
    int resident = 0;
    for (int a = 0; a < job.n_active; ++a) {
        State::Expert& x = s.experts[static_cast<std::size_t>(a)];
        x.next.store(0, std::memory_order_relaxed);
        x.gu_done.store(0, std::memory_order_relaxed);
        x.down_done.store(0, std::memory_order_relaxed);
        x.submitted.store(false, std::memory_order_relaxed);
        x.landed = job.landed[static_cast<std::size_t>(a)];
        x.gated = false;
        x.wave = -1;
        if (x.landed == nullptr) {
            resident += G;
        } else if (!s.marks) {
            s.marks = true;
            s.resident_prefix = a;
        }
    }
    for (std::size_t i = 0; i < job.waves.size(); ++i) {
        s.experts[static_cast<std::size_t>(job.waves[i].after_a)].wave = static_cast<int>(i);
        s.experts[static_cast<std::size_t>(job.waves[i].expert_a)].gated = true;
    }
    for (int c = 0; c < B; ++c) {
        s.blocks[static_cast<std::size_t>(c)].store(0, std::memory_order_relaxed);
    }
    s.gu_low.store(0, std::memory_order_relaxed);
    s.left.store(job.n_active * (G + B), std::memory_order_relaxed);
    s.resident_left.store(s.marks ? resident + s.resident_prefix * B : 0, std::memory_order_relaxed);
    s.resident_ns.store(0, std::memory_order_relaxed);

    const std::array<ThreadPool::Phase, 2> phases{
        ThreadPool::Phase{job.prologue_tasks, s.units.prologue, s.units.ctx},
        ThreadPool::Phase{static_cast<std::size_t>(s.pool.size()), &State::loop_task, &s}};
    s.pool.start(phases, job.spin_us);  // its release publishes the state above
    s.in_flight = true;
}

JobTimes Sweep::wait() {
    State& s = *state_;
    if (s.in_flight) {
        s.pool.wait();
        s.in_flight = false;
        s.times = s.pool.last_job();
        if (s.marks) {
            s.times.resident_done = at(s.resident_ns.load(std::memory_order_relaxed));
        }
    }
    return s.times;
}

}  // namespace ttiom::host::detail
