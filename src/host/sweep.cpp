// SPDX-License-Identifier: Apache-2.0

#include "host/sweep.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>
#include <vector>

namespace ttiom::host::detail {

namespace {

std::int64_t now_ticks() { return std::chrono::steady_clock::now().time_since_epoch().count(); }
std::chrono::steady_clock::time_point at(std::int64_t ticks) {
    return std::chrono::steady_clock::time_point(std::chrono::steady_clock::duration(ticks));
}

// The array sizes in member order (row_start_ .. slot_weight_).
std::array<std::size_t, 14> table_sizes(int max_rows, int max_picks, int max_experts) {
    const auto mr = static_cast<std::size_t>(max_rows);
    const auto mp = static_cast<std::size_t>(max_picks);
    const auto me = static_cast<std::size_t>(max_experts);
    return {
        (mr + 1) * sizeof(int),
        mr * sizeof(std::int32_t),
        mp * sizeof(int),
        (me + 1) * sizeof(int),
        me * sizeof(int),
        me * sizeof(const std::byte*),
        me * sizeof(const std::atomic<bool>*),
        me * sizeof(int),
        me * sizeof(std::uint8_t),
        me * sizeof(int),
        me * sizeof(const std::atomic<bool>*),
        me * sizeof(SweepWave),
        mp * sizeof(std::int32_t),
        mp * sizeof(float)};
}

std::size_t rounded(std::size_t bytes) { return (std::max<std::size_t>(bytes, 1) + 63) / 64 * 64; }

}  // namespace

Scratch::Scratch(std::size_t bytes) {
    bytes = rounded(bytes);
    p_ = ::operator new(bytes, std::align_val_t{64});
    std::memset(p_, 0, bytes);
}

Scratch::~Scratch() {
    if (p_ != nullptr) {
        ::operator delete(p_, std::align_val_t{64});
    }
}

PickTable::PickTable(std::string who, int max_rows, int max_picks, int max_experts) :
    who_(std::move(who)), max_rows_(max_rows), max_picks_(max_picks), max_experts_(max_experts) {
    const auto z = table_sizes(max_rows, max_picks, max_experts);
    Scratch* arrays[] = {
        &row_start_,
        &row_group_,
        &by_row_,
        &exp_start_,
        &exp_fill_,
        &exp_record_,
        &exp_landed_,
        &exp_active_,
        &exp_wave_,
        &active_,
        &active_landed_,
        &waves_,
        &slot_row_,
        &slot_weight_};
    for (std::size_t i = 0; i < z.size(); ++i) {
        *arrays[i] = Scratch(z[i]);
        bytes_ += rounded(z[i]);
    }
}

std::size_t PickTable::bytes_for(int max_rows, int max_picks, int max_experts) {
    std::size_t n = 0;
    for (const std::size_t b : table_sizes(max_rows, max_picks, max_experts)) {
        n += rounded(b);
    }
    return n;
}

int PickTable::max_picks_for(const std::string& who, int max_rows, int expert_used_count) {
    const std::int64_t picks = std::int64_t{std::max(max_rows, 1)} * std::max(expert_used_count, 1);
    if (picks > std::numeric_limits<int>::max()) {
        throw std::invalid_argument(
            who + ": max_rows " + std::to_string(max_rows) + " × expert_used_count " +
            std::to_string(expert_used_count) + " = " + std::to_string(picks) + " picks overflow int");
    }
    return static_cast<int>(picks);
}

void PickTable::invalid(const std::string& what) const { throw std::invalid_argument(who_ + ": " + what); }

int PickTable::prepare(
    int layer,
    int n_layers,
    std::span<const float> x,
    int n_rows,
    std::span<const ColdPick> picks,
    std::span<float> y,
    int hidden) {
    if (layer < 0 || layer >= n_layers) {
        invalid("layer " + std::to_string(layer) + " is out of range");
    }
    if (n_rows < 0 || n_rows > max_rows_) {
        invalid("n_rows " + std::to_string(n_rows) + " is outside [0, " + std::to_string(max_rows_) + "]");
    }
    const std::size_t values = static_cast<std::size_t>(n_rows) * static_cast<std::size_t>(hidden);
    if (x.size() < values || y.size() < values) {
        invalid("x and y must hold n_rows × " + std::to_string(hidden) + " values");
    }
    if (picks.size() > static_cast<std::size_t>(max_picks_)) {
        invalid(std::to_string(picks.size()) + " picks exceed the capacity of " + std::to_string(max_picks_));
    }
    const int n_experts = max_experts_;
    const int n_picks = static_cast<int>(picks.size());
    int* rs = row_start_.as<int>();
    int* es = exp_start_.as<int>();
    int* fill = exp_fill_.as<int>();
    int* order = by_row_.as<int>();
    auto* rg = row_group_.as<std::int32_t>();
    auto** rec = exp_record_.as<const std::byte*>();
    auto** landed = exp_landed_.as<const std::atomic<bool>*>();
    std::fill(rs, rs + n_rows + 1, 0);
    std::fill(rg, rg + n_rows, -1);
    std::fill(es, es + n_experts + 1, 0);
    for (const ColdPick& p : picks) {
        if (p.row < 0 || p.row >= n_rows) {
            invalid("pick row " + std::to_string(p.row) + " is outside [0, " + std::to_string(n_rows) + ")");
        }
        if (p.expert < 0 || p.expert >= n_experts) {
            invalid("pick expert " + std::to_string(p.expert) + " is outside [0, " + std::to_string(n_experts) + ")");
        }
        if (p.group < 0) {
            invalid("pick group " + std::to_string(p.group) + " is negative");
        }
        if (p.record == nullptr) {
            invalid(
                "the pick (row " + std::to_string(p.row) + ", expert " + std::to_string(p.expert) + ") has no record");
        }
        if (rg[p.row] < 0) {
            rg[p.row] = p.group;
        } else if (rg[p.row] != p.group) {
            invalid(
                "row " + std::to_string(p.row) + " has picks of groups " + std::to_string(rg[p.row]) + " and " +
                std::to_string(p.group));
        }
        if (es[p.expert + 1] == 0) {
            rec[p.expert] = p.record;
            landed[p.expert] = p.landed;
        } else if (rec[p.expert] != p.record || landed[p.expert] != p.landed) {
            invalid("the picks of expert " + std::to_string(p.expert) + " differ in record or landed");
        }
        ++rs[p.row + 1];
        ++es[p.expert + 1];
    }
    // Counting sort by row, then a stable one by expert: slots in (expert, row) order.
    for (int r = 0; r < n_rows; ++r) {
        rs[r + 1] += rs[r];
    }
    for (int i = 0; i < n_picks; ++i) {
        order[rs[picks[static_cast<std::size_t>(i)].row]++] = i;
    }
    for (int e = 0; e < n_experts; ++e) {
        es[e + 1] += es[e];
        fill[e] = es[e];
    }
    auto* srow = slot_row_.as<std::int32_t>();
    auto* sweight = slot_weight_.as<float>();
    for (int i = 0; i < n_picks; ++i) {
        const ColdPick& p = picks[static_cast<std::size_t>(order[i])];
        const int s = fill[p.expert]++;
        if (s > es[p.expert] && srow[s - 1] == p.row) {
            invalid(
                "the pick (row " + std::to_string(p.row) + ", expert " + std::to_string(p.expert) +
                ") is listed twice");
        }
        srow[s] = p.row;
        sweight[s] = p.weight;
    }
    n_active_ = 0;
    int* act = active_.as<int>();
    int* act_of = exp_active_.as<int>();
    auto** act_landed = active_landed_.as<const std::atomic<bool>*>();
    for (int e = 0; e < n_experts; ++e) {
        act_of[e] = -1;
        if (es[e + 1] > es[e]) {
            act_of[e] = n_active_;
            act_landed[n_active_] = landed[e];
            act[n_active_++] = e;
        }
    }
    return n_picks;
}

int PickTable::prepare_waves(const WaveReads& waves) {
    if (waves.reads.empty()) {
        return 0;
    }
    if (waves.submit == nullptr) {
        invalid("waves without a submit");
    }
    const int* act_of = exp_active_.as<int>();
    const auto* const* rec = exp_record_.as<const std::byte*>();
    const auto* const* landed = exp_landed_.as<const std::atomic<bool>*>();
    auto* used = exp_wave_.as<std::uint8_t>();  // bit 0: an after, bit 1: an expert
    std::fill(used, used + max_experts_, std::uint8_t{0});
    auto* out = waves_.as<SweepWave>();
    int n = 0;
    for (const WaveRead& w : waves.reads) {
        const auto what = [&w] {  // only on a refusal: start allocates nothing
            return "the wave read (after " + std::to_string(w.after) + ", expert " + std::to_string(w.expert) + ") ";
        };
        const auto picked = [&](int e) { return e >= 0 && e < max_experts_ && act_of[e] >= 0; };
        if (!picked(w.after) || !picked(w.expert)) {
            invalid(what() + "names an expert without picks");
        }
        if (w.after >= w.expert) {
            invalid(what() + "needs after < expert");
        }
        if ((used[w.after] & 1U) != 0 || (used[w.expert] & 2U) != 0) {
            invalid(what() + "repeats an after or an expert");
        }
        if (w.mark == nullptr || landed[w.expert] != w.mark) {
            invalid(what() + "has a mark that is not the expert's landed");
        }
        if (rec[w.expert] != rec[w.after]) {
            invalid(what() + "has an expert whose record is not after's");
        }
        used[w.after] |= 1U;
        used[w.expert] |= 2U;
        out[n++] = SweepWave{act_of[w.after], act_of[w.expert], &w};
    }
    return n;
}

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

    // The all-idle time: idle counts the claim loops that found nothing claimable, changed only on their idle
    // transitions; the loop that makes it full stamps idle_since, the first that leaves closes the interval.
    alignas(64) std::atomic<int> idle{0};
    std::atomic<std::int64_t> idle_since{0};
    std::atomic<std::int64_t> starved_ns{0};
    bool downs_first = false;  // a chunk step's job with waves: downs free slots first (docs/architecture.md § 10.5)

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
        bool idling = false;
        while (left.load(std::memory_order_relaxed) > 0) {
            const bool claimed =
                downs_first ? try_down(worker) || try_gate_up(worker) : try_gate_up(worker) || try_down(worker);
            if (claimed) {
                if (idling) {
                    idling = false;
                    end_idle();
                }
                continue;
            }
            if (!idling) {
                idling = true;
                if (idle.fetch_add(1, std::memory_order_acq_rel) + 1 == pool.size()) {
                    idle_since.store(now_ticks(), std::memory_order_relaxed);
                }
            }
            __builtin_ia32_pause();
        }
        if (idling) {
            end_idle();
        }
    }
    void end_idle() {
        if (idle.fetch_sub(1, std::memory_order_acq_rel) == pool.size()) {
            // 0: the loop that made it full has not stamped yet; the interval is that short.
            if (const std::int64_t t = idle_since.exchange(0, std::memory_order_relaxed); t != 0) {
                starved_ns.fetch_add(now_ticks() - t, std::memory_order_relaxed);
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
    s.downs_first = job.hook.downs_first && !job.waves.empty();
    s.idle.store(0, std::memory_order_relaxed);
    s.idle_since.store(0, std::memory_order_relaxed);
    s.starved_ns.store(0, std::memory_order_relaxed);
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
        s.times.starved = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::duration(s.starved_ns.load(std::memory_order_relaxed)));
    }
    return s.times;
}

}  // namespace ttiom::host::detail
