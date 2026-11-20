// SPDX-License-Identifier: Apache-2.0

#include "host/iq2xs_form.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

#include "host/cpu_features.hpp"
#include "host/kernels.hpp"
#include "host/sweep.hpp"
#include "ttiom/loader/model_dir.hpp"

namespace ttiom::host {

namespace detail {

namespace {

// The units of ColdExpertFfn (src/host/cold_expert_ffn.cpp), copied with the weights' addresses inside each pick's
// record; ColdExpertFfn is the bit and speed baseline until HOST-CUTOVER deletes it.
constexpr int hidden = 5120;  // K of gate and up, N of down
constexpr int inter = 2304;   // N of gate and up, K of down
constexpr int hidden_blocks = hidden / qk_k;
constexpr int inter_blocks = inter / qk_k;
constexpr std::size_t xq_row_bytes = hidden_blocks * q8k_block_bytes;
constexpr std::size_t hq_row_bytes = inter_blocks * q8k_block_bytes;
constexpr int gate_up_cols = qk_k;  // columns per gate/up unit: one Q8_K block of h
constexpr int gate_up_units = inter / gate_up_cols;
constexpr int down_cols = 64;  // columns per down block (TILED_MMID_GROUP)
constexpr int down_blocks = hidden / down_cols;
constexpr int quantize_rows = 4;  // rows of x per quantize task
constexpr int window = tiled_max_rows;

[[noreturn]] void invalid(const std::string& what) { throw std::invalid_argument("HostKernel (iq2_xs): " + what); }

// 64-byte aligned, zeroed scratch.
class Scratch {
public:
    Scratch() = default;
    explicit Scratch(std::size_t bytes) {
        bytes = (std::max<std::size_t>(bytes, 1) + 63) / 64 * 64;
        p_ = std::aligned_alloc(64, bytes);
        if (p_ == nullptr) {
            throw std::bad_alloc();
        }
        std::memset(p_, 0, bytes);
    }
    Scratch(Scratch&& o) noexcept : p_(o.p_) { o.p_ = nullptr; }
    Scratch& operator=(Scratch&& o) noexcept {
        std::swap(p_, o.p_);
        return *this;
    }
    Scratch(const Scratch&) = delete;
    Scratch& operator=(const Scratch&) = delete;
    ~Scratch() { std::free(p_); }

    template <class T>
    T* as() const {
        return static_cast<T*>(p_);
    }

private:
    void* p_ = nullptr;
};

bool supported(gguf::Type t) {
    return t == gguf::Type::IQ2_XXS || t == gguf::Type::IQ2_XS || t == gguf::Type::IQ2_S || t == gguf::Type::IQ3_XXS;
}

std::uint64_t matrix_bytes(gguf::Type t, std::uint64_t k, std::uint64_t n) {
    const auto traits = gguf::traits(t);
    return n * (k / traits.block_elems) * traits.block_bytes;
}

class Iq2XsKernel final : public HostKernel {
public:
    struct Worker {
        Scratch workspace;       // tiled_ws
        Scratch g, u;            // window × gate_up_cols
        Scratch h;               // gate_up_cols
        Scratch g_rows, u_rows;  // window float*
        Scratch y_rows;          // max_rows float*
    };
    struct Layer {
        int types[3];
        float clamp;
        std::size_t up_at, down_at;              // inside the record
        std::size_t gate_row, up_row, down_row;  // weight row strides
    };

    Iq2XsKernel(const RecordLayout& layout, ThreadPool& p, int rows) :
        pool_(p), max_rows_(rows), sweep_(p, units(), std::max(layout.experts, 1)) {
        require_cpu_features("HostKernel (iq2_xs)");
        if (max_rows_ < 1) {
            invalid("max_rows must be at least 1");
        }
        // Row independence, as ColdExpertFfn's: every row takes the vec_dots only while no expert reaches the tiled
        // threshold.
        if (max_rows_ >= tiled_min_rows) {
            invalid(
                "max_rows " + std::to_string(max_rows_) + " reaches the tiled threshold " +
                std::to_string(tiled_min_rows) + ": a row's path would depend on other sessions' rows");
        }
        if (layout.experts < 1) {
            invalid("no experts");
        }
        max_experts_ = layout.experts;
        for (std::size_t l = 0; l < layout.layers.size(); ++l) {
            const RecordLayer& rl = layout.layers[l];
            Layer out{};
            for (int m = 0; m < 3; ++m) {
                const auto t = rl.types[static_cast<std::size_t>(m)];
                const std::string name = "layer " + std::to_string(l) + " " +
                                         (m == 0   ? "gate"
                                          : m == 1 ? "up"
                                                   : "down");
                if (!supported(t)) {
                    invalid(name + " has the unsupported type " + std::string(gguf::type_name(t)));
                }
                out.types[m] = static_cast<int>(t);
            }
            const std::uint64_t g = matrix_bytes(rl.types[0], hidden, inter);
            const std::uint64_t u = matrix_bytes(rl.types[1], hidden, inter);
            const std::uint64_t d = matrix_bytes(rl.types[2], inter, hidden);
            if (rl.bytes[0] != g || rl.bytes[1] != u || rl.bytes[2] != d || rl.rec != g + u + d) {
                invalid(
                    "layer " + std::to_string(l) + "'s record of " + std::to_string(rl.rec) +
                    " B is not gate, up and down at 5,120 × 2,304 (" + std::to_string(g + u + d) + " B)");
            }
            out.clamp = rl.clamp;
            out.up_at = g;
            out.down_at = g + u;
            out.gate_row = g / inter;
            out.up_row = u / inter;
            out.down_row = d / hidden;
            layers_.push_back(out);
        }
        const std::int64_t picks = std::int64_t{max_rows_} * std::max(layout.expert_used_count, 1);
        if (picks > std::numeric_limits<int>::max()) {
            invalid(
                "max_rows " + std::to_string(max_rows_) + " × expert_used_count " +
                std::to_string(layout.expert_used_count) + " = " + std::to_string(picks) + " picks overflow int");
        }
        max_picks_ = static_cast<int>(picks);

        const auto mr = static_cast<std::size_t>(max_rows_);
        const auto mp = static_cast<std::size_t>(max_picks_);
        const auto me = static_cast<std::size_t>(max_experts_);
        xq_ = Scratch(mr * xq_row_bytes);
        hq_ = Scratch(mp * hq_row_bytes);
        row_start_ = Scratch((mr + 1) * sizeof(int));
        row_group_ = Scratch(mr * sizeof(std::int32_t));
        by_row_ = Scratch(mp * sizeof(int));
        exp_start_ = Scratch((me + 1) * sizeof(int));
        exp_fill_ = Scratch(me * sizeof(int));
        exp_record_ = Scratch(me * sizeof(const std::byte*));
        exp_landed_ = Scratch(me * sizeof(const std::atomic<bool>*));
        exp_active_ = Scratch(me * sizeof(int));
        exp_wave_ = Scratch(me * sizeof(std::uint8_t));
        active_ = Scratch(me * sizeof(int));
        active_landed_ = Scratch(me * sizeof(const std::atomic<bool>*));
        waves_ = Scratch(me * sizeof(SweepWave));
        slot_row_ = Scratch(mp * sizeof(std::int32_t));
        slot_weight_ = Scratch(mp * sizeof(float));
        xq_ptr_ = Scratch(mp * sizeof(const void*));
        hq_ptr_ = Scratch(mp * sizeof(const void*));
        auto** hp = hq_ptr_.as<const void*>();
        for (std::size_t s = 0; s < mp; ++s) {
            hp[s] = hq_.as<std::byte>() + s * hq_row_bytes;
        }

        workers_.resize(static_cast<std::size_t>(pool_.size()));
        for (auto& w : workers_) {
            w.workspace = Scratch(matmul_workspace_bytes());
            w.g = Scratch(static_cast<std::size_t>(window) * gate_up_cols * sizeof(float));
            w.u = Scratch(static_cast<std::size_t>(window) * gate_up_cols * sizeof(float));
            w.h = Scratch(gate_up_cols * sizeof(float));
            w.g_rows = Scratch(window * sizeof(float*));
            w.u_rows = Scratch(window * sizeof(float*));
            w.y_rows = Scratch(mr * sizeof(float*));
            for (int i = 0; i < window; ++i) {
                w.g_rows.as<float*>()[i] = w.g.as<float>() + static_cast<std::size_t>(i) * gate_up_cols;
                w.u_rows.as<float*>()[i] = w.u.as<float>() + static_cast<std::size_t>(i) * gate_up_cols;
            }
        }
    }

    ~Iq2XsKernel() override { sweep_.wait(); }
    Iq2XsKernel(const Iq2XsKernel&) = delete;
    Iq2XsKernel& operator=(const Iq2XsKernel&) = delete;

    void start(
        int layer,
        std::span<const float> x,
        int rows,
        std::span<const ColdPick> picks,
        std::span<float> y,
        int spin_us,
        const WaveReads& waves) override {
        if (sweep_.in_flight()) {
            throw std::logic_error("HostKernel (iq2_xs)::start: a run is in flight");
        }
        const auto t0 = std::chrono::steady_clock::now();
        times_ = {t0, t0, t0, t0};
        const int n_picks = prepare(layer, x, rows, picks, y);
        const int n_waves = prepare_waves(waves);
        if (n_picks == 0) {
            std::fill(y.begin(), y.begin() + static_cast<std::ptrdiff_t>(rows) * hidden, 0.0F);
            return;
        }
        lm_ = &layers_[static_cast<std::size_t>(layer)];
        x_data_ = x.data();
        y_data_ = y.data();
        n_rows_ = rows;
        SweepJob job;
        job.prologue_tasks = static_cast<std::size_t>((rows + quantize_rows - 1) / quantize_rows);
        job.n_active = n_active_;
        job.landed = {active_landed_.as<const std::atomic<bool>*>(), static_cast<std::size_t>(n_active_)};
        job.waves = {waves_.as<SweepWave>(), static_cast<std::size_t>(n_waves)};
        job.hook = waves;
        job.spin_us = spin_us;
        sweep_.start(job);
        started_ = t0;
    }

    JobTimes wait() override {
        if (sweep_.in_flight()) {
            times_ = sweep_.wait();
            times_.start = started_;
        }
        return times_;
    }

private:
    SweepUnits units() {
        SweepUnits u;
        u.gate_up_units = gate_up_units;
        u.down_blocks = down_blocks;
        u.prologue = &Iq2XsKernel::quantize_task;
        u.gate_up = &Iq2XsKernel::gate_up_unit;
        u.down = &Iq2XsKernel::down_unit;
        u.ctx = this;
        return u;
    }

    // Validates the picks and sorts them by (expert, row) into the slot arrays, as ColdExpertFfn's prepare, plus each
    // expert's record and landed. Returns the number of picks.
    int prepare(int layer, std::span<const float> x, int n_rows, std::span<const ColdPick> picks, std::span<float> y) {
        if (layer < 0 || layer >= static_cast<int>(layers_.size())) {
            invalid("layer " + std::to_string(layer) + " is out of range");
        }
        if (n_rows < 0 || n_rows > max_rows_) {
            invalid("n_rows " + std::to_string(n_rows) + " is outside [0, " + std::to_string(max_rows_) + "]");
        }
        const std::size_t values = static_cast<std::size_t>(n_rows) * hidden;
        if (x.size() < values || y.size() < values) {
            invalid("x and y must hold n_rows × 5120 values");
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
                invalid(
                    "pick expert " + std::to_string(p.expert) + " is outside [0, " + std::to_string(n_experts) + ")");
            }
            if (p.group < 0) {
                invalid("pick group " + std::to_string(p.group) + " is negative");
            }
            if (p.record == nullptr) {
                invalid(
                    "the pick (row " + std::to_string(p.row) + ", expert " + std::to_string(p.expert) +
                    ") has no record");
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
        auto** xp = xq_ptr_.as<const void*>();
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
            xp[s] = xq_.as<std::byte>() + static_cast<std::size_t>(p.row) * xq_row_bytes;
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

    // Checks waves against the prepared picks and fills waves_ by active index. Returns their number.
    int prepare_waves(const WaveReads& waves) {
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
                return "the wave read (after " + std::to_string(w.after) + ", expert " + std::to_string(w.expert) +
                       ") ";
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

    // 1. x to Q8_K, once per row.
    static void quantize_task(void* ctx, std::size_t task, int /*worker*/) {
        const Iq2XsKernel& m = *static_cast<const Iq2XsKernel*>(ctx);
        const int r1 = std::min(m.n_rows_, static_cast<int>(task + 1) * quantize_rows);
        for (int r = static_cast<int>(task) * quantize_rows; r < r1; ++r) {
            quantize_q8k(
                m.x_data_ + static_cast<std::size_t>(r) * hidden,
                m.xq_.as<std::byte>() + static_cast<std::size_t>(r) * xq_row_bytes,
                hidden);
        }
    }

    // 2. g, u and h per (expert, 256 columns of N); each unit writes one Q8_K block of each of the expert's h rows.
    static void gate_up_unit(void* ctx, int a, int b, int worker) {
        Iq2XsKernel& m = *static_cast<Iq2XsKernel*>(ctx);
        Worker& w = m.workers_[static_cast<std::size_t>(worker)];
        const int* es = m.exp_start_.as<int>();
        const auto* sweight = m.slot_weight_.as<float>();
        const auto* const* xp = m.xq_ptr_.as<const void*>();
        const int e = m.active_.as<int>()[a];
        const int c0 = b * gate_up_cols;
        const Layer& lm = *m.lm_;
        const std::byte* gate_w = m.exp_record_.as<const std::byte*>()[e];
        const std::byte* up_w = gate_w + lm.up_at;
        const float limit = lm.clamp;
        float* h = w.h.as<float>();
        const bool tiled = path_tiled(es[e + 1] - es[e]);  // once per expert, for every window
        for (int s0 = es[e]; s0 < es[e + 1]; s0 += window) {
            const int n = std::min(window, es[e + 1] - s0);
            matmul_rows(
                {lm.types[0],
                 gate_w,
                 lm.gate_row,
                 hidden_blocks,
                 c0,
                 c0 + gate_up_cols,
                 n,
                 xp + s0,
                 w.g_rows.as<float*>(),
                 false,
                 tiled,
                 w.workspace.as<void>()});
            matmul_rows(
                {lm.types[1],
                 up_w,
                 lm.up_row,
                 hidden_blocks,
                 c0,
                 c0 + gate_up_cols,
                 n,
                 xp + s0,
                 w.u_rows.as<float*>(),
                 false,
                 tiled,
                 w.workspace.as<void>()});
            for (int i = 0; i < n; ++i) {
                const float* g = w.g.as<float>() + static_cast<std::size_t>(i) * gate_up_cols;
                const float* u = w.u.as<float>() + static_cast<std::size_t>(i) * gate_up_cols;
                const float weight = sweight[s0 + i];
                for (int j = 0; j < gate_up_cols; ++j) {
                    // model.py Expert.forward: clamp, silu(gate) * up, then the routing weight
                    const float gj = std::min(g[j], limit);
                    const float uj = std::min(std::max(u[j], -limit), limit);
                    h[j] = weight * (gj / (1.0F + std::exp(-gj)) * uj);
                }
                quantize_q8k(
                    h,
                    m.hq_.as<std::byte>() + static_cast<std::size_t>(s0 + i) * hq_row_bytes +
                        static_cast<std::size_t>(b) * q8k_block_bytes,
                    gate_up_cols);
            }
        }
    }

    // 3. y per 64 output columns: active expert a's W_down·h added into block c; the first zeroes it.
    static void down_unit(void* ctx, int a, int c, int worker) {
        Iq2XsKernel& m = *static_cast<Iq2XsKernel*>(ctx);
        Worker& w = m.workers_[static_cast<std::size_t>(worker)];
        const int* es = m.exp_start_.as<int>();
        const auto* srow = m.slot_row_.as<std::int32_t>();
        const auto* const* hp = m.hq_ptr_.as<const void*>();
        const int c0 = c * down_cols;
        if (a == 0) {
            for (int r = 0; r < m.n_rows_; ++r) {
                std::fill_n(m.y_data_ + static_cast<std::size_t>(r) * hidden + c0, down_cols, 0.0F);
            }
        }
        const Layer& lm = *m.lm_;
        float** y_rows = w.y_rows.as<float*>();
        const int e = m.active_.as<int>()[a];
        const int n = es[e + 1] - es[e];
        for (int i = 0; i < n; ++i) {
            y_rows[i] = m.y_data_ + static_cast<std::size_t>(srow[es[e] + i]) * hidden + c0;
        }
        matmul_rows(
            {lm.types[2],
             m.exp_record_.as<const std::byte*>()[e] + lm.down_at,
             lm.down_row,
             inter_blocks,
             c0,
             c0 + down_cols,
             n,
             hp + es[e],
             y_rows,
             true,
             path_tiled(n),
             w.workspace.as<void>()});
    }

    ThreadPool& pool_;
    int max_rows_;
    int max_picks_ = 0;
    int max_experts_ = 0;
    std::vector<Layer> layers_;
    std::vector<Worker> workers_;

    // Scratch of one job, sized in the constructor.
    Scratch xq_;             // max_rows × xq_row_bytes
    Scratch hq_;             // max_picks × hq_row_bytes
    Scratch row_start_;      // int, max_rows + 1
    Scratch row_group_;      // int32, max_rows: each row's group, −1 before its first pick
    Scratch by_row_;         // int, max_picks: pick indices sorted by row
    Scratch exp_start_;      // int, max_experts + 1
    Scratch exp_fill_;       // int, max_experts
    Scratch exp_record_;     // const std::byte*, max_experts
    Scratch exp_landed_;     // const std::atomic<bool>*, max_experts
    Scratch exp_active_;     // int, max_experts: the expert's active index, −1 without picks
    Scratch exp_wave_;       // uint8, max_experts: prepare_waves' marks
    Scratch active_;         // int, max_experts: experts with picks, ascending
    Scratch active_landed_;  // const std::atomic<bool>*, max_experts
    Scratch waves_;          // SweepWave, max_experts
    Scratch slot_row_;       // int32, max_picks: picks sorted by (expert, row)
    Scratch slot_weight_;    // float, max_picks
    Scratch xq_ptr_;         // const void*, max_picks
    Scratch hq_ptr_;         // const void*, max_picks
    int n_active_ = 0;
    JobTimes times_;
    std::chrono::steady_clock::time_point started_;

    // The job in flight: its inputs, read by the units.
    const Layer* lm_ = nullptr;
    const float* x_data_ = nullptr;
    float* y_data_ = nullptr;
    int n_rows_ = 0;

    Sweep sweep_;  // last: its destructor waits for a job before the scratch goes
};

}  // namespace

std::unique_ptr<HostKernel> make_iq2xs_kernel(const RecordLayout& layout, ThreadPool& pool, int max_rows) {
    return std::make_unique<Iq2XsKernel>(layout, pool, max_rows);
}

}  // namespace detail

namespace {

class Iq2XsForm final : public HostForm {
public:
    explicit Iq2XsForm(const HostPack& pack) : pack_(pack) {}

    FormKind kind() const override { return FormKind::iq2_xs; }
    FileRange locate(int layer, int expert) const override {
        return {static_cast<std::uint32_t>(reader::Pack::host), pack_.off(layer, expert), pack_.rec(layer)};
    }
    std::uint64_t slot_bytes(int layer, int expert) const override {
        return (locate(layer, expert).size + 4095) / 4096 * 4096;
    }
    std::uint64_t scratch_bytes(int /*max_rows*/) const override { return 0; }
    std::unique_ptr<HostKernel> make_kernel(ThreadPool& pool, int max_rows) const override {
        detail::RecordLayout layout;
        layout.experts = pack_.experts();
        layout.expert_used_count = static_cast<int>(pack_.expert_used_count());
        const auto clamp = pack_.swiglu_clamp_exp();
        const HostLayout& hl = pack_.layout();
        for (int l = 0; l < pack_.layers(); ++l) {
            detail::RecordLayer rl;
            rl.types = pack_.layer_types(l);
            rl.clamp = clamp[static_cast<std::size_t>(l)];
            rl.rec = pack_.rec(l);
            rl.bytes = hl.matrix_bytes[static_cast<std::size_t>(l)];
            layout.layers.push_back(rl);
        }
        return detail::make_iq2xs_kernel(layout, pool, max_rows);
    }

private:
    const HostPack& pack_;
};

}  // namespace

std::unique_ptr<HostForm> make_host_form(FormKind kind, const ModelDir& dir) {
    switch (kind) {
        case FormKind::iq2_xs:
            if (!dir.has_host_pack()) {
                throw std::runtime_error(
                    "host_form: iq2_xs needs host-pack.gguf in the Model Directory; run ttiom-convert host-pack");
            }
            return std::make_unique<Iq2XsForm>(dir.host_pack());
        case FormKind::mxfp4: break;
    }
    throw std::runtime_error("host_form: the mxfp4 form is not built yet (005-SSD-STREAMING/HOST-TIER/MXFP4-FFN)");
}

}  // namespace ttiom::host
