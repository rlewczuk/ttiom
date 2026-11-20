// SPDX-License-Identifier: Apache-2.0

#include "ttiom/host/cold_expert_ffn.hpp"

#include <algorithm>
#include <array>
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
#include "host/expert_weights.hpp"
#include "host/kernels.hpp"
#include "ttiom/loader/ista.hpp"

namespace ttiom::host {

static_assert(static_cast<int>(gguf::Type::IQ2_XXS) == detail::type_iq2_xxs);
static_assert(static_cast<int>(gguf::Type::IQ2_XS) == detail::type_iq2_xs);
static_assert(static_cast<int>(gguf::Type::IQ3_XXS) == detail::type_iq3_xxs);
static_assert(static_cast<int>(gguf::Type::IQ2_S) == detail::type_iq2_s);

namespace {

constexpr int hidden = 5120;  // K of gate and up, N of down
constexpr int inter = 2304;   // N of gate and up, K of down
constexpr int hidden_blocks = hidden / detail::qk_k;
constexpr int inter_blocks = inter / detail::qk_k;
constexpr std::size_t xq_row_bytes = hidden_blocks * detail::q8k_block_bytes;
constexpr std::size_t hq_row_bytes = inter_blocks * detail::q8k_block_bytes;
constexpr int gate_up_cols = detail::qk_k;  // columns per gate/up task: one Q8_K block of h
constexpr int down_cols = 64;               // columns per down task (TILED_MMID_GROUP)
constexpr int down_tasks = hidden / down_cols;
constexpr int quantize_rows = 4;  // rows of x per quantize task
constexpr int window = detail::tiled_max_rows;

[[noreturn]] void invalid(const std::string& what) { throw std::invalid_argument("ColdExpertFfn: " + what); }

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

struct Matrix3 {
    IstaExperts m[3];  // gate, up, down
};

int type_id(const IstaExperts& t) { return static_cast<int>(t.type); }

bool supported(gguf::Type t) {
    return t == gguf::Type::IQ2_XXS || t == gguf::Type::IQ2_XS || t == gguf::Type::IQ2_S || t == gguf::Type::IQ3_XXS;
}

}  // namespace

struct ColdExpertFfn::Impl {
    struct Worker {
        Scratch workspace;       // tiled_ws
        Scratch g, u;            // window × gate_up_cols
        Scratch h;               // gate_up_cols
        Scratch g_rows, u_rows;  // window float*
        Scratch y_rows;          // max_rows float*
    };

    ThreadPool& pool;
    int max_rows;
    int max_picks;
    int max_experts = 0;
    std::vector<Matrix3> layers;
    std::vector<float> clamp;  // swiglu_clamp_exp per layer
    std::vector<Worker> workers;

    // Scratch of one run(), sized in the constructor.
    Scratch xq;           // max_rows × xq_row_bytes
    Scratch hq;           // max_picks × hq_row_bytes
    Scratch row_start;    // int, max_rows + 1
    Scratch row_group;    // int32, max_rows: each row's group, −1 before its first pick
    Scratch by_row;       // int, max_picks: pick indices sorted by row
    Scratch exp_start;    // int, max_experts + 1
    Scratch exp_fill;     // int, max_experts
    Scratch active;       // int, max_experts: experts with picks, ascending
    Scratch slot_row;     // int32, max_picks: picks sorted by (expert, row)
    Scratch slot_weight;  // float, max_picks
    Scratch xq_ptr;       // const void*, max_picks
    Scratch hq_ptr;       // const void*, max_picks
    int n_active = 0;
    JobTimes times;

    Impl(const detail::ExpertSource& source, ThreadPool& p, int rows) : pool(p), max_rows(rows) {
        detail::require_cpu_features("ColdExpertFfn");
        if (max_rows < 1) {
            invalid("max_rows must be at least 1");
        }
        // Row independence: every row takes the vec_dots, which compute each row as alone, only while no expert
        // reaches the tiled threshold. Below it an expert's rows of other sessions could move a row onto the tiled
        // path (docs/architecture.md § 8.2.7 row 1). Lowering kernels.hpp's tiled_min_rows into reach needs
        // per-(expert, group) runs first (002-ENGINE/BATCH/MOE-ROWS spec.md § Path rule, the fallback).
        if (max_rows >= detail::tiled_min_rows) {
            invalid(
                "max_rows " + std::to_string(max_rows) + " reaches the tiled threshold " +
                std::to_string(detail::tiled_min_rows) + ": a row's path would depend on other sessions' rows");
        }
        if (source.metadata == nullptr) {
            invalid("no metadata");
        }
        const gguf::Reader& meta = *source.metadata;
        for (const char* key :
             {"deepseek41.block_count", "deepseek41.expert_used_count", "deepseek41.swiglu_clamp_exp"}) {
            if (!meta.has(key)) {
                invalid(std::string("the metadata lacks ") + key);
            }
        }
        const auto n_layers = static_cast<int>(meta.get<std::uint32_t>("deepseek41.block_count"));
        const auto used = static_cast<int>(meta.get<std::uint32_t>("deepseek41.expert_used_count"));
        clamp = meta.get_array<float>("deepseek41.swiglu_clamp_exp");
        if (static_cast<int>(clamp.size()) < n_layers) {
            invalid(
                "deepseek41.swiglu_clamp_exp has " + std::to_string(clamp.size()) + " entries for " +
                std::to_string(n_layers) + " layers");
        }
        if (static_cast<int>(source.experts.size()) != 3 * n_layers) {
            invalid(
                "expected " + std::to_string(3 * n_layers) + " expert tensors, got " +
                std::to_string(source.experts.size()));
        }
        layers.resize(static_cast<std::size_t>(n_layers));
        for (int l = 0; l < n_layers; ++l) {
            auto& lm = layers[static_cast<std::size_t>(l)];
            for (int m = 0; m < 3; ++m) {
                const IstaExperts& t = source.experts[3 * static_cast<std::size_t>(l) + static_cast<std::size_t>(m)];
                const std::string name = "layer " + std::to_string(l) + " " +
                                         (m == 0   ? "gate"
                                          : m == 1 ? "up"
                                                   : "down");
                if (!supported(t.type)) {
                    invalid(name + " has the unsupported type " + std::string(gguf::type_name(t.type)));
                }
                if (t.data == nullptr) {
                    invalid(name + " is not mapped (open IstaGguf with MapMode::map or map_locked)");
                }
                const std::uint64_t k = m == 2 ? inter : hidden;
                const std::uint64_t n = m == 2 ? hidden : inter;
                if (t.ne[0] != k || t.ne[1] != n || t.ne[2] == 0 || (m > 0 && t.ne[2] != lm.m[0].ne[2])) {
                    invalid(name + " has the wrong shape");
                }
                const auto traits = gguf::traits(t.type);
                if (t.slice_size != n * (k / traits.block_elems) * traits.block_bytes) {
                    invalid(name + " has the wrong slice size");
                }
                lm.m[m] = t;
            }
            max_experts = std::max(max_experts, static_cast<int>(lm.m[0].ne[2]));
        }
        // Checked before any scratch: once the pick count fits an int (and max_rows < tiled_min_rows), every
        // scratch size below is far from size_t's range, and run()'s int indices stay within max_picks.
        const std::int64_t picks = std::int64_t{max_rows} * std::max(used, 1);
        if (picks > std::numeric_limits<int>::max()) {
            invalid(
                "max_rows " + std::to_string(max_rows) + " × expert_used_count " + std::to_string(used) + " = " +
                std::to_string(picks) + " picks overflow int");
        }
        max_picks = static_cast<int>(picks);

        const auto mr = static_cast<std::size_t>(max_rows);
        const auto mp = static_cast<std::size_t>(max_picks);
        const auto me = static_cast<std::size_t>(max_experts);
        xq = Scratch(mr * xq_row_bytes);
        hq = Scratch(mp * hq_row_bytes);
        row_start = Scratch((mr + 1) * sizeof(int));
        row_group = Scratch(mr * sizeof(std::int32_t));
        by_row = Scratch(mp * sizeof(int));
        exp_start = Scratch((me + 1) * sizeof(int));
        exp_fill = Scratch(me * sizeof(int));
        active = Scratch(me * sizeof(int));
        slot_row = Scratch(mp * sizeof(std::int32_t));
        slot_weight = Scratch(mp * sizeof(float));
        xq_ptr = Scratch(mp * sizeof(const void*));
        hq_ptr = Scratch(mp * sizeof(const void*));
        auto** hp = hq_ptr.as<const void*>();
        for (std::size_t s = 0; s < mp; ++s) {
            hp[s] = hq.as<std::byte>() + s * hq_row_bytes;
        }

        workers.resize(static_cast<std::size_t>(pool.size()));
        for (auto& w : workers) {
            w.workspace = Scratch(detail::matmul_workspace_bytes());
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

    // Validates the picks and sorts them by (expert, row) into the slot arrays.
    // Returns the number of picks.
    int prepare(int layer, std::span<const float> x, int n_rows, std::span<const ColdPick> picks, std::span<float> y) {
        if (layer < 0 || layer >= static_cast<int>(layers.size())) {
            invalid("layer " + std::to_string(layer) + " is out of range");
        }
        if (n_rows < 0 || n_rows > max_rows) {
            invalid("n_rows " + std::to_string(n_rows) + " is outside [0, " + std::to_string(max_rows) + "]");
        }
        const std::size_t values = static_cast<std::size_t>(n_rows) * hidden;
        if (x.size() < values || y.size() < values) {
            invalid("x and y must hold n_rows × 5120 values");
        }
        if (picks.size() > static_cast<std::size_t>(max_picks)) {
            invalid(std::to_string(picks.size()) + " picks exceed the capacity of " + std::to_string(max_picks));
        }
        const int n_experts = static_cast<int>(layers[static_cast<std::size_t>(layer)].m[0].ne[2]);
        const int n_picks = static_cast<int>(picks.size());
        int* rs = row_start.as<int>();
        int* es = exp_start.as<int>();
        int* fill = exp_fill.as<int>();
        int* order = by_row.as<int>();
        auto* rg = row_group.as<std::int32_t>();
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
            if (rg[p.row] < 0) {
                rg[p.row] = p.group;
            } else if (rg[p.row] != p.group) {
                invalid(
                    "row " + std::to_string(p.row) + " has picks of groups " + std::to_string(rg[p.row]) + " and " +
                    std::to_string(p.group));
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
        auto* srow = slot_row.as<std::int32_t>();
        auto* sweight = slot_weight.as<float>();
        auto** xp = xq_ptr.as<const void*>();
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
            xp[s] = xq.as<std::byte>() + static_cast<std::size_t>(p.row) * xq_row_bytes;
        }
        n_active = 0;
        int* act = active.as<int>();
        for (int e = 0; e < n_experts; ++e) {
            if (es[e + 1] > es[e]) {
                act[n_active++] = e;
            }
        }
        return n_picks;
    }

    // The job in flight: its inputs, read by the three phases' tasks.
    const Matrix3* lm = nullptr;
    float limit = 0;
    const float* x_data = nullptr;
    float* y_data = nullptr;
    int n_rows = 0;
    bool in_flight = false;  // this FFN's job, not the pool's: another FFN may share the pool

    void start(
        int layer,
        std::span<const float> x,
        int rows,
        std::span<const ColdPick> picks,
        std::span<float> y,
        int spin_us) {
        if (in_flight) {
            throw std::logic_error("ColdExpertFfn::start: a run is in flight");
        }
        const auto t0 = std::chrono::steady_clock::now();
        times = {t0, t0, t0, t0};
        const int n_picks = prepare(layer, x, rows, picks, y);
        if (n_picks == 0) {
            std::fill(y.begin(), y.begin() + static_cast<std::ptrdiff_t>(rows) * hidden, 0.0F);
            return;
        }
        lm = &layers[static_cast<std::size_t>(layer)];
        limit = clamp[static_cast<std::size_t>(layer)];
        x_data = x.data();
        y_data = y.data();
        n_rows = rows;
        const std::array<ThreadPool::Phase, 3> phases{
            ThreadPool::Phase{
                static_cast<std::size_t>((rows + quantize_rows - 1) / quantize_rows), &Impl::quantize_task, this},
            ThreadPool::Phase{static_cast<std::size_t>(n_active) * (inter / gate_up_cols), &Impl::gate_up_task, this},
            ThreadPool::Phase{down_tasks, &Impl::down_task, this}};
        pool.start(phases, spin_us);
        in_flight = true;
        times.start = t0;
    }

    JobTimes wait() {
        if (in_flight) {
            pool.wait();
            in_flight = false;
            const JobTimes job = pool.last_job();
            times.first_task = job.first_task;
            times.done = job.done;
            times.resident_done = job.done;
        }
        return times;
    }

    // 1. x to Q8_K, once per row.
    static void quantize_task(void* ctx, std::size_t task, int /*worker*/) {
        const Impl& m = *static_cast<const Impl*>(ctx);
        const int r1 = std::min(m.n_rows, static_cast<int>(task + 1) * quantize_rows);
        for (int r = static_cast<int>(task) * quantize_rows; r < r1; ++r) {
            detail::quantize_q8k(
                m.x_data + static_cast<std::size_t>(r) * hidden,
                m.xq.as<std::byte>() + static_cast<std::size_t>(r) * xq_row_bytes,
                hidden);
        }
    }

    // 2. g, u and h per (expert, 256 columns of N); each task writes one Q8_K block
    //    of each of the expert's h rows.
    static void gate_up_task(void* ctx, std::size_t task, int worker) {
        Impl& m = *static_cast<Impl*>(ctx);
        constexpr int blocks = inter / gate_up_cols;
        Worker& w = m.workers[static_cast<std::size_t>(worker)];
        const int* es = m.exp_start.as<int>();
        const auto* sweight = m.slot_weight.as<float>();
        const auto* const* xp = m.xq_ptr.as<const void*>();
        const int e = m.active.as<int>()[task / blocks];
        const int b = static_cast<int>(task % blocks);
        const int c0 = b * gate_up_cols;
        const IstaExperts& gate = m.lm->m[0];
        const IstaExperts& up = m.lm->m[1];
        const std::byte* gate_w = gate.data + static_cast<std::size_t>(e) * gate.slice_size;
        const std::byte* up_w = up.data + static_cast<std::size_t>(e) * up.slice_size;
        const std::size_t gate_row = gate.slice_size / inter;
        const std::size_t up_row = up.slice_size / inter;
        const float limit = m.limit;
        float* h = w.h.as<float>();
        const bool tiled = detail::path_tiled(es[e + 1] - es[e]);  // once per expert, for every window
        for (int s0 = es[e]; s0 < es[e + 1]; s0 += window) {
            const int n = std::min(window, es[e + 1] - s0);
            detail::matmul_rows(
                {type_id(gate),
                 gate_w,
                 gate_row,
                 hidden_blocks,
                 c0,
                 c0 + gate_up_cols,
                 n,
                 xp + s0,
                 w.g_rows.as<float*>(),
                 false,
                 tiled,
                 w.workspace.as<void>()});
            detail::matmul_rows(
                {type_id(up),
                 up_w,
                 up_row,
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
                detail::quantize_q8k(
                    h,
                    m.hq.as<std::byte>() + static_cast<std::size_t>(s0 + i) * hq_row_bytes +
                        static_cast<std::size_t>(b) * detail::q8k_block_bytes,
                    gate_up_cols);
            }
        }
    }

    // 3. y per 64 output columns: from +0, each expert's W_down·h added in
    //    ascending expert ID. Each output element belongs to one task.
    static void down_task(void* ctx, std::size_t task, int worker) {
        Impl& m = *static_cast<Impl*>(ctx);
        Worker& w = m.workers[static_cast<std::size_t>(worker)];
        const int* es = m.exp_start.as<int>();
        const int* act = m.active.as<int>();
        const auto* srow = m.slot_row.as<std::int32_t>();
        const auto* const* hp = m.hq_ptr.as<const void*>();
        const int c0 = static_cast<int>(task) * down_cols;
        for (int r = 0; r < m.n_rows; ++r) {
            std::fill_n(m.y_data + static_cast<std::size_t>(r) * hidden + c0, down_cols, 0.0F);
        }
        const IstaExperts& down = m.lm->m[2];
        const std::size_t down_row = down.slice_size / hidden;
        float** y_rows = w.y_rows.as<float*>();
        for (int a = 0; a < m.n_active; ++a) {
            const int e = act[a];
            const int n = es[e + 1] - es[e];
            for (int i = 0; i < n; ++i) {
                y_rows[i] = m.y_data + static_cast<std::size_t>(srow[es[e] + i]) * hidden + c0;
            }
            detail::matmul_rows(
                {type_id(down),
                 down.data + static_cast<std::size_t>(e) * down.slice_size,
                 down_row,
                 inter_blocks,
                 c0,
                 c0 + down_cols,
                 n,
                 hp + es[e],
                 y_rows,
                 true,
                 detail::path_tiled(n),
                 w.workspace.as<void>()});
        }
    }
};

namespace {

detail::ExpertSource source_of(const IstaGguf& weights) {
    detail::ExpertSource source;
    source.metadata = &weights.metadata();
    if (!source.metadata->has("deepseek41.block_count")) {
        return source;  // the Impl names the missing key
    }
    const auto n_layers = static_cast<int>(source.metadata->get<std::uint32_t>("deepseek41.block_count"));
    for (int l = 0; l < n_layers; ++l) {
        for (const Matrix m : {Matrix::gate, Matrix::up, Matrix::down}) {
            source.experts.push_back(weights.experts(l, m));
        }
    }
    return source;
}

}  // namespace

ColdExpertFfn::ColdExpertFfn(const IstaGguf& weights, ThreadPool& pool, int max_rows) :
    ColdExpertFfn(source_of(weights), pool, max_rows) {}

ColdExpertFfn::ColdExpertFfn(const detail::ExpertSource& source, ThreadPool& pool, int max_rows) :
    impl_(std::make_unique<Impl>(source, pool, max_rows)) {}

ColdExpertFfn::~ColdExpertFfn() { impl_->wait(); }

void ColdExpertFfn::run(
    int layer, std::span<const float> x, int n_rows, std::span<const ColdPick> picks, std::span<float> y) {
    impl_->start(layer, x, n_rows, picks, y, -1);
    impl_->wait();
}

void ColdExpertFfn::start(
    int layer, std::span<const float> x, int n_rows, std::span<const ColdPick> picks, std::span<float> y, int spin_us) {
    impl_->start(layer, x, n_rows, picks, y, spin_us);
}

JobTimes ColdExpertFfn::wait() { return impl_->wait(); }

JobTimes ColdExpertFfn::last_run() const { return impl_->times; }

}  // namespace ttiom::host
