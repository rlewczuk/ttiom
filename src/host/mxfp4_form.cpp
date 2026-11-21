// SPDX-License-Identifier: Apache-2.0

#include "host/mxfp4_form.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "dense/model_args.hpp"
#include "host/cpu_features.hpp"
#include "host/mxfp4_kernels.hpp"
#include "host/sweep.hpp"
#include "ttiom/loader/coded_pack.hpp"

namespace ttiom::host::detail {

namespace {

// The units of MXFP4-KERNEL-BENCH's Mxfp4Ffn (research/mxfp4-kernel-bench 1e109c0, test/host/mxfp4/mxfp4_ffn.cpp)
// on the ordered sweep instead of three pool phases.
constexpr int hidden = 5120;                               // K of gate and up, N of down
constexpr int inter = 2304;                                // N of gate and up, K of down
constexpr std::size_t x_bytes = mxfp4::act_bytes(hidden);  // 10,240
constexpr std::size_t h_bytes = mxfp4::act_bytes(inter);   // 4,608
constexpr int gate_up_cols = 64;                           // 2 tile rows: 2 blocks of h
constexpr int gate_up_units = inter / gate_up_cols;
constexpr int down_cols = 32;  // 1 tile row of down
constexpr int down_blocks = hidden / down_cols;
constexpr int quantize_rows = 4;
constexpr int chunk = 16;                                    // slots per rows_dot call
constexpr std::size_t fixed_bytes = std::size_t{64} * 1024;  // the kernel object, its Sweep and small vectors
const char* const who = "HostKernel (mxfp4)";

static_assert(x_bytes % 64 == 0 && h_bytes % 64 == 0);

[[noreturn]] void invalid(const std::string& what) { throw std::invalid_argument(std::string(who) + ": " + what); }

int max_picks_of(const Mxfp4Layout& layout, int max_rows) {
    return PickTable::max_picks_for(who, max_rows, layout.expert_used_count);
}

// The checks before any allocation, then the pick table.
PickTable table_of(const Mxfp4Layout& layout, int max_rows) {
    require_mxfp4_cpu_features(who);
    if (max_rows < 1) {
        invalid("max_rows must be at least 1");
    }
    if (layout.experts < 1) {
        invalid("no experts");
    }
    return PickTable(who, max_rows, max_picks_of(layout, max_rows), layout.experts);
}

class Mxfp4Kernel final : public HostKernel {
public:
    Mxfp4Kernel(const Mxfp4Layout& layout, ThreadPool& pool, int max_rows) :
        layout_(layout),
        table_(table_of(layout, max_rows)),
        xa_(static_cast<std::size_t>(max_rows) * x_bytes),
        ha_(static_cast<std::size_t>(table_.max_picks()) * h_bytes),
        sweep_(pool, units(), layout.experts) {}

    ~Mxfp4Kernel() override { sweep_.wait(); }
    Mxfp4Kernel(const Mxfp4Kernel&) = delete;
    Mxfp4Kernel& operator=(const Mxfp4Kernel&) = delete;

    void start(
        int layer,
        std::span<const float> x,
        int rows,
        std::span<const ColdPick> picks,
        std::span<float> y,
        int spin_us,
        const WaveReads& waves) override {
        if (sweep_.in_flight()) {
            throw std::logic_error(std::string(who) + "::start: a run is in flight");
        }
        const auto t0 = std::chrono::steady_clock::now();
        times_ = {t0, t0, t0, t0};
        const int n_picks = table_.prepare(layer, layout_.layers, x, rows, picks, y, hidden);
        const int n_waves = table_.prepare_waves(waves);
        if (n_picks == 0) {
            std::fill(y.begin(), y.begin() + static_cast<std::ptrdiff_t>(rows) * hidden, 0.0F);
            return;
        }
        x_data_ = x.data();
        y_data_ = y.data();
        n_rows_ = rows;
        SweepJob job;
        job.prologue_tasks = static_cast<std::size_t>((rows + quantize_rows - 1) / quantize_rows);
        job.n_active = table_.n_active();
        job.landed = table_.active_landed();
        job.waves = table_.waves(n_waves);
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
        u.prologue = &Mxfp4Kernel::quantize_task;
        u.gate_up = &Mxfp4Kernel::gate_up_unit;
        u.down = &Mxfp4Kernel::down_unit;
        u.ctx = this;
        return u;
    }

    const std::byte* x_row(int r) const { return xa_.as<std::byte>() + static_cast<std::size_t>(r) * x_bytes; }
    std::byte* h_slot(int s) const { return ha_.as<std::byte>() + static_cast<std::size_t>(s) * h_bytes; }

    // 1. x to the kernel's activations, once per row.
    static void quantize_task(void* ctx, std::size_t task, int /*worker*/) {
        const Mxfp4Kernel& m = *static_cast<const Mxfp4Kernel*>(ctx);
        const int r1 = std::min(m.n_rows_, static_cast<int>(task + 1) * quantize_rows);
        for (int r = static_cast<int>(task) * quantize_rows; r < r1; ++r) {
            mxfp4::quantize_row(
                m.x_data_ + static_cast<std::size_t>(r) * hidden, hidden, const_cast<std::byte*>(m.x_row(r)));
        }
    }

    // 2. g, u and h per (expert, 64 columns of N); each tile row of 32 columns is one act_quant block of h.
    static void gate_up_unit(void* ctx, int a, int unit, int /*worker*/) {
        const Mxfp4Kernel& m = *static_cast<const Mxfp4Kernel*>(ctx);
        const PickTable& t = m.table_;
        const int e = t.active()[a];
        const int* es = t.exp_start();
        const std::byte* gate = t.record(e);
        const std::byte* up = gate + mxfp4_matrix_bytes;
        const float limit = m.layout_.limit;
        alignas(64) float g[chunk][32];
        alignas(64) float u[chunk][32];
        alignas(64) float h[32];
        const std::byte* acts[chunk];
        float* gp[chunk];
        float* up_[chunk];
        for (int i = 0; i < chunk; ++i) {
            gp[i] = g[i];
            up_[i] = u[i];
        }
        for (int s0 = es[e]; s0 < es[e + 1]; s0 += chunk) {
            const int n = std::min(chunk, es[e + 1] - s0);
            for (int i = 0; i < n; ++i) {
                acts[i] = m.x_row(t.slot_row()[s0 + i]);
            }
            for (int tr = unit * gate_up_cols / 32; tr < (unit + 1) * gate_up_cols / 32; ++tr) {
                mxfp4::rows_dot(gate, hidden / 32, tr, n, acts, gp);
                mxfp4::rows_dot(up, hidden / 32, tr, n, acts, up_);
                for (int i = 0; i < n; ++i) {
                    mxfp4::h_block(g[i], u[i], t.slot_weight()[s0 + i], limit, h);
                    mxfp4::quantize_row(h, 32, m.h_slot(s0 + i) + mxfp4::act_bytes(32 * tr));
                }
            }
        }
    }

    // 3. y per 32 output columns: active expert a's W_down·h added into block c; the first zeroes it.
    static void down_unit(void* ctx, int a, int c, int /*worker*/) {
        const Mxfp4Kernel& m = *static_cast<const Mxfp4Kernel*>(ctx);
        const PickTable& t = m.table_;
        const int c0 = c * down_cols;
        if (a == 0) {
            for (int r = 0; r < m.n_rows_; ++r) {
                std::fill_n(m.y_data_ + static_cast<std::size_t>(r) * hidden + c0, down_cols, 0.0F);
            }
        }
        const int e = t.active()[a];
        const int* es = t.exp_start();
        const std::byte* down = t.record(e) + 2 * mxfp4_matrix_bytes;
        alignas(64) float o[chunk][32];
        const std::byte* acts[chunk];
        float* op[chunk];
        for (int i = 0; i < chunk; ++i) {
            op[i] = o[i];
        }
        for (int s0 = es[e]; s0 < es[e + 1]; s0 += chunk) {
            const int n = std::min(chunk, es[e + 1] - s0);
            for (int i = 0; i < n; ++i) {
                acts[i] = m.h_slot(s0 + i);
            }
            mxfp4::rows_dot(down, inter / 32, c, n, acts, op);
            for (int i = 0; i < n; ++i) {
                float* yr = m.y_data_ + static_cast<std::size_t>(t.slot_row()[s0 + i]) * hidden + c0;
                for (int j = 0; j < down_cols; ++j) {
                    yr[j] += o[i][j];
                }
            }
        }
    }

    Mxfp4Layout layout_;
    PickTable table_;
    Scratch xa_;  // max_rows × x_bytes: x in the kernel's form
    Scratch ha_;  // max_picks × h_bytes: h per slot
    JobTimes times_;
    std::chrono::steady_clock::time_point started_;

    // The job in flight: its inputs, read by the units.
    const float* x_data_ = nullptr;
    float* y_data_ = nullptr;
    int n_rows_ = 0;

    Sweep sweep_;  // last: its destructor waits for a job before the scratch goes
};

class Mxfp4Form final : public HostForm {
public:
    explicit Mxfp4Form(const CodedPack& pack) : pack_(pack) {
        require_mxfp4_cpu_features("host_form (mxfp4)");
        const auto args = dense::ModelArgs::parse(pack.metadata().get<std::string>("ttiom-coded.config.inference"));
        layout_.layers = pack.layers();
        layout_.experts = pack.experts();
        layout_.expert_used_count = args.n_activated_experts;
        layout_.limit = static_cast<float>(args.swiglu_limit);
    }

    FormKind kind() const override { return FormKind::mxfp4; }
    FileRange locate(int layer, int expert) const override {
        const FileRange& r = pack_.expert(layer, expert).bytes;
        return {static_cast<std::uint32_t>(reader::Pack::coded), r.offset, r.size};
    }
    std::uint64_t slot_bytes(int layer, int expert) const override {
        return (locate(layer, expert).size + 4095) / 4096 * 4096;
    }
    std::uint64_t scratch_bytes(int max_rows) const override { return mxfp4_scratch_bytes(layout_, max_rows); }
    std::unique_ptr<HostKernel> make_kernel(ThreadPool& pool, int max_rows) const override {
        require_mxfp4_cpu_features(who);
        constexpr std::uint32_t shapes[3][2] = {{inter, hidden}, {inter, hidden}, {hidden, inter}};  // n, k
        for (int l = 0; l < pack_.layers(); ++l) {
            for (int e = 0; e < pack_.experts(); ++e) {
                const CodedExpert& x = pack_.expert(l, e);
                bool fits = x.bytes.size == mxfp4_record_bytes;
                for (int m = 0; m < 3; ++m) {
                    const CodedMatrix& t = x.matrices[static_cast<std::size_t>(m)];
                    fits = fits && t.n == shapes[m][0] && t.k == shapes[m][1] &&
                           t.bytes.offset == x.bytes.offset + static_cast<std::uint64_t>(m) * mxfp4_matrix_bytes;
                }
                if (!fits) {
                    const CodedMatrix& g = x.matrices[0];
                    invalid(
                        "layer " + std::to_string(l) + " expert " + std::to_string(e) + "'s gate is [" +
                        std::to_string(g.n) + ", " + std::to_string(g.k) +
                        "]: the kernel needs gate and up [2,304, 5,120] and down [5,120, 2,304] (5,120 × 2,304), back "
                        "to back");
                }
            }
        }
        return make_mxfp4_kernel(layout_, pool, max_rows);
    }

private:
    const CodedPack& pack_;
    Mxfp4Layout layout_;
};

}  // namespace

std::unique_ptr<HostForm> make_mxfp4_form(const CodedPack& pack) { return std::make_unique<Mxfp4Form>(pack); }

std::unique_ptr<HostKernel> make_mxfp4_kernel(const Mxfp4Layout& layout, ThreadPool& pool, int max_rows) {
    return std::make_unique<Mxfp4Kernel>(layout, pool, max_rows);
}

std::size_t mxfp4_scratch_bytes(const Mxfp4Layout& layout, int max_rows) {
    const int picks = max_picks_of(layout, max_rows);
    const auto rows = static_cast<std::size_t>(std::max(max_rows, 1));
    return rows * x_bytes + static_cast<std::size_t>(picks) * h_bytes +
           PickTable::bytes_for(std::max(max_rows, 1), picks, std::max(layout.experts, 1)) + fixed_bytes;
}

}  // namespace ttiom::host::detail
