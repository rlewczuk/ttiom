// SPDX-License-Identifier: Apache-2.0

#include "ttiom/moe/moe_step.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "dense/embedding.hpp"
#include "moe/adapters.hpp"
#include "moe/seams.hpp"
#include "moe/testing.hpp"

namespace ttiom {

namespace {

using Clock = std::chrono::steady_clock;
constexpr std::size_t kDim = 5120;
constexpr int kMaxPasses = 8;
constexpr int kSessions = 32;  // docs/architecture.md § 8.2: Session indices 0..31

void check_session(int session, const char* where) {
    if (session < 0 || session >= kSessions) {
        throw std::out_of_range(
            std::string("MoeStep::") + where + ": session " + std::to_string(session) + " outside 0.." +
            std::to_string(kSessions - 1));
    }
}

float ms_since(Clock::time_point t0) { return std::chrono::duration<float, std::milli>(Clock::now() - t0).count(); }

placement::Phase phase_of(dense::Mode mode) {
    switch (mode) {
        case dense::Mode::Prefill: return placement::Phase::prefill;
        case dense::Mode::Decode: return placement::Phase::decode;
        case dense::Mode::Score: return placement::Phase::score;
    }
    throw std::invalid_argument("MoeStep: unknown step mode");
}

int largest(const placement::Placement& p) {
    return p.slots.empty() ? 0 : *std::max_element(p.slots.begin(), p.slots.end());
}

}  // namespace

struct MoeStep::Impl {
    std::unique_ptr<moe::Backend> backend;
    std::unique_ptr<placement::Policy> policy;
    placement::UsageProfile& profile;
    placement::TraceRecorder* trace;
    MoeOptions options;

    std::unique_ptr<moe::HotSeam> hot;
    std::unique_ptr<moe::ColdSeam> cold;
    std::unique_ptr<moe::DeviceWork> work;
    std::unique_ptr<moe::CacheSeam> cache;
    placement::Placement placement;
    bool any_slots = false;
    int decode_rows = 0, chunk_tokens = 0;

    // Host buffers, sized in prepare(): the layer's MoE input and Cold sum, its split, and MOE's copies of its picks
    // (DENSE's spans are overwritten by the next layer's router before layer L's trace record is written).
    std::vector<float> x, y;
    std::vector<HotPick> hot_picks;
    std::vector<host::ColdPick> cold_picks;
    std::vector<placement::Expert> experts;
    std::vector<float> weights;
    std::vector<std::uint8_t> on_device;

    bool cold_started = false;     // route() (or cold() with overlap off) started the layer's Cold job
    std::map<int, int> cold_rows;  // per shape: its staging may be non-zero only in rows below this
    struct Session {
        std::uint32_t number = 0;  // its request sequence number, the trace's session
        bool reset = true;         // a never-reset Session counts as reset once
        std::uint32_t prompt_rows = 0;
        MoeCounters counters;  // since its last reset
    };
    std::array<Session, kSessions> sessions{};
    std::uint32_t requests = 0;              // the last request number taken
    std::vector<placement::Result> results;  // since the last tick
    MoeCounters counters;

    // The step's rows, resolved in begin() (empty Step fields: Session 0 at start_pos + i in the step's mode).
    std::vector<std::int32_t> row_session;
    std::vector<std::uint32_t> row_number;
    std::vector<std::uint64_t> row_pos;
    std::vector<placement::Phase> row_phase;
    std::size_t step_rows = 0;
    bool uniform = true;  // one request number and phase, positions pos + i: LayerStep's per-row spans stay empty

    // The step in progress.
    std::optional<placement::LayerStep> pending;  // the layer whose layer_ms runs; its record is written when it ends
    Clock::time_point layer_start;
    std::array<placement::LayerTiming, placement::kLayers> timings{};
    std::vector<placement::LayerTiming> last;

    Impl(
        std::unique_ptr<moe::Backend> b,
        std::unique_ptr<placement::Policy> p,
        placement::UsageProfile& prof,
        placement::TraceRecorder* t,
        MoeOptions o) :
        backend(std::move(b)), policy(std::move(p)), profile(prof), trace(t), options(std::move(o)) {}
    ~Impl() {
        if (cold) {
            cold->wait();  // before x and y go
        }
    }
    Impl(const Impl&) = delete;
    Impl& operator=(const Impl&) = delete;

    bool fixed() const { return options.reproducible || options.forced.has_value(); }
    perf::Breakdown* bd() const { return options.breakdown; }
    int shape_rows(int rows) const { return rows <= decode_rows ? decode_rows : chunk_tokens; }

    moe::CacheSeam& the_cache() const {
        if (!cache) {
            throw std::logic_error("MoeStep: called before prepare()");
        }
        return *cache;
    }

    void prepare(int decode_rows_, int chunk_tokens_) {
        if (cache) {
            throw std::logic_error("MoeStep: prepare() called twice");
        }
        decode_rows = decode_rows_;
        chunk_tokens = chunk_tokens_;
        hot = backend->make_hot(chunk_tokens);
        cold = backend->make_cold(chunk_tokens);
        work = backend->make_device_work(decode_rows, chunk_tokens);
        const placement::Budgets budgets = backend->budgets();
        placement = options.forced ? check_forced(*options.forced, budgets) : settle(budgets);
        any_slots = largest(placement) > 0;
        hot->allocate_scan(placement.slots);
        const auto n = static_cast<std::size_t>(chunk_tokens);
        x.resize(n * kDim);
        y.resize(n * kDim);
        hot_picks.reserve(n * placement::kPicks);
        cold_picks.reserve(n * placement::kPicks);
        experts.resize(n * placement::kPicks);
        weights.resize(n * placement::kPicks);
        on_device.resize(n * placement::kPicks);
        row_session.resize(n);
        row_number.resize(n);
        row_pos.resize(n);
        row_phase.resize(n);
        cache = backend->make_cache(placement);
    }

    // initial() until the largest layer's slot count no longer grows, each pass on the original budget minus the
    // scan outputs of the previous pass's largest layer (docs/architecture.md § 4.3, sizing the scan outputs). The
    // last pass fits since its scan outputs are no larger than those subtracted.
    placement::Placement settle(const placement::Budgets& budgets) {
        placement::Placement p = policy->initial(budgets, profile);
        for (int pass = 2; pass <= kMaxPasses; ++pass) {
            const std::uint64_t scan = hot->scan_bytes(largest(p));
            placement::Budgets reduced = budgets;
            reduced.cache_bytes = scan >= budgets.cache_bytes ? 0 : budgets.cache_bytes - scan;
            placement::Placement next = policy->initial(reduced, profile);
            const bool settled = largest(next) <= largest(p);
            p = std::move(next);
            if (settled) {
                return p;
            }
        }
        throw std::runtime_error(
            "MoeStep: the largest layer's slot count kept growing for " + std::to_string(kMaxPasses) + " passes");
    }

    placement::Placement check_forced(const placement::Placement& forced, const placement::Budgets& budgets) const {
        if (forced.slots.size() != placement::kLayers || budgets.slot_bytes.size() != placement::kLayers) {
            throw std::invalid_argument(
                "MoeStep: the forced placement has " + std::to_string(forced.slots.size()) + " layers, not " +
                std::to_string(placement::kLayers));
        }
        std::uint64_t sum = hot->scan_bytes(largest(forced));
        for (std::size_t l = 0; l < forced.slots.size(); ++l) {
            sum += std::uint64_t{forced.slots[l]} * budgets.slot_bytes[l];
            if (sum > budgets.cache_bytes) {
                throw std::invalid_argument(
                    "MoeStep: the forced placement exceeds the cache budget of " + std::to_string(budgets.cache_bytes) +
                    " B at layer " + std::to_string(l));
            }
        }
        return forced;
    }

    // Ends the pending layer's layer_ms and writes its trace record.
    void close_layer() {
        if (!pending) {
            return;
        }
        placement::LayerTiming& t = timings[pending->layer];
        t.layer_ms = ms_since(layer_start);
        if (trace != nullptr) {
            trace->step(*pending, t);
        }
        pending.reset();
    }

    void reset_session(int s) {
        Session& x = sessions[static_cast<std::size_t>(s)];
        x.reset = true;
        x.prompt_rows = 0;
        x.counters = {};
    }

    // Checks the Step's per-row fields, then resolves its rows, applies the implicit resets (a Session whose first
    // row is at position 0, docs/architecture.md § 8.2.2) and gives each reset Session the next request number, in
    // row order.
    void resolve_rows(const dense::Step& s) {
        const std::size_t rows = s.tokens.size();
        const bool per_row = !s.sessions.empty() || !s.positions.empty() || !s.modes.empty();
        if (per_row && (s.sessions.size() != rows || s.positions.size() != rows || s.modes.size() != rows)) {
            throw std::invalid_argument(
                "MoeStep::begin: a step of " + std::to_string(rows) +
                " rows needs as many sessions, positions and modes, or none");
        }
        if (per_row) {
            for (const std::int32_t x : s.sessions) {
                check_session(x, "begin");
            }
        }
        if (rows > row_session.size()) {  // more rows than prepare()'s chunk: not on LayerStack's path
            row_session.resize(rows);
            row_number.resize(rows);
            row_pos.resize(rows);
            row_phase.resize(rows);
        }
        step_rows = rows;
        for (std::size_t i = 0; i < rows; ++i) {
            row_session[i] = per_row ? s.sessions[i] : 0;
            row_pos[i] =
                static_cast<std::uint64_t>(per_row ? s.positions[i] : s.start_pos + static_cast<std::int64_t>(i));
            row_phase[i] = phase_of(per_row ? s.modes[i] : s.mode);
        }
        std::uint32_t seen = 0;  // bit s: Session s had a row before this one
        for (std::size_t i = 0; i < rows; ++i) {
            const auto bit = std::uint32_t{1} << row_session[i];
            if ((seen & bit) == 0) {
                seen |= bit;
                if (row_pos[i] == 0) {
                    reset_session(row_session[i]);
                }
                Session& x = sessions[static_cast<std::size_t>(row_session[i])];
                if (x.reset) {
                    x.reset = false;
                    x.number = ++requests;
                }
            }
            row_number[i] = sessions[static_cast<std::size_t>(row_session[i])].number;
        }
        uniform = true;
        for (std::size_t i = 1; i < rows && uniform; ++i) {
            uniform = row_number[i] == row_number[0] && row_phase[i] == row_phase[0] && row_pos[i] == row_pos[0] + i;
        }
    }

    void begin(const dense::Step& s) {
        moe::CacheSeam& c = the_cache();
        resolve_rows(s);
        cold->wait();  // a job left running by a throw between route() and cold()
        cold_started = false;
        {
            const perf::Scope gate(bd(), perf::Part::promotion);
            c.pause_writes();
            std::vector<placement::Result> r = c.commit();
            results.insert(results.end(), r.begin(), r.end());
        }
        pending.reset();
        timings = {};
    }

    // Cold first (docs/architecture.md § 3.2): with overlap on, the Cold job starts here, before the L2 write and
    // B_L's enqueue, with the write gate still closed; cold() opens the gate, waits for it and closes the gate.
    void route(const dense::MoeInput& in) {
        const perf::Scope routing(bd(), perf::Part::routing);
        close_layer();
        layer_start = Clock::now();
        moe::CacheSeam& c = the_cache();
        const std::size_t n = static_cast<std::size_t>(in.rows) * in.k;
        hot_picks.clear();
        cold_picks.clear();
        if (static_cast<std::size_t>(in.rows) > step_rows) {
            throw std::invalid_argument(
                "MoeStep::route: " + std::to_string(in.rows) + " rows in a step of " + std::to_string(step_rows));
        }
        for (int r = 0; r < in.rows; ++r) {
            MoeCounters& mine = sessions[static_cast<std::size_t>(row_session[r])].counters;
            mine.routed_picks += static_cast<std::uint64_t>(in.k);
            for (int j = 0; j < in.k; ++j) {
                const std::size_t i = (static_cast<std::size_t>(r) * in.k) + j;
                const std::int32_t e = in.picks[i];
                const float w = in.weights[i];
                const int slot = c.slot(in.layer, e);
                experts[i] = static_cast<placement::Expert>(e);
                weights[i] = w;
                on_device[i] = slot >= 0 ? 1 : 0;
                if (slot >= 0) {
                    hot_picks.push_back(
                        {.row = r,
                         .expert = static_cast<std::int16_t>(e),
                         .slot = static_cast<std::int16_t>(slot),
                         .weight = w});
                    ++mine.hot_picks;
                } else {
                    cold_picks.push_back({.row = r, .expert = e, .weight = w, .group = row_session[r]});
                }
            }
        }
        counters.routed_picks += n;
        counters.hot_picks += hot_picks.size();
        perf::mark(bd(), in.layer, perf::Event::split);
        const auto rows = static_cast<std::size_t>(in.rows);
        pending = placement::LayerStep{
            .session = rows > 0 ? row_number[0] : 0,
            .phase = rows > 0 ? row_phase[0] : phase_of(in.step.mode),
            .pos = rows > 0 ? row_pos[0] : static_cast<std::uint64_t>(in.step.start_pos),
            .tokens = static_cast<std::uint32_t>(in.rows),
            .layer = static_cast<std::uint16_t>(in.layer),
            .experts = std::span<const placement::Expert>(experts).first(n),
            .weights = std::span<const float>(weights).first(n),
            .on_device = std::span<const std::uint8_t>(on_device).first(n)};
        if (!uniform) {
            pending->sessions = std::span<const std::uint32_t>(row_number).first(rows);
            pending->positions = std::span<const std::uint64_t>(row_pos).first(rows);
            pending->phases = std::span<const placement::Phase>(row_phase).first(rows);
        }
        if (options.overlap) {
            start_cold(in);
        }
        try {
            if (placement.slots[in.layer] > 0) {
                const perf::Scope write(bd(), perf::Part::sync);
                perf::count_writes(bd(), perf::Write::l2, hot->write_picks(in.layer, shape_rows(in.rows), hot_picks));
            }
        } catch (...) {
            cold->wait();  // the job reads x and writes y: never left running past an exception
            throw;
        }
        perf::mark(bd(), in.layer, perf::Event::l2_written);
    }

    // x to fp32 and the Cold job's start, if the layer has Cold picks.
    void start_cold(const dense::MoeInput& in) {
        cold_started = !cold_picks.empty();
        if (!cold_started) {
            return;
        }
        const perf::Scope cold_scope(bd(), perf::Part::cold);
        const std::size_t valid = static_cast<std::size_t>(in.rows) * kDim;
        const std::span<const bfloat16> xh = in.x_host();
        for (std::size_t i = 0; i < valid; ++i) {
            x[i] = static_cast<float>(xh[i]);
        }
        perf::mark(bd(), in.layer, perf::Event::pool_start);
        const int spin = in.step.mode == dense::Mode::Prefill ? -1 : options.decode_spin_us;
        cold->start(
            in.layer, std::span<const float>(x).first(valid), in.rows, cold_picks, std::span(y).first(valid), spin);
    }

    void hot_phase(const dense::MoeDeviceInput& in) {
        const int R = static_cast<int>(in.x_fp8.logical_shape()[-2]);
        if (placement.slots[in.layer] > 0) {
            if (R > decode_rows && (!pending || pending->layer != in.layer)) {
                // Open's warm-up (docs/architecture.md § 6.3) runs the chunk shape with no route: one pick of weight
                // 0 runs the prefill ops once, before the captures, and adds exactly 0. The next route rewrites it.
                const HotPick none{.row = 0, .expert = 0, .slot = 0, .weight = 0.0f};
                hot->write_picks(in.layer, R, std::span(&none, 1));
            }
            hot->enqueue(in.layer, the_cache().slots(in.layer), in.x_fp8, work->hot_sum(R));
        } else if (any_slots) {
            // The Hot sum is shared by all layers: it still holds an earlier layer's sum.
            work->zero_hot(R);
        }
    }

    void cold_phase(const dense::MoeInput& in) {
        if (!pending || pending->layer != in.layer) {
            throw std::logic_error("MoeStep: cold() without route() of layer " + std::to_string(in.layer));
        }
        const placement::LayerStep& step = *pending;
        moe::CacheSeam& c = the_cache();
        placement::LayerTiming& t = timings[in.layer];
        const int R = shape_rows(in.rows);
        if (!options.overlap) {
            {
                const perf::Scope wait(bd(), perf::Part::device_b);
                const auto t0 = Clock::now();
                work->wait_device();
                t.device_ms = ms_since(t0);
            }
            start_cold(in);
        }
        if (cold_started) {
            {
                const perf::Scope gate(bd(), perf::Part::promotion);
                c.resume_writes();
            }
            try {
                observe(step);
            } catch (...) {
                cold->wait();  // no device call while the gate is open: close it before the error goes up
                c.pause_writes();
                throw;
            }
            const perf::Scope cold_scope(bd(), perf::Part::cold);
            perf::mark(bd(), in.layer, perf::Event::wait_entered);
            const host::JobTimes job = cold->wait();
            perf::mark(bd(), in.layer, perf::Event::wait_returned);
            perf::mark(bd(), in.layer, perf::Event::pool_first_task, job.first_task);
            perf::mark(bd(), in.layer, perf::Event::pool_done, job.done);
            t.cpu_ms = std::chrono::duration<float, std::milli>(job.done - job.start).count();
            const perf::Scope gate(bd(), perf::Part::promotion);
            c.pause_writes();
        } else {
            observe(step);
        }
        // The staging's rows from `dirty` on are 0. A layer without Cold picks only zeroes what is not 0 yet: zeros
        // after zeros write nothing.
        int& dirty = cold_rows[R];
        const perf::Scope write(bd(), perf::Part::sync);
        std::vector<dense::E0Region> regions;
        if (cold_started) {
            regions = dense::e0_regions(dirty, in.rows);
            dirty = in.rows;
        } else if (dirty > 0) {
            regions.push_back({.first_row = 0, .rows = dirty, .zero = true});
            dirty = 0;
        }
        cold_started = false;
        perf::count_writes(bd(), perf::Write::l3, regions.size());
        for (const dense::E0Region& region : regions) {
            const std::span<const float> src = region.zero ? std::span<const float>{}
                                                           : std::span<const float>(y).subspan(
                                                                 static_cast<std::size_t>(region.first_row) * kDim,
                                                                 static_cast<std::size_t>(region.rows) * kDim);
            work->write_cold(R, region.first_row, region.rows, src);
        }
        perf::mark(bd(), in.layer, perf::Event::l3_written);
    }

    // The Policy's observe and the Usage Profile's count of the pending layer: host-only, so they run while the
    // write gate is open.
    void observe(const placement::LayerStep& step) {
        const perf::Scope routing(bd(), perf::Part::routing);
        if (!options.forced) {
            policy->observe(step);
        }
        profile.count(step);
    }

    void tick(placement::Phase phase, std::uint32_t tokens, std::uint32_t session) {
        const placement::Tick t{.phase = phase, .tokens = tokens, .results = results, .hints = {}};
        const perf::Scope routing(bd(), perf::Part::routing);
        placement::Decisions d;
        if (!options.forced) {
            d = policy->tick(t);
            const perf::Scope apply(bd(), perf::Part::promotion);
            the_cache().apply(d);
        }
        if (trace != nullptr) {
            trace->tick(t, d, session);
        }
        results.clear();
    }

    // docs/architecture.md § 8.2.6: prompt rows wait for their Session's end_prompt(); a step with decode or score
    // rows ticks once over them, as decode if any is a decode row, for the first of them's request.
    void end(const dense::Step&) {
        close_layer();
        last.assign(timings.begin(), timings.end());
        std::uint32_t ticked = 0, first = 0;
        bool decode = false;
        for (std::size_t i = 0; i < step_rows; ++i) {
            if (row_phase[i] == placement::Phase::prefill) {
                ++sessions[static_cast<std::size_t>(row_session[i])].prompt_rows;
            } else {
                first = ticked == 0 ? row_number[i] : first;
                ++ticked;
                decode = decode || row_phase[i] == placement::Phase::decode;
            }
        }
        if (ticked > 0) {
            tick(decode ? placement::Phase::decode : placement::Phase::score, ticked, first);
        }
        const perf::Scope gate(bd(), perf::Part::promotion);
        the_cache().resume_writes();
    }

    void end_prompt(int s) {
        check_session(s, "end_prompt");
        Session& x = sessions[static_cast<std::size_t>(s)];
        tick(placement::Phase::prefill, x.prompt_rows, x.number);
        x.prompt_rows = 0;
    }

    void load_initial_experts(bool wait, std::function<void(const InitialLoadReport&)> done) {
        moe::CacheSeam& c = the_cache();
        c.start_initial_load(std::move(done));
        if (wait || fixed()) {
            c.wait_initial_load();
        }
        if (fixed()) {
            c.freeze();
        }
    }
};

MoeStep::MoeStep(
    const ModelDir& model_dir,
    host::ThreadPool& pool,
    const placement::Config& config,
    placement::UsageProfile& profile,
    placement::TraceRecorder* trace,
    const ExpertCacheConfig& cache_config,
    reader::Reader& reader,
    MoeOptions options) :
    impl_(std::make_unique<Impl>(
        moe::make_backend(model_dir, pool, cache_config, reader),
        moe::make_policy(config, options),
        profile,
        trace,
        std::move(options))) {}

MoeStep::MoeStep(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

MoeStep::~MoeStep() = default;

void MoeStep::prepare(const dense::Context& ctx) {
    impl_->backend->bind(ctx.device);
    impl_->prepare(ctx.decode_rows, ctx.chunk_tokens);
}

void MoeStep::begin(const dense::Step& step) { impl_->begin(step); }
void MoeStep::route(const dense::MoeInput& in) { impl_->route(in); }
void MoeStep::hot(const dense::MoeDeviceInput& in) { impl_->hot_phase(in); }
void MoeStep::cold(const dense::MoeInput& in) { impl_->cold_phase(in); }

void MoeStep::combine(const dense::MoeDeviceInput& in, ttnn::Tensor& out) {
    impl_->work->combine(static_cast<int>(in.x_fp8.logical_shape()[-2]), out);
}

void MoeStep::end(const dense::Step& step) { impl_->end(step); }
void MoeStep::end_prompt(int session) { impl_->end_prompt(session); }

void MoeStep::reset(int session) {
    check_session(session, "reset");
    impl_->reset_session(session);
}

void MoeStep::load_initial_experts(bool wait, std::function<void(const InitialLoadReport&)> done) {
    impl_->load_initial_experts(wait, std::move(done));
}

ExpertCache& MoeStep::cache() {
    ExpertCache* real = impl_->cache ? impl_->cache->real() : nullptr;
    if (real == nullptr) {
        throw std::logic_error("MoeStep: no ExpertCache (before prepare(), or over fakes)");
    }
    return *real;
}

MoeCounters MoeStep::counters() const { return impl_->counters; }

MoeCounters MoeStep::counters(int session) const {
    check_session(session, "counters");
    return impl_->sessions[static_cast<std::size_t>(session)].counters;
}

std::span<const placement::LayerTiming> MoeStep::last_step() const { return impl_->last; }

namespace moe::detail {

std::unique_ptr<MoeStep> Access::make(
    std::unique_ptr<Backend> backend,
    std::unique_ptr<placement::Policy> policy,
    placement::UsageProfile& profile,
    placement::TraceRecorder* trace,
    MoeOptions options) {
    return std::unique_ptr<MoeStep>(new MoeStep(
        std::make_unique<MoeStep::Impl>(std::move(backend), std::move(policy), profile, trace, std::move(options))));
}

void Access::prepare(MoeStep& step, int decode_rows, int chunk_tokens) {
    step.impl_->prepare(decode_rows, chunk_tokens);
}

}  // namespace moe::detail

}  // namespace ttiom
