// SPDX-License-Identifier: Apache-2.0

#include "sweep.hpp"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <span>
#include <deque>
#include <memory>
#include <nlohmann/json.hpp>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <variant>
#include <vector>

#include "host_emu.hpp"
#include "reader_emu.hpp"
#include "ttiom/placement/policy.hpp"
#include "ttiom/placement/strata_policy.hpp"
#include "ttiom/placement/usage_profile.hpp"

namespace ttiom::placement::sweep {

namespace {

double ms_of(std::uint64_t ns) { return static_cast<double>(ns) / 1e6; }

double step_ms(const TraceStep& s) {
    double sum = 0;
    for (const StepRecord& r : s.layers) {
        if ((r.flags & 2) != 0 && std::isfinite(r.timing.layer_ms)) {
            sum += r.timing.layer_ms;
        }
    }
    return sum;
}

// A step record continues the current step unless its layer does not follow the last one's.
bool same_step(const TraceStep& s, const StepRecord& r) {
    const StepRecord& last = s.layers.back();
    return r.layer > last.layer && r.phase == last.phase && r.pos == last.pos && r.session == last.session &&
           r.tokens == last.tokens;
}

}  // namespace

Trace load_trace(const std::filesystem::path& path) {
    TraceReader reader(path);
    Trace out{reader.header(), {}};
    Segment seg;
    double previous_tick_ms = 0;
    auto place = [&](Segment& s, const double end_ms) {  // begin times of a segment's steps
        if (s.steps.size() == 1) {
            s.steps[0].begin_ms = previous_tick_ms;
            return;
        }
        double t = end_ms;
        for (auto it = s.steps.rbegin(); it != s.steps.rend(); ++it) {
            t -= step_ms(*it);
            it->begin_ms = std::max(t, previous_tick_ms);
        }
    };
    while (auto record = reader.next()) {
        if (auto* step = std::get_if<StepRecord>(&*record)) {
            if (seg.steps.empty() || !same_step(seg.steps.back(), *step)) {
                seg.steps.push_back({step->phase, step->tokens, 0.0, {}});
            }
            seg.steps.back().layers.push_back(std::move(*step));
            continue;
        }
        auto& tick = std::get<TickRecord>(*record);
        // tick.results keeps the Expert Cache's Results; the Host Cache's (ids from kFirstPrefetchId) go apart.
        const auto host = [](const Result& r) { return r.id >= kFirstPrefetchId; };
        if (std::any_of(tick.results.begin(), tick.results.end(), host)) {
            seg.all_results = tick.results;
            std::copy_if(tick.results.begin(), tick.results.end(), std::back_inserter(seg.host_results), host);
            std::erase_if(tick.results, host);
        }
        const double t = ms_of(tick.t_ns);
        place(seg, t);
        previous_tick_ms = t;
        seg.tick = std::move(tick);
        out.segments.push_back(std::move(seg));
        seg = {};
    }
    if (reader.truncated()) {
        throw std::runtime_error("sweep: " + path.string() + " is truncated");
    }
    if (!seg.steps.empty()) {
        double t = previous_tick_ms;
        for (TraceStep& s : seg.steps) {
            s.begin_ms = t;
            t += step_ms(s);
        }
        out.segments.push_back(std::move(seg));
    }
    return out;
}

namespace {

struct Known {  // a Promotion the replay decided (or an initial load)
    std::uint16_t layer;
    Expert expert, replaces;
    bool load;
};

struct Queued {
    std::uint32_t id;
    double finish_ms;
};

struct Upload {  // a Promotion through the link (the time model): committed at the first step at or after finish
    double finish_ms;
    Result result;
};

struct Ready {  // a Promotion's SSD part read, or none needed: its upload may start
    std::uint32_t id;
    double ready_ms, submit_ms, start_ms;
};

constexpr std::uint32_t kDecodeRows = 32;  // a step of more rows is a chunk step (MoeRoute's)

bool same_decisions(const Decisions& a, const Decisions& b) {
    return a.promote == b.promote && a.evict == b.evict && a.prefetch == b.prefetch && a.cancel == b.cancel &&
           a.admit == b.admit && a.host_evict == b.host_evict && a.release == b.release && a.tail_set == b.tail_set &&
           a.tail_clear == b.tail_clear;
}

// Whether a step ticks: it has a decode or score row (docs/architecture.md § 8.2.6).
bool ticks(const TraceStep& s) {
    if (s.layers.empty()) {
        return false;
    }
    const StepRecord& r = s.layers.front();
    if (r.phases.empty()) {
        return r.phase != Phase::prefill;
    }
    return std::any_of(r.phases.begin(), r.phases.end(), [](Phase p) { return p != Phase::prefill; });
}

class Replayer {
public:
    Replayer(
        const Trace& trace,
        const UsageProfile& profile,
        const Budgets& budgets,
        Policy& policy,
        const Options& options) :
        trace_(trace), budgets_(budgets), options_(options), policy_(policy) {
        check_dims();
        if (!options_.record.empty()) {
            Config c;
            c.trace = options_.record;
            c.policy = std::string(policy_.name());
            const std::uint64_t unix_ns = trace.header.start_unix_ns;
            rec_ = open_trace(
                c,
                {budgets.layers, budgets.experts, budgets.picks},
                TraceClock{[unix_ns] { return unix_ns; }, [t = t_ns_] { return *t; }});
            if (!rec_) {
                throw std::runtime_error("sweep: cannot record to " + options_.record.string());
            }
        }
        const Placement placement = policy_.initial(budgets, profile);
        const CardPlacement& p = placement.cards.at(0);
        m_.slots = p.slots;
        m_.layer_decode_picks.assign(budgets.layers, 0);
        m_.layer_decode_hot.assign(budgets.layers, 0);
        resident_.assign(std::size_t{budgets.layers} * budgets.experts, 0);
        for (const Promotion& load : p.loads) {
            known_[load.id] = {load.layer, load.expert, -1, true};
            if (options_.model == CacheModel::emulated) {
                submit(load.id, options_.io.loads_start_ms);
            }
        }
        // Recorded, a 2.0 trace has no Host Results to commit: no Host side, as without Host classes.
        const TraceHeader& h = trace.header;
        const bool host_results = h.major > 2 || (h.major == 2 && h.minor >= 1);
        if (!budgets.host.classes.empty() && (options_.model == CacheModel::emulated || host_results)) {
            m_.host = true;
            m_.coded_form = budgets.host.copies_feed_promotions;
            host_ = std::make_unique<HostEmu>(
                budgets.host, budgets.layers, budgets.experts, profile_heat(profile, options_.heat_scale));
            route_ = std::make_unique<MoeRoute>(*host_, budgets.host.classes[0].reserve_floor, budgets.experts);
            host_->start_fill(fill_order(placement.host_loads, budgets.experts));
            if (options_.model == CacheModel::emulated && options_.reader) {
                start_reader(*options_.reader);
            }
        }
    }

    Metrics run() {
        std::uint32_t r = 0;
        for (const Segment& seg : trace_.segments) {
            ++r;
            if (options_.model == CacheModel::recorded && seg.tick && !commit_recorded(seg, r)) {
                break;
            }
            for (const TraceStep& s : seg.steps) {
                if (options_.model == CacheModel::emulated) {
                    const double begin = s.begin_ms + w_;
                    if (reader_) {
                        collect(begin);
                    }
                    commit_emulated(begin, s.phase);
                    land_host_loads(s);
                }
                step(s);
            }
            if (seg.tick && !tick(seg, r)) {
                break;
            }
        }
        if (reader_) {
            collect(end_ms_);  // the reads that ended by the replay's end
            m_.ssd_bytes = reader_->bytes();
            m_.wasted_prefetch_bytes = host_->wasted();
        }
        rec_.reset();  // flushed
        return std::move(m_);
    }

private:
    // The fill from t = 0, as many reads in flight as drives (fill_run's lanes); io.fill 0: all landed at once.
    void start_reader(const ReaderModel& rm) {
        reader_ = std::make_unique<ReaderEmu>(rm.drives);
        m_.timed = true;
        for (const DriveModel& d : rm.drives) {
            rates_.push_back(d.rate_bps);
        }
        const std::vector<HostEmu::Started> fill = host_->take_started();
        if (!rm.fill) {
            host_->land_all();
            return;
        }
        std::vector<std::pair<std::uint32_t, std::uint64_t>> reads;
        reads.reserve(fill.size());
        for (const HostEmu::Started& f : fill) {
            reads.emplace_back(f.id, f.bytes);
        }
        reader_->start_fill(0, reads, rm.drives.size(), rm.part_bytes);
    }

    // The reads that ended by t: Host loads land, Promotions' SSD parts go to the link.
    void collect(double t) {
        for (const ReadEnd& e : reader_->advance(t)) {
            if (options_.keep_detail) {
                m_.read_log.push_back(e);
            }
            if (e.tag == ReaderEmu::kNoTag) {
                continue;
            }
            if (e.tag >= kFirstPrefetchId) {
                host_->land(
                    e.tag,
                    e.cancelled ? Result::Status::cancelled : Result::Status::done,
                    e.bytes,
                    static_cast<float>(e.start_ms - e.submit_ms),
                    static_cast<float>(e.end_ms - e.start_ms));
            } else {
                ready_.push_back({e.tag, e.end_ms, e.submit_ms, e.start_ms});
            }
        }
        // One link FIFO, in the order the uploads may start; all of them are ready by t.
        std::stable_sort(
            ready_.begin(), ready_.end(), [](const Ready& a, const Ready& b) { return a.ready_ms < b.ready_ms; });
        for (const Ready& x : ready_) {
            const std::uint64_t bytes = budgets_.cards[0].slot_bytes.at(known_.at(x.id).layer);
            const double up = static_cast<double>(bytes) / options_.reader->link_bps * 1e3;
            const double start = std::max(x.ready_ms, link_free_);
            link_free_ = start + up;
            uploads_.push_back(
                {link_free_,
                 {x.id,
                  Result::Status::done,
                  bytes,
                  static_cast<float>(x.start_ms - x.submit_ms),
                  static_cast<float>(x.ready_ms - x.start_ms),
                  static_cast<float>(up)}});
        }
        ready_.clear();
    }

    // A Promotion decided at t: its SSD part through the reader unless a Host copy feeds it (MXFP4 with the bytes
    // in RAM), then the upload; io.free_swaps: done at t.
    void promote_timed(const Promotion& p, double t) {
        const ReaderModel& rm = *options_.reader;
        if (rm.free_swaps) {
            uploads_.push_back({t, {p.id, Result::Status::done, 0, 0.0f, 0.0f, 0.0f}});
            return;
        }
        if (budgets_.host.copies_feed_promotions && host_->holds_bytes(p.layer, p.expert)) {
            ready_.push_back({p.id, t, t, t});
            return;
        }
        reader_->submit(
            t, budgets_.cards[0].slot_bytes.at(p.layer), ByteClass::promotion, rm.promotion_part_bytes, p.id);
    }

    // When a demand read submitted at t lands: a join claims the load's read (raised, or a fill read not yet
    // submitted read whole); a load not in flight (a take-back, or already read) adds nothing.
    double land_of(const MoeRoute::Read& rd, double t) {
        if (rd.join) {
            const std::optional<std::uint32_t> ticket = reader_->claim(*rd.join, t);
            return ticket ? reader_->demand_end(*ticket) : t;
        }
        return reader_->demand_end(reader_->submit(t, rd.bytes, ByteClass::demand));
    }

    // A layer's felt wait at t_start (replay clock): max(0, t_land - t_start + b n_off - h).
    double felt(const StepRecord& rec, double t_start) {
        double t_land = t_start;
        for (const MoeRoute::Read& rd : route_->reads()) {
            t_land = std::max(t_land, land_of(rd, t_start));
        }
        const ColdFit& c = options_.cold;
        const double n_off = route_->offline_distinct() + route_->joins();
        const double device = (rec.flags & 2) != 0 && std::isfinite(rec.timing.device_ms) ? rec.timing.device_ms : 0.0;
        const double h = std::max(device, c.a + c.b * route_->host_picks());
        end_ms_ = std::max(end_ms_, t_land);
        return std::max(0.0, t_land - t_start + c.b * n_off - h);
    }
    void submit(std::uint32_t id, double at_ms) {
        const IoModel& io = options_.io;
        const double mib = static_cast<double>(budgets_.cards[0].slot_bytes.at(known_.at(id).layer)) / 1048576.0;
        const double finish = std::max(at_ms + io.latency_ms, last_finish_ + mib * io.ms_per_mib);
        last_finish_ = finish;
        queue_.push_back({id, finish});
    }

    void check_dims() const {
        const TraceHeader& h = trace_.header;
        const auto refuse = [&](const std::string& what) {
            throw std::invalid_argument("sweep: the trace's " + what + " differ from the budgets'");
        };
        if (h.layers != budgets_.layers || h.experts != budgets_.experts) {
            refuse(std::to_string(h.layers) + " x " + std::to_string(h.experts) + " experts");
        }
        for (const Segment& seg : trace_.segments) {
            for (const TraceStep& s : seg.steps) {
                for (const StepRecord& r : s.layers) {
                    if (r.k != budgets_.picks) {
                        refuse(std::to_string(r.k) + " picks per token");
                    }
                }
            }
        }
    }

    void make_resident(std::uint32_t id, bool decode) {
        const Known& k = known_.at(id);
        const std::size_t row = std::size_t{k.layer} * budgets_.experts;
        resident_[row + static_cast<std::size_t>(k.expert)] = 1;
        if (k.replaces >= 0) {
            resident_[row + static_cast<std::size_t>(k.replaces)] = 0;
            ++m_.evictions;
            m_.decode_evictions += decode ? 1 : 0;
        }
    }

    void commit_emulated(double begin_ms, Phase phase) {
        while (!queue_.empty() && queue_.front().finish_ms <= begin_ms) {
            const std::uint32_t id = queue_.front().id;
            queue_.pop_front();
            make_resident(id, phase != Phase::prefill);
            const std::uint64_t bytes = budgets_.cards[0].slot_bytes.at(known_.at(id).layer);
            results_.push_back({id, Result::Status::done, bytes, 0.0f, 0.0f, 0.0f});
        }
        while (!uploads_.empty() && uploads_.front().finish_ms <= begin_ms) {  // the time model's Promotions
            make_resident(uploads_.front().result.id, phase != Phase::prefill);
            results_.push_back(uploads_.front().result);
            uploads_.pop_front();
        }
    }

    // When a Host load (fill, prefetch) lands: with the reader, when its read ends (collect); without, every load
    // submitted before step s lands at its begin. Either commits at the begin, after the Expert Cache's commit, its
    // Result to the next tick.
    void land_host_loads(const TraceStep& /*s*/) {
        if (host_) {
            if (!reader_) {
                host_->land_all();
                (void)host_->take_started();
            }
            const std::vector<Result> h = host_->commit();
            results_.insert(results_.end(), h.begin(), h.end());
        }
    }

    // The Results of tick r, committed before its segment's steps.
    bool commit_recorded(const Segment& seg, std::uint32_t r) {
        const TickRecord& tick = *seg.tick;  // NOLINT(bugprone-unchecked-optional-access): the caller's check
        for (const Result& res : tick.results) {
            if (!known_.contains(res.id)) {
                m_.diverged_tick = r;
                return false;
            }
            if (res.status == Result::Status::done) {
                make_resident(res.id, tick.phase != Phase::prefill);
            }
        }
        if (host_) {
            for (const Result& res : seg.host_results) {
                if (!host_->commit_recorded(res)) {
                    m_.diverged_tick = r;
                    return false;
                }
            }
        }
        return true;
    }

    void step(const TraceStep& s) {
        const bool decode = s.phase != Phase::prefill;
        m_.tokens += s.tokens;
        if (decode) {
            m_.decode_tokens += s.tokens;
            ++m_.decode_steps;
        }
        const bool ticking = ticks(s);
        const bool timed = reader_ != nullptr;
        const bool chunk = s.tokens > kDecodeRows;
        double elapsed = 0, cpu = 0;  // the step's timed layer_ms so far; a chunk's cpu_ms
        chunk_reads_.clear();
        for (const StepRecord& rec : s.layers) {
            const std::size_t row = std::size_t{rec.layer} * budgets_.experts;
            on_device_.assign(rec.experts.size(), 0);
            const bool compare = (rec.flags & 1) != 0;
            for (std::size_t i = 0; i < rec.experts.size(); ++i) {
                const Expert e = rec.experts[i];
                if (e < 0) {
                    continue;
                }
                const std::uint8_t on = resident_[row + static_cast<std::size_t>(e)];
                on_device_[i] = on;
                ++m_.picks;
                m_.hot += on;
                if (decode) {
                    ++m_.decode_picks;
                    m_.decode_hot += on;
                    ++m_.layer_decode_picks[rec.layer];
                    m_.layer_decode_hot[rec.layer] += on;
                }
                if (compare) {
                    ++m_.compared;
                    m_.mismatches += on != rec.on_device[i] ? 1 : 0;
                    if (decode) {
                        ++m_.decode_compared;
                        m_.decode_mismatches += on != rec.on_device[i] ? 1 : 0;
                    }
                }
            }
            LayerStep view = rec.view();
            view.on_device = on_device_;
            if (host_) {
                view.tiers = route(rec, row, ticking);
            }
            if (timed) {
                const bool has_times = (rec.flags & 2) != 0;
                if (chunk) {
                    const std::span<const MoeRoute::Read> r = route_->reads();
                    chunk_reads_.insert(chunk_reads_.end(), r.begin(), r.end());
                    cpu += has_times && std::isfinite(rec.timing.cpu_ms) ? rec.timing.cpu_ms : 0.0;
                } else {
                    const double f = felt(rec, s.begin_ms + elapsed + w_);
                    w_ += f;
                    m_.felt_ms[static_cast<std::size_t>(s.phase)] += f;
                    if (options_.keep_detail) {
                        m_.layer_felt.push_back(f);
                    }
                }
                if (chunk && options_.keep_detail) {
                    m_.layer_felt.push_back(0.0);
                }
                elapsed += has_times && std::isfinite(rec.timing.layer_ms) ? rec.timing.layer_ms : 0.0;
            }
            if (rec_) {
                rec_->step(view, rec.timing);
            }
            policy_.observe(view);
        }
        if (timed && chunk) {  // its distinct Offline reads at its begin, in file order (layer-major)
            std::stable_sort(chunk_reads_.begin(), chunk_reads_.end(), [](const auto& a, const auto& b) {
                return std::tie(a.layer, a.expert) < std::tie(b.layer, b.expert);
            });
            const double begin = s.begin_ms + w_;
            double last = begin;
            for (const MoeRoute::Read& rd : chunk_reads_) {
                last = std::max(last, land_of(rd, begin));
            }
            const double wait = std::max(0.0, last - begin - cpu);
            end_ms_ = std::max(end_ms_, last);
            w_ += wait;
            m_.chunk_wait_ms += wait;
            ++m_.chunks;
        } else if (timed) {
            m_.felt_tokens[static_cast<std::size_t>(s.phase)] += s.tokens;
        }
        end_ms_ = std::max(end_ms_, s.begin_ms + elapsed + w_);
        if (host_ && !ticking) {  // a step that does not tick releases its transients without the Policy
            Decisions d;
            d.release = host_->transients();
            host_->apply(d);
        }
    }

    // The layer step through MOE's route: the tiers the Policy sees (the trace's, recorded), counted.
    std::span<const Tier> route(const StepRecord& rec, std::size_t row, bool ticking) {
        const bool recorded = options_.model == CacheModel::recorded && !rec.tiers.empty();
        skip_.clear();
        if (recorded) {
            for (const Tier t : rec.tiers) {
                skip_.push_back(t == Tier::skipped ? 1 : 0);
            }
        }
        route_->layer(
            rec.layer,
            rec.experts,
            skip_,
            std::span<const std::uint8_t>(resident_).subspan(row, budgets_.experts),
            rec.tokens,
            tiers_);
        const std::vector<Tier>& used = recorded ? rec.tiers : tiers_;
        const std::size_t k = rec.k;
        for (std::size_t i = 0; i < rec.experts.size(); ++i) {
            if (rec.experts[i] < 0) {
                continue;
            }
            if (!rec.tiers.empty()) {
                ++m_.tier_compared;
                m_.tier_mismatches += tiers_[i] != rec.tiers[i] ? 1 : 0;
            }
            const Tier t = used[i];
            ++m_.tier_picks[static_cast<std::size_t>(t)];
            const Phase phase = rec.phases.empty() ? rec.phase : rec.phases[i / k];
            if (phase != Phase::prefill) {
                ++m_.decode_tier_picks[static_cast<std::size_t>(t)];
                const double w = rec.weights[i];
                m_.decode_weight += w;
                m_.decode_device_weight += t == Tier::device ? w : 0.0;
                m_.decode_skipped_weight += t == Tier::skipped ? w : 0.0;
            }
        }
        if (ticking) {
            ++m_.decode_layer_steps;
            m_.decode_offline_distinct += route_->offline_distinct();
        }
        if (options_.keep_detail) {
            m_.layer_tiers.push_back(used);
        }
        return used;
    }

    bool tick(const Segment& seg, std::uint32_t r) {
        const TickRecord& rec = *seg.tick;  // NOLINT(bugprone-unchecked-optional-access): the caller's check
        ++m_.ticks;
        Tick t = rec.view();
        const bool recorded = options_.model == CacheModel::recorded;
        const double t_tick = ms_of(rec.t_ns) + w_;  // the replay clock
        if (!recorded) {
            t.results = results_;
            if (reader_) {
                end_ms_ = std::max(end_ms_, t_tick);
                reader_->run(t_tick);
                t.io.queued = reader_->queued();
                t.io.drive_rate_bps = rates_;
            } else if (host_) {
                t.io = {};  // the replay's own I/O state: none without the reader
            }
        } else if (host_ && !seg.all_results.empty()) {
            t.results = seg.all_results;
        }
        std::vector<ExpertRef> emulated;
        bool transients_differ = false;
        if (host_) {
            emulated = host_->transients();
            if (recorded && rec.host) {
                ++m_.transients_compared;
                transients_differ = emulated != rec.transients;
                m_.transients_mismatches += transients_differ ? 1 : 0;
            } else {
                t.transients = emulated;
            }
        }
        if (options_.keep_promotions) {
            for (const Result& res : t.results) {
                if (res.id < kFirstPrefetchId && !known_.at(res.id).load) {
                    m_.results.emplace_back(r, res.id);
                }
            }
        }
        const Decisions d = policy_.tick(t);
        if (rec_) {
            *t_ns_ = rec.t_ns;
            rec_->tick(t, d, rec.session);
        }
        results_.clear();
        const bool decode = rec.phase != Phase::prefill;
        for (const Promotion& p : d.promote) {
            known_[p.id] = {p.layer, p.expert, p.replaces, false};
            ++m_.promotions;
            m_.decode_promotions += decode ? 1 : 0;
            if (options_.keep_promotions) {
                m_.decided.emplace_back(r, p);
            }
            if (reader_) {
                promote_timed(p, t_tick);
            } else if (options_.model == CacheModel::emulated) {
                submit(p.id, ms_of(rec.t_ns));
            }
        }
        if (host_) {
            m_.admissions += d.admit.size();
            m_.host_evictions += d.host_evict.size();
            if (transients_differ) {  // the trace's transients are not the emulation's: release the emulation's
                Decisions own;
                own.release = emulated;
                host_->apply(own);
            } else {
                host_->apply(d);
            }
            host_->set_heat(policy_.heat());
        }
        if (reader_) {  // the Prefetches' reads, then the cancels of Host loads
            for (const HostEmu::Started& st : host_->take_started()) {
                reader_->submit(t_tick, st.bytes, ByteClass::prefetch, options_.reader->part_bytes, st.id);
            }
            for (const std::uint32_t id : d.cancel) {
                if (id >= kFirstPrefetchId) {
                    reader_->cancel_tag(id, t_tick);
                }
            }
        }
        if (options_.keep_detail) {
            TickLog log{{t.transients.begin(), t.transients.end()}, d};
            for (std::size_t c = 0; host_ && c < host_->classes(); ++c) {
                log.free.push_back(host_->free_slots(c));
                log.lingering.push_back(host_->lingering_slots(c));
            }
            m_.tick_log.push_back(std::move(log));
        }
        if (recorded && (rec.host ? !same_decisions(d, rec.decisions) : d.promote != rec.decisions.promote)) {
            m_.diverged_tick = r;
            return false;
        }
        return true;
    }

    const Trace& trace_;
    const Budgets& budgets_;
    Options options_;
    Policy& policy_;
    Metrics m_;
    std::vector<std::uint8_t> resident_;
    std::vector<std::uint8_t> on_device_;
    std::unordered_map<std::uint32_t, Known> known_;
    std::deque<Queued> queue_;
    double last_finish_ = 0;
    std::vector<Result> results_;  // emulated: committed since the last tick
    std::unique_ptr<HostEmu> host_;
    std::unique_ptr<MoeRoute> route_;
    std::vector<std::uint8_t> skip_;
    std::vector<Tier> tiers_;
    // The time model (Options::reader, emulated with Host classes).
    std::unique_ptr<ReaderEmu> reader_;
    std::vector<double> rates_;
    double w_ = 0;       // felt wait so far: replay clock - trace clock
    double end_ms_ = 0;  // the replay clock's latest time: step ends, landings, ticks
    std::vector<Ready> ready_;
    std::deque<Upload> uploads_;
    double link_free_ = 0;
    std::vector<MoeRoute::Read> chunk_reads_;
    // Options::record: the recorder, and its steady clock, the current source tick's t_ns (0 at the open).
    std::shared_ptr<std::uint64_t> t_ns_ = std::make_shared<std::uint64_t>(0);
    std::unique_ptr<TraceRecorder> rec_;
};

}  // namespace

Metrics replay(
    const Trace& trace, const UsageProfile& profile, const Budgets& budgets, Policy& policy, const Options& options) {
    return Replayer(trace, profile, budgets, policy, options).run();
}

Metrics replay(
    const Trace& trace,
    const UsageProfile& profile,
    const Budgets& budgets,
    const Config& placement,
    const Options& options) {
    const std::unique_ptr<Policy> policy = make_policy(placement);
    Options o = options;
    o.heat_scale = placement.strata.heat_scale;  // MOE's: the config's (moe_step.cpp)
    return replay(trace, profile, budgets, *policy, o);
}

Budgets budgets_of(const Trace& trace, std::uint64_t cache_bytes, std::vector<std::uint64_t> slot_bytes) {
    std::uint16_t picks = 0;
    for (const Segment& seg : trace.segments) {
        if (!seg.steps.empty() && !seg.steps.front().layers.empty()) {
            picks = seg.steps.front().layers.front().k;
            break;
        }
    }
    return {
        .layers = trace.header.layers,
        .experts = trace.header.experts,
        .picks = picks,
        .cards = {{cache_bytes, std::move(slot_bytes)}}};
}

std::vector<std::uint16_t> slot_counts(
    std::uint64_t cache_bytes, const std::vector<std::uint64_t>& slot_bytes, const UsageProfile& profile) {
    StrataPolicy policy;
    const Budgets budgets{
        .layers = profile.layers(),
        .experts = profile.experts(),
        .picks = static_cast<std::uint16_t>(profile.k()),
        .cards = {{cache_bytes, slot_bytes}}};
    return policy.initial(budgets, profile).cards.at(0).slots;
}

std::vector<std::uint64_t> table_5_1() { return std::vector<std::uint64_t>(40, 18'800'640); }

namespace {

const std::vector<std::string> kStrataKeys = {"heat_scale", "decay", "decay_tokens", "margin", "bonus", "max_inflight"};
const std::vector<std::string> kSweepKeys = {
    "prefill.chunk_tokens",
    "cache.reserve_mib",
    "host.bytes",
    "host.form",
    "host.reserve_floor",
    "io.drives",
    "io.link_gbps",
    "io.free_swaps",
    "io.fill"};

bool is_strata(const std::string& k) {
    return std::find(kStrataKeys.begin(), kStrataKeys.end(), k) != kStrataKeys.end();
}

// The canonical key: a strata key without its prefix, any other key as it is.
std::string key_of(const std::string& key) {
    const std::string k = key.starts_with("placement.strata.") ? key.substr(17) : key;
    if (!is_strata(k) && !k.starts_with("placement.") &&
        std::find(kSweepKeys.begin(), kSweepKeys.end(), k) == kSweepKeys.end()) {
        throw std::invalid_argument("sweep: unknown key " + key);
    }
    return k;
}

// The `placement` object with k (canonical) set to v.
void put(nlohmann::json& placement, const std::string& k, const nlohmann::json& v) {
    std::string path = is_strata(k) ? "strata." + k : k.substr(10);
    nlohmann::json* at = &placement;
    for (std::size_t dot = path.find('.'); dot != std::string::npos; dot = path.find('.')) {
        at = &(*at)[path.substr(0, dot)];
        path = path.substr(dot + 1);
    }
    (*at)[path] = v;
}

// Throws std::invalid_argument naming the key unless v is a value k takes.
void check(const std::string& k, const nlohmann::json& v) {
    if (!v.is_primitive() || v.is_null()) {
        throw std::invalid_argument("sweep: " + k + ": " + v.dump() + " is not a number, string or boolean");
    }
    if (is_strata(k) || k.starts_with("placement.")) {
        nlohmann::json placement = nlohmann::json::object();
        put(placement, k, v);
        (void)parse_config(placement);  // names the dotted key
        return;
    }
    if (k == "host.form") {
        if (!v.is_string() || (v != "iq2_xs" && v != "mxfp4")) {
            throw std::invalid_argument("sweep: host.form is iq2_xs or mxfp4, not " + v.dump());
        }
        return;
    }
    if (k == "io.drives") {
        if (!v.is_string()) {
            throw std::invalid_argument("sweep: io.drives takes RATE_GBPS:LATENCY_MS joined by +, not " + v.dump());
        }
        (void)parse_drives(v.get<std::string>());
        return;
    }
    const bool number = v.is_number();
    const double x = number ? v.get<double>() : 0;
    if (k == "io.link_gbps") {
        if (!number || !(x > 0) || !std::isfinite(x)) {
            throw std::invalid_argument("sweep: io.link_gbps takes a number above 0, not " + v.dump());
        }
        return;
    }
    if (k == "io.free_swaps" || k == "io.fill") {
        if (!number || (x != 0 && x != 1)) {
            throw std::invalid_argument("sweep: " + k + " takes 0 or 1, not " + v.dump());
        }
        return;
    }
    // The whole numbers are read as integers: at most 2^53 (exact in a double), host.reserve_floor a uint32.
    const double most = k == "host.reserve_floor" ? 4294967295.0 : 9007199254740992.0;
    const bool ok = k == "cache.reserve_mib" ? number && x >= 0 : number && x >= 1 && x <= most && x == std::floor(x);
    if (!ok) {
        throw std::invalid_argument(
            "sweep: " + k + " takes a " +
            (k == "cache.reserve_mib" ? std::string("number from 0")
                                      : "whole number from 1 to " + std::to_string(static_cast<std::uint64_t>(most))) +
            ", not " + v.dump());
    }
}

}  // namespace

std::vector<DriveModel> parse_drives(const std::string& text) {
    const auto refuse = [&] {
        throw std::invalid_argument(
            "sweep: io.drives takes RATE_GBPS:LATENCY_MS joined by +, each above 0, not \"" + text + "\"");
    };
    std::vector<DriveModel> out;
    std::size_t at = 0;
    while (true) {
        const std::size_t plus = text.find('+', at);
        const std::string one = text.substr(at, plus == std::string::npos ? std::string::npos : plus - at);
        const std::size_t colon = one.find(':');
        if (colon == std::string::npos) {
            refuse();
        }
        double rate = 0, latency = 0;
        try {
            std::size_t used_rate = 0, used_latency = 0;
            rate = std::stod(one.substr(0, colon), &used_rate);
            latency = std::stod(one.substr(colon + 1), &used_latency);
            if (used_rate != colon || used_latency != one.size() - colon - 1) {
                refuse();
            }
        } catch (const std::logic_error&) {
            refuse();
        }
        if (!(rate > 0) || !(latency > 0) || !std::isfinite(rate) || !std::isfinite(latency)) {
            refuse();
        }
        out.push_back({rate * 1e9, latency});
        if (plus == std::string::npos) {
            break;
        }
        at = plus + 1;
    }
    return out;
}

ReaderModel reader_of(const Settings& row) {
    ReaderModel r;
    const auto it = row.find("io.drives");
    r.drives = parse_drives(it == row.end() ? std::string(kDefaultDrives) : it->second.get<std::string>());
    if (const auto l = row.find("io.link_gbps"); l != row.end()) {
        r.link_bps = l->second.get<double>() * 1e9;
    }
    if (const auto f = row.find("io.free_swaps"); f != row.end()) {
        r.free_swaps = f->second.get<double>() == 1;
    }
    if (const auto f = row.find("io.fill"); f != row.end()) {
        r.fill = f->second.get<double>() == 1;
    }
    return r;
}

std::pair<std::string, nlohmann::json> parse_setting(const std::string& kv) {
    const std::size_t eq = kv.find('=');
    if (eq == std::string::npos) {
        throw std::invalid_argument("sweep: " + kv + " is not K=V");
    }
    const std::string k = key_of(kv.substr(0, eq)), v = kv.substr(eq + 1);
    std::size_t used = 0;
    double number = 0;
    try {
        number = std::stod(v, &used);
    } catch (const std::logic_error&) {
        used = 0;
    }
    nlohmann::json value;
    if (!v.empty() && used == v.size() && std::isfinite(number)) {
        constexpr double kExact = 9007199254740992.0;  // 2^53: whole numbers below it print without a fraction
        if (number == std::floor(number) && std::abs(number) < kExact) {
            value = static_cast<std::int64_t>(number);
        } else {
            value = number;
        }
    } else if (v == "true" || v == "false") {
        value = v == "true";
    } else {
        value = v;
    }
    check(k, value);
    return {k, value};
}

std::vector<Settings> grid_rows(const Settings& base, const nlohmann::json& grid) {
    std::vector<std::pair<std::string, std::vector<nlohmann::json>>> axes;
    if (!grid.is_null()) {
        if (!grid.is_object()) {
            throw std::invalid_argument("sweep: the grid is not a JSON object");
        }
        for (const auto& [key, values] : grid.items()) {
            if (!values.is_array()) {
                throw std::invalid_argument("sweep: grid key " + key + " is not a list");
            }
            const std::string k = key_of(key);
            for (const nlohmann::json& v : values) {
                check(k, v);
            }
            axes.emplace_back(k, values.get<std::vector<nlohmann::json>>());
        }
    }
    std::vector<Settings> rows{base};
    const bool any = !axes.empty() && std::all_of(axes.begin(), axes.end(), [](auto& a) { return !a.second.empty(); });
    std::vector<std::size_t> at(axes.size(), 0);
    while (any) {
        Settings row = base;
        for (std::size_t i = 0; i < axes.size(); ++i) {
            row[axes[i].first] = axes[i].second[at[i]];
        }
        rows.push_back(std::move(row));
        std::size_t i = 0;
        while (i < axes.size() && ++at[i] == axes[i].second.size()) {
            at[i++] = 0;
        }
        if (i == axes.size()) {
            break;
        }
    }
    return rows;
}

Config config_of(const Settings& row) {
    nlohmann::json placement = {{"strata", nlohmann::json::object()}};
    for (const auto& [k, v] : row) {
        if (is_strata(k) || k.starts_with("placement.")) {
            put(placement, k, v);  // parse_config checks the range and, for the counts, that it is whole
        }
    }
    return parse_config(placement);
}

std::uint64_t cache_bytes_for_total(
    std::uint32_t total, const std::vector<std::uint64_t>& slot_bytes, const UsageProfile& profile) {
    auto sum = [&](std::uint64_t b) {
        const std::vector<std::uint16_t> s = slot_counts(b, slot_bytes, profile);
        return std::accumulate(s.begin(), s.end(), 0u);
    };
    std::uint64_t lo = 0,
                  hi = std::accumulate(slot_bytes.begin(), slot_bytes.end(), std::uint64_t{0}) * profile.experts();
    while (lo < hi) {
        const std::uint64_t mid = lo + (hi - lo) / 2;
        if (sum(mid) >= total) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    if (sum(lo) != total) {
        throw std::invalid_argument("sweep: no cache_bytes gives " + std::to_string(total) + " slots");
    }
    return lo;
}

std::uint64_t settle(
    std::uint64_t budget,
    std::uint64_t scan_bytes_per_slot,
    const std::vector<std::uint64_t>& slot_bytes,
    const UsageProfile& profile) {
    auto largest = [](const std::vector<std::uint16_t>& s) { return *std::max_element(s.begin(), s.end()); };
    std::vector<std::uint16_t> p = slot_counts(budget, slot_bytes, profile);
    for (int pass = 2; pass <= 8; ++pass) {
        const std::uint64_t scan = scan_bytes_per_slot * largest(p);
        const std::uint64_t reduced = scan >= budget ? 0 : budget - scan;
        std::vector<std::uint16_t> next = slot_counts(reduced, slot_bytes, profile);
        const bool settled = largest(next) <= largest(p);
        p = std::move(next);
        if (settled) {
            return reduced;
        }
    }
    throw std::runtime_error("sweep: the largest layer kept growing");
}

ColdFit fit_cold(const Trace& trace) {
    double n = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (const Segment& seg : trace.segments) {
        for (const TraceStep& s : seg.steps) {
            if (s.phase == Phase::prefill) {
                continue;
            }
            for (const StepRecord& r : s.layers) {
                if ((r.flags & 3) != 3 || !std::isfinite(r.timing.cpu_ms)) {
                    continue;
                }
                const double x = static_cast<double>(std::count(r.on_device.begin(), r.on_device.end(), 0));
                const double y = r.timing.cpu_ms;
                n += 1;
                sx += x;
                sy += y;
                sxx += x * x;
                sxy += x * y;
            }
        }
    }
    ColdFit fit;
    fit.n = static_cast<std::uint64_t>(n);
    const double den = n * sxx - sx * sx;
    if (n > 0 && den != 0) {
        fit.b = (n * sxy - sx * sy) / den;
        fit.a = (sy - fit.b * sx) / n;
    }
    return fit;
}

TraceArg parse_trace_arg(const std::string& arg) {
    const std::size_t colon = arg.find(':');
    if (colon != std::string::npos && colon > 0 && arg.substr(0, colon).find('/') == std::string::npos) {
        return {arg.substr(0, colon), arg.substr(colon + 1)};
    }
    const std::filesystem::path p(arg);
    return {p.stem().string(), p};
}

Metrics pool(std::span<const Metrics> all) {
    if (all.empty()) {
        throw std::invalid_argument("sweep: pool of no replays");
    }
    if (all.size() == 1) {
        return all[0];
    }
    Metrics m;
    m.slots = all[0].slots;
    m.layer_decode_picks.assign(all[0].layer_decode_picks.size(), 0);
    m.layer_decode_hot.assign(all[0].layer_decode_hot.size(), 0);
    const auto add = [](auto& to, const auto& from) {
        for (std::size_t i = 0; i < to.size() && i < from.size(); ++i) {
            to[i] += from[i];
        }
    };
    for (const Metrics& x : all) {
        m.picks += x.picks;
        m.hot += x.hot;
        m.decode_picks += x.decode_picks;
        m.decode_hot += x.decode_hot;
        m.tokens += x.tokens;
        m.decode_tokens += x.decode_tokens;
        m.decode_steps += x.decode_steps;
        m.promotions += x.promotions;
        m.decode_promotions += x.decode_promotions;
        m.evictions += x.evictions;
        m.decode_evictions += x.decode_evictions;
        add(m.layer_decode_picks, x.layer_decode_picks);
        add(m.layer_decode_hot, x.layer_decode_hot);
        m.compared += x.compared;
        m.mismatches += x.mismatches;
        m.decode_compared += x.decode_compared;
        m.decode_mismatches += x.decode_mismatches;
        m.ticks += x.ticks;
        m.diverged_tick = std::max(m.diverged_tick, x.diverged_tick);
        m.host = m.host || x.host;
        m.coded_form = m.coded_form || x.coded_form;
        add(m.tier_picks, x.tier_picks);
        add(m.decode_tier_picks, x.decode_tier_picks);
        m.decode_layer_steps += x.decode_layer_steps;
        m.decode_offline_distinct += x.decode_offline_distinct;
        m.admissions += x.admissions;
        m.host_evictions += x.host_evictions;
        m.decode_weight += x.decode_weight;
        m.decode_device_weight += x.decode_device_weight;
        m.decode_skipped_weight += x.decode_skipped_weight;
        m.tier_compared += x.tier_compared;
        m.tier_mismatches += x.tier_mismatches;
        m.transients_compared += x.transients_compared;
        m.transients_mismatches += x.transients_mismatches;
        m.timed = m.timed || x.timed;
        add(m.felt_ms, x.felt_ms);
        add(m.felt_tokens, x.felt_tokens);
        m.chunk_wait_ms += x.chunk_wait_ms;
        m.chunks += x.chunks;
        add(m.ssd_bytes, x.ssd_bytes);
        m.wasted_prefetch_bytes += x.wasted_prefetch_bytes;
    }
    return m;
}

std::vector<Category> categories(std::span<const std::string> names) {
    std::vector<Category> out{{"all", {}}};
    for (std::size_t i = 0; i < names.size(); ++i) {
        out[0].traces.push_back(i);
    }
    if (names.size() < 2) {
        return out;
    }
    for (std::size_t i = 0; i < names.size(); ++i) {
        const auto it = std::find_if(out.begin() + 1, out.end(), [&](const Category& c) { return c.name == names[i]; });
        if (it == out.end()) {
            out.push_back({names[i], {i}});
        } else {
            it->traces.push_back(i);
        }
    }
    return out;
}

}  // namespace ttiom::placement::sweep
