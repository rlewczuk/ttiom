// SPDX-License-Identifier: Apache-2.0

#include "sweep.hpp"

#include <algorithm>
#include <cmath>
#include <deque>
#include <memory>
#include <nlohmann/json.hpp>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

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
        // Only the Expert Cache's Results: the Host Cache's (ids from kFirstPrefetchId) wait for TRACE-REPLAY's
        // three-tier replay.
        std::erase_if(tick.results, [](const Result& r) { return r.id >= kFirstPrefetchId; });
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

class Replayer {
public:
    Replayer(
        const Trace& trace,
        const UsageProfile& profile,
        const Budgets& budgets,
        const Config& config,
        const Options& options) :
        trace_(trace), budgets_(budgets), options_(options), policy_(make_policy(config)) {
        check_dims();
        const CardPlacement p = policy_->initial(budgets, profile).cards.at(0);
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
    }

    Metrics run() {
        std::uint32_t r = 0;
        for (const Segment& seg : trace_.segments) {
            ++r;
            if (options_.model == CacheModel::recorded && seg.tick && !commit_recorded(*seg.tick, r)) {
                break;
            }
            for (const TraceStep& s : seg.steps) {
                if (options_.model == CacheModel::emulated) {
                    commit_emulated(s.begin_ms, s.phase);
                }
                step(s);
            }
            if (seg.tick && !tick(*seg.tick, r)) {
                break;
            }
        }
        return std::move(m_);
    }

private:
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
    }

    // The Results of tick r, committed before its segment's steps.
    bool commit_recorded(const TickRecord& tick, std::uint32_t r) {
        for (const Result& res : tick.results) {
            if (!known_.contains(res.id)) {
                m_.diverged_tick = r;
                return false;
            }
            if (res.status == Result::Status::done) {
                make_resident(res.id, tick.phase != Phase::prefill);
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
            policy_->observe(view);
        }
    }

    bool tick(const TickRecord& rec, std::uint32_t r) {
        ++m_.ticks;
        Tick t = rec.view();
        if (options_.model == CacheModel::emulated) {
            t.results = results_;
        }
        if (options_.keep_promotions) {
            for (const Result& res : t.results) {
                if (!known_.at(res.id).load) {
                    m_.results.emplace_back(r, res.id);
                }
            }
        }
        const Decisions d = policy_->tick(t);
        results_.clear();
        const bool decode = rec.phase != Phase::prefill;
        for (const Promotion& p : d.promote) {
            known_[p.id] = {p.layer, p.expert, p.replaces, false};
            ++m_.promotions;
            m_.decode_promotions += decode ? 1 : 0;
            if (options_.keep_promotions) {
                m_.decided.emplace_back(r, p);
            }
            if (options_.model == CacheModel::emulated) {
                submit(p.id, ms_of(rec.t_ns));
            }
        }
        if (options_.model == CacheModel::recorded && d.promote != rec.decisions.promote) {
            m_.diverged_tick = r;
            return false;
        }
        return true;
    }

    const Trace& trace_;
    const Budgets& budgets_;
    Options options_;
    std::unique_ptr<Policy> policy_;
    Metrics m_;
    std::vector<std::uint8_t> resident_;
    std::vector<std::uint8_t> on_device_;
    std::unordered_map<std::uint32_t, Known> known_;
    std::deque<Queued> queue_;
    double last_finish_ = 0;
    std::vector<Result> results_;  // emulated: committed since the last tick
};

}  // namespace

Metrics replay(
    const Trace& trace,
    const UsageProfile& profile,
    const Budgets& budgets,
    const Config& placement,
    const Options& options) {
    return Replayer(trace, profile, budgets, placement, options).run();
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

std::string key_of(const std::string& key) {
    const std::string k = key.starts_with("placement.strata.") ? key.substr(17) : key;
    if (std::find(kStrataKeys.begin(), kStrataKeys.end(), k) == kStrataKeys.end() && k != "prefill.chunk_tokens" &&
        k != "cache.reserve_mib") {
        throw std::invalid_argument("sweep: unknown key " + key);
    }
    return k;
}

}  // namespace

std::pair<std::string, double> parse_setting(const std::string& kv) {
    const std::size_t eq = kv.find('=');
    if (eq == std::string::npos) {
        throw std::invalid_argument("sweep: " + kv + " is not K=V");
    }
    const std::string k = key_of(kv.substr(0, eq)), v = kv.substr(eq + 1);
    std::size_t used = 0;
    double value = 0;
    try {
        value = std::stod(v, &used);
    } catch (const std::logic_error&) {
        used = 0;
    }
    if (v.empty() || used != v.size() || !std::isfinite(value)) {
        throw std::invalid_argument("sweep: " + kv + ": the value is not a number");
    }
    return {k, value};
}

std::vector<Settings> grid_rows(const Settings& base, const nlohmann::json& grid) {
    std::vector<std::pair<std::string, std::vector<double>>> axes;
    if (!grid.is_null()) {
        if (!grid.is_object()) {
            throw std::invalid_argument("sweep: the grid is not a JSON object");
        }
        for (const auto& [key, values] : grid.items()) {
            const bool numbers = values.is_array() &&
                                 std::all_of(values.begin(), values.end(), [](const auto& v) { return v.is_number(); });
            if (!numbers) {
                throw std::invalid_argument("sweep: grid key " + key + " is not a list of numbers");
            }
            axes.emplace_back(key_of(key), values.get<std::vector<double>>());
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
    nlohmann::json strata = nlohmann::json::object();
    for (const auto& [k, v] : row) {
        if (std::find(kStrataKeys.begin(), kStrataKeys.end(), k) != kStrataKeys.end()) {
            strata[k] = v;  // parse_config checks the range and, for the counts, that it is whole
        }
    }
    return parse_config({{"strata", strata}});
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

}  // namespace ttiom::placement::sweep
