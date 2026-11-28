// SPDX-License-Identifier: Apache-2.0

// A score request (002-ENGINE/ENGINE/SCORE spec): the Score Windows on the Step Thread, the row math.

#include "engine/score.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "engine/request.hpp"

namespace ttiom::engine::detail {

namespace {

constexpr std::size_t window_rows = 16;

double ms_between(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

class Score final : public Runner {
public:
    explicit Score(Running& r) : Runner(r) {}

    bool start() override {
        const Request& q = r_.request;
        r_.positions = 0;
        for (const std::int32_t id : q.tokens) {
            if (id >= r_.info.vocab) {
                r_.reject(
                    "tokens: id " + std::to_string(id) + " is outside the vocabulary of " +
                    std::to_string(r_.info.vocab));
                return false;
            }
        }
        n_ = static_cast<std::int64_t>(q.tokens.size());
        if (n_ > r_.info.max_context) {
            r_.reject(
                "tokens: " + std::to_string(n_) + " tokens pass the model's context of " +
                std::to_string(r_.info.max_context));
            return false;
        }
        r_.prompt_tokens = n_;
        logits_.resize(window_rows * static_cast<std::size_t>(r_.info.vocab));
        return true;
    }

    void admitted(const CacheMatch* /*match*/) override {
        r_.publish(
            {protocol::ProgressEvent{.id = r_.request.id, .prompt_tokens = n_, .prefilled = 0, .session = r_.session}});
    }

    std::optional<Feed> feed() override {
        if (at_ >= n_ - 1) {
            return std::nullopt;
        }
        const std::size_t t = rows();
        return Feed{
            .chunk = false,
            .kind = PartKind::score,
            .ids = std::span(r_.request.tokens).subspan(static_cast<std::size_t>(at_), t),
            .logits = std::span(logits_).subspan(0, t * static_cast<std::size_t>(r_.info.vocab))};
    }

    void fed(std::size_t /*rows*/) override { ran_ = true; }

    void after_step(std::optional<std::int32_t> /*sampled*/) override {
        if (!ran_) {
            return;
        }
        ran_ = false;
        const Request& q = r_.request;
        const auto vocab = static_cast<std::size_t>(r_.info.vocab);
        const bool timed = r_.breakdown_timed();
        double rows_ms = 0;  // score_row's host top-k: the score phase's sampling_ms
        const std::size_t t = rows();
        std::vector<protocol::Event> events;
        events.reserve(t);
        for (std::size_t row = 0; row < t; ++row) {
            const std::int64_t pos = at_ + static_cast<std::int64_t>(row);
            const std::int32_t target = q.tokens[static_cast<std::size_t>(pos) + 1];
            const auto values = std::span<const float>(logits_).subspan(row * vocab, vocab);
            const auto t0 = timed ? Clock::now() : Clock::time_point{};
            const ScoreRow row_result = score_row(values, target, r_.info.eos);
            if (timed) {
                rows_ms += ms_between(t0, Clock::now());
            }
            events.push_back(score_event(q.id, pos, target, row_result));
        }
        at_ += static_cast<std::int64_t>(t);
        r_.positions = at_;
        if (!r_.first_call) {
            throw std::logic_error("score: rows fed before any backend call");
        }
        r_.timings.score_ms = ms_between(*r_.first_call, Clock::now());
        r_.timings.score[perf::Part::sampling] += rows_ms;
        r_.publish(std::move(events));
        if (at_ >= n_ - 1) {
            r_.final(protocol::FinishReason::done);
        }
    }

private:
    std::size_t rows() const { return std::min(window_rows, static_cast<std::size_t>(n_ - 1 - at_)); }

    std::int64_t n_ = 0, at_ = 0;  // at_: the rows scored so far
    std::vector<float> logits_;
    bool ran_ = false;
};

}  // namespace

std::unique_ptr<Runner> make_score(Running& r) { return std::make_unique<Score>(r); }

ScoreRow score_row(std::span<const float> logits, std::int32_t target, std::int32_t eos) {
    double m = -std::numeric_limits<double>::infinity();
    for (const float l : logits) {
        m = std::max(m, static_cast<double>(l));
    }
    double sum = 0;
    for (const float l : logits) {
        sum += std::exp(static_cast<double>(l) - m);
    }
    const double lse = m + std::log(sum);
    const auto logp = [&](std::int32_t id) { return static_cast<double>(logits[static_cast<std::size_t>(id)]) - lse; };

    std::vector<std::int32_t> ids(logits.size());
    std::iota(ids.begin(), ids.end(), 0);
    const std::size_t k = std::min(score_top, ids.size());
    std::partial_sort(
        ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(k), ids.end(), [&](std::int32_t a, std::int32_t b) {
            // NaN ranks below every number, so the order stays strict weak on a non-finite row.
            const auto key = [&](std::int32_t i) {
                const float l = logits[static_cast<std::size_t>(i)];
                return std::isnan(l) ? -std::numeric_limits<float>::infinity() : l;
            };
            const float la = key(a), lb = key(b);
            return la > lb || (la == lb && a < b);
        });
    ScoreRow r{.logp = logp(target), .logp_argmax = 0, .logp_eos = logp(eos), .argmax = 0, .top = {}};
    r.top.reserve(k);
    for (std::size_t i = 0; i < k; ++i) {
        r.top.emplace_back(ids[i], logp(ids[i]));
    }
    if (!r.top.empty()) {
        r.argmax = r.top[0].first;
        r.logp_argmax = r.top[0].second;
    }
    return r;
}

protocol::ScoreEvent score_event(const std::string& id, std::int64_t pos, std::int32_t target, const ScoreRow& r) {
    return {
        .id = id,
        .pos = pos,
        .target = target,
        .logp = r.logp,
        .argmax = r.argmax,
        .logp_argmax = r.logp_argmax,
        .logp_eos = r.logp_eos,
        .top = r.top};
}

}  // namespace ttiom::engine::detail
