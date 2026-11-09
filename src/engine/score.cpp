// SPDX-License-Identifier: Apache-2.0

// A score request (002-ENGINE/ENGINE/SCORE spec): parsing, the Score Windows on the Step Thread, the row math.

#include "engine/score.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <string>
#include <vector>

#include "engine/request.hpp"

namespace ttiom::engine::detail {

using nlohmann::json;

namespace {

constexpr std::size_t window_rows = 16;

[[noreturn]] void bad_tokens(const std::string& reason) { throw BadField("tokens: " + reason); }

double ms_between(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

}  // namespace

// Only `tokens` gets here: parse() rejects every other field, the sampling fields and `text` included.
void parse_score(const json& o, Request& r, const Limits& limits) {
    r.kind = Kind::score;
    r.sampling.seed = 0;  // decision 3: a score request reports seed 0
    const auto it = o.find("tokens");
    if (it == o.end()) {
        bad_tokens("missing");
    }
    if (!it->is_array()) {
        bad_tokens("not an array");
    }
    const auto n = static_cast<std::int64_t>(it->size());
    if (n < 2) {
        bad_tokens(std::to_string(n) + " tokens, a score request needs at least 2");
    }
    if (n > limits.context_length) {
        bad_tokens(std::to_string(n) + " tokens pass context_length " + std::to_string(limits.context_length));
    }
    r.tokens.reserve(it->size());
    for (const json& t : *it) {
        const bool in_range = t.is_number_unsigned()
                                  ? t.get<std::uint64_t>() <= std::numeric_limits<std::int32_t>::max()
                                  : t.is_number_integer() && t.get<std::int64_t>() >= 0 &&
                                        t.get<std::int64_t>() <= std::numeric_limits<std::int32_t>::max();
        if (!in_range) {
            bad_tokens("not an integer in 0..2^31-1");
        }
        r.tokens.push_back(static_cast<std::int32_t>(t.get<std::int64_t>()));
    }
}

void run_score(Running& r) {
    const Request& q = r.request;
    r.positions = 0;
    for (const std::int32_t id : q.tokens) {
        if (id >= r.info.vocab) {
            r.reject(
                "tokens: id " + std::to_string(id) + " is outside the vocabulary of " + std::to_string(r.info.vocab));
            return;
        }
    }
    const auto n = static_cast<std::int64_t>(q.tokens.size());
    if (n > r.info.max_context) {
        r.reject(
            "tokens: " + std::to_string(n) + " tokens pass the model's context of " +
            std::to_string(r.info.max_context));
        return;
    }
    r.prompt_tokens = n;
    r.publish();

    r.begin();
    const auto vocab = static_cast<std::size_t>(r.info.vocab);
    std::vector<float> logits(window_rows * vocab);
    const perf::Totals at_start = r.backend.breakdown();
    const auto start = Clock::now();
    const bool timed = r.breakdown_timed();
    double rows_ms = 0;  // score_row's host top-k: the score phase's sampling_ms
    std::int64_t emitted = 0;
    for (std::int64_t a = 0; a < n - 1; a += static_cast<std::int64_t>(window_rows)) {
        if (r.cancelled()) {
            r.take_segments("score");
            r.final("cancel");
            return;
        }
        const auto t = std::min(window_rows, static_cast<std::size_t>(n - 1 - a));
        const auto ids = std::span(q.tokens).subspan(static_cast<std::size_t>(a), t);
        r.backend.window(ids, std::span(logits).subspan(0, t * vocab));
        for (std::size_t row = 0; row < t; ++row) {
            const std::int64_t pos = a + static_cast<std::int64_t>(row);
            const std::int32_t target = q.tokens[static_cast<std::size_t>(pos) + 1];
            const auto values = std::span<const float>(logits).subspan(row * vocab, vocab);
            const auto t0 = timed ? Clock::now() : Clock::time_point{};
            const ScoreRow row_result = score_row(values, target, r.info.eos);
            if (timed) {
                rows_ms += ms_between(t0, Clock::now());
            }
            r.event(score_event(q.id, pos, target, row_result));
        }
        emitted += static_cast<std::int64_t>(t);
        r.positions = emitted;
        r.timings.score_ms = ms_between(start, Clock::now());
        r.timings.score = r.backend.breakdown() - at_start;
        r.timings.score[perf::Part::sampling] += rows_ms;
        r.publish();
    }
    r.take_segments("score");
    r.final("done");
}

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

json score_event(const std::string& id, std::int64_t pos, std::int32_t target, const ScoreRow& r) {
    json top = json::array();
    for (const auto& [t, lp] : r.top) {
        top.push_back(json::array({t, lp}));
    }
    return {
        {"type", "score"},
        {"id", id},
        {"pos", pos},
        {"target", target},
        {"logp", r.logp},
        {"argmax", r.argmax},
        {"logp_argmax", r.logp_argmax},
        {"logp_eos", r.logp_eos},
        {"top", std::move(top)}};
}

}  // namespace ttiom::engine::detail
