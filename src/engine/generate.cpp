// SPDX-License-Identifier: Apache-2.0

// A generate request on the Step Thread (002-ENGINE/ENGINE/REQUESTS spec § Generation).

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "engine/request.hpp"

namespace ttiom::engine::detail {

namespace {

double ms_between(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

// The stop string whose match ends first in `text`, ties by request order. A match must end past `old_len`, since
// the text before held none: each search starts at old_len − |s| + 1.
std::optional<std::string> find_stop(
    const std::vector<std::string>& stops, const std::string& text, std::size_t old_len) {
    std::optional<std::string> best;
    std::size_t best_end = 0;
    for (const std::string& s : stops) {
        const std::size_t from = old_len + 1 > s.size() ? old_len + 1 - s.size() : 0;
        const std::size_t at = text.find(s, from);
        if (at != std::string::npos && (!best || at + s.size() < best_end)) {
            best = s;
            best_end = at + s.size();
        }
    }
    return best;
}

}  // namespace

void run_generate(Running& r) {
    const Request& q = r.request;
    const std::int64_t limit = r.context_limit();

    std::vector<std::int32_t> prompt;
    if (q.text) {
        const auto t0 = Clock::now();
        prompt = r.codec.encode(*q.text);
        r.timings.tokenize_ms = ms_between(t0, Clock::now());
        if (prompt.empty()) {
            r.reject("text: no tokens");
            return;
        }
    } else {
        prompt = q.tokens;
        for (const std::int32_t id : prompt) {
            if (id >= r.info.vocab) {
                r.reject(
                    "tokens: id " + std::to_string(id) + " is outside the vocabulary of " +
                    std::to_string(r.info.vocab));
                return;
            }
        }
    }
    const auto n = static_cast<std::int64_t>(prompt.size());
    if (n >= limit) {
        r.reject(
            std::string(q.text ? "text" : "tokens") + ": " + std::to_string(n) + " tokens reach the context of " +
            std::to_string(limit));
        return;
    }
    r.prompt_tokens = n;
    r.publish();  // fail() during the prefill reports the prompt length

    Sampling sampling = q.sampling;
    if (r.reproducible()) {
        sampling = {.temperature = 0.0f, .top_p = 1.0f, .top_k = 0, .seed = 0};
        if (q.asks_sampling) {
            r.warning("sampling_overridden", q.id + ": Reproducible Mode samples greedily with seed 0");
        }
    }
    const std::int64_t max_tokens = q.max_tokens.value_or(limit - n);

    r.begin();
    const auto decoder = r.codec.decoder();
    const perf::Totals at_prefill = r.backend.breakdown();
    const auto prefill_start = Clock::now();
    const bool prefilled = r.backend.prefill(prompt, r.progress());
    const auto decode_start = Clock::now();
    const perf::Totals at_decode = r.backend.breakdown();
    r.timings.prefill_ms = ms_between(prefill_start, decode_start);
    r.timings.prefill = at_decode - at_prefill;
    r.take_segments("prefill");
    r.publish();
    if (!prefilled) {
        r.final("cancel");
        return;
    }

    std::string text;  // the pieces pushed so far, without the final flush (decision 7)
    auto last_event = prefill_start;
    std::int32_t previous = 0;
    for (std::uint64_t k = 0;; ++k) {
        if (k > 0) {
            if (r.cancelled()) {
                r.take_segments("decode");
                r.final("cancel");
                return;
            }
            r.backend.window(std::span(&previous, 1), {});
        }
        const std::int32_t id = r.backend.sample(sampling, k);
        previous = id;
        std::string piece = decoder->push(id);
        const std::size_t old_len = text.size();
        text += piece;
        ++r.completion_tokens;

        std::optional<std::string> reason;
        nlohmann::json extra = nlohmann::json::object();
        if (id == r.info.eos && !q.ignore_eos) {
            reason = "stop";
        } else if (const auto s = piece.empty() ? std::nullopt : find_stop(q.stop, text, old_len)) {
            reason = "stop";
            extra["stop_text"] = *s;
        } else if (r.completion_tokens == max_tokens || n + r.completion_tokens == limit) {
            reason = "length";
        }
        if (reason) {
            piece += decoder->flush();
        }
        const auto now = Clock::now();
        r.event({{"type", "token"}, {"id", q.id}, {"token", id}, {"text", piece}, {"ms", ms_between(last_event, now)}});
        last_event = now;
        r.timings.decode_ms = ms_between(decode_start, now);
        r.timings.decode = r.backend.breakdown() - at_decode;
        r.publish();
        if (reason) {
            r.take_segments("decode");
            r.final(*reason, extra);
            return;
        }
    }
}

}  // namespace ttiom::engine::detail
