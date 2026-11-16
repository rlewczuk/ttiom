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
#include <stdexcept>
#include <string>
#include <vector>

#include "engine/request.hpp"
#include "engine/scheduler.hpp"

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

class Generate final : public Runner {
public:
    explicit Generate(Running& r) : Runner(r) {}

    bool start() override {
        const Request& q = r_.request;
        limit_ = r_.context_limit();
        if (q.text) {
            const auto t0 = Clock::now();
            prompt_ = r_.codec.encode(*q.text);
            r_.timings.tokenize_ms = ms_between(t0, Clock::now());
            if (prompt_.empty()) {
                r_.reject("text: no tokens");
                return false;
            }
        } else {
            prompt_ = q.tokens;
            for (const std::int32_t id : prompt_) {
                if (id >= r_.info.vocab) {
                    r_.reject(
                        "tokens: id " + std::to_string(id) + " is outside the vocabulary of " +
                        std::to_string(r_.info.vocab));
                    return false;
                }
            }
        }
        const auto n = static_cast<std::int64_t>(prompt_.size());
        if (n >= limit_) {
            r_.reject(
                std::string(q.text ? "text" : "tokens") + ": " + std::to_string(n) + " tokens reach the context of " +
                std::to_string(limit_));
            return false;
        }
        r_.prompt_tokens = n;
        r_.publish();  // fail() during the prefill reports the prompt length

        sampling_ = q.sampling;
        if (r_.reproducible()) {
            sampling_ = {.temperature = 0.0f, .top_p = 1.0f, .top_k = 0, .seed = 0};
            if (q.asks_sampling) {
                r_.warning("sampling_overridden", q.id + ": Reproducible Mode samples greedily with seed 0");
            }
        }
        max_tokens_ = q.max_tokens.value_or(limit_ - n);
        split_ = split_prompt(n, r_.chunk_tokens(), r_.sessions());
        decoder_ = r_.codec.decoder();
        return true;
    }

    std::optional<Feed> feed() override {
        const std::span<const std::int32_t> prompt(prompt_);
        switch (state_) {
            case State::prompt:
                if (next_chunk_ < split_.chunks.size()) {
                    const auto n = static_cast<std::size_t>(split_.chunks[next_chunk_]);
                    return Feed{.chunk = true, .kind = PartKind::prompt, .ids = prompt.subspan(fed_, n), .logits = {}};
                }
                return Feed{.chunk = false, .kind = PartKind::prompt, .ids = prompt.subspan(fed_), .logits = {}};
            case State::decode:
                return Feed{.chunk = false, .kind = PartKind::decode, .ids = std::span(&previous_, 1), .logits = {}};
            default: return std::nullopt;
        }
    }

    void fed() override {
        if (state_ == State::decode) {
            state_ = State::sample;
            return;
        }
        if (next_chunk_ < split_.chunks.size()) {
            fed_ += static_cast<std::size_t>(split_.chunks[next_chunk_++]);
        } else {
            fed_ = prompt_.size();
        }
        if (fed_ == prompt_.size()) {
            state_ = State::prompt_due;
        }
    }

    bool prompt_due() const override { return state_ == State::prompt_due; }
    bool prompt_open() const override { return fed_ > 0 && (state_ == State::prompt || state_ == State::prompt_due); }

    void prompt_ended(bool completed) override {
        if (!r_.first_call) {
            throw std::logic_error("generate: the prompt ended before any backend call");
        }
        const auto first_call = *r_.first_call;
        decode_start_ = Clock::now();
        r_.timings.prefill_ms = ms_between(first_call, decode_start_);  // cancelled or not, as v1
        r_.publish();
        if (completed) {
            last_event_ = first_call;
            state_ = State::sample;
        }
    }

    std::optional<std::pair<Sampling, std::uint64_t>> sample() const override {
        if (state_ != State::sample) {
            return std::nullopt;
        }
        return std::pair{sampling_, static_cast<std::uint64_t>(r_.completion_tokens)};
    }

    void after_step(std::optional<std::int32_t> sampled) override {
        if (!sampled) {
            r_.publish();
            return;
        }
        const Request& q = r_.request;
        const std::int32_t id = *sampled;
        previous_ = id;
        std::string piece = decoder_->push(id);
        const std::size_t old_len = text_.size();
        text_ += piece;
        ++r_.completion_tokens;

        std::optional<std::string> reason;
        nlohmann::json extra = nlohmann::json::object();
        if (id == r_.info.eos && !q.ignore_eos) {
            reason = "stop";
        } else if (const auto s = piece.empty() ? std::nullopt : find_stop(q.stop, text_, old_len)) {
            reason = "stop";
            extra["stop_text"] = *s;
        } else if (r_.completion_tokens == max_tokens_ || r_.prompt_tokens + r_.completion_tokens == limit_) {
            reason = "length";
        }
        if (reason) {
            piece += decoder_->flush();
        }
        const auto now = Clock::now();
        r_.timings.decode_ms = ms_between(decode_start_, now);
        nlohmann::json token{
            {"type", "token"}, {"id", q.id}, {"token", id}, {"text", piece}, {"ms", ms_between(last_event_, now)}};
        r_.publish({std::move(token)});
        last_event_ = now;
        state_ = State::decode;
        if (reason) {
            r_.final(*reason, extra);
        }
    }

private:
    // prompt: chunks or the short part to feed; prompt_due: all fed, end_prompt next; sample: a row to sample;
    // decode: the last id to feed.
    enum class State : std::uint8_t { prompt, prompt_due, sample, decode };

    State state_ = State::prompt;
    std::int64_t limit_ = 0, max_tokens_ = 0;
    std::vector<std::int32_t> prompt_;
    PromptSplit split_;
    std::size_t next_chunk_ = 0, fed_ = 0;
    Sampling sampling_;
    std::unique_ptr<PieceDecoder> decoder_;
    std::string text_;  // the pieces pushed so far, without the final flush (decision 7)
    std::int32_t previous_ = 0;
    Clock::time_point decode_start_, last_event_;
};

}  // namespace

std::unique_ptr<Runner> make_generate(Running& r) { return std::make_unique<Generate>(r); }

}  // namespace ttiom::engine::detail
