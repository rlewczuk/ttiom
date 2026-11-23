// SPDX-License-Identifier: Apache-2.0

// A generate request on the Step Thread (002-ENGINE/ENGINE/REQUESTS spec § Generation).

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "engine/prompt_check.hpp"
#include "engine/request.hpp"
#include "engine/scheduler.hpp"
#include "ttiom/protocol/stop.hpp"

namespace ttiom::engine::detail {

namespace {

double ms_between(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

class Generate final : public Runner {
public:
    explicit Generate(Running& r) : Runner(r) {}

    bool start() override {
        const Request& q = r_.request;
        limit_ = r_.context_limit();
        if (q.checked) {  // checked on the reader at arrival
            prompt_ = q.checked->ids;
            r_.timings.tokenize_ms = q.checked->tokenize_ms;
        } else {
            PromptCheck check = check_prompt(q.prompt, r_.codec, r_.info, limit_);
            r_.timings.tokenize_ms = check.tokenize_ms;
            if (const auto& no = check.rejection) {
                if (has_stderr_error(no->code)) {
                    r_.reject(no->message);
                } else {
                    r_.prompt_tokens = no->prompt_tokens;
                    r_.final(protocol::FinishReason::error, std::nullopt, protocol::FinalError{no->code, no->message});
                }
                return false;
            }
            prompt_ = std::move(check.ids);
        }
        const auto n = static_cast<std::int64_t>(prompt_.size());
        r_.prompt_tokens = n;
        if (q.grammar) {  // read before `ready`: refused at admission, before any step (§ Grammars)
            r_.refuse({.code = protocol::ErrorCode::unsupported_grammar, .message = std::string(no_grammar_support)});
            return false;
        }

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
        stop_.emplace(q.stop);
        progress();  // admitted; fail() during the prefill reports the prompt length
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
        progress();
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
        const bool special = r_.codec.is_special(id);
        std::string piece = decoder_->push(id);
        ++r_.completion_tokens;

        // The trim at stop strings (docs/ENGINE-JSONL.md § Stop strings and held text): EOS wins, after the held
        // text; at a match the decoder's held bytes are dropped; at length the held text and bytes come out.
        std::optional<protocol::FinishReason> reason;
        std::optional<std::string> stop_text;
        std::string text;
        if (id == r_.info.eos && !q.ignore_eos) {
            reason = protocol::FinishReason::stop;
            text = stop_->release() + piece + decoder_->flush();
        } else {
            protocol::StopMatcher::Step step = stop_->push(piece, special);
            text = std::move(step.text);
            if (step.stop) {
                reason = protocol::FinishReason::stop;
                stop_text = std::move(step.stop);
            } else if (r_.completion_tokens == max_tokens_ || r_.prompt_tokens + r_.completion_tokens == limit_) {
                reason = protocol::FinishReason::length;
                text += stop_->release() + decoder_->flush();
            }
        }
        const auto now = Clock::now();
        r_.timings.decode_ms = ms_between(decode_start_, now);
        r_.publish({protocol::TokenEvent{
            .id = q.id, .token = id, .text = std::move(text), .ms = ms_between(last_event_, now), .special = special}});
        last_event_ = now;
        state_ = State::decode;
        if (reason) {
            r_.final(*reason, std::move(stop_text));
        }
    }

private:
    void progress() {
        r_.publish({protocol::ProgressEvent{
            .id = r_.request.id, .prompt_tokens = r_.prompt_tokens, .prefilled = static_cast<std::int64_t>(fed_)}});
    }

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
    std::optional<protocol::StopMatcher> stop_;  // built in start()
    std::int32_t previous_ = 0;
    Clock::time_point decode_start_, last_event_;
};

}  // namespace

std::unique_ptr<Runner> make_generate(Running& r) { return std::make_unique<Generate>(r); }

}  // namespace ttiom::engine::detail
