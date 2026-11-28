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
        if (q.compiled) {  // checked, and compiled with grammar, on the reader at arrival
            prompt_ = q.compiled->ids;
            if (q.compiled->grammar) {
                matcher_.emplace(*q.compiled->grammar);
            }
            r_.timings.tokenize_ms = q.compiled->tokenize_ms;
            r_.timings.grammar_ms = q.compiled->grammar_ms;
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
        if (q.grammar && !q.compiled) {  // read before `ready`: compiled at admission, before any step (§ Grammars)
            GrammarCheck g = check_grammar(*q.grammar, r_.vocabulary);
            r_.timings.grammar_ms = g.ms;
            if (!g.grammar) {
                r_.refuse({.code = protocol::ErrorCode::unsupported_grammar, .message = std::move(g.refusal)});
                return false;
            }
            matcher_.emplace(*g.grammar);
        }
        if (matcher_) {
            bits_.assign(r_.vocabulary.words(), 0);
        }

        sampling_ = q.sampling;
        if (r_.reproducible()) {
            sampling_ = {.temperature = 0.0f, .top_p = 1.0f, .top_k = 0, .seed = 0};
            if (q.asks_sampling) {
                r_.warning("sampling_overridden", q.id + ": Reproducible Mode samples greedily with seed 0");
            }
        }
        max_tokens_ = q.max_tokens.value_or(limit_ - n);
        decoder_ = r_.codec.decoder();
        stop_.emplace(q.stop);
        return true;
    }

    std::span<const std::int32_t> prompt_ids() const override { return prompt_; }

    // The prompt from R: rows [0, R) are restored, the rest goes through prompt_feed as from 0.
    void admitted(const CacheMatch* match) override {
        const std::int64_t R = match ? match->cached_tokens : 0;
        fed_ = static_cast<std::size_t>(R);
        start_ = fed_;
        targets_ = r_.cache_targets(prompt_, R);
        last_point_ = targets_.start;
        std::optional<protocol::ProgressCache> cache;
        if (match) {
            cache = protocol::ProgressCache{
                .matched_tokens = match->matched_tokens,
                .cached_tokens = R,
                .tier = match->tier,
                .restore_ms = r_.restore_ms};
        }
        progress(std::move(cache));  // fail() during the prefill reports the prompt length
    }

    std::optional<Feed> feed() override {
        const std::span<const std::int32_t> prompt(prompt_);
        switch (state_) {
            case State::prompt: {
                // The largest chunk it may take now, ending at a cut; the loop feeds the rows the chooser gives it.
                const auto at = static_cast<std::int64_t>(fed_), p = static_cast<std::int64_t>(prompt_.size());
                const PromptFeed f = cache_feed(targets_, at, p, r_.sweep_tokens(), r_.sessions());
                return Feed{
                    .chunk = f.chunk,
                    .kind = PartKind::prompt,
                    .ids = prompt.subspan(fed_, static_cast<std::size_t>(f.rows)),
                    .logits = {},
                    .left = target_left(targets_, at, p)};
            }
            case State::decode:
                return Feed{.chunk = false, .kind = PartKind::decode, .ids = std::span(&previous_, 1), .logits = {}};
            default: return std::nullopt;
        }
    }

    void fed(std::size_t rows) override {
        if (state_ == State::decode) {
            state_ = State::sample;
            due_ = false;
            return;
        }
        call_first_ = static_cast<std::int64_t>(fed_);
        call_end_ = static_cast<std::int64_t>(fed_ + rows);
        due_ = true;
        fed_ += rows;
        if (fed_ == prompt_.size()) {
            state_ = State::prompt_due;
        }
        progress();
    }

    std::vector<PlannedPoint> due_points(std::int64_t lowest) override {
        if (!due_) {
            return {};
        }
        due_ = false;
        std::vector<PlannedPoint> points = call_points(
            targets_, call_first_, call_end_, static_cast<std::int64_t>(prompt_.size()), lowest, last_point_);
        if (!points.empty()) {
            last_point_ = points.back().position;
        }
        return points;
    }

    bool prompt_due() const override { return state_ == State::prompt_due; }
    bool prompt_open() const override {
        return fed_ > start_ && (state_ == State::prompt || state_ == State::prompt_due);
    }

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

    std::optional<SampleWant> sample() override {
        if (state_ != State::sample) {
            return std::nullopt;
        }
        const SampleWant want{
            .sampling = sampling_, .step = static_cast<std::uint64_t>(r_.completion_tokens), .allowed = {}};
        if (!matcher_) {
            return want;
        }
        // The EOS rule (§ Grammars): the engine owns EOS's bit, set in an accepting state or when nothing else is
        // allowed (forced).
        const auto t0 = Clock::now();
        matcher_->mask(bits_);
        const auto eos = static_cast<std::size_t>(r_.info.eos);
        const std::uint64_t eos_bit = std::uint64_t{1} << (eos % 64);
        bits_[eos / 64] &= ~eos_bit;
        const bool other = std::any_of(bits_.begin(), bits_.end(), [](std::uint64_t w) { return w != 0; });
        if (!other || matcher_->accepting()) {
            bits_[eos / 64] |= eos_bit;
        }
        r_.timings.mask_ms += ms_between(t0, Clock::now());
        return SampleWant{.sampling = want.sampling, .step = want.step, .allowed = bits_};
    }

    void after_step(std::optional<std::int32_t> sampled) override {
        if (!sampled) {
            r_.publish();
            return;
        }
        const Request& q = r_.request;
        const std::int32_t id = *sampled;
        if (matcher_) {
            advance(*matcher_, id);
        }
        previous_ = id;
        const bool special = r_.codec.is_special(id);
        std::string piece = decoder_->push(id);
        ++r_.completion_tokens;
        r_.completion_ids.push_back(id);

        // The trim at stop strings (docs/ENGINE-JSONL.md § Stop strings and held text): EOS wins, after the held
        // text; at a match the decoder's held bytes are dropped; at length the held text and bytes come out.
        protocol::StopMatcher& stop = *stop_;  // NOLINT(bugprone-unchecked-optional-access): start() emplaced it
        std::optional<protocol::FinishReason> reason;
        std::optional<std::string> stop_text;
        std::string text;
        if (id == r_.info.eos && !q.ignore_eos) {
            reason = protocol::FinishReason::stop;
            text = stop.release() + piece + decoder_->flush();
        } else {
            protocol::StopMatcher::Step step = stop.push(piece, special);
            text = std::move(step.text);
            if (step.stop) {
                reason = protocol::FinishReason::stop;
                stop_text = std::move(step.stop);
            } else if (r_.completion_tokens == max_tokens_ || r_.prompt_tokens + r_.completion_tokens == limit_) {
                reason = protocol::FinishReason::length;
                text += stop.release() + decoder_->flush();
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
    // The matcher past the sampled id; a masked or unaccepted id is the backend's fault (the failure path).
    void advance(grammar::Matcher& matcher, std::int32_t id) {
        const auto t0 = Clock::now();
        const auto i = static_cast<std::size_t>(id);
        if (id < 0 || i / 64 >= bits_.size() || (bits_[i / 64] >> (i % 64) & 1U) == 0) {
            throw std::logic_error(
                "generate " + r_.request.id + ": the backend sampled masked id " + std::to_string(id));
        }
        if (id != r_.info.eos && !matcher.accept(id)) {
            throw std::logic_error(
                "generate " + r_.request.id + ": the grammar does not accept sampled id " + std::to_string(id));
        }
        r_.timings.mask_ms += ms_between(t0, Clock::now());
        if (!pruned_warned_ && matcher.pruned()) {  // § Grammars, Masked sampling: once per request
            pruned_warned_ = true;
            r_.warning(
                "grammar_pruned",
                r_.request.id + ": the grammar's parse stacks reached 4096; some continuations are no longer allowed");
        }
    }

    void progress(std::optional<protocol::ProgressCache> cache = std::nullopt) {
        r_.publish({protocol::ProgressEvent{
            .id = r_.request.id,
            .prompt_tokens = r_.prompt_tokens,
            .prefilled = static_cast<std::int64_t>(fed_),
            .session = r_.session,
            .cache = std::move(cache)}});
    }

    // prompt: chunks or the short part to feed; prompt_due: all fed, end_prompt next; sample: a row to sample;
    // decode: the last id to feed.
    enum class State : std::uint8_t { prompt, prompt_due, sample, decode };

    State state_ = State::prompt;
    std::int64_t limit_ = 0, max_tokens_ = 0;
    std::vector<std::int32_t> prompt_;
    std::size_t fed_ = 0, start_ = 0;             // start_: R, the rows restored at admission
    CacheTargets targets_{};                      // r_.cache_targets(prompt_, R), from admitted()
    std::int64_t call_first_ = 0, call_end_ = 0;  // the prompt call just fed, [first, end)
    bool due_ = false;                            // its points not yet asked for
    std::int64_t last_point_ = 0;                 // the position of the previous point, else targets_.start
    Sampling sampling_;
    std::unique_ptr<PieceDecoder> decoder_;
    std::optional<protocol::StopMatcher> stop_;  // built in start()
    std::int32_t previous_ = 0;
    Clock::time_point decode_start_, last_event_;
    std::optional<grammar::Matcher> matcher_;  // with a grammar
    std::vector<std::uint64_t> bits_;          // its mask, then the EOS rule
    bool pruned_warned_ = false;
};

}  // namespace

std::unique_ptr<Runner> make_generate(Running& r) { return std::make_unique<Generate>(r); }

}  // namespace ttiom::engine::detail
