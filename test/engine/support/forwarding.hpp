// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <doctest/doctest.h>

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "engine_harness.hpp"
#include "ttiom/engine/backend.hpp"
#include "ttiom/engine/codec.hpp"
#include "ttiom/engine/fake_backend.hpp"

namespace ttiom::test::engine {

// ByteCodec, but encode throws std::runtime_error on a text containing `throw_on`, and on one containing `block_on`
// signals its entry and waits until release(). Every encode records its thread.
class TestCodec final : public ttiom::engine::Codec {
public:
    std::string throw_on = "\x01throw", block_on =
                                            "\x01"
                                            "block";

    std::vector<std::int32_t> encode(std::string_view text) const override {
        {
            const std::lock_guard lock(mutex_);
            threads_.push_back(std::this_thread::get_id());
        }
        if (text.find(throw_on) != std::string_view::npos) {
            throw std::runtime_error("TestCodec: the throw marker");
        }
        if (text.find(block_on) != std::string_view::npos) {
            std::unique_lock lock(mutex_);
            entered_ = true;
            cv_.notify_all();
            cv_.wait(lock, [this] { return released_; });
        }
        return bytes_.encode(text);
    }
    std::vector<std::int32_t> encode_plain(std::string_view text) const override { return bytes_.encode_plain(text); }
    std::optional<std::int32_t> special(std::string_view text) const override { return bytes_.special(text); }
    bool is_special(std::int32_t id) const override { return bytes_.is_special(id); }
    std::string token_bytes(std::int32_t id) const override { return bytes_.token_bytes(id); }
    std::unique_ptr<ttiom::engine::PieceDecoder> decoder() const override { return bytes_.decoder(); }

    // True once an encode is blocked on the marker; false after the timeout.
    bool wait_entered(std::chrono::duration<double> timeout = std::chrono::seconds(5)) const {
        std::unique_lock lock(mutex_);
        return cv_.wait_for(lock, timeout, [this] { return entered_; });
    }
    void release() const {
        {
            const std::lock_guard lock(mutex_);
            released_ = true;
        }
        cv_.notify_all();
    }
    // The thread of every encode call so far, in call order.
    std::vector<std::thread::id> encode_threads() const {
        const std::lock_guard lock(mutex_);
        return threads_;
    }

private:
    ttiom::engine::ByteCodec bytes_;
    mutable std::vector<std::thread::id> threads_;
    mutable std::mutex mutex_;
    mutable std::condition_variable cv_;
    mutable bool entered_ = false, released_ = false;
};

// Forwards every call to the harness's FakeBackend; subclasses replace what a case needs. `codec_override` and the
// info overrides replace those of FakeBackend. A case that acts in the prefill overrides v1's prefill(ids,
// Progress), which is virtual here only to keep that case's body as v1 wrote it: it is called once per chunk, with
// that one chunk's ids (not the whole prompt) and an empty Progress, and its default feeds the chunk alone. An
// override that forwards to FakeBackend's v1 prefill(ids, Progress) adds an end_prompt per chunk.
class Forwarding : public ttiom::engine::Backend {
public:
    explicit Forwarding(EngineHarness& h) : h_(h), fake_(h.fake()) {}
    using Backend::reset;
    using Backend::sample;
    using Backend::window;

    const ttiom::engine::Codec* codec_override = nullptr;
    std::optional<std::int32_t> info_sessions;
    std::optional<std::int64_t> info_max_context;
    std::optional<std::int64_t> info_layer_skip_tail;
    std::optional<std::uint64_t> info_prompt_cache_host_bytes;
    std::vector<std::size_t> full_froms;    // every prefill call's full_from, in call order
    std::vector<std::size_t> prefill_rows;  // and its ids

    ttiom::engine::ModelInfo info() const override {
        ttiom::engine::ModelInfo i = fake_.info();
        i.sessions = info_sessions.value_or(i.sessions);
        i.max_context = info_max_context.value_or(i.max_context);
        i.layer_skip_tail = info_layer_skip_tail.value_or(i.layer_skip_tail);
        i.prompt_cache_host_bytes = info_prompt_cache_host_bytes.value_or(i.prompt_cache_host_bytes);
        return i;
    }
    const ttiom::engine::Codec& codec() const override {
        return codec_override != nullptr ? *codec_override : fake_.codec();
    }
    void load_initial_experts(bool wait) override { fake_.load_initial_experts(wait); }
    void reset(std::int32_t session) override { fake_.reset(session); }
    std::int64_t position(std::int32_t session) const override { return fake_.position(session); }
    virtual bool prefill(std::span<const std::int32_t> chunk, const ttiom::engine::Progress&) {
        fake_.prefill(0, chunk, 0);
        return true;
    }
    // FakeBackend never skips: the call's full_from is recorded, and the chunk fed whole. A skip is a chunk's alone, as
    // dense::check_step requires: never a Prefill Sweep's (over chunk_tokens).
    void prefill(std::int32_t session, std::span<const std::int32_t> ids, std::size_t full_from) override {
        REQUIRE(session == 0);
        CHECK(
            (full_from == 0 ||
             (full_from == ids.size() && ids.size() <= static_cast<std::size_t>(info().chunk_tokens))));
        full_froms.push_back(full_from);
        prefill_rows.push_back(ids.size());
        (void)prefill(ids, ttiom::engine::Progress{});
    }
    void end_prompt(std::int32_t session, bool completed, std::int64_t prompt_tokens) override {
        fake_.end_prompt(session, completed, prompt_tokens);
    }
    void window(std::span<const ttiom::engine::Part> parts) override { fake_.window(parts); }
    void sample(std::span<const ttiom::engine::SampleRow> rows, std::span<std::int32_t> out) override {
        fake_.sample(rows, out);
    }
    ttiom::engine::Counters counters() const override { return fake_.counters(); }
    ttiom::engine::Picks session_picks(std::int32_t session) const override { return fake_.session_picks(session); }
    bool save_profile() override { return fake_.save_profile(); }
    ttiom::reader::Reader* reader() override { return fake_.reader(); }
    ttiom::engine::KvLayout kv_layout() const override { return fake_.kv_layout(); }
    std::int64_t point_reach(std::int32_t s) const override { return fake_.point_reach(s); }
    void read_rows(std::int32_t s, std::int64_t first, std::int64_t end, std::span<std::byte> out) override {
        fake_.read_rows(s, first, end, out);
    }
    void write_rows(std::int32_t s, std::int64_t first, std::int64_t end, std::span<const std::byte> in) override {
        fake_.write_rows(s, first, end, in);
    }
    void read_point(std::int32_t s, std::int64_t R, std::span<std::byte> out) override { fake_.read_point(s, R, out); }
    void restore(
        std::int32_t s, std::int64_t R, std::span<const std::int32_t> tail, std::span<const std::byte> point) override {
        fake_.restore(s, R, tail, point);
    }

protected:
    EngineHarness& h_;
    ttiom::engine::FakeBackend& fake_;
};

}  // namespace ttiom::test::engine
