// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <thread>
#include <vector>

#include "ttiom/engine/backend.hpp"
#include "ttiom/engine/codec.hpp"
#include "ttiom/perf/breakdown.hpp"

namespace ttiom::engine {

struct FakeWindow {  // one per window part
    std::int64_t start;
    std::size_t length;
    bool all_logits;
    std::int32_t session;
    std::uint64_t step;
};

struct FakePrefill {  // one per end_prompt; a cancelled prefill: completed false, the chunks it ran
    std::int64_t start;
    std::size_t tokens, chunks;
    bool completed;
    std::int32_t session;
    std::uint64_t step;  // the last step that fed the prompt
};

struct FakeChunk {
    std::int32_t session;
    std::uint64_t step;
    std::size_t length;
};

struct FakeSample {
    std::int32_t session;
    std::uint64_t step;  // the last step begun before it
};

struct FakeReset {
    std::int32_t session;
    std::uint64_t after_step;  // the steps begun before it
};

struct FakeRestore {
    std::int32_t session;
    std::int64_t R;
    bool in_place;             // no point: the Session's own ring
    std::uint64_t after_step;  // the steps begun before it
};

struct FakeRecord {
    std::vector<FakeWindow> windows;
    std::vector<FakePrefill> prefills;
    std::uint64_t ticks = 0, steps = 0, resets = 0, save_calls = 0, saves = 0;
    std::vector<bool> initial_loads;  // each load_initial_experts call's `wait`
    std::vector<FakeChunk> chunks;
    std::vector<FakeSample> samples;
    std::vector<FakeReset> reset_log;
    std::vector<FakeRestore> restore_log;  // a restore at 0 is also a reset
    std::uint64_t kv_reads = 0;            // read_rows and read_point calls
};

class KvReach;  // src/engine/kv_reach.hpp

// The device-free model of the engine's host tests (002-ENGINE/ENGINE/SEAM spec § FakeBackend), configured by
// the fake.* keys, with one sequence per KV set (kv_sets(Config)). Each prefill chunk and each window is one step,
// numbered over the backend's lifetime whatever its row count. A session's rows depend only on its own p, x and g, and
// with fake.kv_logits also on its whole prefix (the row's digest). Its breakdown (perf.*): the fake.step_ms sleep is
// device_a_ms, the row computation dispatch_ms, sample() sampling_ms; per step 1 write, per sample 1 readback, no
// replays. Under perf.sync_segments each step's record splits the sleep evenly over its 81 segments. Its KV I/O
// (006-CACHE/KV-IO spec § FakeBackend) has the device's sources and ring, every row and state 16 B [d, splitmix64(d ⊕
// tag)] generated from the Session's digests; write_rows checks each row's form and restore their agreement
// (std::logic_error "FakeBackend::write_rows: …" / "FakeBackend::restore: …"); a KvReach with S = 128 + max(32,
// chunk_tokens) and no lag limits read_point and an in-place restore as the device's ring would. Its Prompt Cache host
// Tier is prompt_cache.host.mib, "auto" the fallback of 4 GiB (source host_cache), 0 when prompt_cache_wanted is false;
// kv_identity "fake\nfake.salt=<n>". While prompt_cache_wanted, it prepares prompt_cache.ssd.dirs at construction
// (prepare_cache_dirs) for info().prompt_cache_ssd_dirs; it has no reader.
class FakeBackend final : public Backend {
public:
    FakeBackend(const Config&, Notices&);
    ~FakeBackend() override;  // joins the load_initial_experts(false) threads; does not release a hang
    FakeBackend(const FakeBackend&) = delete;
    FakeBackend& operator=(const FakeBackend&) = delete;

    ModelInfo info() const override;
    const Codec& codec() const override { return codec_; }
    void load_initial_experts(bool wait) override;
    using Backend::prefill;
    using Backend::reset;
    using Backend::sample;
    using Backend::window;
    void reset(std::int32_t session) override;
    std::int64_t position(std::int32_t session) const override;
    void prefill(std::int32_t session, std::span<const std::int32_t> ids, std::size_t full_from) override;
    void end_prompt(std::int32_t session, bool completed, std::int64_t prompt_tokens) override;
    void window(std::span<const Part> parts) override;
    void sample(std::span<const SampleRow> rows, std::span<std::int32_t> out) override;
    Counters counters() const override;
    Picks session_picks(std::int32_t session) const override;
    bool save_profile() override;
    perf::Totals breakdown() const override { return breakdown_.totals(); }
    std::vector<perf::SegmentTimes> take_segments() override { return breakdown_.take_segments(); }
    KvLayout kv_layout() const override;
    std::int64_t point_reach(std::int32_t session) const override;
    void read_rows(std::int32_t session, std::int64_t first, std::int64_t end, std::span<std::byte> out) override;
    void write_rows(std::int32_t session, std::int64_t first, std::int64_t end, std::span<const std::byte> in) override;
    void read_point(std::int32_t session, std::int64_t R, std::span<std::byte> out) override;
    void restore(
        std::int32_t session,
        std::int64_t R,
        std::span<const std::int32_t> tail,
        std::span<const std::byte> point) override;

    FakeRecord record() const;  // a copy, from any thread
    void release_hang();        // ends a fake.hang_at_step block, and every later one; from any thread

    static constexpr std::int32_t vocab = ByteCodec::vocab;
    // The row at position p fed token x, after g samples since the last reset: byte ids 3..258
    // (h >> 40) · 2^-24 · 16 − 8, h = splitmix64 chained over (salt, p, x, id); ids 0 and 2 −30, ids 259..265
    // special_logit; id 1 +30 when eos_after >= 0 and g >= eos_after, else −30; `tie` rounds every value to an
    // integer but special_logit. When markup_logit is set, the bytes '<', '/', '"' and ｜DSML｜ (id 265) are at
    // it instead (rounded under `tie`). row.size() == vocab.
    static void logits(
        std::uint64_t salt,
        std::int64_t eos_after,
        bool tie,
        std::int64_t p,
        std::int32_t x,
        std::uint64_t g,
        std::span<float> row,
        float special_logit = -30.0f,
        std::optional<float> markup_logit = std::nullopt);

private:
    struct Sequence {  // one session's
        std::int64_t position = 0;
        std::uint64_t generated = 0;  // samples since reset
        bool has_row = false;
        std::vector<float> last_row = std::vector<float>(vocab);
        bool prompt_open = false;  // fed a chunk or prompt part since the last end_prompt or reset
        std::int64_t prompt_start = 0;
        std::size_t prompt_chunks = 0;
        std::uint64_t prompt_step = 0;
        // d_q of positions [0, position): d_q = splitmix64(d_{q−1} + x_q · 0x9E3779B97F4A7C15 + q), d_{−1} =
        // splitmix64(salt); the KV rows, ring and state are generated from them (006-CACHE/KV-IO spec § FakeBackend).
        std::vector<std::uint64_t> digests;
        // Rows written since the last restore or reset, per source and kind (kv, key): a row's digest by row index.
        bool write_pending = false;
        std::vector<std::vector<std::optional<std::uint64_t>>> written;
    };

    std::uint64_t begin_step();
    Sequence& seq(std::int32_t session);
    const Sequence& seq(std::int32_t session) const;
    void check_feed(const Sequence&, std::span<const std::int32_t> ids) const;
    void feed_prompt(Sequence&, std::uint64_t step);
    void extend(Sequence&, std::span<const std::int32_t> ids) const;  // the digests of ids fed at its position
    void check_not_written(const Sequence&, const char* call) const;  // the write-then-restore rule
    void row(const Sequence&, std::int64_t p, std::int32_t x, std::span<float> out) const;
    void count_rows(std::int32_t session, std::size_t rows);
    void tick();

    Notices& notices_;
    ByteCodec codec_;
    std::uint64_t salt_;
    std::int64_t eos_after_;
    bool tie_;
    bool kv_logits_;  // fake.kv_logits: a row's salt also mixes its position's digest
    float special_logit_;
    std::optional<float> markup_logit_;
    std::int64_t step_ms_, hang_at_, throw_at_, warn_at_;
    std::int64_t join_at_, join_marks_, join_every_ms_;  // fake.join_*: a step's fake fill joins
    bool join_stall_;
    std::size_t chunk_;
    std::size_t sweep_;  // prefill.sweep_tokens; "auto" is the chunk (no ledger, no Offline records)
    std::int64_t max_context_;
    std::int32_t sessions_;  // the KV sets (kv_sets(Config)); running_ is the sessions key
    std::int32_t running_;
    bool profile_writes_;
    // The Prompt Cache's host Tier (no ledger): prompt_cache.host.mib, "auto" 4 GiB from the "Host Cache"; 0 when off.
    std::uint64_t prompt_cache_bytes_;
    const char* prompt_cache_source_;
    std::vector<PromptCacheDir> prompt_cache_dirs_;
    std::vector<int> aux_cpus_;  // threads.aux_cpus: the background initial load's thread

    // Step Thread state.
    std::vector<Sequence> seqs_;
    std::unique_ptr<KvReach> reach_;
    std::uint64_t next_step_ = 0;
    perf::Breakdown breakdown_;

    mutable std::mutex mutex_;  // guards the members below
    std::condition_variable hang_cv_;
    bool hang_released_ = false;
    FakeRecord record_;
    Counters counters_{};
    std::vector<Picks> picks_;  // per session, since its reset
    std::vector<std::thread> loaders_;
};

}  // namespace ttiom::engine
