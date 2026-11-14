// SPDX-License-Identifier: Apache-2.0

// The device backend (002-ENGINE/ENGINE/DEVICE spec): the whole model behind Backend.

#include "ttiom/engine/device_backend.hpp"

#include <pthread.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

#include <tt-metalium/allocator.hpp>
#include <tt-metalium/buffer_types.hpp>
#include <tt-metalium/mesh_device.hpp>

#include "dense/cpu_mask.hpp"
#include "ttiom/dense/layer_stack.hpp"
#include "ttiom/engine/backend.hpp"
#include "ttiom/engine/codec.hpp"
#include "ttiom/engine/config.hpp"
#include "ttiom/engram/engram.hpp"
#include "ttiom/loader/model_dir.hpp"
#include "ttiom/placement/trace.hpp"
#include "ttiom/tokenizer.hpp"

namespace ttiom::engine {

DeviceParams device_params(const Config& c) {
    DeviceParams p;
    p.model_dir = c.get_string("model_dir");
    p.dense.context_length = c.get_int("context_length");
    p.dense.chunk_tokens = static_cast<int>(c.get_int("prefill.chunk_tokens"));
    p.device.device_id = static_cast<int>(c.get_int("device.id"));
    p.device.trace_region_bytes = static_cast<std::size_t>(c.get_int("device.trace_region_mib")) << 20;
    p.device.command_queues = 2;
    p.device.metal_thread_cpus = c.get_cpus("threads.aux_cpus");
    p.step_cpu = static_cast<int>(c.get_int("threads.step_cpu"));
    p.pool.cpus = c.get_cpus("host.cpus");
    p.pool.spin_us = static_cast<int>(c.get_int("host.spin_us"));
    p.engram.decode_readers = static_cast<int>(c.get_int("engram.decode_readers"));
    p.engram.batch_readers = static_cast<int>(c.get_int("engram.batch_readers"));
    p.engram.cpus = c.get_cpus("engram.cpus");
    p.lock_host_variants = c.get_bool("memory.lock_host_variants");
    p.cache.budget_mib = c.cache_budget_mib();
    p.cache.reserve_mib = static_cast<std::uint64_t>(c.get_int("cache.reserve_mib"));
    p.cache.staging_bytes = static_cast<std::size_t>(c.get_int("cache.staging_mib")) << 20;
    p.cache.direct_io = c.get_bool("cache.direct_io");
    p.cache.staging_buffers = static_cast<std::uint32_t>(c.get_int("cache.staging_buffers"));
    p.cache.io_threads = static_cast<std::uint32_t>(c.get_int("cache.io_threads"));
    p.cache.verify_checksums = c.get_bool("cache.verify_checksums");
    p.cache.write_bytes = static_cast<std::size_t>(c.get_int("cache.write_kib")) << 10;
    p.cache.io_cpus = c.get_cpus("cache.io_cpus");
    p.placement = c.placement();
    if (p.placement.profile.shipped.empty()) {
        p.placement.profile.shipped = p.model_dir / "usage-profile.shipped";  // ModelDir::shipped_profile()
    }
    p.placement.profile.learned = placement::learned_profile_path(p.placement, p.model_dir);
    p.profile = {
        .shipped = p.placement.profile.shipped,
        .learned = p.placement.profile.learned,
        .read_only = p.placement.profile.read_only,
        .shipped_only = p.placement.profile.shipped_only};
    p.moe.reproducible = c.get_bool("reproducible");
    p.moe.overlap = true;
    p.moe.decode_spin_us = static_cast<int>(c.get_int("host.decode_spin_us"));
    p.debug = c.get_string("log.level") == "debug";
    p.breakdown = c.get_bool("perf.breakdown");
    p.sync_segments = c.get_bool("perf.sync_segments");
    p.layer_events = c.get_bool("perf.layer_events");
    return p;
}

std::unique_ptr<host::ThreadPool> make_cold_pool(const host::ThreadPoolOptions& options) {
    const dense::detail::ScopedCallerCpus caller(options.cpus);
    return std::make_unique<host::ThreadPool>(options);
}

namespace {

constexpr int kLayers = 40;
constexpr std::int32_t kLogitColumns = 129280;

// DRAM allocated on the device: interleaved buffers spread evenly over the banks.
std::uint64_t dram_bytes(ttnn::MeshDevice& device) {
    using tt::tt_metal::BufferType;
    const auto& allocator = device.allocator();
    return std::uint64_t{allocator->get_num_banks(BufferType::DRAM)} *
           allocator->get_statistics(BufferType::DRAM).total_allocated_bytes;
}

// Runs one startup step; any exception becomes DeviceError("<step>: <what>").
template <class F>
auto at_step(std::string_view step, F&& f) {
    try {
        return f();
    } catch (const std::exception& e) {
        throw DeviceError(std::string(step) + ": " + e.what());
    }
}

class DeviceBackend final : public Backend {
public:
    DeviceBackend(DeviceParams params, Notices& notices) :
        p_(std::move(params)),
        notices_(notices),
        breakdown_(perf::Breakdown::Options{
            .timed = p_.breakdown, .sync_segments = p_.sync_segments, .layer_events = p_.layer_events}) {
        p_.dense.breakdown = &breakdown_;
        p_.engram.breakdown = &breakdown_;
        p_.moe.breakdown = &breakdown_;
        try {
            open();
        } catch (...) {
            close();  // in the shutdown order, not the members' reverse order
            throw;
        }
    }
    ~DeviceBackend() override { close(); }
    DeviceBackend(const DeviceBackend&) = delete;
    DeviceBackend& operator=(const DeviceBackend&) = delete;

    ModelInfo info() const override { return info_; }
    const Codec& codec() const override { return *codec_; }

    void load_initial_experts(bool wait) override {
        loads_started_ = true;
        moe_->load_initial_experts(wait, [this](const InitialLoadReport& r) {
            loads_reported_ = true;
            notices_.cache_loaded(r.ms, r.experts, r.failed);
        });
    }

    // One session until 002-ENGINE/BATCH/DEVICE-BACKEND (SCHEDULER plan decision 12): session 0, one window part,
    // one sample row; std::logic_error otherwise.
    using Backend::prefill;
    using Backend::reset;
    using Backend::sample;
    using Backend::window;

    void reset(std::int32_t session) override {
        one_session(session);
        if (trace_ && (p_.profile.read_only || p_.profile.shipped_only)) {
            trace_->flush();  // REQUESTS calls no save_profile() then, which flushes it otherwise
        }
        stack_->reset();
        moe_->reset(0);
        const MoeCounters m = moe_->counters();
        picks_at_reset_ = {.routed_picks = m.routed_picks, .hot_picks = m.hot_picks};
    }

    std::int64_t position(std::int32_t session) const override {
        one_session(session);
        return stack_->position();
    }

    void prefill(std::int32_t session, std::span<const std::int32_t> ids) override {
        one_session(session);
        check_feed(ids, "prefill");
        if (ids.size() > static_cast<std::size_t>(p_.dense.chunk_tokens)) {
            throw std::invalid_argument(
                "prefill: a chunk of " + std::to_string(ids.size()) + " ids, more than prefill.chunk_tokens");
        }
        stack_->run(dense::Step{
            .mode = dense::Mode::Prefill,
            .tokens = ids,
            .start_pos = stack_->position(),
            .logits = dense::Logits::None});
    }

    // Also on a cancel: MoeStep counts the prompt's rows until it (DEVICE plan decision 2).
    void end_prompt(std::int32_t session, bool /*completed*/, std::int64_t /*prompt_tokens*/) override {
        one_session(session);
        moe_->end_prompt(0);
    }

    void window(std::span<const Part> parts) override {
        if (parts.size() != 1 || parts[0].kind == PartKind::prompt) {
            throw std::logic_error("window: one decode or score part until DEVICE-BACKEND");
        }
        const Part& part = parts[0];
        one_session(part.session);
        const std::span<const std::int32_t> ids = part.ids;
        const std::span<float> logits = part.logits;
        check_feed(ids, "window");
        if (ids.size() > 16) {
            throw std::invalid_argument("window: " + std::to_string(ids.size()) + " ids, at most 16");
        }
        if (part.kind == PartKind::decode) {
            if (!logits.empty()) {
                throw std::invalid_argument("window: a decode part with logits");
            }
            stack_->run(dense::Step{
                .mode = dense::Mode::Decode,
                .tokens = ids,
                .start_pos = stack_->position(),
                .logits = dense::Logits::None});
            return;
        }
        const std::size_t want = ids.size() * static_cast<std::size_t>(kLogitColumns);
        if (logits.size() != want) {
            throw std::invalid_argument(
                "window: logits hold " + std::to_string(logits.size()) + " values, not " + std::to_string(want));
        }
        stack_->run(dense::Step{
            .mode = dense::Mode::Score, .tokens = ids, .start_pos = stack_->position(), .logits = dense::Logits::All});
        const std::span<const float> rows = stack_->logits();
        if (rows.size() != want) {
            throw std::invalid_argument(
                "window: the stack read back " + std::to_string(rows.size()) + " values, not " + std::to_string(want));
        }
        std::copy(rows.begin(), rows.end(), logits.begin());
    }

    // The seed passes unchanged: DENSE keys each draw on (seed, position), and position = prompt + step.
    void sample(std::span<const SampleRow> rows, std::span<std::int32_t> out) override {
        if (rows.size() != 1 || out.size() != 1) {
            throw std::logic_error("sample: one row until DEVICE-BACKEND");
        }
        one_session(rows[0].session);
        const Sampling& s = rows[0].sampling;
        out[0] = stack_->sample(
            dense::Sampling{.temperature = s.temperature, .top_p = s.top_p, .top_k = s.top_k, .seed = s.seed});
    }

    Picks session_picks(std::int32_t session) const override {
        one_session(session);
        const MoeCounters m = moe_->counters();
        return {
            .routed_picks = m.routed_picks - picks_at_reset_.routed_picks,
            .hot_picks = m.hot_picks - picks_at_reset_.hot_picks};
    }

    Counters counters() const override {
        const MoeCounters m = moe_->counters();
        const ExpertCacheStats c = moe_->cache().stats();
        return {
            .routed_picks = m.routed_picks,
            .hot_picks = m.hot_picks,
            .promotions = c.done,
            .promotion_failures = c.failed,
            .evictions = c.evictions};
    }

    bool save_profile() override {
        if (trace_) {
            trace_->flush();
        }
        return profile_->save();
    }

    perf::Totals breakdown() const override { return breakdown_.totals(); }
    std::vector<perf::SegmentTimes> take_segments() override { return breakdown_.take_segments(); }

private:
    // Spec § Startup, steps 2-9 (PROCESS pinned this thread, step 1).
    void open() {
        dir_ = at_step("model_dir", [&] { return ModelDir::open(p_.model_dir, MapMode::map); });
        if (p_.lock_host_variants) {
            at_step("lock thread", [&] {
                lock_thread_ = std::thread([this] {
                    try {
                        const cpu_set_t set = dense::detail::cpu_set_from(p_.engram.cpus, true);
                        if (!p_.engram.cpus.empty()) {
                            (void)pthread_setaffinity_np(pthread_self(), sizeof set, &set);
                        }
                        dir_->ista().lock();
                    } catch (const std::exception& e) {
                        notices_.warning("memory_lock_failed", e.what());
                    }
                });
            });
        }
        at_step("tokenizer", [&] { codec_ = std::make_unique<TokenizerCodec>(Tokenizer(dir_->ista().metadata())); });
        at_step("thread pool", [&] { pool_ = make_cold_pool(p_.pool); });
        at_step("usage profile", [&] {
            profile_ = std::make_unique<placement::UsageProfile>(placement::UsageProfile::load(p_.profile));
        });
        at_step("trace", [&] { trace_ = placement::open_trace(p_.placement); });
        p_.cache.warn = [this](std::string_view code, std::string_view message) { notices_.warning(code, message); };
        // MoeStep keeps references to p_.placement and p_.cache, which outlive it.
        at_step("moe", [&] {
            moe_ = std::make_unique<MoeStep>(*dir_, *pool_, p_.placement, *profile_, trace_.get(), p_.cache, p_.moe);
        });
        at_step("engram", [&] { engram_ = std::make_unique<engram::EngramStage>(dir_->engram(), p_.engram); });
        at_step("device", [&] {
            device_ = dense::open_device(p_.device);
            dram_after_open_ = dram_bytes(*device_);
        });
        at_step(
            "layer_stack", [&] { stack_ = dense::LayerStack::open(*device_, *dir_, p_.dense, *moe_, engram_.get()); });
        at_step("info", [&] {
            const Tokenizer& t = codec_->tokenizer();
            if (t.vocab_size() != static_cast<std::size_t>(kLogitColumns)) {
                throw DeviceError(
                    "the tokenizer has " + std::to_string(t.vocab_size()) + " tokens, the model " +
                    std::to_string(kLogitColumns) + " logit columns");
            }
            std::uint32_t slots = 0;
            for (int l = 0; l < kLayers; ++l) {
                slots += moe_->cache().slots(l).count;
            }
            info_ = ModelInfo{
                .vocab = kLogitColumns,
                .bos = t.bos(),
                .eos = t.eos(),
                .max_context = p_.dense.context_length,
                .kv_mib = static_cast<double>(stack_->memory().kv) / static_cast<double>(1 << 20),
                .cache_slots = slots,
                .sessions = 1,
                .chunk_tokens = p_.dense.chunk_tokens};
        });
    }

    // ARCH § 1.2: the stack, the MoE stage (the Expert Cache), the Engram stage, the device, then the host parts.
    // Idempotent; also the cleanup of a failed open.
    void close() noexcept {
        const auto closed = [this](const char* name) {
            if (p_.debug) {
                notices_.diag({{"close", name}});
            }
        };
        // cache_loaded comes exactly once, also when the input ends before the initial load does: cancel the rest
        // and wait for the report here, so it comes before the close diags and a wait failure gives the diag.
        if (moe_ && loads_started_ && !loads_reported_) {
            try {
                moe_->cache().freeze();
                moe_->cache().wait_initial_load();
            } catch (const std::exception& e) {
                notices_.diag({{"initial_load_not_reported", e.what()}});
            }
        }
        if (stack_) {
            stack_.reset();
            closed("layer_stack");
        }
        if (moe_) {
            moe_.reset();
            closed("moe");
        }
        if (engram_) {
            engram_.reset();
            closed("engram");
        }
        if (device_) {
            if (p_.debug) {
                notices_.diag({{"dram_after_open", dram_after_open_}, {"dram_before_close", dram_bytes(*device_)}});
            }
            device_.reset();
            closed("device");
        }
        pool_.reset();
        profile_.reset();
        trace_.reset();
        if (lock_thread_.joinable()) {
            lock_thread_.join();
        }
        codec_.reset();
        dir_.reset();
    }

    static void one_session(std::int32_t session) {
        if (session != 0) {
            throw std::logic_error("session " + std::to_string(session) + ": one session until DEVICE-BACKEND");
        }
    }

    void check_feed(std::span<const std::int32_t> ids, const char* what) const {
        if (ids.empty()) {
            throw std::invalid_argument(std::string(what) + ": no ids");
        }
        if (stack_->position() + static_cast<std::int64_t>(ids.size()) > p_.dense.context_length) {
            throw std::invalid_argument(
                std::string(what) + ": position " + std::to_string(stack_->position()) + " + " +
                std::to_string(ids.size()) + " ids exceeds context_length " + std::to_string(p_.dense.context_length));
        }
    }

    DeviceParams p_;  // MoeStep refers to its placement and cache members
    Notices& notices_;
    perf::Breakdown breakdown_;  // the stages' timers; before them, so it outlives them
    std::optional<ModelDir> dir_;
    std::thread lock_thread_;
    std::unique_ptr<TokenizerCodec> codec_;
    std::unique_ptr<host::ThreadPool> pool_;
    std::unique_ptr<placement::UsageProfile> profile_;
    std::unique_ptr<placement::TraceRecorder> trace_;
    std::unique_ptr<MoeStep> moe_;
    std::unique_ptr<engram::EngramStage> engram_;
    std::shared_ptr<ttnn::MeshDevice> device_;
    std::unique_ptr<dense::LayerStack> stack_;
    std::uint64_t dram_after_open_ = 0;
    bool loads_started_ = false;
    std::atomic<bool> loads_reported_{false};  // set on an I/O thread
    ModelInfo info_{};
    Picks picks_at_reset_{};
};

}  // namespace

std::unique_ptr<Backend> make_device_backend(const Config& c, Notices& notices) {
    if (c.get_int("sessions") > 1) {
        throw DeviceError("sessions " + std::to_string(c.get_int("sessions")) + ": the device serves 1 session");
    }
    return std::make_unique<DeviceBackend>(device_params(c), notices);
}

}  // namespace ttiom::engine
