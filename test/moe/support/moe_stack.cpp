// SPDX-License-Identifier: Apache-2.0

#include "moe_stack.hpp"

#include <sched.h>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include "dense/testing.hpp"
#include "host_pack_map.hpp"
#include "moe/adapters.hpp"
#include "moe/testing.hpp"
#include "ref_hooks.hpp"
#include "test_paths.hpp"

namespace ttiom::test::moe {

namespace testing = ::ttiom::dense::testing;
using ttiom::dense::Logits;
using ttiom::dense::Mode;
using ttiom::dense::Step;

namespace {

constexpr int kLayers = 40;
constexpr int kExperts = 384;
constexpr int kScoreRows = 16;

// The first n CPUs of the affinity other than 0 and 1 (the step thread's and the Expert Cache's I/O CPU).
std::vector<int> pool_cpus(int n) {
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof set, &set) != 0) {
        throw std::runtime_error("make_moe_step: sched_getaffinity failed");
    }
    std::vector<int> cpus;
    for (int c = 2; c < CPU_SETSIZE && static_cast<int>(cpus.size()) < n; ++c) {
        if (CPU_ISSET(c, &set)) {
            cpus.push_back(c);
        }
    }
    if (static_cast<int>(cpus.size()) < n) {
        throw std::invalid_argument(
            "make_moe_step: the affinity has " + std::to_string(cpus.size()) + " CPUs besides 0 and 1, not " +
            std::to_string(n));
    }
    return cpus;
}

// Valgrind preloads its core into the client (no valgrind.h needed).
bool under_valgrind() {
    const char* preload = std::getenv("LD_PRELOAD");
    return preload != nullptr && std::string_view(preload).find("vgpreload") != std::string_view::npos;
}

placement::Config forced_profile(const ModelDir& dir, placement::Config c) {
    c.profile.shipped_only = true;
    c.profile.read_only = true;
    if (c.profile.shipped.empty()) {
        c.profile.shipped = dir.shipped_profile();
    }
    if (c.profile.learned.empty()) {
        c.profile.learned = dir.learned_profile();
    }
    return c;
}

}  // namespace

const ModelDir& model_dir() {
    static const ModelDir dir = [] {
        const auto path = ttiom::test::require_path("TTIOM_MODEL_DIR");
        if (!std::filesystem::exists(path / "manifest.json")) {
            std::cerr << "skipped: no " << (path / "manifest.json").string()
                      << "; the Model Directory is built by 002-ENGINE/CONVERT\n";
            std::exit(77);
        }
        if (under_valgrind()) {
            // Its address space (128 GB in 3.22) is smaller than the Host Pack (≈ 149 GB), so the kit's mmap fails.
            std::cerr << "skipped: valgrind cannot map the Host Pack the kit's Cold Experts read\n";
            std::exit(77);
        }
        return ModelDir::open(path);
    }();
    return dir;
}

namespace {

ExpertCacheConfig kit_cache(ExpertCacheConfig c) {
    if (c.cpus.empty()) {
        c.cpus = {1};
    }
    return c;
}

// The Host Cache of the kit (Plan decision 1): every expert resident, its record in place in the read-only mapping,
// so the model tests read through the page cache as the ISTA mapping did, not ≈ 149 GB by O_DIRECT per kit.
class MappedHost final : public ttiom::moe::HostSeam {
public:
    MappedHost(const host::HostForm& form, const HostPackMap& map) : form_(form), map_(map) {}
    std::optional<HostSlot> find(int layer, int expert) const override {
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast): HostSlot::data is writable; the kernel only reads it
        auto* data = const_cast<std::byte*>(map_.at(form_.locate(layer, expert).offset));
        return HostSlot{.cls = 0, .index = static_cast<std::uint32_t>((layer * kExperts) + expert), .data = data};
    }
    HostCache::State state(const HostSlot&) const override { return HostCache::State::resident; }
    bool failed(const HostSlot&) const override { return false; }
    const std::atomic<bool>& landed(const HostSlot&) const override { return landed_; }
    void demand(const HostSlot&) override { throw std::logic_error("MappedHost: every expert is resident"); }
    void set_hot(int, int, bool) override {}
    std::vector<placement::Result> commit() override { return {}; }
    void set_heat(std::span<const float>) override {}
    void start_fill(
        std::span<const placement::Prefetch>, std::function<void(const HostCacheLoadReport&)> done) override {
        done({.ms = 0, .experts = 0, .failed = 0, .bytes = 0});
    }
    std::uint64_t offset(int layer, int expert) const override { return form_.locate(layer, expert).offset; }
    void touch(const HostSlot&) override { throw std::logic_error("MappedHost: every expert is resident"); }
    std::optional<HostSlot> lease(int, int) override { throw std::logic_error("MappedHost: every expert is resident"); }
    reader::ReadRequest wave_read(const HostSlot&, int, int) const override {
        throw std::logic_error("MappedHost: every expert is resident");
    }
    void end_waves(std::span<const std::pair<HostSlot, placement::ExpertRef>>) override {}
    std::span<const placement::ExpertRef> transients() const override { return {}; }
    void check(const placement::Decisions&) const override {}
    void apply(const placement::Decisions&) override {}
    std::optional<reader::ReadResult> demand_result(const HostSlot&) override { return std::nullopt; }

private:
    const host::HostForm& form_;
    const HostPackMap& map_;
    std::atomic<bool> landed_{true};
};

// The real Backend but for make_host, which gives a MappedHost.
class MappedBackend final : public ttiom::moe::Backend {
public:
    MappedBackend(std::unique_ptr<ttiom::moe::Backend> real, const host::HostForm& form, const HostPackMap& map) :
        real_(std::move(real)), form_(form), map_(map) {}
    void bind(ttnn::MeshDevice& device) override { real_->bind(device); }
    std::unique_ptr<ttiom::moe::HotSeam> make_hot(int max_rows) override { return real_->make_hot(max_rows); }
    std::unique_ptr<ttiom::moe::ColdSeam> make_cold(int max_rows) override { return real_->make_cold(max_rows); }
    std::unique_ptr<ttiom::moe::DeviceWork> make_device_work(int decode_rows, int chunk_tokens) override {
        return real_->make_device_work(decode_rows, chunk_tokens);
    }
    placement::Budgets budgets() override { return real_->budgets(); }
    std::unique_ptr<ttiom::moe::CacheSeam> make_cache(const placement::Placement& p) override {
        return real_->make_cache(p);
    }
    std::unique_ptr<ttiom::moe::ReaderSeam> make_reader() override { return real_->make_reader(); }
    std::unique_ptr<ttiom::moe::HostSeam> make_host(const placement::HostBudget&) override {
        return std::make_unique<MappedHost>(form_, map_);
    }

private:
    std::unique_ptr<ttiom::moe::Backend> real_;
    const host::HostForm& form_;
    const HostPackMap& map_;
};

}  // namespace

MoeStepKit::MoeStepKit(const ModelDir& dir, const MoeStepOptions& o, std::vector<int> cpus) :
    cache_(kit_cache(o.cache)),
    placement_(forced_profile(dir, o.placement)),
    pool_(std::make_unique<host::ThreadPool>(host::ThreadPoolOptions{.cpus = std::move(cpus)})),
    profile_(placement::UsageProfile::load(
        {.shipped = placement_.profile.shipped,
         .learned = placement_.profile.learned,
         .read_only = true,
         .shipped_only = true})),
    reader_(dir, reader::ReaderConfig{.cpus = {1}}),
    form_(host::make_host_form(host::FormKind::iq2_xs, dir)),
    map_(std::make_unique<HostPackMap>(dir.host_pack().reader(0).path().parent_path())),
    step_(ttiom::moe::testing::make(
        std::make_unique<MappedBackend>(
            ttiom::moe::make_backend(dir, *form_, *pool_, cache_, reader_, host_config_), *form_, *map_),
        ttiom::moe::make_policy(placement_, o.moe),
        profile_,
        o.trace,
        o.moe)) {}

MoeStepKit::~MoeStepKit() = default;

MoeStep& MoeStepKit::step() { return *step_; }
host::ThreadPool& MoeStepKit::pool() { return *pool_; }
placement::UsageProfile& MoeStepKit::profile() { return profile_; }
const host::HostForm& MoeStepKit::form() { return *form_; }
const std::byte* MoeStepKit::record(int layer, int expert) { return map_->at(form_->locate(layer, expert).offset); }

int pool_cpus_available() {
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof set, &set) != 0) {
        throw std::runtime_error("pool_cpus_available: sched_getaffinity failed");
    }
    int n = 0;
    for (int c = 2; c < CPU_SETSIZE; ++c) {
        n += CPU_ISSET(c, &set) ? 1 : 0;
    }
    return n;
}

std::vector<int> clamp_pools(const std::vector<int>& wanted, int available, std::vector<std::string>* notes) {
    const std::string why = ": the affinity has " + std::to_string(available) + " CPUs besides 0 and 1";
    std::vector<int> out;
    for (const int w : wanted) {
        const int n = std::min(w, available);
        if (n <= 0 || std::find(out.begin(), out.end(), n) != out.end()) {
            if (notes != nullptr) {
                notes->push_back("pool " + std::to_string(w) + " skipped" + why);
            }
            continue;
        }
        if (n != w && notes != nullptr) {
            notes->push_back("pool " + std::to_string(w) + " clamped to " + std::to_string(n) + why);
        }
        out.push_back(n);
    }
    return out;
}

std::unique_ptr<MoeStepKit> make_moe_step(const ModelDir& dir, const MoeStepOptions& options) {
    return std::unique_ptr<MoeStepKit>(new MoeStepKit(dir, options, pool_cpus(options.pool_size)));
}

placement::Placement forced_placement(const std::vector<std::vector<int>>& hot) {
    if (hot.size() != kLayers) {
        throw std::invalid_argument(
            "forced_placement: " + std::to_string(hot.size()) + " layers, not " + std::to_string(kLayers));
    }
    placement::Placement p;
    p.spare.assign(kLayers, 0);
    std::uint32_t id = 1;
    for (int l = 0; l < kLayers; ++l) {
        const std::vector<int>& experts = hot[l];
        if (std::set<int>(experts.begin(), experts.end()).size() != experts.size()) {
            throw std::invalid_argument("forced_placement: layer " + std::to_string(l) + " repeats an expert");
        }
        p.slots.push_back(static_cast<std::uint16_t>(experts.size()));
        for (const int e : experts) {
            if (e < 0 || e >= kExperts) {
                throw std::invalid_argument(
                    "forced_placement: expert " + std::to_string(e) + " at layer " + std::to_string(l));
            }
            p.loads.push_back(
                {.id = id++,
                 .layer = static_cast<std::uint16_t>(l),
                 .expert = static_cast<placement::Expert>(e),
                 .replaces = -1});
        }
    }
    return p;
}

LayerForwardHook::LayerForwardHook(
    MoeStep& moe,
    test::dense::RefMoeHook& ref,
    int layer,
    std::function<void(const ttiom::dense::MoeInput&)> on_route) :
    moe_(moe), ref_(ref), layer_(layer), on_route_(std::move(on_route)) {}

ttiom::dense::MoeHook& LayerForwardHook::at(int layer) {
    if (layer == layer_) {
        return moe_;
    }
    return ref_;
}

void LayerForwardHook::prepare(const ttiom::dense::Context& c) {
    ref_.prepare(c);
    moe_.prepare(c);
}
void LayerForwardHook::begin(const Step& s) {
    ref_.begin(s);
    moe_.begin(s);
}
void LayerForwardHook::end(const Step& s) {
    ref_.end(s);
    moe_.end(s);
}
void LayerForwardHook::route(const ttiom::dense::MoeInput& in) {
    at(in.layer).route(in);
    if (in.layer == layer_ && on_route_) {
        on_route_(in);
    }
}
void LayerForwardHook::hot(const ttiom::dense::MoeDeviceInput& in) { at(in.layer).hot(in); }
void LayerForwardHook::cold(const ttiom::dense::MoeInput& in) { at(in.layer).cold(in); }
void LayerForwardHook::combine(const ttiom::dense::MoeDeviceInput& in, ttnn::Tensor& out) {
    at(in.layer).combine(in, out);
}

MoeStack::MoeStack(
    ttnn::MeshDevice& device, const ModelDir& dir, std::unique_ptr<MoeStepKit> kit, const StackOptions& options) :
    device_(device), chunk_tokens_(options.config.chunk_tokens), kit_(std::move(kit)) {
    ttiom::dense::MoeHook& hook =
        options.hook != nullptr ? *options.hook : static_cast<ttiom::dense::MoeHook&>(kit_->step());
    stack_ = testing::open(
        device,
        dir,
        options.config,
        hook,
        nullptr,
        testing::OpenOptions{.weight_layers = options.weight_layers, .top_weights = options.top_weights});
    if (options.initial_load == InitialLoad::Wait) {
        kit_->step().load_initial_experts(true);
    }
}

MoeStack::~MoeStack() { stack_.reset(); }

int32_t MoeStack::prefill(std::span<const int32_t> tokens, std::vector<float>* last_logits) {
    if (tokens.empty()) {
        throw std::invalid_argument("MoeStack::prefill: no tokens");
    }
    for (std::size_t at = 0; at < tokens.size(); at += static_cast<std::size_t>(chunk_tokens_)) {
        const std::span<const int32_t> chunk =
            tokens.subspan(at, std::min(tokens.size() - at, static_cast<std::size_t>(chunk_tokens_)));
        const bool last = at + chunk.size() == tokens.size();
        stack_->run(Step{
            .mode = Mode::Prefill,
            .tokens = chunk,
            .start_pos = stack_->position(),
            .logits = last && last_logits != nullptr ? Logits::Last : Logits::None});
        if (last && last_logits != nullptr) {
            const std::span<const float> l = stack_->logits();
            last_logits->assign(l.begin(), l.end());
        }
    }
    moe().end_prompt(0);
    return stack_->sample(ttiom::dense::Sampling{.temperature = 0});
}

int32_t MoeStack::decode(int32_t token, std::vector<float>* logits) {
    stack_->run(Step{
        .mode = Mode::Decode,
        .tokens = std::span(&token, 1),
        .start_pos = stack_->position(),
        .logits = logits != nullptr ? Logits::Last : Logits::None});
    if (logits != nullptr) {
        const std::span<const float> l = stack_->logits();
        logits->assign(l.begin(), l.end());
    }
    return stack_->sample(ttiom::dense::Sampling{.temperature = 0});
}

std::span<const float> MoeStack::score(std::span<const int32_t> tokens) {
    if (tokens.empty() || tokens.size() > kScoreRows) {
        throw std::invalid_argument("MoeStack::score: a Score Window has 1 to 16 rows");
    }
    stack_->run(Step{.mode = Mode::Score, .tokens = tokens, .start_pos = stack_->position(), .logits = Logits::All});
    return stack_->logits();
}

Generated MoeStack::generate_greedy(std::span<const int32_t> prompt, int n, bool logits) {
    Generated g;
    if (n <= 0) {
        return g;
    }
    std::vector<float> row;
    std::vector<float>* want = logits ? &row : nullptr;
    reset();
    int32_t t = prefill(prompt, want);
    for (int i = 0;; ++i) {
        g.tokens.push_back(t);
        g.logits.insert(g.logits.end(), row.begin(), row.end());
        if (i + 1 == n) {
            return g;
        }
        t = decode(t, want);
    }
}

void MoeStack::reset() { stack_->reset(); }
ttiom::dense::LayerStack& MoeStack::stack() { return *stack_; }
MoeStep& MoeStack::moe() { return kit_->step(); }
MoeStepKit& MoeStack::kit() { return *kit_; }
ttnn::MeshDevice& MoeStack::device() { return device_; }

}  // namespace ttiom::test::moe
