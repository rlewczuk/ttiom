// SPDX-License-Identifier: Apache-2.0

#include "moe_stack.hpp"

#include <sched.h>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <future>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include "dense/testing.hpp"
#include "engine/scheduler.hpp"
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
            // Its address space (128 GB in 3.22) is smaller than the Host Pack (≈ 149 GB), which record() maps.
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

constexpr std::uint64_t kSmallHostBytes = std::uint64_t{8} << 30;  // KitHost::small: 8 GiB

// The kit's Host Cache classes over the form's slot bytes, floor = the Host Pack's reader lanes + the pool's CPUs (as
// ENGINE's ledger_inputs): 8 GiB, or (full) every record plus each class's floor. Any size above the floors gives the
// same outputs; only the test time depends on it.
placement::HostBudget kit_budget(
    KitHost host,
    const ModelDir& dir,
    const host::HostForm& form,
    const reader::Reader& reader,
    std::size_t pool_size,
    const placement::UsageProfile& profile) {
    const int layers = dir.coded_pack().layers(), experts = dir.coded_pack().experts();
    std::vector<std::uint64_t> slot_bytes;
    slot_bytes.reserve(static_cast<std::size_t>(layers) * static_cast<std::size_t>(experts));
    for (int l = 0; l < layers; ++l) {
        for (int e = 0; e < experts; ++e) {
            slot_bytes.push_back(form.slot_bytes(l, e));
        }
    }
    const auto pack = static_cast<reader::Pack>(form.locate(0, 0).file);
    const auto floor = static_cast<std::uint32_t>(reader.lanes(pack)) + static_cast<std::uint32_t>(pool_size);
    std::uint64_t bytes = kSmallHostBytes;
    if (host == KitHost::full) {
        const std::set<std::uint64_t> sizes(slot_bytes.begin(), slot_bytes.end());
        bytes = 0;
        for (const std::uint64_t b : slot_bytes) {
            bytes += b;
        }
        for (const std::uint64_t b : sizes) {
            bytes += std::uint64_t{floor} * b;
        }
    }
    return placement::host_classes(bytes, slot_bytes, floor, profile);
}

HostCacheConfig kit_host_config(const ModelDir& dir) {
    return {
        .layers = static_cast<std::uint16_t>(dir.coded_pack().layers()),
        .experts = static_cast<std::uint16_t>(dir.coded_pack().experts()),
        .lock = false,
        .fill_cpus = {1}};
}

// KitHost::small runs the miss path (HOST-TIER § Tests and runs): no fill, so every non-Hot expert starts Offline.
// The caller's host_cache_loaded runs, then `loaded` is set.
MoeOptions kit_moe(MoeOptions o, KitHost host, const std::shared_ptr<std::promise<void>>& loaded) {
    o.host_fill = host == KitHost::full;
    o.host_cache_loaded = [inner = std::move(o.host_cache_loaded), loaded](const HostCacheLoadReport& r) {
        if (inner) {
            inner(r);
        }
        loaded->set_value();
    };
    return o;
}

}  // namespace

MoeStepKit::MoeStepKit(const ModelDir& dir, const MoeStepOptions& o, std::vector<int> cpus) :
    dir_(dir),
    cache_(kit_cache(o.cache)),
    placement_(forced_profile(dir, o.placement)),
    pool_(std::make_unique<host::ThreadPool>(host::ThreadPoolOptions{.cpus = std::move(cpus)})),
    profile_(placement::UsageProfile::load(
        {.shipped = placement_.profile.shipped,
         .learned = placement_.profile.learned,
         .read_only = true,
         .shipped_only = true})),
    reader_(dir, reader::ReaderConfig{.cpus = {1}}),
    host_config_(kit_host_config(dir)),
    form_(host::make_host_form(host::FormKind::iq2_xs, dir)),
    host_(o.host),
    host_budget_(kit_budget(o.host, dir, *form_, reader_, static_cast<std::size_t>(pool_->size()), profile_)),
    step_(ttiom::moe::testing::make(
        ttiom::moe::make_backend(dir, *form_, *pool_, cache_, reader_, host_config_),
        ttiom::moe::make_policy(placement_, o.moe),
        profile_,
        o.trace,
        kit_moe(o.moe, o.host, loaded_),
        host_budget_)) {}

MoeStepKit::~MoeStepKit() = default;

MoeStep& MoeStepKit::step() { return *step_; }
host::ThreadPool& MoeStepKit::pool() { return *pool_; }
placement::UsageProfile& MoeStepKit::profile() { return profile_; }
const host::HostForm& MoeStepKit::form() { return *form_; }
KitHost MoeStepKit::host() const { return host_; }
void MoeStepKit::wait_host_cache_loaded() { loaded_future_.wait(); }
const std::byte* MoeStepKit::record(int layer, int expert) {
    if (!map_) {
        map_ = std::make_unique<HostPackMap>(dir_.host_pack().reader(0).path().parent_path());
    }
    return map_->at(form_->locate(layer, expert).offset);
}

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

placement::CardPlacement forced_placement(const std::vector<std::vector<int>>& hot) {
    if (hot.size() != kLayers) {
        throw std::invalid_argument(
            "forced_placement: " + std::to_string(hot.size()) + " layers, not " + std::to_string(kLayers));
    }
    placement::CardPlacement p;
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
        testing::OpenOptions{
            .weight_layers = options.weight_layers,
            .top_weights = options.top_weights,
            .embedding = options.embedding});
    if (kit_->host() == KitHost::full) {
        kit_->wait_host_cache_loaded();  // every record resident before the first step
    }
    if (options.initial_load == InitialLoad::Wait) {
        kit_->step().load_initial_experts(true);
    }
}

MoeStack::~MoeStack() { stack_.reset(); }

int32_t MoeStack::prefill(std::span<const int32_t> tokens, std::vector<float>* last_logits, std::int64_t tail) {
    if (tokens.empty()) {
        throw std::invalid_argument("MoeStack::prefill: no tokens");
    }
    for (std::size_t at = 0; at < tokens.size(); at += static_cast<std::size_t>(chunk_tokens_)) {
        const std::span<const int32_t> chunk =
            tokens.subspan(at, std::min(tokens.size() - at, static_cast<std::size_t>(chunk_tokens_)));
        const bool last = at + chunk.size() == tokens.size();
        const std::int64_t from = ::ttiom::engine::detail::full_from(
            static_cast<std::int64_t>(tokens.size() - at),
            static_cast<std::int64_t>(chunk.size()),
            chunk_tokens_,
            tail);
        stack_->run(Step{
            .mode = Mode::Prefill,
            .tokens = chunk,
            .start_pos = stack_->position(),
            .logits = last && last_logits != nullptr ? Logits::Last : Logits::None,
            .full_from = static_cast<std::size_t>(from)});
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

Generated MoeStack::generate_greedy(std::span<const int32_t> prompt, int n, bool logits, std::int64_t tail) {
    Generated g;
    if (n <= 0) {
        return g;
    }
    std::vector<float> row;
    std::vector<float>* want = logits ? &row : nullptr;
    reset();
    int32_t t = prefill(prompt, want, tail);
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
