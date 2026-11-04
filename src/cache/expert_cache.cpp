// SPDX-License-Identifier: Apache-2.0

// The commit follows Strata's cache_tick_swaps (ds4_model.cu L7000-7078): the incoming
// expert takes the spare, the outgoing expert's slot becomes the new spare.

#include "ttiom/cache/expert_cache.hpp"

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

#include <tt-metalium/allocator.hpp>
#include <tt-metalium/buffer_types.hpp>
#include <ttnn/tensor/tensor_ops.hpp>
#include <ttnn/tensor/tensor_spec.hpp>
#include <ttnn/tensor/types.hpp>

#include "cache/device_slot_writer.hpp"
#include "cache/pipeline.hpp"
#include "cache/residency.hpp"

namespace ttiom {

namespace {

using cache::detail::Clock;
using placement::Result;

const char* const matrix_names[3] = {"gate", "up", "down"};

std::uint64_t matrix_bytes(const PackTensor& t) {
    const auto& p = t.padded_shape;
    return std::uint64_t{p[0]} * (p[1] / 32) * (p[2] / 32) * tile_bytes(t.format);
}

class FileReader final : public cache::ExpertReader {
public:
    FileReader(const std::filesystem::path& path, bool direct) : reader_(path, direct) {}
    std::span<const std::byte> read(std::uint64_t offset, std::size_t size, io::AlignedBuffer& buf) override {
        return reader_.read_into(offset, size, buf);
    }

private:
    io::DirectReader reader_;
};

// One (layer, matrix)'s format and padded shape, the same for every expert.
struct MatrixKind {
    TensixFormat format;
    std::vector<std::uint32_t> padded_shape;
    std::uint64_t bytes;
};

std::vector<std::array<MatrixKind, 3>> matrix_kinds(const DevicePack& pack) {
    std::vector<std::array<MatrixKind, 3>> kinds;
    for (int l = 0; l < pack.layers(); ++l) {
        std::array<MatrixKind, 3> layer;
        for (int m = 0; m < 3; ++m) {
            const PackTensor& first = pack.expert(l, 0).matrices[m];
            layer[m] = {first.format, first.padded_shape, matrix_bytes(first)};
            for (int e = 0; e < pack.experts(); ++e) {
                const PackTensor& t = pack.expert(l, e).matrices[m];
                if (t.format != first.format || t.padded_shape != first.padded_shape ||
                    t.bytes.size != layer[m].bytes) {
                    throw std::runtime_error(
                        "Expert Cache: layer " + std::to_string(l) + " " + matrix_names[m] + ": " + t.name +
                        " differs in format, padded shape or size from " + first.name);
                }
            }
        }
        kinds.push_back(std::move(layer));
    }
    return kinds;
}

}  // namespace

struct ExpertCache::State {
    struct Pending {
        std::uint16_t layer;
        placement::Expert expert, replaces;
        std::uint16_t slot;
        bool load;
    };

    State(const DevicePack& p, const placement::Placement& placement, const ExpertCacheConfig& c) :
        pack(p), config(c), kinds(matrix_kinds(p)), residency(check(placement, p), p.experts()) {
        check_config();
    }

    static std::span<const std::uint16_t> check(const placement::Placement& placement, const DevicePack& pack) {
        if (placement.slots.size() != static_cast<std::size_t>(pack.layers())) {
            throw std::invalid_argument(
                "Expert Cache: the Placement has " + std::to_string(placement.slots.size()) +
                " layers, the Device Pack " + std::to_string(pack.layers()));
        }
        return placement.slots;
    }

    void check_config() const {
        std::size_t largest = 0;
        for (const auto& layer : kinds) {
            for (const MatrixKind& k : layer) {
                const std::size_t unit = std::lcm<std::size_t>(tile_bytes(k.format), io::AlignedBuffer::alignment);
                if (config.staging_bytes < unit) {
                    throw std::invalid_argument(
                        "Expert Cache: cache.staging_mib holds less than " + std::to_string(unit) + " bytes");
                }
                if (config.write_bytes < tile_bytes(k.format)) {
                    throw std::invalid_argument("Expert Cache: cache.write_kib is smaller than one tile");
                }
                largest = std::max<std::size_t>(largest, k.bytes);
            }
        }
        if (config.verify_checksums && config.staging_bytes < largest) {
            throw std::invalid_argument(
                "Expert Cache: cache.verify_checksums needs cache.staging_mib to hold a whole matrix (" +
                std::to_string(largest) + " bytes)");
        }
    }

    void take_loads(const placement::Placement& placement) {
        std::vector<std::uint16_t> next(residency.layers(), 0);
        for (const placement::Promotion& p : placement.loads) {
            check_range(p.layer, p.expert);
            if (next[p.layer] >= residency.slot_count(p.layer) || residency.promoting(p.layer, p.expert)) {
                throw std::invalid_argument(
                    "Expert Cache: initial load " + std::to_string(p.id) + " of layer " + std::to_string(p.layer) +
                    " does not fit its slots or repeats an expert");
            }
            const std::uint16_t slot = next[p.layer]++;
            residency.take(p.layer, slot);  // the i-th load of a layer lands in slot i
            residency.set_promoting(p.layer, p.expert, true);
            if (!pending.emplace(p.id, Pending{p.layer, p.expert, -1, slot, true}).second) {
                throw std::invalid_argument("Expert Cache: initial load id " + std::to_string(p.id) + " repeats");
            }
            loads.push_back(p);
        }
    }

    void start(cache::SlotWriter& w, cache::ExpertReader* r) {
        writer = &w;
        if (r == nullptr) {
            owned_reader = std::make_unique<FileReader>(pack.reader(0).path(), config.direct_io);
            r = owned_reader.get();
        }
        reader = r;
        pipeline = std::make_unique<cache::detail::Pipeline>(pack, config, *writer, *reader);
    }

    void check_range(int layer, int expert) const {
        if (layer < 0 || layer >= residency.layers() || expert < 0 || expert >= residency.experts()) {
            throw std::invalid_argument(
                "Expert Cache: layer " + std::to_string(layer) + " expert " + std::to_string(expert) +
                " is out of range");
        }
    }

    std::shared_ptr<cache::detail::Job> job(std::uint32_t id, const Pending& p, bool load) const {
        auto j = std::make_shared<cache::detail::Job>();
        j->id = id;
        j->layer = p.layer;
        j->slot = p.slot;
        j->load = load;
        j->applied = Clock::now();
        j->pack = &pack.expert(p.layer, p.expert);
        return j;
    }

    // Every check of apply() before any change: ranges, and ids not already pending or repeated.
    void validate(const placement::Decisions& d) const {
        for (std::size_t i = 0; i < d.promote.size(); ++i) {
            const placement::Promotion& p = d.promote[i];
            check_range(p.layer, p.expert);
            if (p.replaces >= 0) {
                check_range(p.layer, p.replaces);
            }
            bool repeated = pending.count(p.id) != 0;
            for (std::size_t j = 0; j < i && !repeated; ++j) {
                repeated = d.promote[j].id == p.id;
            }
            if (repeated) {
                throw std::invalid_argument("Expert Cache: Promotion id " + std::to_string(p.id) + " is in use");
            }
        }
        for (const placement::Eviction& e : d.evict) {
            check_range(e.layer, e.expert);
        }
    }

    void reject(std::uint32_t id) {
        results.push_back({id, Result::Status::cancelled, 0, 0, 0, 0});
        ++stats.rejected;
    }

    void promote(const placement::Promotion& p) {
        if (frozen || residency.hot(p.layer, p.expert) || residency.promoting(p.layer, p.expert) ||
            (p.replaces >= 0 && !residency.hot(p.layer, p.replaces))) {
            reject(p.id);
            return;
        }
        const auto slot = residency.take_free(p.layer);
        if (!slot) {
            reject(p.id);
            return;
        }
        residency.set_promoting(p.layer, p.expert, true);
        const Pending entry{p.layer, p.expert, p.replaces, *slot, false};
        pending.emplace(p.id, entry);
        pipeline->push(job(p.id, entry, false));
    }

    // A queued Promotion is dropped and reported now; one in flight reports itself when it stops.
    void cancel(std::uint32_t id) {
        auto it = pending.find(id);
        if (it == pending.end()) {
            return;  // unknown or already reported
        }
        if (it->second.load && !loads_started) {  // never queued: start_initial_load() skips it
            loads.erase(std::find_if(loads.begin(), loads.end(), [id](const auto& p) { return p.id == id; }));
            ++loads_cancelled;
        } else if (pipeline->cancel(id) != cache::detail::Pipeline::Cancel::queued) {
            return;  // in flight: it reports itself when it stops
        }
        residency.release(it->second.layer, it->second.slot);
        residency.set_promoting(it->second.layer, it->second.expert, false);
        pending.erase(it);
        results.push_back({id, Result::Status::cancelled, 0, 0, 0, 0});
        ++stats.cancelled;
    }

    void evicted(std::uint16_t layer, std::uint16_t slot) {
        writer->freed(layer, slot);
        ++stats.evictions;
    }

    // The body of commit(): Evictions, then the finished Promotions in the order they finished.
    void absorb() {
        if (config.warn) {
            for (const std::string& notice : pipeline->take_pin_errors()) {
                config.warn("io_cpus_ignored", notice);
            }
        }
        for (const placement::Eviction& e : evictions) {
            if (auto slot = residency.evict(e.layer, e.expert)) {
                evicted(e.layer, *slot);
            }
        }
        evictions.clear();
        for (cache::detail::Finished& f : pipeline->take_finished()) {
            auto it = pending.find(f.id);
            const Pending p = it->second;
            pending.erase(it);
            residency.set_promoting(p.layer, p.expert, false);
            auto status = f.status;
            if (status == Result::Status::done && frozen) {
                status = Result::Status::cancelled;  // nothing changes after freeze()
                writer->dropped(f.id);
            }
            if (status == Result::Status::done) {
                residency.make_hot(p.layer, p.expert, p.slot);
                if (p.replaces >= 0) {
                    if (auto slot = residency.evict(p.layer, p.replaces)) {
                        evicted(p.layer, *slot);
                    }
                }
                writer->made_hot(f.id);
                ++stats.done;
                stats.bytes += f.bytes;
                stats.read_ms += f.read_ms;
                stats.upload_ms += f.upload_ms;
                stats.total_ms += f.total_ms;
            } else {
                residency.release(p.layer, p.slot);
                if (status == Result::Status::failed) {
                    ++stats.failed;
                    if (config.warn) {
                        config.warn(
                            "promotion_failed",
                            "layer " + std::to_string(p.layer) + " expert " + std::to_string(p.expert) + ": " +
                                f.cause);
                    }
                } else {
                    ++stats.cancelled;
                }
            }
            results.push_back({f.id, status, f.bytes, f.queue_ms, f.read_ms, f.upload_ms});
        }
    }

    const DevicePack& pack;
    ExpertCacheConfig config;
    std::vector<std::array<MatrixKind, 3>> kinds;
    cache::detail::Residency residency;
    std::vector<SlotTensors> tensors;
    std::unique_ptr<cache::SlotWriter> owned_writer;
    std::unique_ptr<cache::ExpertReader> owned_reader;
    cache::SlotWriter* writer = nullptr;
    cache::ExpertReader* reader = nullptr;
    std::unordered_map<std::uint32_t, Pending> pending;
    std::vector<placement::Promotion> loads;
    std::vector<placement::Eviction> evictions;
    std::vector<Result> results;
    ExpertCacheStats stats;
    bool frozen = false;
    bool loads_started = false;
    std::uint32_t loads_cancelled = 0;                  // before start_initial_load()
    std::unique_ptr<cache::detail::Pipeline> pipeline;  // declared last: its threads stop first
};

std::vector<std::uint64_t> ExpertCache::slot_bytes(const DevicePack& pack) {
    std::vector<std::uint64_t> bytes;
    for (const auto& layer : matrix_kinds(pack)) {
        bytes.push_back(layer[0].bytes + layer[1].bytes + layer[2].bytes);
    }
    return bytes;
}

placement::Budgets ExpertCache::budgets(
    ttnn::MeshDevice& device, const DevicePack& pack, const ExpertCacheConfig& config) {
    placement::Budgets budgets{0, slot_bytes(pack)};
    if (config.budget_mib) {
        budgets.cache_bytes = *config.budget_mib << 20;
        return budgets;
    }
    // The statistics are per bank (ARCH E4).
    const auto type = tt::tt_metal::BufferType::DRAM;
    const auto& allocator = device.allocator();
    const std::uint64_t free =
        std::uint64_t{allocator->get_statistics(type).total_free_bytes} * allocator->get_num_banks(type);
    const std::uint64_t reserve = config.reserve_mib << 20;
    budgets.cache_bytes = free > reserve ? free - reserve : 0;
    return budgets;
}

ExpertCache::ExpertCache(
    ttnn::MeshDevice& device,
    const DevicePack& pack,
    const placement::Placement& placement,
    const ExpertCacheConfig& config,
    cache::ExpertReader* reader) :
    state_(std::make_unique<State>(pack, placement, config)) {
    State& s = *state_;
    s.tensors.resize(pack.layers());
    std::vector<std::array<std::uint64_t, 3>> bytes(pack.layers());
    for (int l = 0; l < pack.layers(); ++l) {
        SlotTensors& t = s.tensors[l];
        t.count = placement.slots[l];
        for (int m = 0; m < 3; ++m) {
            const MatrixKind& k = s.kinds[l][m];
            t.formats[m] = k.format;
            bytes[l][m] = k.bytes;
            if (t.count == 0) {
                continue;
            }
            const tt::tt_metal::TensorSpec spec(
                ttnn::Shape({1, t.count, k.padded_shape[1], k.padded_shape[2]}),
                tt::tt_metal::TensorLayout(
                    to_data_type(k.format),
                    tt::tt_metal::PageConfig(ttnn::Layout::TILE),
                    tt::tt_metal::MemoryConfig{}));
            try {
                (m == 0 ? t.gate : m == 1 ? t.up : t.down) = ttnn::create_device_tensor(spec, &device);
            } catch (const std::exception& e) {
                throw std::runtime_error(
                    "Expert Cache: layer " + std::to_string(l) + ": cannot allocate " + std::to_string(t.count) + " " +
                    matrix_names[m] + " slots: " + e.what());
            }
        }
    }
    s.owned_writer = std::make_unique<cache::detail::DeviceSlotWriter>(device, s.tensors, std::move(bytes));
    s.take_loads(placement);
    s.start(*s.owned_writer, reader);
}

ExpertCache::ExpertCache(
    const DevicePack& pack,
    const placement::Placement& placement,
    const ExpertCacheConfig& config,
    cache::SlotWriter& writer,
    cache::ExpertReader* reader) :
    state_(std::make_unique<State>(pack, placement, config)) {
    State& s = *state_;
    s.tensors.resize(pack.layers());
    for (int l = 0; l < pack.layers(); ++l) {
        s.tensors[l].count = placement.slots[l];
        for (int m = 0; m < 3; ++m) {
            s.tensors[l].formats[m] = s.kinds[l][m].format;
        }
    }
    s.take_loads(placement);
    s.start(writer, reader);
}

ExpertCache::~ExpertCache() {
    State& s = *state_;
    s.pipeline.reset();
    for (const auto& [id, p] : s.pending) {
        s.writer->dropped(id);
    }
    s.writer->finish();
}

void ExpertCache::start_initial_load(std::function<void(const InitialLoadReport&)> done) {
    State& s = *state_;
    if (s.loads_started) {
        throw std::logic_error("Expert Cache: start_initial_load() called twice");
    }
    s.loads_started = true;
    s.pipeline->start_loads(s.loads.size(), s.loads_cancelled, std::move(done));
    for (const placement::Promotion& p : s.loads) {
        s.pipeline->push(s.job(p.id, s.pending.at(p.id), true));
    }
}

void ExpertCache::wait_initial_load() {
    State& s = *state_;
    if (!s.loads_started) {
        throw std::logic_error("Expert Cache: wait_initial_load() before start_initial_load()");
    }
    if (!s.pipeline->gate().is_open()) {
        throw std::logic_error("Expert Cache: wait_initial_load() while writes are paused");
    }
    s.pipeline->wait_loads();
    s.absorb();
}

void ExpertCache::pause_writes() { state_->pipeline->gate().close(); }

void ExpertCache::resume_writes() { state_->pipeline->gate().open(); }

void ExpertCache::freeze() {
    State& s = *state_;
    s.frozen = true;
    s.evictions.clear();
    std::vector<std::uint32_t> ids;
    ids.reserve(s.pending.size());
    for (const auto& [id, p] : s.pending) {
        ids.push_back(id);
    }
    std::sort(ids.begin(), ids.end());
    for (std::uint32_t id : ids) {
        s.cancel(id);
    }
}

void ExpertCache::apply(const placement::Decisions& decisions) {
    State& s = *state_;
    s.validate(decisions);
    if (!s.frozen) {
        for (std::uint32_t id : decisions.cancel) {
            s.cancel(id);
        }
    }
    for (const placement::Promotion& p : decisions.promote) {
        s.promote(p);
    }
    if (!s.frozen) {
        s.evictions.insert(s.evictions.end(), decisions.evict.begin(), decisions.evict.end());
    }
}

std::vector<Result> ExpertCache::commit() {
    State& s = *state_;
    s.absorb();
    return std::exchange(s.results, {});
}

int ExpertCache::slot(int layer, int expert) const {
    state_->check_range(layer, expert);
    return state_->residency.slot(layer, expert);
}

std::span<const int> ExpertCache::residency(int layer) const {
    state_->check_range(layer, 0);
    return state_->residency.map(layer);
}

const SlotTensors& ExpertCache::slots(int layer) const {
    state_->check_range(layer, 0);
    return state_->tensors[layer];
}

ExpertCacheStats ExpertCache::stats() const { return state_->stats; }

}  // namespace ttiom
