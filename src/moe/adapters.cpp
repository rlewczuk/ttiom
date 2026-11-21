// SPDX-License-Identifier: Apache-2.0

#include "moe/adapters.hpp"

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/distributed.hpp>
#include <ttnn/operations/creation/creation.hpp>
#include <ttnn/operations/data_movement/tilize_with_val_padding/tilize_with_val_padding.hpp>
#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/tensor/tensor.hpp>

#include "ttiom/devexp/hot_expert_ffn.hpp"
#include "ttiom/host/host_form.hpp"
#include "ttiom/hostcache/host_cache.hpp"

namespace ttiom::moe {
namespace {

constexpr std::uint32_t kDim = 5120;

class RealHot final : public HotSeam {
public:
    RealHot(ttnn::MeshDevice& device, int max_rows) : ffn_(device, max_rows) {}
    std::uint64_t scan_bytes(int slots) const override { return HotExpertFfn::scan_bytes(slots); }
    void allocate_scan(std::span<const std::uint16_t> slots) override { ffn_.allocate_scan(slots); }
    int write_picks(int layer, int R, std::span<const HotPick> picks) override {
        return ffn_.write_picks(layer, R, picks);
    }
    void enqueue(int layer, const SlotTensors& slots, const ttnn::Tensor& x_fp8, ttnn::Tensor& out) override {
        ffn_.enqueue(layer, slots, x_fp8, out);
    }

private:
    HotExpertFfn ffn_;
};

class KernelCold final : public ColdSeam {
public:
    explicit KernelCold(std::unique_ptr<host::HostKernel> kernel) : kernel_(std::move(kernel)) {}
    void start(
        int layer,
        std::span<const float> x,
        int n_rows,
        std::span<const host::ColdPick> picks,
        std::span<float> y,
        int spin_us) override {
        kernel_->start(layer, x, n_rows, picks, y, spin_us, host::WaveReads{});
    }
    host::JobTimes wait() override { return kernel_->wait(); }

private:
    std::unique_ptr<host::HostKernel> kernel_;
};

class RealCache final : public CacheSeam {
public:
    // ExpertCache has no move, so it is built in place, after the ExpertReader it reads through.
    RealCache(
        ttnn::MeshDevice& device,
        const CodedPack& pack,
        const placement::Placement& placement,
        const ExpertCacheConfig& config,
        reader::Reader& reader) :
        reader_(cache::make_reader_expert_reader(reader)), cache_(device, pack, placement, config, *reader_) {}
    int slot(int layer, int expert) const override { return cache_.slot(layer, expert); }
    const SlotTensors& slots(int layer) const override { return cache_.slots(layer); }
    std::vector<placement::Result> commit() override { return cache_.commit(); }
    void apply(const placement::Decisions& d) override { cache_.apply(d); }
    void pause_writes() override { cache_.pause_writes(); }
    void resume_writes() override { cache_.resume_writes(); }
    void start_initial_load(std::function<void(const InitialLoadReport&)> done) override {
        cache_.start_initial_load(std::move(done));
    }
    void wait_initial_load() override { cache_.wait_initial_load(); }
    void freeze() override { cache_.freeze(); }
    ExpertCache* real() override { return &cache_; }

private:
    std::unique_ptr<cache::ExpertReader> reader_;
    ExpertCache cache_;
};

// Every (layer, expert)'s record in the form's pack, layer-major.
std::vector<FileRange> records_of(const host::HostForm& form, int layers, int experts) {
    std::vector<FileRange> r;
    r.reserve(static_cast<std::size_t>(layers) * static_cast<std::size_t>(experts));
    for (int l = 0; l < layers; ++l) {
        for (int e = 0; e < experts; ++e) {
            r.push_back(form.locate(l, e));
        }
    }
    return r;
}

class RealHost final : public HostSeam {
public:
    RealHost(
        const placement::HostBudget& budget,
        std::vector<FileRange> records,
        int experts,
        reader::Reader& reader,
        const HostCacheConfig& config) :
        records_(std::move(records)), experts_(experts), cache_(budget, records_, reader, config) {}
    std::optional<HostSlot> find(int layer, int expert) const override { return cache_.find(layer, expert); }
    HostCache::State state(const HostSlot& s) const override { return cache_.state(s); }
    bool failed(const HostSlot& s) const override { return cache_.failed(s); }
    const std::atomic<bool>& landed(const HostSlot& s) const override { return cache_.landed(s); }
    void demand(const HostSlot& s) override { cache_.demand(s); }
    void set_hot(int layer, int expert, bool hot) override { cache_.set_hot(layer, expert, hot); }
    std::vector<placement::Result> commit() override { return cache_.commit(); }
    void set_heat(std::span<const float> heat) override { cache_.set_heat(heat); }
    void start_fill(
        std::span<const placement::Prefetch> loads, std::function<void(const HostCacheLoadReport&)> done) override {
        cache_.start_fill(loads, std::move(done));
    }
    std::uint64_t offset(int layer, int expert) const override {
        return records_
            .at((static_cast<std::size_t>(layer) * static_cast<std::size_t>(experts_)) +
                static_cast<std::size_t>(expert))
            .offset;
    }

private:
    std::vector<FileRange> records_;
    int experts_;
    HostCache cache_;
};

ttnn::Tensor zeros(ttnn::MeshDevice& device, int R, ttnn::Layout layout) {
    return ttnn::zeros(
        ttnn::Shape({1, 1, static_cast<std::uint32_t>(R), kDim}),
        ttnn::DataType::FLOAT32,
        layout,
        std::ref(device),
        tt::tt_metal::MemoryConfig{});
}

class RealDeviceWork final : public DeviceWork {
public:
    RealDeviceWork(ttnn::MeshDevice& device, int decode_rows, int chunk_tokens) :
        device_(device), zero_host_(static_cast<std::size_t>(chunk_tokens) * kDim * sizeof(float), std::byte{0}) {
        for (const int R : {decode_rows, chunk_tokens}) {
            if (!shapes_.contains(R)) {
                shapes_.emplace(
                    R,
                    Shape{
                        .hot = zeros(device, R, ttnn::Layout::TILE),
                        .cold = zeros(device, R, ttnn::Layout::ROW_MAJOR)});
            }
        }
    }
    ttnn::Tensor& hot_sum(int R) override { return shape(R).hot; }
    void zero_hot(int R) override {
        ttnn::Tensor& hot = shape(R).hot;
        ttnn::zeros_like(hot, std::nullopt, std::nullopt, std::nullopt, std::nullopt, hot);
    }
    // A non-blocking write copies its payload into the issue ring at the call (docs/architecture.md § 2), so src may
    // be reused right after.
    void write_cold(int R, int first_row, int rows, std::span<const float> src) override {
        constexpr std::size_t row_bytes = std::size_t{kDim} * sizeof(float);
        const auto* bytes = src.empty() ? zero_host_.data() : reinterpret_cast<const std::byte*>(src.data());
        ttnn::copy_to_device(
            device_.mesh_command_queue(0),
            bytes,
            shape(R).cold,
            tt::tt_metal::BufferRegion(first_row * row_bytes, rows * row_bytes));
    }
    void combine(int R, ttnn::Tensor& out) override {
        Shape& s = shape(R);
        // One add at every shape, so budget 0 and an all-Cold placement go through the same op (0 + c, not a copy).
        ttnn::add(s.hot, ttnn::tilize_with_zero_padding(s.cold), std::nullopt, std::nullopt, out);
    }
    void wait_device() override { tt::tt_metal::distributed::Finish(device_.mesh_command_queue(0)); }

private:
    struct Shape {
        ttnn::Tensor hot, cold;
    };
    Shape& shape(int R) {
        const auto it = shapes_.find(R);
        if (it == shapes_.end()) {
            throw std::out_of_range("MoeStep: no shape of " + std::to_string(R) + " rows");
        }
        return it->second;
    }

    ttnn::MeshDevice& device_;
    std::map<int, Shape> shapes_;
    std::vector<std::byte> zero_host_;
};

// HotExpertFfn over the Coded Pack's pages (docs/architecture.md § 5.4), the Host Form's kernel over the Host Cache's
// slots and MOE's own device work.
class RealBackend final : public Backend {
public:
    RealBackend(
        const ModelDir& model_dir,
        const host::HostForm& form,
        host::ThreadPool& pool,
        const ExpertCacheConfig& config,
        reader::Reader& reader,
        const HostCacheConfig& host_config) :
        form_(form),
        pool_(pool),
        config_(config),
        reader_(reader),
        host_config_(host_config),
        pack_(model_dir.coded_pack()) {}
    void bind(ttnn::MeshDevice& device) override { device_ = &device; }
    std::unique_ptr<HotSeam> make_hot(int max_rows) override { return std::make_unique<RealHot>(device(), max_rows); }
    std::unique_ptr<ColdSeam> make_cold(int max_rows) override {
        return make_cold_seam(form_.make_kernel(pool_, max_rows));
    }
    placement::Budgets budgets() override { return ExpertCache::budgets(device(), pack_, config_); }
    std::unique_ptr<CacheSeam> make_cache(const placement::Placement& placement) override {
        return std::make_unique<RealCache>(device(), pack_, placement, config_, reader_);
    }
    std::unique_ptr<DeviceWork> make_device_work(int decode_rows, int chunk_tokens) override {
        return std::make_unique<RealDeviceWork>(device(), decode_rows, chunk_tokens);
    }
    std::unique_ptr<HostSeam> make_host(const placement::HostBudget& budget) override {
        const int layers = static_cast<int>(pack_.layers()), experts = static_cast<int>(pack_.experts());
        return std::make_unique<RealHost>(budget, records_of(form_, layers, experts), experts, reader_, host_config_);
    }

private:
    ttnn::MeshDevice& device() const {
        if (device_ == nullptr) {
            throw std::logic_error("MoeStep: no device bound");
        }
        return *device_;
    }

    const host::HostForm& form_;
    host::ThreadPool& pool_;
    const ExpertCacheConfig& config_;
    reader::Reader& reader_;
    const HostCacheConfig& host_config_;
    const CodedPack& pack_;
    ttnn::MeshDevice* device_ = nullptr;
};

}  // namespace

std::unique_ptr<ColdSeam> make_cold_seam(std::unique_ptr<host::HostKernel> kernel) {
    return std::make_unique<KernelCold>(std::move(kernel));
}

std::unique_ptr<Backend> make_backend(
    const ModelDir& model_dir,
    const host::HostForm& form,
    host::ThreadPool& pool,
    const ExpertCacheConfig& config,
    reader::Reader& reader,
    const HostCacheConfig& host_config) {
    return std::make_unique<RealBackend>(model_dir, form, pool, config, reader, host_config);
}

}  // namespace ttiom::moe
