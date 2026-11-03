// SPDX-License-Identifier: Apache-2.0

#include "ttiom/loader/ista.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "ttiom/loader/error.hpp"

namespace ttiom {

namespace {

constexpr std::string_view architecture = "deepseek41";
constexpr std::array<std::string_view, 3> matrix_names{"gate", "up", "down"};  // Matrix order

std::string str(std::uint64_t value) { return std::to_string(value); }

// docs/formats.md § Host Variants slice formula: s bytes per 256 values.
bool is_ista_type(gguf::Type type) {
    return type == gguf::Type::IQ2_XXS || type == gguf::Type::IQ2_XS || type == gguf::Type::IQ2_S ||
           type == gguf::Type::IQ3_XXS;
}

std::string ne_string(const std::vector<std::uint64_t>& ne) {
    std::string s = "[";
    for (std::size_t i = 0; i < ne.size(); ++i) {
        s += (i ? ", " : "") + str(ne[i]);
    }
    return s + "]";
}

// The dimensions of shard 1, each a UINT32 > 0.
std::uint32_t dimension(const gguf::Reader& shard1, std::string_view key) {
    const auto value = shard1.get<std::uint32_t>(key);
    if (value == 0) {
        throw LoadError(shard1.path(), std::string(key) + " is 0");
    }
    return value;
}

// The stacked tensor at index 3 * layer + m.
std::string expert_name(std::size_t index) {
    return "blk." + str(index / 3) + ".ffn_" + std::string(matrix_names[index % 3]) + "_exps.weight";
}

std::size_t matrix_index(Matrix matrix) {
    const auto m = static_cast<std::size_t>(matrix);
    if (m >= matrix_names.size()) {
        throw std::out_of_range("IstaGguf: matrix " + str(m) + " out of range");
    }
    return m;
}

}  // namespace

// The 4 shards mmapped whole, read-only, and the lock state of lock().
struct IstaGguf::Mapping {
    struct Region {
        void* base = MAP_FAILED;
        std::size_t length = 0;
    };
    std::array<Region, shard_count> regions;
    std::mutex mutex;
    bool locked = false;  // under mutex

    Mapping() = default;
    Mapping(const Mapping&) = delete;
    Mapping& operator=(const Mapping&) = delete;
    ~Mapping() {
        for (const Region& region : regions) {
            if (region.base != MAP_FAILED) {
                ::munmap(region.base, region.length);
            }
        }
    }

    void map(std::uint32_t file, const std::filesystem::path& path, std::uint64_t size) {
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            throw LoadError(path, std::string("cannot open: ") + std::strerror(errno));
        }
        void* base = ::mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
        const int error = errno;
        ::close(fd);  // the mapping keeps the file
        if (base == MAP_FAILED) {
            throw LoadError(path, std::string("mmap: ") + std::strerror(error));
        }
        regions[file] = {base, size};
    }
};

std::filesystem::path IstaGguf::shard_name(std::uint32_t file) {
    if (file >= shard_count) {
        throw std::out_of_range("IstaGguf: file index " + str(file) + " out of range");
    }
    return "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS-0000" + str(file + 1) + "-of-00004.gguf";
}

IstaGguf::IstaGguf(const std::filesystem::path& dir, MapMode mode) : dir_(dir) {
    // Quick check step 4 (docs/formats.md): headers first, every rule, then the readers.
    headers_.reserve(shard_count);
    for (std::uint32_t file = 0; file < shard_count; ++file) {
        headers_.emplace_back(dir / shard_name(file));
    }
    const gguf::Reader& shard1 = headers_[0];
    if (const auto arch = shard1.get<std::string>("general.architecture"); arch != architecture) {
        throw LoadError(shard1.path(), "general.architecture is '" + arch + "', expected 'deepseek41'");
    }
    const std::int32_t total = shard1.get<std::int32_t>("split.tensors.count");
    std::uint64_t counted = 0;
    for (std::uint32_t file = 0; file < shard_count; ++file) {
        const gguf::Reader& shard = headers_[file];
        if (const auto count = shard.get<std::uint16_t>("split.count"); count != shard_count) {
            throw LoadError(shard.path(), "split.count is " + str(count) + ", expected 4");
        }
        if (const auto no = shard.get<std::uint16_t>("split.no"); no != file) {
            throw LoadError(shard.path(), "split.no is " + str(no) + ", expected " + str(file) + " by its name");
        }
        if (const auto count = shard.get<std::int32_t>("split.tensors.count"); count != total) {
            throw LoadError(
                shard.path(),
                "split.tensors.count is " + std::to_string(count) + ", shard 1 has " + std::to_string(total));
        }
        if (file > 0) {
            for (const auto& key : shard.keys()) {
                if (key == "general.architecture" || key.starts_with("deepseek41.")) {
                    throw LoadError(shard.path(), "key " + key + " is only allowed in shard 1");
                }
            }
        }
        counted += shard.tensors().size();
    }
    if (total < 0 || counted != static_cast<std::uint64_t>(total)) {
        throw LoadError(
            dir, "the shards hold " + str(counted) + " tensors, split.tensors.count is " + std::to_string(total));
    }

    const std::uint32_t layers = dimension(shard1, "deepseek41.block_count");
    const std::uint32_t experts = dimension(shard1, "deepseek41.expert_count");
    const std::uint64_t hidden = dimension(shard1, "deepseek41.embedding_length");
    const std::uint64_t intermediate = dimension(shard1, "deepseek41.expert_feed_forward_length");
    if (3 * std::uint64_t{layers} > counted) {
        throw LoadError(
            shard1.path(),
            "deepseek41.block_count is " + str(layers) + ", but the shards hold only " + str(counted) +
                " tensors (3 expert tensors per layer)");
    }
    layers_ = static_cast<int>(layers);
    experts_per_tensor_ = static_cast<int>(experts);

    tensors_.reserve(3 * static_cast<std::size_t>(layers));
    for (std::uint32_t layer = 0; layer < layers; ++layer) {
        for (std::size_t m = 0; m < matrix_names.size(); ++m) {
            const std::string name = expert_name(3 * std::size_t{layer} + m);
            const gguf::TensorInfo* info = nullptr;
            std::uint32_t found = 0;
            for (std::uint32_t file = 0; file < shard_count; ++file) {
                if (const auto* candidate = headers_[file].find(name)) {
                    if (info != nullptr) {
                        throw LoadError(dir, name + " is in shards " + str(found + 1) + " and " + str(file + 1));
                    }
                    info = candidate;
                    found = file;
                }
            }
            if (info == nullptr) {
                throw LoadError(dir, name + " is in no shard");
            }
            const auto& path = headers_[found].path();
            const bool down = matrix_names[m] == "down";
            const std::vector<std::uint64_t> ne{down ? intermediate : hidden, down ? hidden : intermediate, experts};
            if (info->ne != ne) {
                throw LoadError(path, name + ": ne " + ne_string(info->ne) + ", expected " + ne_string(ne));
            }
            if (!is_ista_type(info->type)) {
                throw LoadError(
                    path,
                    name + ": type " + std::string(gguf::type_name(info->type)) +
                        " is not IQ2_XXS, IQ2_XS, IQ2_S or IQ3_XXS");
            }
            const auto traits = gguf::traits(info->type);
            // size = X * slice holds by construction: gguf::Reader computes size from ne and the type.
            const std::uint64_t slice = ne[1] * (ne[0] / traits.block_elems * traits.block_bytes);
            tensors_.push_back(
                {info->type, {ne[0], ne[1], ne[2]}, FileRange{found, info->offset, info->size}, slice, nullptr});
        }
    }

    readers_.reserve(shard_count);
    for (std::uint32_t file = 0; file < shard_count; ++file) {
        readers_.emplace_back(dir / shard_name(file));
    }
    if (mode != MapMode::none) {
        mapping_ = std::make_unique<Mapping>();
        for (std::uint32_t file = 0; file < shard_count; ++file) {
            mapping_->map(file, readers_[file].path(), readers_[file].size());
        }
        for (IstaExperts& t : tensors_) {
            t.data = static_cast<const std::byte*>(mapping_->regions[t.bytes.file].base) + t.bytes.offset;
        }
    }
    if (mode == MapMode::map_locked) {
        lock();
    }
}

IstaGguf::IstaGguf(IstaGguf&&) noexcept = default;
IstaGguf& IstaGguf::operator=(IstaGguf&&) noexcept = default;
IstaGguf::~IstaGguf() = default;

const gguf::Reader& IstaGguf::metadata() const { return headers_.at(0); }

void IstaGguf::lock() const {
    if (!mapping_) {
        throw std::logic_error("IstaGguf::lock: " + dir_.string() + " was opened with MapMode::none");
    }
    const std::lock_guard guard(mapping_->mutex);
    if (mapping_->locked) {
        return;
    }
    // Each tensor's range rounded out to pages of its mapping, which starts at file offset 0.
    struct Range {
        std::byte* start;
        std::size_t length;
    };
    const auto page = static_cast<std::uint64_t>(::sysconf(_SC_PAGESIZE));
    std::vector<Range> ranges;
    ranges.reserve(tensors_.size());
    std::uint64_t needed = 0;
    for (const IstaExperts& t : tensors_) {
        const std::uint64_t first = t.bytes.offset / page * page;
        const std::uint64_t end = (t.bytes.offset + t.bytes.size + page - 1) / page * page;
        ranges.push_back({static_cast<std::byte*>(mapping_->regions[t.bytes.file].base) + first, end - first});
        needed += end - first;
    }
    rlimit limit{};
    if (::getrlimit(RLIMIT_MEMLOCK, &limit) == 0 && limit.rlim_cur != RLIM_INFINITY && limit.rlim_cur < needed) {
        throw LoadError(
            dir_,
            "RLIMIT_MEMLOCK soft limit of " + str(limit.rlim_cur) + " bytes is below the " + str(needed) +
                " bytes needed to lock the expert tensors");
    }
    for (std::size_t i = 0; i < ranges.size(); ++i) {
        if (::mlock(ranges[i].start, ranges[i].length) != 0) {
            const int error = errno;
            // A failing mlock may leave part of its own range locked: undo it too.
            for (std::size_t j = 0; j <= i; ++j) {
                ::munlock(ranges[j].start, ranges[j].length);
            }
            throw LoadError(
                readers_[tensors_[i].bytes.file].path(),
                expert_name(i) + ": mlock: " + std::system_category().message(error));
        }
    }
    mapping_->locked = true;
}

const IstaExperts& IstaGguf::experts(int layer, Matrix matrix) const {
    const std::size_t m = matrix_index(matrix);
    if (layer < 0 || layer >= layers_) {
        throw std::out_of_range("IstaGguf: layer " + std::to_string(layer) + " out of range");
    }
    return tensors_[3 * static_cast<std::size_t>(layer) + m];
}

FileRange IstaGguf::expert_slice(int layer, Matrix matrix, int expert) const {
    const IstaExperts& t = experts(layer, matrix);
    if (expert < 0 || expert >= experts_per_tensor_) {
        throw std::out_of_range("IstaGguf: expert " + std::to_string(expert) + " out of range");
    }
    return {t.bytes.file, t.bytes.offset + static_cast<std::uint64_t>(expert) * t.slice_size, t.slice_size};
}

const io::DirectReader& IstaGguf::reader(std::uint32_t file) const {
    if (file >= shard_count) {
        throw std::out_of_range("IstaGguf: file index " + str(file) + " out of range");
    }
    return readers_[file];
}

std::span<const std::byte> IstaGguf::read(const FileRange& range, io::AlignedBuffer& buf) const {
    return reader(range.file).read_into(range.offset, range.size, buf);
}

}  // namespace ttiom
