// SPDX-License-Identifier: Apache-2.0

#include "ttiom/loader/host_pack.hpp"

#include <array>
#include <cstddef>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "loader/ttiom_gguf.hpp"
#include "ttiom/loader/error.hpp"

namespace ttiom {
namespace {

constexpr std::string_view arch = "ttiom-host";
constexpr std::uint32_t version_major = 1;
constexpr std::uint64_t shards = 4;
constexpr const char* matrix_names[3] = {"gate", "up", "down"};

// § Host Variants' slice table: bytes per 256-value block; 0 for any other type.
std::uint64_t block_bytes(gguf::Type type) {
    switch (type) {
        case gguf::Type::IQ2_XXS: return 66;
        case gguf::Type::IQ2_XS: return 74;
        case gguf::Type::IQ2_S: return 82;
        case gguf::Type::IQ3_XXS: return 98;
        default: return 0;
    }
}

std::string type_text(gguf::Type type) {
    return block_bytes(type) != 0 ? std::string(gguf::type_name(type))
                                  : std::to_string(static_cast<std::uint32_t>(type));
}

std::uint64_t pad(std::uint64_t x) { return (x + 4095) / 4096 * 4096; }

struct HostRecord {
    std::string name;
    FileRange bytes;  // the rec(L) bytes, without the padding
    Checksum checksum;
};

}  // namespace

std::uint64_t HostLayout::off(int layer, int expert) const {
    if (layer < 0 || static_cast<std::size_t>(layer) >= rec.size() || expert < 0 || expert >= experts) {
        throw std::out_of_range(
            "HostLayout::off: (" + std::to_string(layer) + ", " + std::to_string(expert) + ") outside " +
            std::to_string(rec.size()) + " layers of " + std::to_string(experts) + " experts");
    }
    return layer_start[static_cast<std::size_t>(layer)] + static_cast<std::uint64_t>(expert) * pad(rec[layer]);
}

HostLayout host_layout(
    std::span<const std::array<gguf::Type, 3>> layer_types,
    int experts,
    std::uint32_t hidden,
    std::uint32_t intermediate) {
    HostLayout layout;
    layout.experts = experts;
    std::uint64_t at = HostPack::data_offset;
    for (std::size_t l = 0; l < layer_types.size(); ++l) {
        const auto& types = layer_types[l];
        std::array<std::uint64_t, 3> bytes{};
        for (std::size_t m = 0; m < 3; ++m) {
            const std::uint64_t s = block_bytes(types[m]);
            if (s == 0) {
                throw std::invalid_argument(
                    "layer " + std::to_string(l) + " " + matrix_names[m] + ": type " + type_text(types[m]) +
                    ", not IQ2_XXS, IQ2_XS, IQ2_S or IQ3_XXS");
            }
            bytes[m] = std::uint64_t{hidden} * (intermediate / 256) * s;  // N · K / 256 · s(T)
        }
        if (types[0] != types[1]) {
            throw std::invalid_argument(
                "layer " + std::to_string(l) + ": gate " + type_text(types[0]) + " and up " + type_text(types[1]) +
                " differ in type");
        }
        layout.matrix_bytes.push_back(bytes);
        layout.rec.push_back(bytes[0] + bytes[1] + bytes[2]);
        layout.layer_start.push_back(at);
        at += static_cast<std::uint64_t>(experts) * pad(layout.rec.back());
    }
    layout.file_bytes = at;
    return layout;
}

struct HostPack::State : loader::detail::PackIndex<HostRecord> {
    State(gguf::Reader header, std::vector<HostRecord> records) :
        PackIndex("HostPack", "the Host Pack", std::move(header), std::move(records)) {}

    int layers = 0;
    int count = 0;
    std::uint32_t block_count = 0;
    std::uint32_t expert_used_count = 0;
    std::vector<float> clamp;
    std::vector<std::array<gguf::Type, 3>> types;
    HostLayout layout;
    std::vector<std::string> source_files;
    std::vector<Checksum> source_checksums;

    std::size_t index(int layer, int expert) const {
        if (layer < 0 || layer >= layers || expert < 0 || expert >= count) {
            throw std::out_of_range(
                "HostPack: (" + std::to_string(layer) + ", " + std::to_string(expert) + ") outside " +
                std::to_string(layers) + " layers of " + std::to_string(count) + " experts");
        }
        return static_cast<std::size_t>(layer) * count + expert;
    }

    // The layer, range-checked as index() checks it.
    std::size_t layer_at(int layer) const {
        if (layer < 0 || layer >= layers) {
            throw std::out_of_range(
                "HostPack: layer " + std::to_string(layer) + " outside " + std::to_string(layers) + " layers");
        }
        return static_cast<std::size_t>(layer);
    }
};

HostPack::HostPack(std::unique_ptr<State> state) : state_(std::move(state)) {}
HostPack::HostPack(HostPack&&) noexcept = default;
HostPack& HostPack::operator=(HostPack&&) noexcept = default;
HostPack::~HostPack() = default;

HostPack HostPack::open(
    const std::filesystem::path& path,
    const DevicePack& device_pack,
    std::uint32_t hidden,
    std::uint32_t intermediate) {
    gguf::Reader metadata(path);
    const auto fail = [&path](const std::string& reason) { throw LoadError(path, reason); };
    const auto key = [](std::string_view name) { return std::string(arch) + "." + std::string(name); };
    const gguf::Reader& pack = device_pack.metadata();
    const std::string pack_path = pack.path().string();

    // 1. Architecture, major version, alignment and data offset (verify.py's _open_host has this order).
    loader::detail::check_architecture(metadata, arch);
    loader::detail::check_major(metadata, arch, version_major);
    loader::detail::check_alignment_and_offset(metadata, data_offset);

    // 2. The same-model check's Device Pack half (§ Host Pack, Keys).
    if (const auto name = metadata.get<std::string>("general.name"), want = pack.get<std::string>("general.name");
        name != want) {
        fail("general.name: " + name + ", but the Device Pack " + pack_path + " has " + want);
    }
    for (const std::string_view config : {"config.hf", "config.inference"}) {
        if (metadata.get<std::string>(key(config)) != pack.get<std::string>("ttiom-pack." + std::string(config))) {
            fail(key(config) + ": differs from ttiom-pack." + std::string(config) + " of the Device Pack " + pack_path);
        }
    }
    const auto layers = metadata.get<std::uint32_t>(key("expert.layers"));
    const auto count = metadata.get<std::uint32_t>(key("expert.count"));
    for (const auto& [k, found, want] :
         {std::tuple{key("expert.layers"), layers, device_pack.layers()},
          std::tuple{key("expert.count"), count, device_pack.experts()}}) {
        if (static_cast<std::int64_t>(found) != want) {
            fail(
                k + ": " + std::to_string(found) + ", but the Device Pack " + pack_path + " has " +
                std::to_string(want));
        }
    }

    // 3. Exactly the records, and the arrays' lengths.
    const auto infos = metadata.tensors();
    const std::size_t n = infos.size();
    if (const std::uint64_t want = std::uint64_t{layers} * count; n != want) {
        fail(
            key("expert.layers") + " " + std::to_string(layers) + " and " + key("expert.count") + " " +
            std::to_string(count) + " give " + std::to_string(want) + " records, the file has " + std::to_string(n) +
            " tensors");
    }
    for (const auto& [name, type, length] :
         {std::tuple{"tensor.checksum", gguf::ValueType::UINT64, 2 * std::uint64_t{n}},
          std::tuple{"source.files", gguf::ValueType::STRING, shards},
          std::tuple{"source.checksum", gguf::ValueType::UINT64, 2 * shards},
          std::tuple{"layer.types", gguf::ValueType::UINT32, 3 * std::uint64_t{layers}},
          std::tuple{"swiglu_clamp_exp", gguf::ValueType::FLOAT32, std::uint64_t{layers}}}) {
        const auto info = metadata.value_info(key(name));
        if (!info || !info->array || info->type != type || info->count != length) {
            fail(
                key(name) + ": expected ARRAY[" + std::string(loader::detail::value_type_name(type)) + "] of " +
                std::to_string(length) + " elements, found " + loader::detail::describe(info));
        }
    }
    if (const auto blocks = metadata.get<std::uint32_t>(key("block_count")); blocks != layers) {
        fail(
            key("block_count") + " " + std::to_string(blocks) + ", expected " + key("expert.layers") + " " +
            std::to_string(layers));
    }

    // 4. The layer types, and the layout they give.
    auto s = std::make_unique<State>(std::move(metadata), std::vector<HostRecord>{});
    const gguf::Reader& m = s->metadata;
    const auto types = m.get_array<std::uint32_t>(key("layer.types"));
    for (std::uint32_t l = 0; l < layers; ++l) {
        s->types.push_back(
            {static_cast<gguf::Type>(types[3 * l]),
             static_cast<gguf::Type>(types[3 * l + 1]),
             static_cast<gguf::Type>(types[3 * l + 2])});
    }
    try {
        s->layout = host_layout(s->types, static_cast<int>(count), hidden, intermediate);
    } catch (const std::invalid_argument& e) {
        fail(key("layer.types") + ": " + e.what());
    }

    // 5. The records: names, then offsets, then shapes, each over all of them, so a record one block too long is
    // named by the next record's offset.
    for (std::size_t i = 0; i < n; ++i) {
        const auto expected = "blk." + std::to_string(i / count) + ".ffn_exps." + std::to_string(i % count);
        if (infos[i].name != expected) {
            fail("tensor " + std::to_string(i) + " is " + infos[i].name + ", expected " + expected);
        }
    }
    for (std::size_t i = 0; i < n; ++i) {
        const auto want = s->layout.off(static_cast<int>(i / count), static_cast<int>(i % count));
        if (infos[i].offset != want) {
            fail(
                "tensor " + infos[i].name + ": tensor-info offset " + std::to_string(infos[i].offset - data_offset) +
                ", expected off(L, E) - D = " + std::to_string(want - data_offset));
        }
    }
    const auto checksums = m.get_array<std::uint64_t>(key("tensor.checksum"));
    for (std::size_t i = 0; i < n; ++i) {
        const auto& info = infos[i];
        const std::uint64_t rec = s->layout.rec[i / count];
        if (info.type != gguf::Type::I8 || info.ne.size() != 2 || info.ne[0] != rec || info.ne[1] != 1) {
            std::string ne;
            for (const auto d : info.ne) {
                ne += (ne.empty() ? "" : ", ") + std::to_string(d);
            }
            fail(
                "tensor " + info.name + ": GGUF type " + std::string(gguf::type_name(info.type)) + " ne [" + ne +
                "], expected I8 ne [" + std::to_string(rec) + ", 1] ([1, rec(L)])");
        }
        s->tensors.push_back(HostRecord{
            .name = info.name,
            .bytes = FileRange{0, info.offset, rec},
            .checksum = Checksum{.lo = checksums[2 * i], .hi = checksums[2 * i + 1]},
        });
    }

    s->layers = static_cast<int>(layers);
    s->count = static_cast<int>(count);
    s->block_count = m.get<std::uint32_t>(key("block_count"));
    s->expert_used_count = m.get<std::uint32_t>(key("expert_used_count"));
    s->clamp = m.get_array<float>(key("swiglu_clamp_exp"));
    s->source_files = m.get_array<std::string>(key("source.files"));
    const auto sums = m.get_array<std::uint64_t>(key("source.checksum"));
    for (std::size_t i = 0; i < shards; ++i) {
        s->source_checksums.push_back(Checksum{.lo = sums[2 * i], .hi = sums[2 * i + 1]});
    }
    return HostPack(std::move(s));
}

const gguf::Reader& HostPack::metadata() const { return state_->metadata; }
int HostPack::layers() const { return state_->layers; }
int HostPack::experts() const { return state_->count; }
std::uint32_t HostPack::block_count() const { return state_->block_count; }
std::uint32_t HostPack::expert_used_count() const { return state_->expert_used_count; }
std::span<const float> HostPack::swiglu_clamp_exp() const { return state_->clamp; }
std::array<gguf::Type, 3> HostPack::layer_types(int layer) const { return state_->types[state_->layer_at(layer)]; }
const HostLayout& HostPack::layout() const { return state_->layout; }
std::uint64_t HostPack::rec(int layer) const { return state_->layout.rec[state_->layer_at(layer)]; }
std::uint64_t HostPack::off(int layer, int expert) const {
    return state_->tensors[state_->index(layer, expert)].bytes.offset;
}
FileRange HostPack::record(int layer, int expert) const { return state_->tensors[state_->index(layer, expert)].bytes; }
const std::string& HostPack::name(int layer, int expert) const {
    return state_->tensors[state_->index(layer, expert)].name;
}
const Checksum& HostPack::checksum(int layer, int expert) const {
    return state_->tensors[state_->index(layer, expert)].checksum;
}
std::span<const std::string> HostPack::source_files() const { return state_->source_files; }
std::span<const Checksum> HostPack::source_checksums() const { return state_->source_checksums; }
const io::DirectReader& HostPack::reader(std::uint32_t file) const { return state_->reader(file); }
std::span<const std::byte> HostPack::read(const FileRange& range, io::AlignedBuffer& buf) const {
    return state_->read(range, buf);
}
bool HostPack::verify(int layer, int expert) const {
    return state_->verify(state_->tensors[state_->index(layer, expert)]);
}

}  // namespace ttiom
