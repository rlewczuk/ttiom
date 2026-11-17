// SPDX-License-Identifier: Apache-2.0

#include "ttiom/loader/device_pack.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <tt-metalium/tensor/tensor_types.hpp>
#include <utility>

#include "loader/ttiom_gguf.hpp"
#include "ttiom/loader/error.hpp"

namespace ttiom {
namespace {

using loader::detail::expert_name;
using loader::detail::PerTensorArray;

constexpr std::string_view arch = "ttiom-pack";
constexpr std::uint32_t version_major = 1;

// docs/formats.md § Keys: the arrays of n, 4n, 3n and 2n elements.
constexpr std::array<PerTensorArray, 8> per_tensor_arrays{{
    {"tensor.format", gguf::ValueType::UINT8, 1},
    {"tensor.orientation", gguf::ValueType::UINT8, 1},
    {"tensor.tile", gguf::ValueType::UINT8, 4},
    {"tensor.shape", gguf::ValueType::UINT32, 3},
    {"tensor.padded_shape", gguf::ValueType::UINT32, 3},
    {"tensor.source", gguf::ValueType::STRING, 1},
    {"tensor.source_file", gguf::ValueType::UINT16, 1},
    {"tensor.checksum", gguf::ValueType::UINT64, 2},
}};

std::string_view format_name(TensixFormat format) {
    static constexpr std::array<std::string_view, 4> names{"bf16", "fp32", "bfp8_b", "bfp4_b"};
    return names.at(static_cast<std::size_t>(format));
}

std::string tile_text(const Layout& l) {
    return std::to_string(l.tile_h) + ", " + std::to_string(l.tile_w) + ", " + std::to_string(l.face_h) + ", " +
           std::to_string(l.face_w);
}

std::uint64_t round_up_32(std::uint64_t x) { return (x + 31) / 32 * 32; }

template <class T>
std::string shape_text(const T& shape) {
    std::string s = "{";
    for (const auto d : shape) {
        s += (s.size() > 1 ? ", " : "") + std::to_string(d);
    }
    return s + "}";
}

}  // namespace

tt::tt_metal::DataType to_data_type(TensixFormat format) {
    using tt::tt_metal::DataType;
    switch (format) {
        case TensixFormat::bf16: return DataType::BFLOAT16;
        case TensixFormat::fp32: return DataType::FLOAT32;
        case TensixFormat::bfp8_b: return DataType::BFLOAT8_B;
        case TensixFormat::bfp4_b: return DataType::BFLOAT4_B;
    }
    throw std::invalid_argument("to_data_type: format code " + std::to_string(static_cast<int>(format)));
}

std::uint32_t tile_bytes(TensixFormat format) {
    switch (format) {
        case TensixFormat::bf16: return 2048;
        case TensixFormat::fp32: return 4096;
        case TensixFormat::bfp8_b: return 1088;
        case TensixFormat::bfp4_b: return 576;
    }
    throw std::invalid_argument("tile_bytes: format code " + std::to_string(static_cast<int>(format)));
}

struct DevicePack::State : loader::detail::ExpertIndex<PackTensor, PackExpert> {
    using ExpertIndex::ExpertIndex;
};

DevicePack::DevicePack(std::unique_ptr<State> state) : state_(std::move(state)) {}
DevicePack::DevicePack(DevicePack&&) noexcept = default;
DevicePack& DevicePack::operator=(DevicePack&&) noexcept = default;
DevicePack::~DevicePack() = default;

DevicePack DevicePack::open(const std::filesystem::path& path) {
    gguf::Reader metadata(path);
    const auto fail = [&path](const std::string& reason) { throw LoadError(path, reason); };
    const auto key = [](std::string_view name) { return std::string(arch) + "." + std::string(name); };

    // 1. Architecture, major version, alignment, data offset.
    loader::detail::check_architecture(metadata, arch);
    loader::detail::check_major(metadata, arch, version_major);
    loader::detail::check_alignment_and_offset(metadata, loader::detail::pack_data_offset);

    // 2. The per-tensor arrays: element i of each describes tensor info i.
    const auto infos = metadata.tensors();
    const std::size_t n = infos.size();
    loader::detail::check_arrays(metadata, arch, per_tensor_arrays);
    const auto formats = metadata.get_array<std::uint8_t>(key("tensor.format"));
    const auto orientations = metadata.get_array<std::uint8_t>(key("tensor.orientation"));
    const auto tiles = metadata.get_array<std::uint8_t>(key("tensor.tile"));
    const auto shapes = metadata.get_array<std::uint32_t>(key("tensor.shape"));
    const auto padded_shapes = metadata.get_array<std::uint32_t>(key("tensor.padded_shape"));
    auto sources = metadata.get_array<std::string>(key("tensor.source"));
    const auto source_files = metadata.get_array<std::uint16_t>(key("tensor.source_file"));
    const auto checksums = metadata.get_array<std::uint64_t>(key("tensor.checksum"));
    const auto source_file_count = metadata.get_array<std::string>(key("source.files")).size();

    // 3. Per tensor, in the Spec's order, so each broken file stops at its own item.
    std::vector<PackTensor> tensors;
    tensors.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        const auto& info = infos[i];
        const auto tensor_fail = [&](std::string_view k, const std::string& reason) {
            fail((k.empty() ? std::string() : key(k) + ": ") + "tensor " + info.name + ": " + reason);
        };
        if (info.type != gguf::Type::I8 || info.ne.size() != 2) {
            tensor_fail(
                "",
                "GGUF type " + std::string(gguf::type_name(info.type)) + " with " + std::to_string(info.ne.size()) +
                    " dimensions, expected I8 with 2");
        }
        if (formats[i] > 3) {
            tensor_fail("tensor.format", "code " + std::to_string(formats[i]) + ", expected 0-3");
        }
        const auto format = static_cast<TensixFormat>(formats[i]);
        if (orientations[i] > 1) {
            tensor_fail("tensor.orientation", "code " + std::to_string(orientations[i]) + ", expected 0 or 1");
        }
        const Layout layout{
            .orientation = static_cast<Orientation>(orientations[i]),
            .tile_h = tiles[4 * i],
            .tile_w = tiles[4 * i + 1],
            .face_h = tiles[4 * i + 2],
            .face_w = tiles[4 * i + 3]};
        const bool tiled = layout.tile_h == 32 && layout.tile_w == 32 && layout.face_h == 16 && layout.face_w == 16;
        const bool row_major = layout.tile_h == 0 && layout.tile_w == 0 && layout.face_h == 0 && layout.face_w == 0;
        if (!tiled && !row_major) {
            tensor_fail("tensor.tile", tile_text(layout) + ", expected 32, 32, 16, 16 or 0, 0, 0, 0");
        }
        if (row_major && format != TensixFormat::bf16 && format != TensixFormat::fp32) {
            tensor_fail("tensor.tile", "row-major " + std::string(format_name(format)) + ", only bf16 and fp32 may be");
        }
        const auto shape_span = std::span(shapes).subspan(3 * i, 3);
        const auto padded_span = std::span(padded_shapes).subspan(3 * i, 3);
        std::vector<std::uint32_t> shape(shape_span.begin(), shape_span.end());
        std::vector<std::uint32_t> padded(padded_span.begin(), padded_span.end());
        const std::array<std::uint64_t, 3> expected_padded{
            shape[0], row_major ? shape[1] : round_up_32(shape[1]), row_major ? shape[2] : round_up_32(shape[2])};
        if (!std::equal(padded.begin(), padded.end(), expected_padded.begin())) {
            tensor_fail("tensor.padded_shape", shape_text(padded) + ", expected " + shape_text(expected_padded));
        }
        // Size and ne0: tiles of tile_bytes, or rows of C elements.
        std::uint64_t expected_size = 0, expected_ne0 = 0;
        if (row_major) {
            const std::uint64_t element = format == TensixFormat::bf16 ? 2 : 4;
            expected_ne0 = shape[2] * element;
            if (__builtin_mul_overflow(expected_ne0, std::uint64_t{shape[0]} * shape[1], &expected_size)) {
                tensor_fail("tensor.shape", shape_text(shape) + " overflows 64 bits");
            }
        } else {
            expected_ne0 = tile_bytes(format);
            const std::uint64_t tile_count = std::uint64_t{padded[0]} * (padded[1] / 32) * (padded[2] / 32);
            if (__builtin_mul_overflow(tile_count, expected_ne0, &expected_size)) {
                tensor_fail("tensor.padded_shape", shape_text(padded) + " overflows 64 bits");
            }
        }
        if (info.size != expected_size || info.ne[0] != expected_ne0) {
            tensor_fail(
                "",
                "GGUF size " + std::to_string(info.size) + " with ne0 " + std::to_string(info.ne[0]) + ", but " +
                    key("tensor.format") + " " + std::string(format_name(format)) + " and " +
                    key("tensor.padded_shape") + " " + shape_text(padded) + " give " + std::to_string(expected_size) +
                    " with ne0 " + std::to_string(expected_ne0));
        }
        if (const auto problem = loader::detail::source_file_problem(source_files[i], source_file_count, arch);
            !problem.empty()) {
            tensor_fail("tensor.source_file", problem);
        }
        tensors.push_back(PackTensor{
            .name = info.name,
            .format = format,
            .shape = std::move(shape),
            .padded_shape = std::move(padded),
            .layout = layout,
            .bytes = FileRange{0, info.offset, info.size},
            .source = std::move(sources[i]),
            .source_file = source_files[i],
            .checksum = Checksum{.lo = checksums[2 * i], .hi = checksums[2 * i + 1]},
        });
    }

    // 4. The expert matrices: names in order; one format, layout and shape per (layer, matrix).
    const auto layers = metadata.get<std::uint32_t>(key("expert.layers"));
    const auto count = metadata.get<std::uint32_t>(key("expert.count"));
    if (3 * std::uint64_t{layers} * count > n) {
        fail(
            key("expert.layers") + " " + std::to_string(layers) + " and " + key("expert.count") + " " +
            std::to_string(count) + " need " + std::to_string(3 * std::uint64_t{layers} * count) +
            " expert tensors, the file has " + std::to_string(n) + " tensors");
    }
    if (layers > std::numeric_limits<int>::max() || count > std::numeric_limits<int>::max()) {
        fail(
            key("expert.layers") + " " + std::to_string(layers) + " or " + key("expert.count") + " " +
            std::to_string(count) + " is past the int range");
    }
    auto experts = State::assemble(
        path,
        tensors,
        static_cast<int>(layers),
        static_cast<int>(count),
        [&](const PackTensor& t, const PackTensor& ref) {
            const auto differs = [&](std::string_view k, const std::string& got, const std::string& want) {
                std::string reason = key(k);
                reason.append(": tensor ").append(t.name).append(": ").append(got).append(", but ");
                reason.append(ref.name).append(" has ").append(want).append(" (one per layer and matrix)");
                fail(reason);
            };
            if (t.format != ref.format) {
                differs("tensor.format", std::string(format_name(t.format)), std::string(format_name(ref.format)));
            }
            if (t.layout.orientation != ref.layout.orientation) {
                differs(
                    "tensor.orientation",
                    std::to_string(static_cast<int>(t.layout.orientation)),
                    std::to_string(static_cast<int>(ref.layout.orientation)));
            }
            if (t.layout != ref.layout) {
                differs("tensor.tile", tile_text(t.layout), tile_text(ref.layout));
            }
            if (t.shape != ref.shape) {
                differs("tensor.shape", shape_text(t.shape), shape_text(ref.shape));
            }
        });

    return DevicePack(std::make_unique<State>(
        "DevicePack",
        "the Pack",
        std::move(metadata),
        std::move(tensors),
        static_cast<int>(layers),
        static_cast<int>(count),
        std::move(experts)));
}

const gguf::Reader& DevicePack::metadata() const { return state_->metadata; }
int DevicePack::layers() const { return state_->layers; }
int DevicePack::experts() const { return state_->count; }
std::span<const PackTensor> DevicePack::tensors() const { return state_->tensors; }
const PackTensor* DevicePack::find(std::string_view name) const { return state_->find(name); }
const PackExpert& DevicePack::expert(int layer, int expert) const { return state_->expert(layer, expert); }
const io::DirectReader& DevicePack::reader(std::uint32_t file) const { return state_->reader(file); }

std::span<const std::byte> DevicePack::read(const FileRange& range, io::AlignedBuffer& buf) const {
    return state_->read(range, buf);
}

bool DevicePack::verify(const PackTensor& tensor) const { return state_->verify(tensor); }

bool DevicePack::verify(const PackTensor& tensor, std::span<const std::byte> bytes) const {
    return state_->verify(tensor, bytes);
}

}  // namespace ttiom
