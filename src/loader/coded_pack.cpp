// SPDX-License-Identifier: Apache-2.0

#include "ttiom/loader/coded_pack.hpp"

#include <array>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "loader/ttiom_gguf.hpp"
#include "ttiom/loader/error.hpp"

namespace ttiom {
namespace {

using loader::detail::expert_name;
using loader::detail::PerTensorArray;

constexpr std::string_view arch = "ttiom-coded";
constexpr std::uint32_t version_major = 1;

// docs/formats.md § Coded Pack, Keys: the arrays of 2n, n, n and 2n elements.
constexpr std::array<PerTensorArray, 4> per_tensor_arrays{{
    {"tensor.shape", gguf::ValueType::UINT32, 2},
    {"tensor.source", gguf::ValueType::STRING, 1},
    {"tensor.source_file", gguf::ValueType::UINT16, 1},
    {"tensor.checksum", gguf::ValueType::UINT64, 2},
}};

std::string nk_text(std::uint64_t n, std::uint64_t k) {
    return "[" + std::to_string(n) + ", " + std::to_string(k) + "]";
}

}  // namespace

struct CodedPack::State : loader::detail::ExpertIndex<CodedMatrix, CodedExpert> {
    using ExpertIndex::ExpertIndex;
};

CodedPack::CodedPack(std::unique_ptr<State> state) : state_(std::move(state)) {}
CodedPack::CodedPack(CodedPack&&) noexcept = default;
CodedPack& CodedPack::operator=(CodedPack&&) noexcept = default;
CodedPack::~CodedPack() = default;

CodedPack CodedPack::open(const std::filesystem::path& path, const DevicePack& device_pack) {
    gguf::Reader metadata(path);
    const auto fail = [&path](const std::string& reason) { throw LoadError(path, reason); };
    const auto key = [](std::string_view name) { return std::string(arch) + "." + std::string(name); };
    const gguf::Reader& pack = device_pack.metadata();
    const std::string pack_path = pack.path().string();

    // 1. Architecture and major version, then the same-model keys against the Device Pack
    // (§ Coded Pack, Keys), then alignment and data offset.
    loader::detail::check_architecture(metadata, arch);
    loader::detail::check_major(metadata, arch, version_major);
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
    loader::detail::check_alignment_and_offset(metadata, loader::detail::pack_data_offset);

    // 2. Exactly the expert matrices, and the per-tensor arrays.
    const auto infos = metadata.tensors();
    const std::size_t n = infos.size();
    if (const std::uint64_t want = 3 * std::uint64_t{layers} * count; n != want) {
        fail(
            key("expert.layers") + " " + std::to_string(layers) + " and " + key("expert.count") + " " +
            std::to_string(count) + " need " + std::to_string(want) + " expert tensors, the file has " +
            std::to_string(n) + " tensors");
    }
    loader::detail::check_arrays(metadata, arch, per_tensor_arrays);
    const auto shapes = metadata.get_array<std::uint32_t>(key("tensor.shape"));
    auto sources = metadata.get_array<std::string>(key("tensor.source"));
    const auto source_files = metadata.get_array<std::uint16_t>(key("tensor.source_file"));
    const auto checksums = metadata.get_array<std::uint64_t>(key("tensor.checksum"));
    const auto source_file_count = metadata.get_array<std::string>(key("source.files")).size();

    // 3. Per tensor: I8 [N·K / 2048, 1088] of its [N, K].
    std::vector<CodedMatrix> tensors;
    tensors.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        const auto& info = infos[i];
        const auto tensor_fail = [&](std::string_view k, const std::string& reason) {
            fail((k.empty() ? std::string() : key(k) + ": ") + "tensor " + info.name + ": " + reason);
        };
        const std::uint32_t rows = shapes[2 * i], cols = shapes[2 * i + 1];
        if (rows == 0 || cols == 0 || rows % 32 != 0 || cols % 64 != 0) {
            tensor_fail("tensor.shape", nk_text(rows, cols) + ": N must be a positive multiple of 32, K of 64");
        }
        const std::uint64_t pages = std::uint64_t{rows} * cols / 2048;
        if (info.type != gguf::Type::I8 || info.ne.size() != 2 || info.ne[0] != page_bytes || info.ne[1] != pages ||
            info.size != pages * page_bytes) {
            std::string ne;
            for (const auto d : info.ne) {
                ne += (ne.empty() ? "" : ", ") + std::to_string(d);
            }
            tensor_fail(
                "",
                "GGUF type " + std::string(gguf::type_name(info.type)) + " ne [" + ne + "] of " +
                    std::to_string(info.size) + " bytes, but " + key("tensor.shape") + " " + nk_text(rows, cols) +
                    " gives I8 ne [" + std::to_string(page_bytes) + ", " + std::to_string(pages) + "] of " +
                    std::to_string(pages * page_bytes) + " bytes");
        }
        if (const auto problem = loader::detail::source_file_problem(source_files[i], source_file_count, arch);
            !problem.empty()) {
            tensor_fail("tensor.source_file", problem);
        }
        tensors.push_back(CodedMatrix{
            .name = info.name,
            .n = rows,
            .k = cols,
            .pages = pages,
            .bytes = FileRange{0, info.offset, info.size},
            .source = std::move(sources[i]),
            .source_file = source_files[i],
            .checksum = Checksum{.lo = checksums[2 * i], .hi = checksums[2 * i + 1]},
        });
    }

    // 4. Names in order; one shape per (layer, matrix). layers and count equal the Device Pack's ints.
    const int layer_count = device_pack.layers(), expert_count = device_pack.experts();
    auto experts =
        State::assemble(path, tensors, layer_count, expert_count, [&](const CodedMatrix& t, const CodedMatrix& ref) {
            if (t.n != ref.n || t.k != ref.k) {
                fail(
                    key("tensor.shape") + ": tensor " + t.name + ": " + nk_text(t.n, t.k) + ", but " + ref.name +
                    " has " + nk_text(ref.n, ref.k) + " (one per layer and matrix)");
            }
        });

    return CodedPack(std::make_unique<State>(
        "CodedPack",
        "the Coded Pack",
        std::move(metadata),
        std::move(tensors),
        layer_count,
        expert_count,
        std::move(experts)));
}

const gguf::Reader& CodedPack::metadata() const { return state_->metadata; }
int CodedPack::layers() const { return state_->layers; }
int CodedPack::experts() const { return state_->count; }
std::span<const CodedMatrix> CodedPack::tensors() const { return state_->tensors; }
const CodedMatrix* CodedPack::find(std::string_view name) const { return state_->find(name); }
const CodedExpert& CodedPack::expert(int layer, int expert) const { return state_->expert(layer, expert); }
const io::DirectReader& CodedPack::reader(std::uint32_t file) const { return state_->reader(file); }

std::span<const std::byte> CodedPack::read(const FileRange& range, io::AlignedBuffer& buf) const {
    return state_->read(range, buf);
}

bool CodedPack::verify(const CodedMatrix& matrix) const { return state_->verify(matrix); }

bool CodedPack::verify(const CodedMatrix& matrix, std::span<const std::byte> bytes) const {
    return state_->verify(matrix, bytes);
}

}  // namespace ttiom
