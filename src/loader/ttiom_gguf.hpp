// SPDX-License-Identifier: Apache-2.0

// What the Device Pack and the Coded Pack readers share: the header checks (docs/formats.md
// § Common rules, § Quick check step 3), each throwing LoadError naming the file and the failing
// key, and the expert index with its accessors.

#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "ttiom/loader/checksum.hpp"
#include "ttiom/loader/error.hpp"
#include "ttiom/loader/gguf.hpp"
#include "ttiom/loader/io.hpp"

namespace ttiom::loader::detail {

constexpr std::uint64_t pack_data_offset = 16777216;         // D of both packs, § Byte order and GGUF rules
constexpr const char* matrix_names[3] = {"w1", "w3", "w2"};  // gate, up, down: § Tensor order and names

struct PerTensorArray {
    std::string_view name;  // after "<arch>."
    gguf::ValueType type;
    std::uint64_t per_tensor;
};

std::string_view value_type_name(gguf::ValueType type);
std::string describe(const std::optional<gguf::ValueInfo>& info);
// layers.L.ffn.experts.E.{w1,w3,w2}.weight
std::string expert_name(int layer, int expert, int matrix);

void check_architecture(const gguf::Reader& metadata, std::string_view arch);
void check_major(const gguf::Reader& metadata, std::string_view arch, std::uint32_t major);
// general.alignment 4096 and the data section at d.
void check_alignment_and_offset(const gguf::Reader& metadata, std::uint64_t d);
// Each <arch>.<name> is an ARRAY of per_tensor elements for each tensor info.
void check_arrays(const gguf::Reader& metadata, std::string_view arch, std::span<const PerTensorArray> arrays);

// A tensor.source_file bound: empty, or why index is not one of the count <arch>.source.files.
std::string source_file_problem(std::uint16_t index, std::size_t count, std::string_view arch);

// The part of both packs' readers the formats share: the header, the file, the per-tensor
// records, the experts by (layer, expert) and their accessors. Expert is {FileRange bytes;
// std::array<Matrix, 3> matrices}; Matrix has name, bytes and checksum.
template <class Matrix, class Expert>
struct ExpertIndex {
    ExpertIndex(
        const char* reader_name,
        const char* file_name,
        gguf::Reader header,
        std::vector<Matrix> records,
        int layer_count,
        int expert_count,
        std::vector<Expert> expert_records) :
        who(reader_name),
        pack(file_name),
        metadata(std::move(header)),
        file(metadata.path()),
        tensors(std::move(records)),
        experts(std::move(expert_records)),
        layers(layer_count),
        count(expert_count) {}

    // The experts in order from tensors 0 to 3 · layers · count: each name as § Tensor order and
    // names gives it, compare(t, ref) against expert 0's matrix of the (layer, matrix) (it throws for
    // a difference), and its region from gate's start to down's payload end. Throws LoadError(path).
    template <class Compare>
    static std::vector<Expert> assemble(
        const std::filesystem::path& path,
        const std::vector<Matrix>& tensors,
        int layers,
        int count,
        Compare&& compare) {
        std::vector<Expert> experts;
        experts.reserve(static_cast<std::size_t>(layers) * count);
        for (int l = 0; l < layers; ++l) {
            for (int e = 0; e < count; ++e) {
                const std::size_t first = 3 * (static_cast<std::size_t>(l) * count + e);
                for (int m = 0; m < 3; ++m) {
                    const Matrix& t = tensors[first + m];
                    if (const auto expected = expert_name(l, e, m); t.name != expected) {
                        throw LoadError(
                            path, "tensor " + std::to_string(first + m) + " is " + t.name + ", expected " + expected);
                    }
                    compare(t, tensors[3 * static_cast<std::size_t>(l) * count + m]);
                }
                const Matrix& gate = tensors[first];
                const Matrix& down = tensors[first + 2];
                experts.push_back(Expert{
                    .bytes = FileRange{0, gate.bytes.offset, down.bytes.offset + down.bytes.size - gate.bytes.offset},
                    .matrices = {gate, tensors[first + 1], down},
                });
            }
        }
        return experts;
    }

    const Matrix* find(std::string_view name) const {
        const auto* info = metadata.find(name);
        return info ? &tensors[static_cast<std::size_t>(info - metadata.tensors().data())] : nullptr;
    }

    const Expert& expert(int layer, int expert) const {
        if (layer < 0 || layer >= layers || expert < 0 || expert >= count) {
            throw std::out_of_range(
                std::string(who) + "::expert: (" + std::to_string(layer) + ", " + std::to_string(expert) +
                ") outside " + std::to_string(layers) + " layers of " + std::to_string(count) + " experts");
        }
        return experts[static_cast<std::size_t>(layer) * count + expert];
    }

    const io::DirectReader& reader(std::uint32_t index) const {
        if (index != 0) {
            throw std::out_of_range(
                std::string(who) + "::reader: file " + std::to_string(index) + ", " + pack + " has file 0 only");
        }
        return file;
    }

    std::span<const std::byte> read(const FileRange& range, io::AlignedBuffer& buf) const {
        return reader(range.file).read_into(range.offset, range.size, buf);
    }

    bool verify(const Matrix& matrix) const {
        io::AlignedBuffer buf;
        return checksum(reader(matrix.bytes.file), matrix.bytes.offset, matrix.bytes.size, buf) == matrix.checksum;
    }

    bool verify(const Matrix& matrix, std::span<const std::byte> bytes) const {
        return bytes.size() == matrix.bytes.size && checksum(bytes) == matrix.checksum;
    }

    const char* who;   // DevicePack, CodedPack
    const char* pack;  // the Pack, the Coded Pack
    gguf::Reader metadata;
    io::DirectReader file;
    std::vector<Matrix> tensors;  // element i describes tensor info i
    std::vector<Expert> experts;  // layer * count + expert
    int layers = 0;
    int count = 0;
};

}  // namespace ttiom::loader::detail
