// SPDX-License-Identifier: Apache-2.0

#include "loader/ttiom_gguf.hpp"

#include <array>
#include <cstddef>

#include "ttiom/loader/error.hpp"

namespace ttiom::loader::detail {

std::string_view value_type_name(gguf::ValueType type) {
    static constexpr std::array<std::string_view, 13> names{
        "UINT8",
        "INT8",
        "UINT16",
        "INT16",
        "UINT32",
        "INT32",
        "FLOAT32",
        "BOOL",
        "STRING",
        "ARRAY",
        "UINT64",
        "INT64",
        "FLOAT64"};
    const auto i = static_cast<std::size_t>(type);
    return i < names.size() ? names[i] : "an unknown type";
}

std::string describe(const std::optional<gguf::ValueInfo>& info) {
    if (!info) {
        return "no such key";
    }
    if (!info->array) {
        return "a " + std::string(value_type_name(info->type)) + " scalar";
    }
    return "ARRAY[" + std::string(value_type_name(info->type)) + "] of " + std::to_string(info->count);
}

std::string expert_name(int layer, int expert, int matrix) {
    return "layers." + std::to_string(layer) + ".ffn.experts." + std::to_string(expert) + "." + matrix_names[matrix] +
           ".weight";
}

void check_architecture(const gguf::Reader& metadata, std::string_view arch) {
    if (const auto a = metadata.get<std::string>("general.architecture"); a != arch) {
        throw LoadError(metadata.path(), "general.architecture: " + a + ", expected " + std::string(arch));
    }
}

void check_major(const gguf::Reader& metadata, std::string_view arch, std::uint32_t major) {
    const auto key = std::string(arch) + ".version_major";
    if (const auto found = metadata.get<std::uint32_t>(key); found != major) {
        throw LoadError(
            metadata.path(), key + ": " + std::to_string(found) + ", this reader knows " + std::to_string(major));
    }
}

void check_alignment_and_offset(const gguf::Reader& metadata, std::uint64_t d) {
    if (const auto alignment = metadata.get<std::uint32_t>("general.alignment"); alignment != 4096) {
        throw LoadError(metadata.path(), "general.alignment: " + std::to_string(alignment) + ", expected 4096");
    }
    if (metadata.data_offset() != d) {
        throw LoadError(
            metadata.path(),
            "data section at " + std::to_string(metadata.data_offset()) + ", expected " + std::to_string(d));
    }
}

void check_arrays(const gguf::Reader& metadata, std::string_view arch, std::span<const PerTensorArray> arrays) {
    const std::size_t n = metadata.tensors().size();
    for (const auto& [name, type, per_tensor] : arrays) {
        const auto k = std::string(arch) + "." + std::string(name);
        const auto info = metadata.value_info(k);
        if (!info || !info->array || info->type != type || info->count != per_tensor * n) {
            throw LoadError(
                metadata.path(),
                k + ": expected ARRAY[" + std::string(value_type_name(type)) + "] of " +
                    std::to_string(per_tensor * n) + " elements, found " + describe(info));
        }
    }
}

std::string source_file_problem(std::uint16_t index, std::size_t count, std::string_view arch) {
    if (index < count) {
        return {};
    }
    return std::to_string(index) + ", but " + std::string(arch) + ".source.files has " + std::to_string(count) +
           " entries";
}

}  // namespace ttiom::loader::detail
