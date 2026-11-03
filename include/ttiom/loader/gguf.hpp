// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "ttiom/loader/error.hpp"

namespace ttiom::gguf {

// The ggml tensor types the readers know, by their ggml ids.
enum class Type : std::uint32_t {  // NOLINT(performance-enum-size): u32 ids as stored in the file
    F32 = 0,
    F16 = 1,
    Q8_0 = 8,
    Q5_K = 13,
    Q6_K = 14,
    IQ2_XXS = 16,
    IQ2_XS = 17,
    IQ3_XXS = 18,
    IQ4_NL = 20,
    IQ2_S = 22,
    I8 = 24,
    I32 = 26,
    I64 = 27,
    BF16 = 30,
};

struct TypeTraits {
    std::uint32_t block_elems;
    std::uint32_t block_bytes;
};

// Throw std::invalid_argument for a value outside Type.
TypeTraits traits(Type type);
std::string_view type_name(Type type);  // ggml's spelling, e.g. "IQ2_XS"

struct TensorInfo {
    std::string name;
    Type type;
    std::vector<std::uint64_t> ne;  // as stored: GGUF order, ne0 first, 0-4 entries
    std::uint64_t offset;           // absolute: data_offset() + the stored offset
    std::uint64_t size;             // bytes, without padding
};

// GGUF value types, by their ids in the file.
enum class ValueType : std::uint32_t {  // NOLINT(performance-enum-size): u32 ids as stored in the file
    UINT8,
    INT8,
    UINT16,
    INT16,
    UINT32,
    INT32,
    FLOAT32,
    BOOL,
    STRING,
    ARRAY,
    UINT64,
    INT64,
    FLOAT64,
};

struct ValueInfo {
    ValueType type;  // the element type for arrays
    bool array;
    std::uint64_t count;  // 1 for scalars
};

// A GGUF file that breaks the format or its checks; what(): "<path>: <reason>".
class Error : public LoadError {
public:
    using LoadError::LoadError;
};

// A GGUF v3 file's header: its key-value pairs and tensor infos, never the
// payloads. Holds no file handle after construction; copyable; every const
// member may run concurrently.
class Reader {
public:
    explicit Reader(const std::filesystem::path& path);  // throws Error

    const std::filesystem::path& path() const { return path_; }
    std::uint64_t file_size() const { return file_size_; }
    std::uint32_t alignment() const { return alignment_; }      // general.alignment, else 32
    std::uint64_t data_offset() const { return data_offset_; }  // header end rounded up to alignment()

    std::span<const std::string> keys() const { return keys_; }  // file order
    bool has(std::string_view key) const;
    std::optional<ValueInfo> value_info(std::string_view key) const;  // nullopt if absent
    // T is one of uint8_t int8_t uint16_t int16_t uint32_t int32_t uint64_t
    // int64_t float double bool std::string, matching the stored type exactly.
    // A missing key, another type, get on an array or get_array on a scalar
    // throws Error naming the key and both types.
    template <class T>
    T get(std::string_view key) const;
    template <class T>
    std::vector<T> get_array(std::string_view key) const;

    std::span<const TensorInfo> tensors() const { return tensors_; }  // file order
    const TensorInfo* find(std::string_view name) const;              // null if absent

private:
    struct Value {
        ValueInfo info;
        std::vector<std::byte> raw;        // numbers and bools, little-endian as stored
        std::vector<std::string> strings;  // STRING values
    };
    struct Hash {
        using is_transparent = void;
        std::size_t operator()(std::string_view s) const { return std::hash<std::string_view>{}(s); }
    };
    using Index = std::unordered_map<std::string, std::size_t, Hash, std::equal_to<>>;

    const Value& value(std::string_view key, ValueType type, bool array) const;

    std::filesystem::path path_;
    std::uint64_t file_size_ = 0;
    std::uint32_t alignment_ = 32;
    std::uint64_t data_offset_ = 0;
    std::vector<std::string> keys_;
    std::vector<Value> values_;  // parallel to keys_
    Index key_index_;
    std::vector<TensorInfo> tensors_;
    Index tensor_index_;
};

}  // namespace ttiom::gguf
