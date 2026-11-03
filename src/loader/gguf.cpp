// SPDX-License-Identifier: Apache-2.0
//
// A port of llama.cpp's ggml/src/gguf.cpp at commit
// 8642541b255bfb5dc39cd351a178be09013a55d6, MIT, Copyright (c) 2023-2026 The
// ggml authors: the type sizes (L94) and gguf_reader with
// gguf_init_from_file_impl (L232-800). Changed: it throws gguf::Error instead
// of logging, reads the header through a pread window, checks every count and
// length against the bytes left before allocating, knows only the tensor types
// of gguf::Type, and keeps no payloads. See THIRD_PARTY_NOTICES.md.

#include "ttiom/loader/gguf.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cerrno>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_set>
#include <utility>

namespace ttiom::gguf {

namespace {

constexpr std::uint32_t version = 3;
constexpr std::uint32_t default_alignment = 32;
constexpr std::size_t max_name = 64;  // GGML_MAX_NAME, with the terminating zero
constexpr std::uint32_t max_dims = 4;
constexpr std::size_t window_size = 1 << 20;

std::string str(std::uint64_t n) { return std::to_string(n); }

// Bytes of one scalar of a value type; 0 for STRING and ARRAY (gguf.cpp L94).
std::size_t value_size(ValueType type) {
    switch (type) {
        case ValueType::UINT8:
        case ValueType::INT8:
        case ValueType::BOOL: return 1;
        case ValueType::UINT16:
        case ValueType::INT16: return 2;
        case ValueType::UINT32:
        case ValueType::INT32:
        case ValueType::FLOAT32: return 4;
        case ValueType::UINT64:
        case ValueType::INT64:
        case ValueType::FLOAT64: return 8;
        case ValueType::STRING:
        case ValueType::ARRAY: return 0;
    }
    return 0;
}

// Every Type, once: its traits and ggml's name (block sizes as gguf-py's GGML_QUANT_SIZES).
struct TypeRow {
    Type type;
    std::string_view name;
    TypeTraits traits;
};

constexpr std::array<TypeRow, 14> type_rows{{
    {Type::F32, "F32", {1, 4}},
    {Type::F16, "F16", {1, 2}},
    {Type::Q8_0, "Q8_0", {32, 34}},
    {Type::Q5_K, "Q5_K", {256, 176}},
    {Type::Q6_K, "Q6_K", {256, 210}},
    {Type::IQ2_XXS, "IQ2_XXS", {256, 66}},
    {Type::IQ2_XS, "IQ2_XS", {256, 74}},
    {Type::IQ3_XXS, "IQ3_XXS", {256, 98}},
    {Type::IQ4_NL, "IQ4_NL", {32, 18}},
    {Type::IQ2_S, "IQ2_S", {256, 82}},
    {Type::I8, "I8", {1, 1}},
    {Type::I32, "I32", {1, 4}},
    {Type::I64, "I64", {1, 8}},
    {Type::BF16, "BF16", {1, 2}},
}};

const TypeRow* find_type(std::uint32_t id) {
    const auto* it = std::ranges::find(type_rows, static_cast<Type>(id), &TypeRow::type);
    return it == type_rows.end() ? nullptr : it;
}

const TypeRow& type_row(Type type, const char* what) {
    const TypeRow* row = find_type(static_cast<std::uint32_t>(type));
    if (row == nullptr) {
        throw std::invalid_argument(
            std::string("gguf::") + what + ": unknown type " + str(static_cast<std::uint32_t>(type)));
    }
    return *row;
}

// A file's fd, closed when the reader is built.
struct Fd {
    int fd;
    explicit Fd(int fd) : fd(fd) {}
    Fd(const Fd&) = delete;
    Fd& operator=(const Fd&) = delete;
    ~Fd() {
        if (fd >= 0) {
            ::close(fd);
        }
    }
};

// Sequential reads of the header through a buffered window of pread, so that
// reading one element costs no syscall (gguf_reader).
class Cursor {
public:
    Cursor(const std::filesystem::path& path, int fd, std::uint64_t file_size) :
        path_(path), fd_(fd), file_size_(file_size), window_(std::min<std::uint64_t>(window_size, file_size)) {}

    std::uint64_t pos() const { return pos_; }
    std::uint64_t left() const { return file_size_ - pos_; }

    [[noreturn]] void fail(const std::string& reason) const { throw Error(path_, reason); }

    void read(void* dst, std::uint64_t n, const char* what) {
        if (n > left()) {
            fail(
                "end of file reading " + std::string(what) + " at offset " + str(pos_) + ": " + str(n) +
                " bytes needed, " + str(left()) + " left");
        }
        auto* out = static_cast<std::byte*>(dst);
        while (n > 0) {
            if (pos_ < window_start_ || pos_ >= window_start_ + window_len_) {
                fill();
            }
            const std::uint64_t at = pos_ - window_start_;
            const std::uint64_t k = std::min<std::uint64_t>(n, window_len_ - at);
            std::memcpy(out, window_.data() + at, k);
            out += k;
            pos_ += k;
            n -= k;
        }
    }

    template <class T>
    T get(const char* what) {
        T value;
        read(&value, sizeof value, what);
        return value;
    }

    // A GGUF string: u64 length, then the bytes. The length is checked against
    // the bytes left first, and the string grows only as its bytes are read.
    std::string string(const std::string& what) {
        const auto length = get<std::uint64_t>(what.c_str());
        if (length > left()) {
            fail(what + ": string length " + str(length) + " exceeds the " + str(left()) + " bytes left");
        }
        std::string s;
        append(s, length, what.c_str());
        return s;
    }

    // Appends n bytes to dst in window-sized steps (n checked by the caller).
    template <class Container>
    void append(Container& dst, std::uint64_t n, const char* what) {
        while (n > 0) {
            const std::uint64_t k = std::min<std::uint64_t>(n, window_size);
            const std::size_t old = dst.size();
            dst.resize(old + k);
            read(dst.data() + old, k, what);
            n -= k;
        }
    }

private:
    void fill() {
        const auto n = static_cast<std::size_t>(std::min<std::uint64_t>(window_.size(), left()));
        std::size_t done = 0;
        while (done < n) {
            const ssize_t got = ::pread(fd_, window_.data() + done, n - done, static_cast<off_t>(pos_ + done));
            if (got < 0) {
                if (errno == EINTR) {
                    continue;
                }
                fail("read at offset " + str(pos_ + done) + " failed: " + std::strerror(errno));
            }
            if (got == 0) {
                fail("unexpected end of file at offset " + str(pos_ + done));
            }
            done += static_cast<std::size_t>(got);
        }
        window_start_ = pos_;
        window_len_ = n;
    }

    const std::filesystem::path& path_;
    int fd_;
    std::uint64_t file_size_;
    std::uint64_t pos_ = 0;
    std::vector<std::byte> window_;
    std::uint64_t window_start_ = 0;
    std::uint64_t window_len_ = 0;
};

template <class T>
constexpr ValueType value_type_of() {
    if constexpr (std::is_same_v<T, std::uint8_t>) {
        return ValueType::UINT8;
    } else if constexpr (std::is_same_v<T, std::int8_t>) {
        return ValueType::INT8;
    } else if constexpr (std::is_same_v<T, std::uint16_t>) {
        return ValueType::UINT16;
    } else if constexpr (std::is_same_v<T, std::int16_t>) {
        return ValueType::INT16;
    } else if constexpr (std::is_same_v<T, std::uint32_t>) {
        return ValueType::UINT32;
    } else if constexpr (std::is_same_v<T, std::int32_t>) {
        return ValueType::INT32;
    } else if constexpr (std::is_same_v<T, std::uint64_t>) {
        return ValueType::UINT64;
    } else if constexpr (std::is_same_v<T, std::int64_t>) {
        return ValueType::INT64;
    } else if constexpr (std::is_same_v<T, float>) {
        return ValueType::FLOAT32;
    } else if constexpr (std::is_same_v<T, double>) {
        return ValueType::FLOAT64;
    } else if constexpr (std::is_same_v<T, bool>) {
        return ValueType::BOOL;
    } else {
        static_assert(std::is_same_v<T, std::string>, "not a GGUF value type");
        return ValueType::STRING;
    }
}

// "UINT32", as gguf-py's GGUFValueType
std::string_view value_type_name(ValueType type) {
    switch (type) {
        case ValueType::UINT8: return "UINT8";
        case ValueType::INT8: return "INT8";
        case ValueType::UINT16: return "UINT16";
        case ValueType::INT16: return "INT16";
        case ValueType::UINT32: return "UINT32";
        case ValueType::INT32: return "INT32";
        case ValueType::FLOAT32: return "FLOAT32";
        case ValueType::BOOL: return "BOOL";
        case ValueType::STRING: return "STRING";
        case ValueType::ARRAY: return "ARRAY";
        case ValueType::UINT64: return "UINT64";
        case ValueType::INT64: return "INT64";
        case ValueType::FLOAT64: return "FLOAT64";
    }
    return "?";
}

std::string describe(ValueType type, bool array) {
    return std::string(value_type_name(type)) + (array ? " array" : "");
}

}  // namespace

TypeTraits traits(Type type) { return type_row(type, "traits").traits; }

std::string_view type_name(Type type) { return type_row(type, "type_name").name; }

Reader::Reader(const std::filesystem::path& path) : path_(path) {
    const Fd fd(::open(path.c_str(), O_RDONLY | O_CLOEXEC));
    if (fd.fd < 0) {
        throw Error(path, std::string("cannot open: ") + std::strerror(errno));
    }
    struct stat st{};
    if (::fstat(fd.fd, &st) != 0) {
        throw Error(path, std::string("cannot stat: ") + std::strerror(errno));
    }
    if (!S_ISREG(st.st_mode)) {
        throw Error(path, "not a regular file");
    }
    file_size_ = static_cast<std::uint64_t>(st.st_size);
    Cursor in(path_, fd.fd, file_size_);

    char magic[4];
    in.read(magic, sizeof magic, "the magic");
    if (std::memcmp(magic, "GGUF", 4) != 0) {
        std::string shown;
        for (char c : magic) {
            shown += std::isprint(static_cast<unsigned char>(c)) ? c : '?';
        }
        in.fail("bad magic '" + shown + "', expected 'GGUF'");
    }
    const auto file_version = in.get<std::uint32_t>("the version");
    if (file_version != version) {
        in.fail("GGUF version " + str(file_version) + " is not supported, only version 3");
    }
    const auto n_tensors = in.get<std::uint64_t>("the tensor count");
    const auto n_kv = in.get<std::uint64_t>("the key-value count");
    // Every count is checked against the bytes left before anything is sized by
    // it: a key-value pair takes at least 14 bytes, a tensor info at least 24.
    if (n_kv > in.left() / 14) {
        in.fail("key-value count " + str(n_kv) + " exceeds what the " + str(in.left()) + " bytes left can hold");
    }
    if (n_tensors > in.left() / 24) {
        in.fail("tensor count " + str(n_tensors) + " exceeds what the " + str(in.left()) + " bytes left can hold");
    }

    for (std::uint64_t i = 0; i < n_kv; ++i) {
        std::string key = in.string("key " + str(i));
        if (key.empty()) {
            in.fail("key " + str(i) + " is empty");
        }
        if (key_index_.contains(key)) {
            in.fail("duplicate key '" + key + "'");
        }
        const std::string where = "key '" + key + "'";
        Value value{};
        auto type = in.get<std::uint32_t>("a value type");
        if (type == static_cast<std::uint32_t>(ValueType::ARRAY)) {
            value.info.array = true;
            type = in.get<std::uint32_t>("an array element type");
            if (type == static_cast<std::uint32_t>(ValueType::ARRAY)) {
                in.fail(where + ": arrays of arrays are not supported");
            }
            value.info.count = in.get<std::uint64_t>("an array count");
        } else {
            value.info.count = 1;
        }
        if (type > static_cast<std::uint32_t>(ValueType::FLOAT64)) {
            in.fail(where + ": invalid value type " + str(type));
        }
        value.info.type = static_cast<ValueType>(type);
        const std::uint64_t count = value.info.count;
        if (value.info.type == ValueType::STRING) {
            if (count > in.left() / sizeof(std::uint64_t)) {
                in.fail(where + ": array count " + str(count) + " exceeds the " + str(in.left()) + " bytes left");
            }
            for (std::uint64_t j = 0; j < count; ++j) {
                value.strings.push_back(in.string(where));
            }
        } else {
            const std::size_t size = value_size(value.info.type);
            if (count > in.left() / size) {
                in.fail(where + ": array count " + str(count) + " exceeds the " + str(in.left()) + " bytes left");
            }
            in.append(value.raw, count * size, where.c_str());
        }
        key_index_.emplace(key, keys_.size());
        keys_.push_back(std::move(key));
        values_.push_back(std::move(value));
    }

    if (const auto info = value_info("general.alignment")) {
        if (info->type != ValueType::UINT32 || info->array) {
            in.fail("general.alignment must be UINT32, is " + describe(info->type, info->array));
        }
        alignment_ = get<std::uint32_t>("general.alignment");
        if (alignment_ == 0 || (alignment_ & (alignment_ - 1)) != 0) {
            in.fail("alignment " + str(alignment_) + " is not a power of two");
        }
    } else {
        alignment_ = default_alignment;
    }

    for (std::uint64_t i = 0; i < n_tensors; ++i) {
        TensorInfo info{};
        info.name = in.string("tensor " + str(i) + " name");
        if (info.name.size() >= max_name) {
            in.fail("tensor " + str(i) + " name is " + str(info.name.size()) + " bytes, at most 63 allowed");
        }
        if (tensor_index_.contains(info.name)) {
            in.fail("duplicate tensor name '" + info.name + "'");
        }
        const std::string where = "tensor '" + info.name + "'";
        const auto n_dims = in.get<std::uint32_t>("a tensor's n_dims");
        if (n_dims > max_dims) {
            in.fail(where + ": n_dims " + str(n_dims) + " exceeds 4");
        }
        std::uint64_t elements = 1;
        for (std::uint32_t d = 0; d < n_dims; ++d) {
            const auto n = in.get<std::uint64_t>("a tensor's ne");
            info.ne.push_back(n);
            if (n > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) ||
                __builtin_mul_overflow(elements, n, &elements) ||
                elements > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
                in.fail(where + ": the element count overflows at ne" + str(d) + " = " + str(n));
            }
        }
        const auto type = in.get<std::uint32_t>("a tensor type");
        if (find_type(type) == nullptr) {
            in.fail(where + ": unsupported tensor type " + str(type));
        }
        info.type = static_cast<Type>(type);
        const TypeTraits t = traits(info.type);
        const std::uint64_t ne0 = info.ne.empty() ? 1 : info.ne[0];
        if (ne0 % t.block_elems != 0) {
            in.fail(
                where + ": ne0 " + str(ne0) + " is not a multiple of the " + std::string(type_name(info.type)) +
                " block size " + str(t.block_elems));
        }
        if (__builtin_mul_overflow(elements / t.block_elems, std::uint64_t{t.block_bytes}, &info.size)) {
            in.fail(where + ": the size in bytes overflows");
        }
        info.offset = in.get<std::uint64_t>("a tensor offset");  // relative until the data offset is known
        tensor_index_.emplace(info.name, tensors_.size());
        tensors_.push_back(std::move(info));
    }

    // The data section starts at the header end rounded up to the alignment;
    // each tensor's offset is the sum of the earlier padded sizes (gguf.cpp L781, L795-797).
    data_offset_ = (in.pos() + alignment_ - 1) / alignment_ * alignment_;
    if (!tensors_.empty() && data_offset_ > file_size_) {
        in.fail("the data section starts at " + str(data_offset_) + ", past the file end " + str(file_size_));
    }
    std::uint64_t expected = 0;
    for (TensorInfo& info : tensors_) {
        const std::string where = "tensor '" + info.name + "'";
        if (info.offset != expected) {
            in.fail(where + ": offset " + str(info.offset) + ", expected " + str(expected));
        }
        info.offset += data_offset_;
        if (info.size > file_size_ || info.offset > file_size_ - info.size) {
            in.fail(
                where + ": " + str(info.size) + " bytes at offset " + str(info.offset) + " end past the file end " +
                str(file_size_));
        }
        // Bounded by the file size, so no overflow.
        expected += (info.size + alignment_ - 1) / alignment_ * alignment_;
    }
}

bool Reader::has(std::string_view key) const { return key_index_.find(key) != key_index_.end(); }

std::optional<ValueInfo> Reader::value_info(std::string_view key) const {
    const auto it = key_index_.find(key);
    if (it == key_index_.end()) {
        return std::nullopt;
    }
    return values_[it->second].info;
}

const TensorInfo* Reader::find(std::string_view name) const {
    const auto it = tensor_index_.find(name);
    return it == tensor_index_.end() ? nullptr : &tensors_[it->second];
}

const Reader::Value& Reader::value(std::string_view key, ValueType type, bool array) const {
    const std::string requested = "requested " + describe(type, array);
    const auto it = key_index_.find(key);
    if (it == key_index_.end()) {
        throw Error(path_, "key '" + std::string(key) + "': missing, " + requested);
    }
    const Value& v = values_[it->second];
    if (v.info.type != type || v.info.array != array) {
        std::string reason =
            "key '" + std::string(key) + "': stored " + describe(v.info.type, v.info.array) + ", " + requested;
        if (v.info.array != array) {
            reason += array ? ": not an array" : ": an array";
        }
        throw Error(path_, reason);
    }
    return v;
}

template <class T>
T Reader::get(std::string_view key) const {
    const Value& v = value(key, value_type_of<T>(), false);
    if constexpr (std::is_same_v<T, std::string>) {
        return v.strings[0];
    } else if constexpr (std::is_same_v<T, bool>) {
        return v.raw[0] != std::byte{0};
    } else {
        std::array<std::byte, sizeof(T)> bytes{};
        std::copy_n(v.raw.begin(), sizeof(T), bytes.begin());
        return std::bit_cast<T>(bytes);
    }
}

template <class T>
std::vector<T> Reader::get_array(std::string_view key) const {
    const Value& v = value(key, value_type_of<T>(), true);
    if constexpr (std::is_same_v<T, std::string>) {
        return v.strings;
    } else if constexpr (std::is_same_v<T, bool>) {
        std::vector<bool> out;
        out.reserve(v.raw.size());
        for (std::byte b : v.raw) {
            out.push_back(b != std::byte{0});
        }
        return out;
    } else {
        std::vector<T> out(v.info.count);
        if (!v.raw.empty()) {  // an empty array has no storage: memcpy from null is undefined
            std::memcpy(out.data(), v.raw.data(), v.raw.size());
        }
        return out;
    }
}

#define TTIOM_GGUF_INSTANTIATE(T)                          \
    template T Reader::get<T>(std::string_view key) const; \
    template std::vector<T> Reader::get_array<T>(std::string_view key) const;

TTIOM_GGUF_INSTANTIATE(std::uint8_t)
TTIOM_GGUF_INSTANTIATE(std::int8_t)
TTIOM_GGUF_INSTANTIATE(std::uint16_t)
TTIOM_GGUF_INSTANTIATE(std::int16_t)
TTIOM_GGUF_INSTANTIATE(std::uint32_t)
TTIOM_GGUF_INSTANTIATE(std::int32_t)
TTIOM_GGUF_INSTANTIATE(std::uint64_t)
TTIOM_GGUF_INSTANTIATE(std::int64_t)
TTIOM_GGUF_INSTANTIATE(float)
TTIOM_GGUF_INSTANTIATE(double)
TTIOM_GGUF_INSTANTIATE(bool)
TTIOM_GGUF_INSTANTIATE(std::string)

#undef TTIOM_GGUF_INSTANTIATE

}  // namespace ttiom::gguf
