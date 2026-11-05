// SPDX-License-Identifier: Apache-2.0
//
// The header parse and range checks are adapted from tt-metal's
// tt-train/sources/ttml/serialization/safetensors.cpp (visit_safetensors_file,
// le64, and the BF16 branch of bytes_to_float_vec), Apache-2.0, commit
// 962a1f71e69d4c9a67947f5932b4158a9bc6c134. See THIRD_PARTY_NOTICES.md.

#pragma once

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <limits>
#include <map>
#include <nlohmann/json.hpp>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace ttiom::test {

inline float bf16_to_float(std::uint16_t bits) { return std::bit_cast<float>(std::uint32_t{bits} << 16); }

// One safetensors file of REF's dumps (python/src/ttiom/ref/dump.py), mapped
// read-only for the object's lifetime. Spans from data<T>() point into the
// mapping. Every error names the file.
class RefDump {
public:
    static RefDump open(const std::filesystem::path& path) {
        RefDump dump;
        dump.path_ = path;
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            dump.fail(std::string("cannot open: ") + std::strerror(errno));
        }
        struct stat st{};
        if (::fstat(fd, &st) != 0) {
            const int err = errno;
            ::close(fd);
            dump.fail(std::string("fstat failed: ") + std::strerror(err));
        }
        const auto size = static_cast<std::size_t>(st.st_size);
        if (size < 8) {
            ::close(fd);
            dump.fail("too small for a safetensors header");
        }
        void* map = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        const int err = errno;
        ::close(fd);  // the mapping stays valid
        if (map == MAP_FAILED) {
            dump.fail(std::string("mmap failed: ") + std::strerror(err));
        }
        dump.map_ = static_cast<const std::byte*>(map);
        dump.map_size_ = size;
        // No readahead for the header's page faults: a cold open would otherwise read ~128 KiB of tensor data
        // around them, which a caller after metadata alone (s2's walk over ~3150 call records) never uses.
        // The tensor reads that follow get it back.
        ::madvise(map, size, MADV_RANDOM);
        dump.parse();
        ::madvise(map, size, MADV_NORMAL);
        return dump;
    }

    // open() of each path on `threads` threads, in path order; throws the first failure in that order. For walks
    // over many small dumps on a busy disk, where each cold open waits behind other jobs' reads and the waits
    // can overlap.
    static std::vector<RefDump> open_all(const std::vector<std::filesystem::path>& paths, unsigned threads) {
        std::vector<std::optional<RefDump>> opened(paths.size());
        std::vector<std::exception_ptr> errors(paths.size());
        std::atomic<std::size_t> next{0};
        {
            std::vector<std::jthread> pool;
            const auto n = std::min<std::size_t>(std::max(threads, 1u), paths.size());
            pool.reserve(n);
            for (std::size_t t = 0; t < n; ++t) {
                pool.emplace_back([&] {
                    for (std::size_t i; (i = next.fetch_add(1)) < paths.size();) {
                        try {
                            opened[i].emplace(open(paths[i]));
                        } catch (...) {
                            errors[i] = std::current_exception();
                        }
                    }
                });
            }
        }
        std::vector<RefDump> out;
        out.reserve(paths.size());
        for (std::size_t i = 0; i < paths.size(); ++i) {
            if (errors[i]) {
                std::rethrow_exception(errors[i]);
            }
            // Each index was taken by one thread, which opened it or set its error.
            std::optional<RefDump>& dump = opened[i];
            if (!dump) {
                throw std::logic_error("RefDump::open_all: " + paths[i].string() + " was neither opened nor failed");
            }
            out.push_back(std::move(*dump));
        }
        return out;
    }

    RefDump(const RefDump&) = delete;
    RefDump& operator=(const RefDump&) = delete;
    RefDump(RefDump&& other) noexcept { swap(other); }
    RefDump& operator=(RefDump&& other) noexcept {
        if (this != &other) {
            RefDump gone(std::move(other));
            swap(gone);
        }
        return *this;
    }
    ~RefDump() {
        if (map_ != nullptr) {
            ::munmap(const_cast<std::byte*>(map_), map_size_);
        }
    }

    const std::filesystem::path& path() const { return path_; }

    std::vector<std::string> names() const {
        std::vector<std::string> out;
        out.reserve(tensors_.size());
        for (const auto& [name, t] : tensors_) {
            out.push_back(name);
        }
        return out;
    }

    // BF16, F32, I64, I32, U8, BOOL, F8_E4M3 or F8_E8M0.
    const std::string& dtype(const std::string& name) const { return tensor(name).dtype; }
    const std::vector<std::int64_t>& shape(const std::string& name) const { return tensor(name).shape; }

    const std::string& metadata(const std::string& key) const {
        const auto it = metadata_.find(key);
        if (it == metadata_.end()) {
            throw std::out_of_range(path_.string() + ": no metadata key " + key);
        }
        return it->second;
    }

    // T: std::uint16_t for BF16 (raw bits), float for F32, std::int64_t for I64,
    // std::int32_t for I32, std::uint8_t for U8, BOOL, F8_E4M3 and F8_E8M0 (raw bits).
    template <class T>
    std::span<const T> data(const std::string& name) const {
        const Tensor& t = tensor(name);
        if (!type_matches<T>(t.dtype)) {
            fail("tensor " + name + " has dtype " + t.dtype + ", not " + type_name<T>());
        }
        if (t.size == 0) {
            return {};
        }
        const std::byte* p = map_ + data_offset_ + t.begin;
        if (reinterpret_cast<std::uintptr_t>(p) % alignof(T) != 0) {
            fail("tensor " + name + " is not aligned for " + type_name<T>());
        }
        return {reinterpret_cast<const T*>(p), t.size / sizeof(T)};
    }

private:
    struct Tensor {
        std::string dtype;
        std::vector<std::int64_t> shape;
        std::size_t begin = 0;  // in the data section
        std::size_t size = 0;   // bytes
    };

    RefDump() = default;

    void swap(RefDump& other) noexcept {
        std::swap(path_, other.path_);
        std::swap(map_, other.map_);
        std::swap(map_size_, other.map_size_);
        std::swap(data_offset_, other.data_offset_);
        std::swap(tensors_, other.tensors_);
        std::swap(metadata_, other.metadata_);
    }

    [[noreturn]] void fail(const std::string& what) const { throw std::runtime_error(path_.string() + ": " + what); }

    const Tensor& tensor(const std::string& name) const {
        const auto it = tensors_.find(name);
        if (it == tensors_.end()) {
            throw std::out_of_range(path_.string() + ": no tensor " + name);
        }
        return it->second;
    }

    static std::size_t element_size(const std::string& dtype) {
        if (dtype == "F32" || dtype == "I32") {
            return 4;
        }
        if (dtype == "I64") {
            return 8;
        }
        if (dtype == "BF16") {
            return 2;
        }
        if (dtype == "U8" || dtype == "BOOL" || dtype == "F8_E4M3" || dtype == "F8_E8M0") {
            return 1;
        }
        return 0;
    }

    template <class T>
    static bool type_matches(const std::string& dtype) {
        if constexpr (std::is_same_v<T, std::uint16_t>) {
            return dtype == "BF16";
        } else if constexpr (std::is_same_v<T, float>) {
            return dtype == "F32";
        } else if constexpr (std::is_same_v<T, std::int64_t>) {
            return dtype == "I64";
        } else if constexpr (std::is_same_v<T, std::int32_t>) {
            return dtype == "I32";
        } else if constexpr (std::is_same_v<T, std::uint8_t>) {
            return dtype == "U8" || dtype == "BOOL" || dtype == "F8_E4M3" || dtype == "F8_E8M0";
        } else {
            static_assert(!sizeof(T), "RefDump::data<T>: T is not a dump element type");
        }
    }

    template <class T>
    static const char* type_name() {
        if constexpr (std::is_same_v<T, std::uint16_t>) {
            return "std::uint16_t";
        } else if constexpr (std::is_same_v<T, float>) {
            return "float";
        } else if constexpr (std::is_same_v<T, std::int64_t>) {
            return "std::int64_t";
        } else if constexpr (std::is_same_v<T, std::int32_t>) {
            return "std::int32_t";
        } else {
            return "std::uint8_t";
        }
    }

    static std::uint64_t le64(const std::byte* p) {
        std::uint64_t v = 0;
        for (int i = 7; i >= 0; --i) {
            v = (v << 8) | std::to_integer<std::uint64_t>(p[i]);
        }
        return v;
    }

    void parse() {
        const std::uint64_t header_len = le64(map_);
        if (header_len > map_size_ - 8) {
            fail("header length " + std::to_string(header_len) + " is past the end of the file");
        }
        data_offset_ = 8 + static_cast<std::size_t>(header_len);
        const std::size_t data_size = map_size_ - data_offset_;
        const auto* header = reinterpret_cast<const char*>(map_ + 8);
        try {
            const auto json = nlohmann::json::parse(header, header + header_len);
            for (const auto& [name, obj] : json.items()) {
                if (name == "__metadata__") {
                    for (const auto& [key, value] : obj.items()) {
                        metadata_[key] = value.get<std::string>();
                    }
                    continue;
                }
                add_tensor(name, obj, data_size);
            }
        } catch (const nlohmann::json::exception& e) {
            fail(std::string("bad safetensors header: ") + e.what());
        }
    }

    void add_tensor(const std::string& name, const nlohmann::json& obj, std::size_t data_size) {
        Tensor t;
        t.dtype = obj.at("dtype").get<std::string>();
        const std::size_t element = element_size(t.dtype);
        if (element == 0) {
            fail("tensor " + name + " has an unsupported dtype " + t.dtype);
        }
        std::uint64_t count = 1;
        for (const auto& d : obj.at("shape")) {
            if (!d.is_number_integer() || d.get<std::int64_t>() < 0) {
                fail("tensor " + name + " has a bad dimension " + d.dump());
            }
            const auto dim = d.get<std::uint64_t>();
            if (dim != 0 && count > std::numeric_limits<std::uint64_t>::max() / element / dim) {
                fail("tensor " + name + " is too large");
            }
            count *= dim;
            t.shape.push_back(static_cast<std::int64_t>(dim));
        }
        const auto& offsets = obj.at("data_offsets");
        const auto begin = offsets.at(0).get<std::uint64_t>();
        const auto end = offsets.at(1).get<std::uint64_t>();
        if (begin > end || end > data_size) {
            fail(
                "tensor " + name + " has data_offsets [" + std::to_string(begin) + ", " + std::to_string(end) +
                "] outside the " + std::to_string(data_size) + " data bytes");
        }
        if (end - begin != count * element) {
            fail(
                "tensor " + name + " has " + std::to_string(end - begin) + " bytes, not the " +
                std::to_string(count * element) + " of its dtype and shape");
        }
        t.begin = static_cast<std::size_t>(begin);
        t.size = static_cast<std::size_t>(end - begin);
        tensors_.emplace(name, std::move(t));
    }

    std::filesystem::path path_;
    const std::byte* map_ = nullptr;
    std::size_t map_size_ = 0;
    std::size_t data_offset_ = 0;
    std::map<std::string, Tensor> tensors_;
    std::map<std::string, std::string> metadata_;
};

}  // namespace ttiom::test
