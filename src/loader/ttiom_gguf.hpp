// SPDX-License-Identifier: Apache-2.0

// What the Device Pack and the Coded Pack readers share: the header checks (docs/formats.md
// § Common rules, § Quick check step 3), each throwing LoadError naming the file and the failing
// key, and the per-tensor index with its accessors.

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

constexpr std::uint64_t pack_data_offset = 16777216;  // D of both packs, § Byte order and GGUF rules

struct PerTensorArray {
    std::string_view name;  // after "<arch>."
    gguf::ValueType type;
    std::uint64_t per_tensor;
};

std::string_view value_type_name(gguf::ValueType type);
std::string describe(const std::optional<gguf::ValueInfo>& info);

void check_architecture(const gguf::Reader& metadata, std::string_view arch);
void check_major(const gguf::Reader& metadata, std::string_view arch, std::uint32_t major);
// general.alignment 4096 and the data section at d.
void check_alignment_and_offset(const gguf::Reader& metadata, std::uint64_t d);
// Each <arch>.<name> is an ARRAY of per_tensor elements for each tensor info.
void check_arrays(const gguf::Reader& metadata, std::string_view arch, std::span<const PerTensorArray> arrays);

// A tensor.source_file bound: empty, or why index is not one of the count <arch>.source.files.
std::string source_file_problem(std::uint16_t index, std::size_t count, std::string_view arch);

// A Coded Pack matrix's tensor.shape as text: "[N, K]".
std::string nk_text(std::uint64_t n, std::uint64_t k);

// The part of both packs' readers the formats share: the header, the file, the per-tensor
// records and their accessors. Record has name, bytes and checksum.
template <class Record>
struct PackIndex {
    PackIndex(const char* reader_name, const char* file_name, gguf::Reader header, std::vector<Record> records) :
        who(reader_name),
        pack(file_name),
        metadata(std::move(header)),
        file(metadata.path()),
        tensors(std::move(records)) {}

    const Record* find(std::string_view name) const {
        const auto* info = metadata.find(name);
        return info ? &tensors[static_cast<std::size_t>(info - metadata.tensors().data())] : nullptr;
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

    bool verify(const Record& record) const {
        io::AlignedBuffer buf;
        return checksum(reader(record.bytes.file), record.bytes.offset, record.bytes.size, buf) == record.checksum;
    }

    bool verify(const Record& record, std::span<const std::byte> bytes) const {
        return bytes.size() == record.bytes.size && checksum(bytes) == record.checksum;
    }

    const char* who;   // DevicePack, CodedPack
    const char* pack;  // the Pack, the Coded Pack
    gguf::Reader metadata;
    io::DirectReader file;
    std::vector<Record> tensors;  // element i describes tensor info i
};

}  // namespace ttiom::loader::detail
