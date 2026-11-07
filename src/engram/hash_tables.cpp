// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "ttiom/engram/lookup.hpp"
#include "ttiom/loader/io.hpp"

namespace ttiom::engram {

namespace {

[[noreturn]] void fail(const std::filesystem::path& path, const std::string& reason) {
    throw std::runtime_error(path.string() + ": " + reason);
}

// Every row id hash % prime + offset of every column lies in [0, rows), and fits uint32_t.
void check(const HashTables& h, const std::filesystem::path& path) {
    for (const auto& t : h.tables) {
        const std::string table = "the hash table of layer " + std::to_string(t.layer);
        if (t.rows > (std::uint64_t{1} << 32)) {
            fail(path, table + " has " + std::to_string(t.rows) + " rows, over 2^32");
        }
        for (int c = 0; c < kColumns; ++c) {
            const std::int64_t prime = t.primes[c], offset = t.offsets[c];
            if (prime < 2 || offset < 0 || static_cast<std::uint64_t>(prime) > t.rows ||
                static_cast<std::uint64_t>(offset) > t.rows - static_cast<std::uint64_t>(prime)) {
                fail(
                    path,
                    table + ": column " + std::to_string(c) + " (prime " + std::to_string(prime) + ", offset " +
                        std::to_string(offset) + ") does not fit its " + std::to_string(t.rows) + " rows");
            }
        }
    }
    const auto negative = std::find_if(h.token_map.begin(), h.token_map.end(), [](std::int32_t id) { return id < 0; });
    if (negative != h.token_map.end()) {
        fail(path, "engram_token_map[" + std::to_string(negative - h.token_map.begin()) + "] is negative");
    }
    if (h.pad_id < 0) {
        fail(path, "the pad id is negative");
    }
}

}  // namespace

HashTables HashTables::from(const EngramFile& file) {
    HashTables h;
    for (int t = 0; t < kTables; ++t) {
        auto& table = h.tables[t];
        table.layer = file.layers()[t];
        table.rows = file.rows(table.layer);
        std::ranges::copy(file.primes(table.layer), table.primes.begin());
        std::ranges::copy(file.offsets(table.layer), table.offsets.begin());
        std::ranges::copy(file.multipliers(table.layer), table.multipliers.begin());
    }
    h.token_map.assign(file.token_map().begin(), file.token_map().end());
    h.pad_id = file.pad_id();
    check(h, file.path());
    return h;
}

HashTables HashTables::from(const gguf::Reader& reader) {
    const auto& path = reader.path();
    const auto layer_ids = reader.get_array<std::int32_t>("deepseek41.engram.layer_ids");
    const auto num_embeddings = reader.get_array<std::int32_t>("deepseek41.engram.num_embeddings");
    if (layer_ids.size() != kTables || num_embeddings.size() != kTables) {
        fail(path, "deepseek41.engram.layer_ids and num_embeddings must hold " + std::to_string(kTables) + " values");
    }
    const io::DirectReader io(path, false);
    // The tensor `name` of `type` and ne, read whole.
    const auto tensor = [&]<class T>(const std::string& name, gguf::Type type, const std::vector<std::uint64_t>& ne) {
        const gguf::TensorInfo* t = reader.find(name);
        if (t == nullptr) {
            fail(path, "no tensor " + name);
        }
        if (t->type != type || t->ne != ne) {
            fail(path, "tensor " + name + " is not " + std::string(gguf::type_name(type)) + " of the expected shape");
        }
        std::vector<T> values(t->size / sizeof(T));
        io.read(t->offset, std::as_writable_bytes(std::span(values)));
        return values;
    };
    const gguf::TensorInfo* map_info = reader.find("engram_token_map.weight");
    const std::uint64_t vocab = map_info != nullptr && map_info->ne.size() == 1 ? map_info->ne[0] : 0;
    const auto token_map = tensor.operator()<std::int32_t>("engram_token_map.weight", gguf::Type::I32, {vocab});
    // (2, N) in numpy order: layer index major.
    const auto primes = tensor.operator()<std::int64_t>("engram_primes.weight", gguf::Type::I64, {kColumns, kTables});
    const auto offsets = tensor.operator()<std::int64_t>("engram_offsets.weight", gguf::Type::I64, {kColumns, kTables});
    const auto multipliers =
        tensor.operator()<std::int64_t>("engram_multipliers.weight", gguf::Type::I64, {4, kTables});

    HashTables h;
    for (int t = 0; t < kTables; ++t) {
        auto& table = h.tables[t];
        table.layer = layer_ids[t];
        if (num_embeddings[t] < 1) {
            fail(path, "deepseek41.engram.num_embeddings[" + std::to_string(t) + "] is not positive");
        }
        table.rows = static_cast<std::uint64_t>(num_embeddings[t]);
        const auto at = std::ptrdiff_t{t} * kColumns;
        std::copy_n(primes.begin() + at, kColumns, table.primes.begin());
        std::copy_n(offsets.begin() + at, kColumns, table.offsets.begin());
        std::copy_n(multipliers.begin() + (std::ptrdiff_t{t} * 4), 4, table.multipliers.begin());
    }
    h.token_map = token_map;
    const auto pad_token = reader.get<std::uint32_t>("deepseek41.engram_pad_token_id");
    if (pad_token >= h.token_map.size()) {
        fail(path, "deepseek41.engram_pad_token_id is outside engram_token_map.weight");
    }
    h.pad_id = h.token_map[pad_token];
    check(h, path);
    return h;
}

}  // namespace ttiom::engram
