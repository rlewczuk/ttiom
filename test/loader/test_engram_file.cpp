// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "loader_test.hpp"
#include "ttiom/loader/engram_file.hpp"
#include "ttiom/loader/error.hpp"

using ttiom::EngramFile;
using ttiom::test::loader::fixture;
using ttiom::test::loader::record;
using ttiom::test::loader::shm_copy;
using json = nlohmann::json;

namespace {

const json& engram() { return record()["engram"]; }

EngramFile open_synthetic() { return EngramFile::open(fixture(engram()["file"].get<std::string>())); }

// The same file from a tmpfs copy, for the cases of thousands of row reads: their O_DIRECT reads do not wait on the
// fixtures' disk (29.6 s and 15.9 s with /v/data2 saturated, 0.1 s quiet; 002-ENGINE/TESTS-SLOW-UNDER-DATA2-IO).
EngramFile open_synthetic_shm() { return EngramFile::open(shm_copy(engram()["file"].get<std::string>())); }

using Row = std::array<std::byte, ttiom::engram_row_bytes>;

std::vector<char> read_file(const std::filesystem::path& path) {
    std::ifstream f(path, std::ios::binary);
    REQUIRE(f);
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

// Each layer's rows from the oracle file engram.py wrote, independent of the Engram File.
const std::map<int, std::vector<Row>>& oracle() {
    static const std::map<int, std::vector<Row>> rows = [] {
        std::map<int, std::vector<Row>> result;
        for (const auto& [layer, file] : engram()["rows"].items()) {
            const auto bytes = read_file(fixture(file.get<std::string>()));
            auto& table = result[std::stoi(layer)];
            table.resize(bytes.size() / sizeof(Row));
            std::memcpy(table.data(), bytes.data(), table.size() * sizeof(Row));
        }
        return result;
    }();
    return rows;
}

// The record's absolute offset of the tensor of name.
std::uint64_t tensor_offset(const std::string& name) {
    for (const auto& t : engram()["tensors"]) {
        if (t["name"].get<std::string>() == name) {
            return t["offset"].get<std::uint64_t>();
        }
    }
    FAIL("no tensor " << name << " in the record");
    return 0;
}

std::uint64_t table_offset(int layer) { return tensor_offset("layers." + std::to_string(layer) + ".engram.rows"); }

Row read_row(const EngramFile& file, int layer, std::uint64_t row) {
    Row got{};
    file.read_row(layer, row, got);
    return got;
}

// The record's value of a key, read back with the getter of its recorded type.
void check_value(const ttiom::gguf::Reader& reader, const json& kv) {
    const auto key = kv["key"].get<std::string>();
    const auto type = kv["type"].get<std::string>();
    const json& value = kv["value"];
    CAPTURE(key);
    if (!kv["array"].get<bool>()) {
        if (type == "STRING") {
            CHECK(reader.get<std::string>(key) == value.get<std::string>());
        } else {
            REQUIRE(type == "UINT32");
            CHECK(reader.get<std::uint32_t>(key) == value.get<std::uint32_t>());
        }
    } else if (type == "STRING") {
        CHECK(reader.get_array<std::string>(key) == value.get<std::vector<std::string>>());
    } else if (type == "INT32") {
        CHECK(reader.get_array<std::int32_t>(key) == value.get<std::vector<std::int32_t>>());
    } else if (type == "UINT16") {
        CHECK(reader.get_array<std::uint16_t>(key) == value.get<std::vector<std::uint16_t>>());
    } else {
        REQUIRE(type == "UINT64");
        CHECK(reader.get_array<std::uint64_t>(key) == value.get<std::vector<std::uint64_t>>());
    }
}

// EngramFile::open(path) throws LoadError whose message contains the path and word.
void check_open_fails(const std::filesystem::path& path, const std::string& word) {
    CAPTURE(path);
    try {
        EngramFile::open(path);
        FAIL("no LoadError");
    } catch (const ttiom::LoadError& e) {
        const std::string what = e.what();
        CHECK_MESSAGE(what.find(path.string()) != std::string::npos, "path not in: " << what);
        CHECK_MESSAGE(what.find(word) != std::string::npos, "'" << word << "' not in: " << what);
    }
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("engram: open gives the synthetic file's layers, rows, path and keys") {
        const EngramFile file = open_synthetic();
        CHECK(file.path() == fixture(engram()["file"].get<std::string>()));
        CHECK(std::vector<int>(file.layers().begin(), file.layers().end()) == std::vector<int>{1, 14});

        std::vector<std::int32_t> num_embeddings;
        std::vector<std::string> keys;
        for (const auto& kv : engram()["kv"]) {
            keys.push_back(kv["key"].get<std::string>());
            if (keys.back() == "ttiom-engram.num_embeddings") {
                num_embeddings = kv["value"].get<std::vector<std::int32_t>>();
            }
        }
        REQUIRE(num_embeddings.size() == 2);
        CHECK(file.rows(1) == static_cast<std::uint64_t>(num_embeddings[0]));
        CHECK(file.rows(14) == static_cast<std::uint64_t>(num_embeddings[1]));

        const auto& metadata = file.metadata();
        CHECK(std::vector<std::string>(metadata.keys().begin(), metadata.keys().end()) == keys);
        for (const auto& kv : engram()["kv"]) {
            check_value(metadata, kv);
        }
        CHECK(metadata.data_offset() == ttiom::engram_data_offset);
        CHECK(metadata.data_offset() == engram()["data_offset"].get<std::uint64_t>());
    }

    TEST_CASE("engram: row_offset of the first and last rows follows docs/formats.md and holds the oracle's row") {
        const EngramFile file = open_synthetic();
        const auto bytes = read_file(file.path());
        for (const int layer : {1, 14}) {
            CAPTURE(layer);
            const auto& rows = oracle().at(layer);
            REQUIRE(file.rows(layer) == rows.size());
            for (const std::uint64_t r : {std::uint64_t{0}, std::uint64_t{rows.size() - 1}}) {
                CAPTURE(r);
                const std::uint64_t offset = file.row_offset(layer, r);
                CHECK(offset == table_offset(layer) + r / 15 * 4096 + r % 15 * 264);
                REQUIRE(offset + sizeof(Row) <= bytes.size());
                CHECK(std::memcmp(bytes.data() + offset, rows[r].data(), sizeof(Row)) == 0);
            }
        }
    }

    TEST_CASE("engram: read_row gives the oracle's first, last and 1,000 random rows of each layer") {
        const EngramFile file = open_synthetic_shm();
        std::mt19937_64 rng(20261103);
        for (const int layer : {1, 14}) {
            CAPTURE(layer);
            const auto& rows = oracle().at(layer);
            std::vector<std::uint64_t> picks{0, rows.size() - 1};
            std::uniform_int_distribution<std::uint64_t> pick(0, rows.size() - 1);
            for (int i = 0; i < 1000; ++i) {
                picks.push_back(pick(rng));
            }
            int wrong = 0;
            for (const std::uint64_t r : picks) {
                wrong += read_row(file, layer, r) != rows[r];
            }
            CHECK(wrong == 0);
        }
    }

    TEST_CASE("engram: 16 threads sharing one EngramFile all read the oracle's rows") {
        const EngramFile file = open_synthetic_shm();
        const auto& oracle_rows = oracle();  // loaded before the threads start
        std::atomic<int> wrong{0};
        std::vector<std::thread> threads;
        threads.reserve(16);
        for (int t = 0; t < 16; ++t) {
            threads.emplace_back([&, t] {
                std::mt19937_64 rng(2000 + t);
                for (int i = 0; i < 1000; ++i) {
                    const int layer = rng() % 2 ? 14 : 1;
                    const auto& rows = oracle_rows.at(layer);
                    const std::uint64_t r = std::uniform_int_distribution<std::uint64_t>(0, rows.size() - 1)(rng);
                    if (read_row(file, layer, r) != rows[r]) {
                        wrong.fetch_add(1);
                    }
                }
            });
        }
        for (auto& thread : threads) {
            thread.join();
        }
        CHECK(wrong.load() == 0);
    }

    TEST_CASE("engram: a layer without a table or a row past the table throws std::out_of_range") {
        const EngramFile file = open_synthetic();
        Row dst{};
        for (const int layer : {0, 2, 15}) {
            CAPTURE(layer);
            CHECK_THROWS_AS(file.rows(layer), std::out_of_range);
            CHECK_THROWS_AS(file.row_offset(layer, 0), std::out_of_range);
            CHECK_THROWS_AS(file.read_row(layer, 0, dst), std::out_of_range);
            CHECK_THROWS_AS(file.primes(layer), std::out_of_range);
            CHECK_THROWS_AS(file.offsets(layer), std::out_of_range);
            CHECK_THROWS_AS(file.multipliers(layer), std::out_of_range);
        }
        for (const int layer : {1, 14}) {
            CAPTURE(layer);
            const std::uint64_t rows = oracle().at(layer).size();
            CHECK_THROWS_AS(file.row_offset(layer, rows), std::out_of_range);
            CHECK_THROWS_AS(file.read_row(layer, rows, dst), std::out_of_range);
            CHECK_NOTHROW(file.read_row(layer, rows - 1, dst));
        }
    }

    TEST_CASE("engram: the token map, pad id and each layer's hash tables equal the record's") {
        const EngramFile file = open_synthetic();
        const auto token_map = engram()["token_map"].get<std::vector<std::int32_t>>();
        CHECK(std::vector<std::int32_t>(file.token_map().begin(), file.token_map().end()) == token_map);
        REQUIRE(token_map.size() > 2);
        CHECK(file.pad_id() == token_map[2]);

        using Values = std::vector<std::int64_t>;
        const auto values = [](std::span<const std::int64_t> s) { return Values(s.begin(), s.end()); };
        const std::vector<int> layers{1, 14};
        for (std::size_t i = 0; i < layers.size(); ++i) {
            CAPTURE(layers[i]);
            CHECK(values(file.primes(layers[i])) == engram()["primes"][i].get<Values>());
            CHECK(values(file.offsets(layers[i])) == engram()["offsets"][i].get<Values>());
            CHECK(values(file.multipliers(layers[i])) == engram()["multipliers"][i].get<Values>());
        }
    }

    TEST_CASE("engram: each faulty file throws LoadError naming the file and its broken rule") {
        const json& bad = engram()["bad"];
        CHECK(bad.size() == 3);
        for (const auto& [name, word] : bad.items()) {
            check_open_fails(fixture(name), word.get<std::string>());
        }
    }

    TEST_CASE("engram: a generic GGUF throws LoadError naming the file and general.architecture") {
        check_open_fails(
            fixture(record()["gguf"]["files"]["generic-a4096.gguf"]["file"].get<std::string>()),
            "general.architecture");
    }

    TEST_CASE("engram: a missing file throws LoadError naming the path") {
        check_open_fails(fixture("model/no-such-engram.gguf"), "no-such-engram.gguf");
    }
}
