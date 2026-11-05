// SPDX-License-Identifier: Apache-2.0

#include <doctest/doctest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "loader_test.hpp"
#include "ttiom/loader/gguf.hpp"

using ttiom::gguf::Reader;
using ttiom::gguf::Type;
using ttiom::gguf::ValueType;
using ttiom::test::loader::fixture;
using ttiom::test::loader::record;
using json = nlohmann::json;

namespace {

const std::vector<Type> all_types{
    Type::F32,
    Type::F16,
    Type::Q8_0,
    Type::Q5_K,
    Type::Q6_K,
    Type::IQ2_XXS,
    Type::IQ2_XS,
    Type::IQ3_XXS,
    Type::IQ4_NL,
    Type::IQ2_S,
    Type::I8,
    Type::I32,
    Type::I64,
    Type::BF16};

// gguf-py's GGUFValueType names, as the record spells them.
const std::map<std::string, ValueType> value_types{
    {"UINT8", ValueType::UINT8},
    {"INT8", ValueType::INT8},
    {"UINT16", ValueType::UINT16},
    {"INT16", ValueType::INT16},
    {"UINT32", ValueType::UINT32},
    {"INT32", ValueType::INT32},
    {"FLOAT32", ValueType::FLOAT32},
    {"BOOL", ValueType::BOOL},
    {"STRING", ValueType::STRING},
    {"UINT64", ValueType::UINT64},
    {"INT64", ValueType::INT64},
    {"FLOAT64", ValueType::FLOAT64}};

Reader open(const std::string& name) {
    return Reader(fixture(record()["gguf"]["files"][name]["file"].get<std::string>()));
}

template <class T>
void check_value(const Reader& reader, const json& kv) {
    const auto key = kv["key"].get<std::string>();
    CAPTURE(key);
    if (kv["array"].get<bool>()) {
        CHECK(reader.get_array<T>(key) == kv["value"].get<std::vector<T>>());
    } else {
        CHECK(reader.get<T>(key) == kv["value"].get<T>());
    }
}

// The value of a record "kv" entry, read with get or get_array of its recorded type.
void check_value(const Reader& reader, const json& kv) {
    switch (value_types.at(kv["type"].get<std::string>())) {
        case ValueType::UINT8: check_value<std::uint8_t>(reader, kv); break;
        case ValueType::INT8: check_value<std::int8_t>(reader, kv); break;
        case ValueType::UINT16: check_value<std::uint16_t>(reader, kv); break;
        case ValueType::INT16: check_value<std::int16_t>(reader, kv); break;
        case ValueType::UINT32: check_value<std::uint32_t>(reader, kv); break;
        case ValueType::INT32: check_value<std::int32_t>(reader, kv); break;
        case ValueType::FLOAT32: check_value<float>(reader, kv); break;
        case ValueType::BOOL: check_value<bool>(reader, kv); break;
        case ValueType::STRING: check_value<std::string>(reader, kv); break;
        case ValueType::UINT64: check_value<std::uint64_t>(reader, kv); break;
        case ValueType::INT64: check_value<std::int64_t>(reader, kv); break;
        case ValueType::FLOAT64: check_value<double>(reader, kv); break;
        case ValueType::ARRAY: FAIL("an ARRAY element type in the record"); break;
    }
}

void check_against_record(const std::string& name) {
    CAPTURE(name);
    const json& file = record()["gguf"]["files"][name];
    const Reader reader = open(name);

    CHECK(reader.file_size() == file["size"].get<std::uint64_t>());
    CHECK(reader.alignment() == file["alignment"].get<std::uint32_t>());
    CHECK(reader.data_offset() == file["data_offset"].get<std::uint64_t>());

    std::vector<std::string> keys;
    for (const auto& kv : file["kv"]) {
        keys.push_back(kv["key"].get<std::string>());
    }
    CHECK(std::vector<std::string>(reader.keys().begin(), reader.keys().end()) == keys);
    for (const auto& kv : file["kv"]) {
        const auto key = kv["key"].get<std::string>();
        CAPTURE(key);
        CHECK(reader.has(key));
        const auto info = reader.value_info(key);
        REQUIRE(info.has_value());
        // NOLINTBEGIN(bugprone-unchecked-optional-access): the REQUIRE above checks it
        CHECK(info->type == value_types.at(kv["type"].get<std::string>()));
        CHECK(info->array == kv["array"].get<bool>());
        CHECK(info->count == (info->array ? kv["value"].size() : 1));
        // NOLINTEND(bugprone-unchecked-optional-access)
        check_value(reader, kv);
    }
    CHECK_FALSE(reader.has("no.such.key"));
    CHECK_FALSE(reader.value_info("no.such.key").has_value());

    const json& tensors = file["tensors"];
    REQUIRE(reader.tensors().size() == tensors.size());
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        const auto& t = reader.tensors()[i];
        const json& expected = tensors[i];
        CAPTURE(t.name);
        CHECK(t.name == expected["name"].get<std::string>());
        CHECK(static_cast<std::uint32_t>(t.type) == expected["type_id"].get<std::uint32_t>());
        CHECK(t.ne == expected["ne"].get<std::vector<std::uint64_t>>());
        CHECK(t.offset == expected["offset"].get<std::uint64_t>());
        CHECK(t.size == expected["size"].get<std::uint64_t>());
        CHECK(reader.find(t.name) == &t);
    }
    CHECK(reader.find("no.such.tensor") == nullptr);
}

// action() throws gguf::Error whose message contains every one of words.
template <class Action>
void check_error(Action&& action, std::initializer_list<std::string> words) {
    try {
        action();
        FAIL("no gguf::Error");
    } catch (const ttiom::gguf::Error& e) {
        const std::string what = e.what();
        for (const auto& word : words) {
            CHECK_MESSAGE(what.find(word) != std::string::npos, "'" << word << "' not in: " << what);
        }
    }
}

// Fuzz support: the positions of a GGUF header's fields, found by walking the
// bytes independently of gguf::Reader (plan decision 3).

std::vector<char> read_file(const std::filesystem::path& path) {
    std::ifstream f(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

void write_file(const std::filesystem::path& path, const std::vector<char>& bytes) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

// path's bytes made `bytes`, rewriting only its 4 KiB blocks that differ: the fuzz tests'
// 1000 files of ~20 KB each wrote ~38 MiB rewritten whole (docs/TESTING_MANUAL.md § Test disk writes).
void update_file(const std::filesystem::path& path, const std::vector<char>& bytes) {
    if (!std::filesystem::exists(path)) {
        write_file(path, bytes);
        return;
    }
    const std::vector<char> old = read_file(path);
    std::fstream f(path, std::ios::binary | std::ios::in | std::ios::out);
    constexpr std::size_t block = 4096;
    for (std::size_t at = 0; at < bytes.size(); at += block) {
        const std::size_t n = std::min(block, bytes.size() - at);
        const auto first = static_cast<std::ptrdiff_t>(at);
        const auto last = static_cast<std::ptrdiff_t>(at + n);
        if (at + n > old.size() || !std::equal(bytes.begin() + first, bytes.begin() + last, old.begin() + first)) {
            f.seekp(static_cast<std::streamoff>(at));
            f.write(bytes.data() + at, static_cast<std::streamsize>(n));
        }
    }
    f.close();
    REQUIRE(f);
    std::filesystem::resize_file(path, bytes.size());
}

template <class T>
T load(const std::vector<char>& bytes, std::size_t pos) {
    T value;
    std::memcpy(&value, bytes.data() + pos, sizeof value);
    return value;
}

template <class T>
void store(std::vector<char>& bytes, std::size_t pos, T value) {
    std::memcpy(bytes.data() + pos, &value, sizeof value);
}

struct Fields {
    std::vector<std::size_t> counts;          // u64: tensor and key-value counts, array counts
    std::vector<std::size_t> lengths;         // u64: string lengths (keys, values, tensor names)
    std::vector<std::size_t> value_types;     // u32: a key-value pair's type
    std::vector<std::size_t> element_types;   // u32: an array's element type
    std::vector<std::size_t> tensor_types;    // u32
    std::vector<std::size_t> n_dims;          // u32
    std::vector<std::size_t> ne;              // u64
    std::vector<std::size_t> tensor_offsets;  // u64
    std::size_t alignment = 0;                // u32 value of general.alignment, 0 if absent
    std::size_t header_end = 0;
};

Fields walk(const std::vector<char>& b) {
    // Bytes per scalar of each GGUF value type; 0 for STRING (8) and ARRAY (9).
    constexpr std::size_t sizes[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    Fields f;
    std::size_t pos = 8;
    f.counts.push_back(pos);
    const auto n_tensors = load<std::uint64_t>(b, pos);
    f.counts.push_back(pos + 8);
    const auto n_kv = load<std::uint64_t>(b, pos + 8);
    pos += 16;
    auto skip_string = [&] {
        f.lengths.push_back(pos);
        pos += 8 + load<std::uint64_t>(b, pos);
    };
    auto skip_value = [&](std::uint32_t type) {
        if (type == 8) {
            skip_string();
        } else {
            pos += sizes[type];
        }
    };
    for (std::uint64_t i = 0; i < n_kv; ++i) {
        const std::string key(b.data() + pos + 8, load<std::uint64_t>(b, pos));
        skip_string();
        f.value_types.push_back(pos);
        const auto type = load<std::uint32_t>(b, pos);
        pos += 4;
        if (type == 9) {
            f.element_types.push_back(pos);
            const auto element = load<std::uint32_t>(b, pos);
            f.counts.push_back(pos + 4);
            const auto count = load<std::uint64_t>(b, pos + 4);
            pos += 12;
            for (std::uint64_t j = 0; j < count; ++j) {
                skip_value(element);
            }
        } else {
            if (key == "general.alignment") {
                f.alignment = pos;
            }
            skip_value(type);
        }
    }
    for (std::uint64_t i = 0; i < n_tensors; ++i) {
        skip_string();
        f.n_dims.push_back(pos);
        const auto dims = load<std::uint32_t>(b, pos);
        pos += 4;
        for (std::uint32_t d = 0; d < dims; ++d) {
            f.ne.push_back(pos);
            pos += 8;
        }
        f.tensor_types.push_back(pos);
        f.tensor_offsets.push_back(pos + 4);
        pos += 12;
    }
    f.header_end = pos;
    return f;
}

template <class T>
T uniform(std::mt19937_64& rng, T lo, T hi) {
    return std::uniform_int_distribution<T>(lo, hi)(rng);
}

std::size_t pick(std::mt19937_64& rng, const std::vector<std::size_t>& positions) {
    REQUIRE(!positions.empty());
    return positions[uniform<std::size_t>(rng, 0, positions.size() - 1)];
}

bool is_type(std::uint32_t id) { return std::ranges::find(all_types, static_cast<Type>(id)) != all_types.end(); }

// A copy of a32 (or, for the alignment field, of fixed-d) with one checked rule
// broken by a random out-of-range value (plan decision 5). Returns what it broke.
std::string break_one_rule(
    std::mt19937_64& rng,
    const std::vector<char>& a32,
    const Fields& a32_fields,
    const std::vector<char>& fixed_d,
    const Fields& fixed_d_fields,
    std::vector<char>& out) {
    const std::uint64_t max64 = std::numeric_limits<std::uint64_t>::max();
    const std::uint32_t max32 = std::numeric_limits<std::uint32_t>::max();
    out = a32;
    const auto beyond_file = [&] { return uniform<std::uint64_t>(rng, a32.size() + 1, max64); };
    switch (uniform(rng, 0, 8)) {
        case 0: out.resize(uniform<std::size_t>(rng, 0, a32_fields.header_end - 1)); return "cut";
        case 1: store(out, pick(rng, a32_fields.counts), beyond_file()); return "count";
        case 2: store(out, pick(rng, a32_fields.lengths), beyond_file()); return "string length";
        case 3: store(out, pick(rng, a32_fields.ne), beyond_file()); return "ne";
        case 4:
            store(out, pick(rng, a32_fields.value_types), uniform<std::uint32_t>(rng, 13, max32));
            return "value type";
        case 5: {
            const std::uint32_t value = uniform(rng, 0, 1) ? 9U : uniform<std::uint32_t>(rng, 13, max32);
            store(out, pick(rng, a32_fields.element_types), value);
            return "element type";
        }
        case 6: {
            std::uint32_t value;
            do {
                value = uniform<std::uint32_t>(rng, 0, max32);
            } while (is_type(value) || (value < 64 && uniform(rng, 0, 1)));  // half of them small
            store(out, pick(rng, a32_fields.tensor_types), value);
            return "tensor type";
        }
        case 7: {
            if (uniform(rng, 0, 1)) {
                store(out, pick(rng, a32_fields.n_dims), uniform<std::uint32_t>(rng, 5, max32));
                return "n_dims";
            }
            const std::size_t at = pick(rng, a32_fields.tensor_offsets);
            const auto stored = load<std::uint64_t>(a32, at);
            std::uint64_t value;
            do {
                value = uniform(rng, 0, 1) ? uniform<std::uint64_t>(rng, 0, max64) : stored + uniform(rng, -64, 64);
            } while (value == stored);
            store(out, at, value);
            return "tensor offset";
        }
        default: {
            out = fixed_d;
            std::uint32_t value;
            do {
                value = uniform<std::uint32_t>(rng, 0, max32);
            } while (value != 0 && (value & (value - 1)) == 0);
            store(out, fixed_d_fields.alignment, value);
            return "alignment";
        }
    }
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("gguf: traits and type names equal gguf-py's GGML_QUANT_SIZES") {
        const json& types = record()["gguf"]["types"];
        CHECK(types.size() == all_types.size());
        for (const auto& [name, expected] : types.items()) {
            CAPTURE(name);
            const auto type = static_cast<Type>(expected["id"].get<std::uint32_t>());
            CHECK(std::find(all_types.begin(), all_types.end(), type) != all_types.end());
            CHECK(ttiom::gguf::traits(type).block_elems == expected["block_elems"].get<std::uint32_t>());
            CHECK(ttiom::gguf::traits(type).block_bytes == expected["block_bytes"].get<std::uint32_t>());
            CHECK(ttiom::gguf::type_name(type) == name);
        }
        for (std::uint32_t id : {2U, 7U, 15U, 31U, 1000U}) {
            CHECK_THROWS_AS(ttiom::gguf::traits(static_cast<Type>(id)), std::invalid_argument);
            CHECK_THROWS_AS(ttiom::gguf::type_name(static_cast<Type>(id)), std::invalid_argument);
        }
    }

    TEST_CASE("gguf: the reader returns the record for generic-a32") { check_against_record("generic-a32.gguf"); }

    TEST_CASE("gguf: the reader returns the record for generic-a4096") { check_against_record("generic-a4096.gguf"); }

    TEST_CASE("gguf: the reader returns the record for no-tensors") { check_against_record("no-tensors.gguf"); }

    TEST_CASE("gguf: the reader returns the record for fixed-d") {
        check_against_record("fixed-d.gguf");
        const Reader reader = open("fixed-d.gguf");
        CHECK(reader.data_offset() == 65536);
        CHECK(reader.keys().back() == "ttiom-test.header_pad");
        const auto checksums = reader.get_array<std::uint64_t>("ttiom-test.tensor.checksum");
        const json& tensors = record()["gguf"]["files"]["fixed-d.gguf"]["tensors"];
        REQUIRE(checksums.size() == 2 * tensors.size());
        for (std::size_t i = 0; i < tensors.size(); ++i) {
            const auto hex = tensors[i]["checksum"].get<std::string>();  // hi, then lo
            CHECK(checksums[2 * i] == std::stoull(hex.substr(16), nullptr, 16));
            CHECK(checksums[2 * i + 1] == std::stoull(hex.substr(0, 16), nullptr, 16));
        }
    }

    TEST_CASE("gguf: a copied reader answers as the original") {
        const Reader original = open("generic-a32.gguf");
        const Reader copy = original;  // NOLINT(performance-unnecessary-copy-initialization)
        CHECK(copy.get<std::string>("test.string") == "ttiom");
        REQUIRE(copy.find("t.f16") != nullptr);
        CHECK(copy.find("t.f16") == &copy.tensors()[1]);
    }

    TEST_CASE("gguf: get and get_array misuse throws Error naming the key and both types") {
        const Reader reader = open("generic-a32.gguf");
        const std::string path = reader.path().string();
        check_error([&] { reader.get<std::uint32_t>("no.such.key"); }, {path, "'no.such.key'", "missing", "UINT32"});
        check_error([&] { reader.get_array<float>("no.such.key"); }, {"'no.such.key'", "missing", "FLOAT32"});
        check_error([&] { reader.get<std::int32_t>("test.uint32"); }, {path, "'test.uint32'", "UINT32", "INT32"});
        check_error([&] { reader.get<std::string>("test.uint8"); }, {"'test.uint8'", "UINT8", "STRING"});
        check_error([&] { reader.get<bool>("test.int8"); }, {"'test.int8'", "INT8", "BOOL"});
        check_error(
            [&] { reader.get<std::int32_t>("test.arr.int32"); }, {"'test.arr.int32'", "INT32 array", "an array"});
        check_error(
            [&] { reader.get_array<std::uint32_t>("test.uint32"); }, {"'test.uint32'", "UINT32", "not an array"});
        check_error(
            [&] { reader.get_array<std::uint64_t>("test.arr.int64"); }, {"'test.arr.int64'", "INT64 array", "UINT64"});
    }

    TEST_CASE("gguf: each corrupted file throws Error naming the file and the broken rule") {
        const json& corrupt = record()["gguf"]["corrupt"];
        CHECK(corrupt.size() == 6);
        for (const auto& [name, word] : corrupt.items()) {
            CAPTURE(name);
            const auto path = fixture("gguf/" + name);
            check_error([&] { Reader{path}; }, {path.string(), word.get<std::string>()});
        }
    }

    TEST_CASE("gguf: a missing file throws Error naming the path") {
        const auto missing = fixture("gguf/no-such-file.gguf");
        check_error([&] { Reader{missing}; }, {missing.string()});
    }

    TEST_CASE("gguf: fuzz with 1000 headers each breaking one checked rule all throw Error") {
        const auto a32 = read_file(fixture("gguf/generic-a32.gguf"));
        const auto fixed_d = read_file(fixture("gguf/fixed-d.gguf"));
        const Fields a32_fields = walk(a32);
        const Fields fixed_d_fields = walk(fixed_d);
        REQUIRE(
            a32_fields.header_end <= record()["gguf"]["files"]["generic-a32.gguf"]["data_offset"].get<std::size_t>());
        REQUIRE(fixed_d_fields.alignment != 0);
        REQUIRE(load<std::uint32_t>(fixed_d, fixed_d_fields.alignment) == 4096);

        const auto path = ttiom::test::loader::scratch_dir() / "fuzz-targeted.gguf";
        std::mt19937_64 rng(20261103);
        std::map<std::string, int> broken;
        std::vector<char> bytes;
        for (int i = 0; i < 1000; ++i) {
            const std::string rule = break_one_rule(rng, a32, a32_fields, fixed_d, fixed_d_fields, bytes);
            ++broken[rule];
            update_file(path, bytes);
            CAPTURE(i);
            CAPTURE(rule);
            CHECK_THROWS_AS(Reader{path}, ttiom::gguf::Error);
        }
        for (const auto& [rule, n] : broken) {
            MESSAGE(rule << ": " << n);
        }
        CHECK(broken.size() == 10);
    }

    TEST_CASE("gguf: fuzz with 1000 headers with random bytes replaced opens consistently or throws Error") {
        const auto a32 = read_file(fixture("gguf/generic-a32.gguf"));
        const auto data_offset = record()["gguf"]["files"]["generic-a32.gguf"]["data_offset"].get<std::size_t>();
        const auto path = ttiom::test::loader::scratch_dir() / "fuzz-random.gguf";
        std::mt19937_64 rng(31102026);
        int opened = 0;
        for (int i = 0; i < 1000; ++i) {
            std::vector<char> bytes = a32;
            const int n = uniform(rng, 1, 8);
            for (int j = 0; j < n; ++j) {
                bytes[uniform<std::size_t>(rng, 0, data_offset - 1)] = static_cast<char>(uniform(rng, 0, 255));
            }
            update_file(path, bytes);
            CAPTURE(i);
            try {
                const Reader reader(path);
                ++opened;
                for (const auto& t : reader.tensors()) {
                    CAPTURE(t.name);
                    CHECK(t.offset % reader.alignment() == 0);
                    CHECK(t.offset + t.size <= reader.file_size());
                }
            } catch (const ttiom::gguf::Error&) {  // NOLINT(bugprone-empty-catch): rejecting it is correct
            } catch (const std::exception& e) {
                FAIL("not a gguf::Error: " << e.what());
            }
        }
        MESSAGE("opened " << opened << " of 1000");
    }
}
