// SPDX-License-Identifier: Apache-2.0

// DevicePack against the synthetic Pack of fixtures/pack.py, whose record.json
// comes from gguf-py and python-xxhash. Payload bytes are read back with
// std::ifstream, independent of io::DirectReader.

#include <doctest/doctest.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <ios>
#include <set>
#include <stdexcept>
#include <span>
#include <string>
#include <thread>
#include <tt-metalium/tensor/tensor_types.hpp>
#include <type_traits>
#include <utility>
#include <vector>

#include "loader_test.hpp"
#include "ttiom/loader/device_pack.hpp"
#include "ttiom/loader/gguf.hpp"

using ttiom::DevicePack;
using ttiom::TensixFormat;
using ttiom::test::loader::fixture;
using ttiom::test::loader::record;
using json = nlohmann::json;

namespace {

constexpr std::uint64_t data_offset_d = 16777216;

const json& pack_record() { return record()["pack"]; }

std::filesystem::path pack_path() { return fixture(pack_record()["path"].get<std::string>()); }

std::vector<std::uint8_t> read_file(const std::filesystem::path& path, std::uint64_t offset, std::uint64_t size) {
    std::ifstream f(path, std::ios::binary);
    REQUIRE(f);
    f.seekg(static_cast<std::streamoff>(offset));
    std::vector<std::uint8_t> bytes(size);
    f.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(size));
    REQUIRE(f.gcount() == static_cast<std::streamsize>(size));
    return bytes;
}

// Byte offset of element (r, c) of matrix b in a tile-layout payload whose element
// is element_bytes wide, as docs/formats.md § Tile byte layout gives it.
std::uint64_t element_offset(
    std::uint64_t element_bytes,
    const std::vector<std::uint32_t>& padded,
    std::uint64_t b,
    std::uint64_t r,
    std::uint64_t c) {
    const std::uint64_t rt = padded[1] / 32, ct = padded[2] / 32;
    const std::uint64_t t = b * rt * ct + (r / 32) * ct + c / 32;
    const std::uint64_t i = r % 32, j = c % 32;
    const std::uint64_t f = 2 * (i / 16) + j / 16;
    const std::uint64_t m = 256 * f + 16 * (i % 16) + j % 16;
    return t * 1024 * element_bytes + m * element_bytes;
}

// The synthetic Pack, opened once and shared by the cases that only read it.
const DevicePack& pack() {
    static const DevicePack opened = DevicePack::open(pack_path());
    return opened;
}

void check_tensor(const ttiom::PackTensor& t, const json& r) {
    CAPTURE(t.name);
    CHECK(t.name == r["name"].get<std::string>());
    CHECK(static_cast<int>(t.format) == r["format"].get<int>());
    CHECK(static_cast<int>(t.layout.orientation) == r["orientation"].get<int>());
    CHECK(
        std::vector<int>{t.layout.tile_h, t.layout.tile_w, t.layout.face_h, t.layout.face_w} ==
        r["tile"].get<std::vector<int>>());
    CHECK(t.layout.row_major() == (r["tile"] == json::array({0, 0, 0, 0})));
    CHECK(t.shape == r["shape"].get<std::vector<std::uint32_t>>());
    CHECK(t.padded_shape == r["padded_shape"].get<std::vector<std::uint32_t>>());
    CHECK(t.source == r["source"].get<std::string>());
    CHECK(t.source_file == r["source_file"].get<int>());
    CHECK(t.bytes == ttiom::FileRange{0, r["offset"].get<std::uint64_t>(), r["size"].get<std::uint64_t>()});
    CHECK(t.checksum.hex() == r["checksum"].get<std::string>());
}

}  // namespace

static_assert(std::is_move_constructible_v<DevicePack> && std::is_move_assignable_v<DevicePack>);
static_assert(!std::is_copy_constructible_v<DevicePack> && !std::is_copy_assignable_v<DevicePack>);

TEST_SUITE("host") {
    TEST_CASE("pack: formats map to tt-metal data types and tile sizes") {
        using tt::tt_metal::DataType;
        CHECK(ttiom::to_data_type(TensixFormat::bf16) == DataType::BFLOAT16);
        CHECK(ttiom::to_data_type(TensixFormat::fp32) == DataType::FLOAT32);
        CHECK(ttiom::to_data_type(TensixFormat::bfp8_b) == DataType::BFLOAT8_B);
        CHECK(ttiom::to_data_type(TensixFormat::bfp4_b) == DataType::BFLOAT4_B);
        CHECK(ttiom::tile_bytes(TensixFormat::bf16) == 2048);
        CHECK(ttiom::tile_bytes(TensixFormat::fp32) == 4096);
        CHECK(ttiom::tile_bytes(TensixFormat::bfp8_b) == 1088);
        CHECK(ttiom::tile_bytes(TensixFormat::bfp4_b) == 576);
        CHECK_THROWS_AS(ttiom::to_data_type(TensixFormat{4}), std::invalid_argument);
        CHECK_THROWS_AS(ttiom::tile_bytes(TensixFormat{4}), std::invalid_argument);
    }

    TEST_CASE("pack: the synthetic Pack is well-formed") {
        const auto path = pack_path();
        const ttiom::gguf::Reader reader(path);
        CHECK(reader.data_offset() == data_offset_d);
        CHECK(pack_record()["data_offset"].get<std::uint64_t>() == data_offset_d);
        REQUIRE(!reader.keys().empty());
        CHECK(reader.keys().back() == "ttiom-pack.header_pad");
        const auto pad = reader.get<std::string>("ttiom-pack.header_pad");
        CHECK(!pad.empty());
        CHECK(pad.find_first_not_of(' ') == std::string::npos);

        std::uint64_t bfp_tiles = 0;
        std::size_t head_padding = 0, norm_padding = 0, scale_padding = 0;
        for (const auto& t : pack_record()["tensors"]) {
            const auto name = t["name"].get<std::string>();
            CAPTURE(name);
            const auto format = t["format"].get<int>();
            const auto bytes = read_file(path, t["offset"], t["size"]);
            if (format == 2 || format == 3) {  // bfp8_b, bfp4_b
                const std::size_t tile_bytes = format == 2 ? 1088 : 576;
                REQUIRE(bytes.size() % tile_bytes == 0);
                for (std::size_t at = 0; at < bytes.size(); at += tile_bytes, ++bfp_tiles) {
                    for (std::size_t e = 0; e < 64; ++e) {
                        if (bytes[at + e] < 120 || bytes[at + e] > 134) {
                            FAIL_CHECK("exponent " << int(bytes[at + e]) << " at byte " << at + e);
                        }
                    }
                    for (std::size_t k = at + 64; k < at + tile_bytes; ++k) {
                        const std::uint8_t b = bytes[k];
                        if (format == 2 ? b == 0x80 : ((b & 0x0F) == 0x8 || (b >> 4) == 0x8)) {
                            FAIL_CHECK("mantissa -0 at byte " << k);
                        }
                    }
                }
                continue;
            }
            if (t["tile"] == json::array({0, 0, 0, 0})) {
                continue;  // row-major: no padding
            }
            // bf16 or fp32 in tile layout: every padding element is +0.
            const std::uint64_t element_bytes = format == 0 ? 2 : 4;
            const auto shape = t["shape"].get<std::vector<std::uint32_t>>();
            const auto padded = t["padded_shape"].get<std::vector<std::uint32_t>>();
            std::size_t padding = 0;
            for (std::uint64_t b = 0; b < padded[0]; ++b) {
                for (std::uint64_t r = 0; r < padded[1]; ++r) {
                    for (std::uint64_t c = 0; c < padded[2]; ++c) {
                        if (r < shape[1] && c < shape[2]) {
                            continue;
                        }
                        ++padding;
                        const auto at = element_offset(element_bytes, padded, b, r, c);
                        for (std::uint64_t k = 0; k < element_bytes; ++k) {
                            if (bytes.at(at + k) != 0) {
                                FAIL_CHECK("padding element (" << b << ", " << r << ", " << c << ") is not +0");
                            }
                        }
                    }
                }
            }
            if (name == "head.weight") {
                head_padding = padding;
            } else if (name.ends_with(".ffn_norm.weight")) {
                norm_padding += padding;
            } else if (name.ends_with(".hc_attn_scale")) {
                scale_padding += padding;
            }
        }
        const auto layers = pack_record()["layers"].get<std::size_t>();
        const auto hidden = record()["shape"]["hidden"].get<std::size_t>();
        CHECK(bfp_tiles > 0);
        CHECK(head_padding == hidden * (1024 - 1000));   // columns 1000-1023
        CHECK(norm_padding == layers * 31 * hidden);     // rows 1-31
        CHECK(scale_padding == layers * (32 * 32 - 3));  // rows 1-31 and columns 3-31 of row 0

        // The four (gate and up, down) format pairs of § Expert regions occur.
        const auto experts = pack_record()["experts"].get<std::size_t>();
        const auto& tensors = pack_record()["tensors"];
        std::set<std::pair<int, int>> pairs;
        for (std::size_t l = 0; l < layers; ++l) {
            const auto& gate = tensors[3 * l * experts];
            CHECK(gate["format"] == tensors[3 * l * experts + 1]["format"]);
            pairs.emplace(gate["format"].get<int>(), tensors[3 * l * experts + 2]["format"].get<int>());
        }
        CHECK(pairs == std::set<std::pair<int, int>>{{3, 3}, {3, 2}, {2, 3}, {2, 2}});
    }

    TEST_CASE("pack: open gives the record's tensors in file order") {
        const auto& tensors = pack_record()["tensors"];
        REQUIRE(pack().tensors().size() == tensors.size());
        for (std::size_t i = 0; i < tensors.size(); ++i) {
            check_tensor(pack().tensors()[i], tensors[i]);
        }
        CHECK(pack().metadata().path() == pack_path());
    }

    TEST_CASE("pack: open gives the record's experts") {
        REQUIRE(pack().layers() == pack_record()["layers"].get<int>());
        REQUIRE(pack().experts() == pack_record()["experts"].get<int>());
        const auto& tensors = pack_record()["tensors"];
        for (const auto& region : pack_record()["expert_regions"]) {
            const int l = region["layer"].get<int>(), e = region["expert"].get<int>();
            CAPTURE(l);
            CAPTURE(e);
            const auto& expert = pack().expert(l, e);
            CHECK(
                expert.bytes ==
                ttiom::FileRange{0, region["offset"].get<std::uint64_t>(), region["size"].get<std::uint64_t>()});
            const std::size_t first = 3 * (static_cast<std::size_t>(l) * pack().experts() + e);
            for (std::size_t m = 0; m < 3; ++m) {
                check_tensor(expert.matrices[m], tensors[first + m]);
            }
        }
        CHECK(pack_record()["expert_regions"].size() == static_cast<std::size_t>(pack().layers() * pack().experts()));
    }

    TEST_CASE("pack: open finds each tensor by name") {
        for (const auto& t : pack().tensors()) {
            CAPTURE(t.name);
            const auto* found = pack().find(t.name);
            REQUIRE(found != nullptr);
            CHECK(found == &t);
        }
        CHECK(pack().find("layers.0.ffn.experts.0.w4.weight") == nullptr);
        CHECK(pack().find("") == nullptr);
    }

    TEST_CASE("pack: open puts every payload on 4096 at or after D") {
        for (const auto& t : pack().tensors()) {
            CAPTURE(t.name);
            CHECK(t.bytes.offset % 4096 == 0);
            CHECK(t.bytes.offset >= data_offset_d);
        }
    }

    TEST_CASE("pack: open refuses out-of-range indices") {
        const auto& p = pack();
        CHECK_THROWS_AS(p.expert(-1, 0), std::out_of_range);
        CHECK_THROWS_AS(p.expert(p.layers(), 0), std::out_of_range);
        CHECK_THROWS_AS(p.expert(0, p.experts()), std::out_of_range);
        CHECK_THROWS_AS(p.expert(0, -1), std::out_of_range);
        CHECK_THROWS_AS(p.reader(1), std::out_of_range);
        CHECK(p.reader(0).path() == pack_path());
        ttiom::io::AlignedBuffer buf;
        CHECK_THROWS_AS(p.read({1, data_offset_d, 4096}, buf), std::out_of_range);
    }

    TEST_CASE("pack: open keeps references valid across a move") {
        auto first = DevicePack::open(pack_path());
        const auto* tensors = first.tensors().data();
        const auto* expert = &first.expert(0, 0);
        const auto* metadata = &first.metadata();
        DevicePack moved(std::move(first));
        CHECK(moved.tensors().data() == tensors);
        CHECK(&moved.expert(0, 0) == expert);
        CHECK(&moved.metadata() == metadata);
        auto assigned = DevicePack::open(pack_path());
        assigned = std::move(moved);
        CHECK(assigned.tensors().data() == tensors);
    }

    TEST_CASE("pack: read gives every tensor and expert as stored, 4096-aligned") {
        const auto path = pack_path();
        ttiom::io::AlignedBuffer buf;
        const auto check_range = [&](const ttiom::FileRange& range) {
            CAPTURE(range.offset);
            const auto bytes = pack().read(range, buf);
            REQUIRE(bytes.size() == range.size);
            CHECK(reinterpret_cast<std::uintptr_t>(bytes.data()) % 4096 == 0);
            const auto expected = read_file(path, range.offset, range.size);
            CHECK(std::equal(bytes.begin(), bytes.end(), expected.begin(), [](std::byte a, std::uint8_t b) {
                return std::to_integer<std::uint8_t>(a) == b;
            }));
        };
        for (const auto& t : pack().tensors()) {
            check_range(t.bytes);
        }
        for (int l = 0; l < pack().layers(); ++l) {
            for (int e = 0; e < pack().experts(); ++e) {
                check_range(pack().expert(l, e).bytes);
            }
        }
    }

    TEST_CASE("pack: verify is true for every tensor, from the file and from its bytes") {
        ttiom::io::AlignedBuffer buf;
        for (const auto& t : pack().tensors()) {
            CAPTURE(t.name);
            CHECK(pack().verify(t));
            CHECK(pack().verify(t, pack().read(t.bytes, buf)));
        }
    }

    TEST_CASE("pack: verify of bytes is false after a flipped byte and for a short span") {
        const auto& t = pack().tensors()[4];
        ttiom::io::AlignedBuffer buf;
        const auto read = pack().read(t.bytes, buf);
        std::vector<std::byte> bytes(read.begin(), read.end());
        REQUIRE(pack().verify(t, bytes));
        CHECK_FALSE(pack().verify(t, std::span(bytes).first(bytes.size() - 1)));
        bytes[bytes.size() / 2] ^= std::byte{1};
        CHECK_FALSE(pack().verify(t, bytes));
    }

    TEST_CASE("pack: verify is false for a tensor with a flipped byte in the file and true for its neighbours") {
        // ~30 MB: the first user of the process's writable copy of the Pack (at least D), which the ModelCopy tests
        // after it reuse; flipped and restored here (docs/TESTING_MANUAL.md § Test disk writes).
        const auto copy = ttiom::test::loader::scratch_file("device-pack.gguf");
        struct Restore {
            std::filesystem::path path;
            ~Restore() { ttiom::test::loader::restore(path, pack_path()); }
        } const restore{copy};
        const auto& target = pack().tensors()[4];  // layer 0, expert 1, up
        REQUIRE(target.name == "layers.0.ffn.experts.1.w3.weight");
        {
            std::fstream f(copy, std::ios::binary | std::ios::in | std::ios::out);
            const auto at = static_cast<std::streamoff>(target.bytes.offset + target.bytes.size / 3);
            char c = 0;
            f.seekg(at);
            f.get(c);
            f.seekp(at);
            f.put(static_cast<char>(c ^ 0x10));
            REQUIRE(f);
        }
        const auto flipped = DevicePack::open(copy);
        CHECK_FALSE(flipped.verify(flipped.tensors()[4]));
        CHECK(flipped.verify(flipped.tensors()[3]));
        CHECK(flipped.verify(flipped.tensors()[5]));
    }

    TEST_CASE("pack: verify from 8 threads on one DevicePack") {
        std::atomic<int> failures = 0;
        std::vector<std::thread> threads;
        threads.reserve(8);
        for (int i = 0; i < 8; ++i) {
            threads.emplace_back([&failures] {
                for (const auto& t : pack().tensors()) {
                    if (!pack().verify(t)) {
                        ++failures;
                    }
                }
            });
        }
        for (auto& thread : threads) {
            thread.join();
        }
        CHECK(failures == 0);
    }

    TEST_CASE("pack: variants open or throw LoadError naming the file and the item") {
        const auto& variants = pack_record()["variants"];
        REQUIRE(variants.size() == 15);
        for (const auto& [name, variant] : variants.items()) {
            SUBCASE(name.c_str()) {
                const auto path = fixture(variant["file"].get<std::string>());
                const auto message = variant["message"].get<std::string>();
                if (variant["opens"].get<bool>()) {
                    CHECK(DevicePack::open(path).tensors().size() > 0);
                } else {
                    try {
                        (void)DevicePack::open(path);
                        FAIL_CHECK("opened");
                    } catch (const ttiom::LoadError& e) {
                        const std::string what = e.what();
                        CAPTURE(what);
                        CHECK(what.find(path.string()) != std::string::npos);
                        CHECK(what.find(message) != std::string::npos);
                    }
                }
            }
        }
    }
}
