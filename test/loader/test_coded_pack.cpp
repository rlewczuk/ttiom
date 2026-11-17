// SPDX-License-Identifier: Apache-2.0

// CodedPack against the synthetic Coded Pack of fixtures/coded.py, whose record.json comes
// from gguf-py and python-xxhash. Payload bytes are read back with std::ifstream, independent
// of io::DirectReader.

#include <doctest/doctest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <ios>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "loader_test.hpp"
#include "ttiom/loader/coded_pack.hpp"
#include "ttiom/loader/device_pack.hpp"
#include "ttiom/loader/error.hpp"

using ttiom::CodedPack;
using ttiom::DevicePack;
using ttiom::test::loader::fixture;
using ttiom::test::loader::record;
using json = nlohmann::json;

namespace {

constexpr std::uint64_t data_offset_d = 16777216;

const json& coded_record() { return record()["coded"]; }

std::filesystem::path coded_path() { return fixture(coded_record()["path"].get<std::string>()); }

const DevicePack& device_pack() {
    static const DevicePack opened = DevicePack::open(fixture(record()["pack"]["path"].get<std::string>()));
    return opened;
}

const CodedPack& coded() {
    static const CodedPack opened = CodedPack::open(coded_path(), device_pack());
    return opened;
}

std::vector<std::byte> read_file(const std::filesystem::path& path, std::uint64_t offset, std::uint64_t size) {
    std::ifstream f(path, std::ios::binary);
    REQUIRE(f);
    f.seekg(static_cast<std::streamoff>(offset));
    std::vector<std::byte> bytes(size);
    f.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(size));
    REQUIRE(f.gcount() == static_cast<std::streamsize>(size));
    return bytes;
}

void check_matrix(const ttiom::CodedMatrix& t, const json& r) {
    CAPTURE(t.name);
    CHECK(t.name == r["name"].get<std::string>());
    CHECK(t.n == r["n"].get<std::uint32_t>());
    CHECK(t.k == r["k"].get<std::uint32_t>());
    CHECK(t.pages == r["pages"].get<std::uint64_t>());
    CHECK(t.source == r["source"].get<std::string>());
    CHECK(t.source_file == r["source_file"].get<int>());
    CHECK(t.bytes == ttiom::FileRange{0, r["offset"].get<std::uint64_t>(), r["size"].get<std::uint64_t>()});
    CHECK(t.checksum.hex() == r["checksum"].get<std::string>());
}

}  // namespace

static_assert(std::is_move_constructible_v<CodedPack> && std::is_move_assignable_v<CodedPack>);
static_assert(!std::is_copy_constructible_v<CodedPack> && !std::is_copy_assignable_v<CodedPack>);

TEST_SUITE("host") {
    TEST_CASE("coded: the synthetic Coded Pack matches record.json") {
        const auto& tensors = coded_record()["tensors"];
        CHECK(CodedPack::page_bytes == coded_record()["page_bytes"].get<std::uint32_t>());
        CHECK(coded().metadata().path() == coded_path());
        CHECK(coded().metadata().data_offset() == data_offset_d);
        REQUIRE(coded().layers() == coded_record()["layers"].get<int>());
        REQUIRE(coded().experts() == coded_record()["experts"].get<int>());
        REQUIRE(coded().tensors().size() == tensors.size());
        for (std::size_t i = 0; i < tensors.size(); ++i) {
            check_matrix(coded().tensors()[i], tensors[i]);
            const auto& t = coded().tensors()[i];
            CHECK(t.bytes.offset % 4096 == 0);
            CHECK(t.bytes.offset >= data_offset_d);
            CHECK(t.bytes.size == t.pages * CodedPack::page_bytes);
            CHECK(coded().find(t.name) == &t);
        }
        CHECK(coded().find("layers.0.ffn.experts.0.w4.weight") == nullptr);
        for (const auto& region : coded_record()["expert_regions"]) {
            const int l = region["layer"].get<int>(), e = region["expert"].get<int>();
            CAPTURE(l);
            CAPTURE(e);
            const auto& expert = coded().expert(l, e);
            CHECK(
                expert.bytes ==
                ttiom::FileRange{0, region["offset"].get<std::uint64_t>(), region["size"].get<std::uint64_t>()});
            const std::size_t first = 3 * (static_cast<std::size_t>(l) * coded().experts() + e);
            for (std::size_t m = 0; m < 3; ++m) {
                check_matrix(expert.matrices[m], tensors[first + m]);
            }
        }
        CHECK(
            coded_record()["expert_regions"].size() == static_cast<std::size_t>(coded().layers() * coded().experts()));
    }

    TEST_CASE("coded: read gives every matrix and expert as stored, 4096-aligned, and verify passes on each") {
        const auto path = coded_path();
        ttiom::io::AlignedBuffer buf;
        const auto check_range = [&](const ttiom::FileRange& range) {
            CAPTURE(range.offset);
            const auto bytes = coded().read(range, buf);
            REQUIRE(bytes.size() == range.size);
            CHECK(reinterpret_cast<std::uintptr_t>(bytes.data()) % 4096 == 0);
            const auto expected = read_file(path, range.offset, range.size);
            CHECK(std::equal(bytes.begin(), bytes.end(), expected.begin()));
        };
        for (const auto& t : coded().tensors()) {
            check_range(t.bytes);
            CHECK(coded().verify(t));
            CHECK(coded().verify(t, coded().read(t.bytes, buf)));
        }
        for (int l = 0; l < coded().layers(); ++l) {
            for (int e = 0; e < coded().experts(); ++e) {
                check_range(coded().expert(l, e).bytes);
            }
        }
    }

    TEST_CASE("coded: verify of bytes is false after a flipped byte and for a short span") {
        const auto& t = coded().tensors()[4];
        ttiom::io::AlignedBuffer buf;
        const auto read = coded().read(t.bytes, buf);
        std::vector<std::byte> bytes(read.begin(), read.end());
        REQUIRE(coded().verify(t, bytes));
        CHECK_FALSE(coded().verify(t, std::span(bytes).first(bytes.size() - 1)));
        bytes[bytes.size() / 2] ^= std::byte{1};
        CHECK_FALSE(coded().verify(t, bytes));
    }

    TEST_CASE("coded: open refuses out-of-range indices and keeps references valid across a move") {
        const auto& c = coded();
        CHECK_THROWS_AS(c.expert(-1, 0), std::out_of_range);
        CHECK_THROWS_AS(c.expert(c.layers(), 0), std::out_of_range);
        CHECK_THROWS_AS(c.expert(0, c.experts()), std::out_of_range);
        CHECK_THROWS_AS(c.reader(1), std::out_of_range);
        CHECK(c.reader(0).path() == coded_path());

        auto first = CodedPack::open(coded_path(), device_pack());
        const auto* tensors = first.tensors().data();
        const auto* expert = &first.expert(0, 0);
        CodedPack moved(std::move(first));
        CHECK(moved.tensors().data() == tensors);
        CHECK(&moved.expert(0, 0) == expert);
    }

    TEST_CASE("coded: a Coded Pack of another Device Pack's shape throws naming the file and the key") {
        // The synthetic Device Pack has 4 layers; the mini Device Pack of the variants 1.
        const auto mini = DevicePack::open(fixture("pack-variants/minor.gguf"));
        try {
            (void)CodedPack::open(coded_path(), mini);
            FAIL_CHECK("opened");
        } catch (const ttiom::LoadError& e) {
            const std::string what = e.what();
            CAPTURE(what);
            CHECK(what.find(coded_path().string()) != std::string::npos);
            CHECK(what.find("ttiom-coded.config.hf") != std::string::npos);
        }
    }

    TEST_CASE("coded: variants throw LoadError naming the file and the item") {
        const auto& variants = coded_record()["variants"];
        REQUIRE(variants.size() == 10);
        for (const auto& [name, variant] : variants.items()) {
            SUBCASE(name.c_str()) {
                const auto path = fixture(variant["file"].get<std::string>());
                const auto pack = DevicePack::open(fixture(variant["pack"].get<std::string>()));
                const auto message = variant["message"].get<std::string>();
                if (variant["opens"].get<bool>()) {
                    CHECK(CodedPack::open(path, pack).tensors().size() == 6);
                } else {
                    try {
                        (void)CodedPack::open(path, pack);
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
