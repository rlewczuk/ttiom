// SPDX-License-Identifier: Apache-2.0

// HostPack against the synthetic Host Pack of fixtures/host.py, cut from the fixture shards by numpy, whose
// record.json comes from gguf-py and python-xxhash; records compared with IstaGguf's slices of the same shards.
// host_layout against docs/formats.md § Host Pack's example 2, typed in here.

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "loader_test.hpp"
#include "test_paths.hpp"
#include "ttiom/loader/device_pack.hpp"
#include "ttiom/loader/error.hpp"
#include "ttiom/loader/host_pack.hpp"
#include "ttiom/loader/ista.hpp"
#include "ttiom/loader/model_dir.hpp"

using ttiom::DevicePack;
using ttiom::HostPack;
using ttiom::Matrix;
using ttiom::gguf::Type;
using ttiom::test::loader::fixture;
using ttiom::test::loader::record;
using json = nlohmann::json;

namespace {

constexpr std::uint64_t d = 16777216;

const json& host_record() { return record()["host"]; }

std::filesystem::path host_path() { return fixture(host_record()["path"].get<std::string>()); }

std::uint32_t hidden() { return record()["shape"]["hidden"].get<std::uint32_t>(); }
std::uint32_t intermediate() { return record()["shape"]["intermediate"].get<std::uint32_t>(); }

const DevicePack& device_pack() {
    static const DevicePack opened = DevicePack::open(fixture(record()["pack"]["path"].get<std::string>()));
    return opened;
}

const HostPack& host() {
    static const HostPack opened = HostPack::open(host_path(), device_pack(), hidden(), intermediate());
    return opened;
}

Type type_of(const std::string& name) {
    static const std::map<std::string, Type> types{
        {"IQ2_XXS", Type::IQ2_XXS}, {"IQ2_XS", Type::IQ2_XS}, {"IQ2_S", Type::IQ2_S}, {"IQ3_XXS", Type::IQ3_XXS}};
    return types.at(name);
}

// docs/formats.md § Records' table: layer -> (gate = up, down).
std::vector<std::array<Type, 3>> real_types() {
    std::map<int, std::pair<Type, Type>> by_layer;
    const auto set = [&](std::initializer_list<int> layers, Type gate, Type down) {
        for (const int l : layers) {
            by_layer[l] = {gate, down};
        }
    };
    set({0, 1, 2, 3, 4, 5, 6, 7, 13, 15, 19, 20, 33, 35, 36, 37}, Type::IQ2_XXS, Type::IQ2_XXS);
    set({11, 14, 18, 28, 29, 34}, Type::IQ2_XXS, Type::IQ2_XS);
    set({8, 10, 16, 21, 22, 32, 39}, Type::IQ2_XXS, Type::IQ2_S);
    set({31}, Type::IQ2_XS, Type::IQ2_XXS);
    set({9, 12, 26, 27}, Type::IQ2_XS, Type::IQ2_XS);
    set({24, 38}, Type::IQ2_XS, Type::IQ2_S);
    set({30}, Type::IQ2_S, Type::IQ2_XXS);
    set({17}, Type::IQ2_S, Type::IQ2_XS);
    set({23}, Type::IQ2_XS, Type::IQ3_XXS);
    set({25}, Type::IQ2_S, Type::IQ2_S);
    REQUIRE(by_layer.size() == 40);
    std::vector<std::array<Type, 3>> types;
    types.reserve(by_layer.size());
    for (const auto& [layer, gd] : by_layer) {
        types.push_back({gd.first, gd.first, gd.second});
    }
    return types;
}

}  // namespace

static_assert(std::is_move_constructible_v<HostPack> && std::is_move_assignable_v<HostPack>);
static_assert(!std::is_copy_constructible_v<HostPack> && !std::is_copy_assignable_v<HostPack>);

TEST_SUITE("host") {
    TEST_CASE("hostpack: the synthetic Host Pack matches record.json") {
        const auto& r = host_record();
        const HostPack& h = host();
        CHECK(h.metadata().path() == host_path());
        CHECK(h.metadata().data_offset() == d);
        REQUIRE(h.layers() == r["layers"].get<int>());
        REQUIRE(h.experts() == r["experts"].get<int>());
        CHECK(h.block_count() == r["block_count"].get<std::uint32_t>());
        CHECK(h.expert_used_count() == r["expert_used_count"].get<std::uint32_t>());
        CHECK(
            std::vector<float>(h.swiglu_clamp_exp().begin(), h.swiglu_clamp_exp().end()) ==
            r["swiglu_clamp_exp"].get<std::vector<float>>());
        for (int l = 0; l < h.layers(); ++l) {
            CAPTURE(l);
            const auto& t = r["types"][static_cast<std::size_t>(l)];
            CHECK(
                h.layer_types(l) == std::array<Type, 3>{
                                        type_of(t[0].get<std::string>()),
                                        type_of(t[1].get<std::string>()),
                                        type_of(t[2].get<std::string>())});
            CHECK(h.rec(l) == r["rec"][static_cast<std::size_t>(l)].get<std::uint64_t>());
        }
        REQUIRE(r["records"].size() == static_cast<std::size_t>(h.layers() * h.experts()));
        for (const json& x : r["records"]) {
            const int l = x["layer"].get<int>(), e = x["expert"].get<int>();
            CAPTURE(x["name"].get<std::string>());
            CHECK(h.name(l, e) == x["name"].get<std::string>());
            CHECK(h.off(l, e) == x["offset"].get<std::uint64_t>());
            CHECK(h.layout().off(l, e) == x["offset"].get<std::uint64_t>());
            CHECK(
                h.record(l, e) ==
                ttiom::FileRange{0, x["offset"].get<std::uint64_t>(), x["size"].get<std::uint64_t>()});
            CHECK(h.checksum(l, e).hex() == x["checksum"].get<std::string>());
        }
        CHECK(h.layout().file_bytes == r["size"].get<std::uint64_t>());
        CHECK(
            std::vector<std::string>(h.source_files().begin(), h.source_files().end()) ==
            r["source_files"].get<std::vector<std::string>>());
        REQUIRE(h.source_checksums().size() == 4);
        for (std::size_t i = 0; i < 4; ++i) {
            CHECK(h.source_checksums()[i].hex() == r["source_checksums"][i].get<std::string>());
        }
    }

    TEST_CASE("hostpack: every record reads as its ISTA slices, 4096-aligned, and verifies") {
        const HostPack& h = host();
        const ttiom::IstaGguf ista(fixture("model"));
        ttiom::io::AlignedBuffer buf, slice_buf;
        for (int l = 0; l < h.layers(); ++l) {
            for (int e = 0; e < h.experts(); ++e) {
                CAPTURE(h.name(l, e));
                const auto bytes = h.read(h.record(l, e), buf);
                CHECK(reinterpret_cast<std::uintptr_t>(bytes.data()) % 4096 == 0);
                std::vector<std::byte> expected;
                for (const Matrix m : {Matrix::gate, Matrix::up, Matrix::down}) {
                    const auto slice = ista.read(ista.expert_slice(l, m, e), slice_buf);
                    expected.insert(expected.end(), slice.begin(), slice.end());
                }
                REQUIRE(bytes.size() == expected.size());
                CHECK(std::equal(bytes.begin(), bytes.end(), expected.begin()));
                CHECK(h.verify(l, e));
            }
        }
    }

    TEST_CASE("hostpack: host_layout of the real layer types gives example 2 and the seven record sizes") {
        const auto types = real_types();
        const ttiom::HostLayout layout = ttiom::host_layout(types, 384, 5120, 2304);
        const std::uint64_t off = layout.off(39, 383);
        CHECK(off == 149'098'692'608);
        CHECK(off - d == 149'081'915'392);
        CHECK(layout.rec[39] == 9'861'120);
        const auto& m = layout.matrix_bytes[39];
        CHECK(off + m[0] == 149'101'733'888);
        CHECK(off + m[0] + m[1] == 149'104'775'168);
        CHECK(off + m[0] + m[1] + m[2] == 149'108'553'728);
        CHECK(layout.file_bytes == 149'108'555'776);
        std::set<std::uint64_t> pads;
        for (const auto rec : layout.rec) {
            pads.insert((rec + 4095) / 4096 * 4096);
        }
        CHECK(
            pads ==
            std::set<std::uint64_t>{9'125'888, 9'494'528, 9'863'168, 10'231'808, 10'600'448, 10'969'088, 11'337'728});
    }

    TEST_CASE("hostpack: host_layout refuses gate and up of two types and a type outside the four, naming the layer") {
        std::vector<std::array<Type, 3>> types{{Type::IQ2_XXS, Type::IQ2_XXS, Type::IQ2_XS}};
        types.push_back({Type::IQ2_XS, Type::IQ2_S, Type::IQ2_S});
        CHECK_THROWS_WITH_AS(
            ttiom::host_layout(types, 2, 256, 256),
            "layer 1: gate IQ2_XS and up IQ2_S differ in type",
            std::invalid_argument);
        types[1] = {Type::IQ2_XS, Type::IQ2_XS, Type::Q8_0};
        CHECK_THROWS_WITH_AS(
            ttiom::host_layout(types, 2, 256, 256),
            "layer 1 down: type 8, not IQ2_XXS, IQ2_XS, IQ2_S or IQ3_XXS",
            std::invalid_argument);
    }

    TEST_CASE("hostpack: out-of-range indices throw and references survive a move") {
        const HostPack& h = host();
        CHECK_THROWS_AS((void)h.record(-1, 0), std::out_of_range);
        CHECK_THROWS_AS((void)h.record(h.layers(), 0), std::out_of_range);
        CHECK_THROWS_AS((void)h.record(0, h.experts()), std::out_of_range);
        CHECK_THROWS_AS((void)h.layout().off(0, h.experts()), std::out_of_range);
        CHECK_THROWS_AS((void)h.reader(1), std::out_of_range);
        CHECK(h.reader(0).path() == host_path());

        auto first = HostPack::open(host_path(), device_pack(), hidden(), intermediate());
        const auto* name = &first.name(0, 1);
        const auto* layout = &first.layout();
        const HostPack moved(std::move(first));
        CHECK(&moved.name(0, 1) == name);
        CHECK(&moved.layout() == layout);
    }

    TEST_CASE("hostpack: variants throw LoadError naming the file and the item") {
        const auto& variants = host_record()["variants"];
        REQUIRE(variants.size() == 19);
        for (const auto& [name, variant] : variants.items()) {
            SUBCASE(name.c_str()) {
                const auto path = fixture(variant["file"].get<std::string>());
                const auto pack = DevicePack::open(fixture(variant["pack"].get<std::string>()));
                const auto h = variant["hidden"].get<std::uint32_t>(), i = variant["intermediate"].get<std::uint32_t>();
                if (variant["opens"].get<bool>()) {
                    CHECK(HostPack::open(path, pack, h, i).layers() == pack.layers());
                } else {
                    try {
                        (void)HostPack::open(path, pack, h, i);
                        FAIL_CHECK("opened");
                    } catch (const ttiom::LoadError& e) {
                        const std::string what = e.what();
                        CAPTURE(what);
                        CHECK(what.find(path.string()) != std::string::npos);
                        CHECK(what.find(variant["message"].get<std::string>()) != std::string::npos);
                    }
                }
            }
        }
    }
}

// The real Model Directory's Host Pack: open, example 2, and 8 records against their ISTA slices. Reads ~16 MiB of
// headers and ~80 MB of records and slices, writes nothing.
TEST_SUITE("model") {
    TEST_CASE("hostpack:model the real Host Pack opens, gives example 2 and its records are their ISTA slices") {
        const auto dir = ttiom::test::require_path("TTIOM_MODEL_DIR");
        const ttiom::ModelDir model = ttiom::ModelDir::open(dir);
        if (!model.has_host_pack()) {
            std::cerr << "skipped: " << (dir / "manifest.json").string() << " lists no host-pack.gguf\n";
            std::exit(77);
        }
        const HostPack& h = model.host_pack();
        CHECK(h.off(39, 383) == 149'098'692'608);
        CHECK(h.layout().file_bytes == 149'108'555'776);
        CHECK(h.reader(0).size() == 149'108'555'776);
        ttiom::io::AlignedBuffer buf, slice_buf;
        for (const int l : {0, 21, 31, 39}) {
            for (const int e : {0, 383}) {
                CAPTURE(h.name(l, e));
                const auto bytes = h.read(h.record(l, e), buf);
                std::vector<std::byte> expected;
                for (const Matrix m : {Matrix::gate, Matrix::up, Matrix::down}) {
                    const auto slice = model.ista().read(model.ista().expert_slice(l, m, e), slice_buf);
                    expected.insert(expected.end(), slice.begin(), slice.end());
                }
                REQUIRE(bytes.size() == expected.size());
                CHECK(std::equal(bytes.begin(), bytes.end(), expected.begin()));
                CHECK(h.verify(l, e));
            }
        }
    }
}
