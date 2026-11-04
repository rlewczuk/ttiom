// SPDX-License-Identifier: Apache-2.0

// ttiom.convert.bfp against tt-metal's host packer: the convert_bfp_cases fixture
// (python -m ttiom.convert.bfp_cases) writes each case's input, numpy's pages and
// numpy's unpacked values; tt-metal tilizes and packs the same input, and unpacks
// numpy's pages. Pages compare byte for byte, values bit for bit.

#include <doctest/doctest.h>

#include <tt-metalium/bfloat4.hpp>
#include <tt-metalium/bfloat8.hpp>
#include <tt-metalium/tilize_utils.hpp>
#include <tt_stl/span.hpp>

#include <bit>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr std::size_t kTile = 32;
constexpr std::size_t kTileElements = kTile * kTile;

struct Case {
    std::string name;
    std::uint32_t b = 0;
    std::uint32_t r = 0;
    std::uint32_t c = 0;
    std::size_t tiles() const { return std::size_t{b} * (r / kTile) * (c / kTile); }
};

struct Format {
    std::string name;
    std::size_t tile_bytes;
    std::vector<std::uint32_t> (*pack)(const std::vector<float>& tilized);
    std::vector<float> (*unpack)(const std::vector<std::uint32_t>& pages);
};

std::vector<std::uint32_t> pack_bfp8(const std::vector<float>& tilized) {
    return pack_as_bfp8_tiles<float>(ttsl::make_const_span(tilized), false, false);
}
std::vector<std::uint32_t> pack_bfp4(const std::vector<float>& tilized) {
    return pack_as_bfp4_tiles<float>(ttsl::make_const_span(tilized), false, false);
}
std::vector<float> unpack_bfp8(const std::vector<std::uint32_t>& pages) {
    return unpack_bfp8_tiles_into_float_vec(ttsl::make_const_span(pages), false, false);
}
std::vector<float> unpack_bfp4(const std::vector<std::uint32_t>& pages) {
    return unpack_bfp4_tiles_into_float_vec(ttsl::make_const_span(pages), false, false);
}

const Format kBfp8{.name = "bfp8_b", .tile_bytes = 1088, .pack = pack_bfp8, .unpack = unpack_bfp8};
const Format kBfp4{.name = "bfp4_b", .tile_bytes = 576, .pack = pack_bfp4, .unpack = unpack_bfp4};

std::filesystem::path cases_dir() { return TTIOM_CONVERT_BFP_CASES; }

std::vector<unsigned char> read_bytes(const std::filesystem::path& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        throw std::runtime_error(path.string() + ": cannot open; run the convert_bfp_cases test");
    }
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

// Little-endian u32 words; a trailing partial word is dropped (the callers check sizes).
std::vector<std::uint32_t> words_of(const std::vector<unsigned char>& bytes) {
    std::vector<std::uint32_t> words(bytes.size() / 4);
    for (std::size_t i = 0; i < words.size(); ++i) {
        words[i] = std::uint32_t{bytes[4 * i]} | std::uint32_t{bytes[4 * i + 1]} << 8U |
                   std::uint32_t{bytes[4 * i + 2]} << 16U | std::uint32_t{bytes[4 * i + 3]} << 24U;
    }
    return words;
}

std::vector<std::uint32_t> read_words(const std::filesystem::path& path) {
    const auto bytes = read_bytes(path);
    if (bytes.size() % 4 != 0) {
        throw std::runtime_error(path.string() + ": size is not a multiple of 4");
    }
    return words_of(bytes);
}

std::vector<Case> read_index() {
    std::ifstream f(cases_dir() / "index.txt");
    if (!f) {
        throw std::runtime_error(
            (cases_dir() / "index.txt").string() + ": cannot open; run the convert_bfp_cases test");
    }
    std::vector<Case> cases;
    Case c;
    while (f >> c.name >> c.b >> c.r >> c.c) {
        cases.push_back(c);
    }
    return cases;
}

// convert_layout over each of the B row-major R × C matrices, in either direction.
std::vector<float> relayout(const std::vector<float>& in, const Case& c, TensorLayoutType from, TensorLayoutType to) {
    const std::size_t matrix = std::size_t{c.r} * c.c;
    std::vector<float> out;
    out.reserve(in.size());
    for (std::size_t b = 0; b < c.b; ++b) {
        const auto one = ttsl::Span<const float>(in.data() + (b * matrix), matrix);
        const auto converted = convert_layout<float>(one, PhysicalSize{c.r, c.c}, from, to);
        out.insert(out.end(), converted.begin(), converted.end());
    }
    return out;
}

// Logical tile of row-major element `index` of a case.
std::size_t tile_of(const Case& c, std::size_t index) {
    const std::size_t col = index % c.c;
    const std::size_t row = (index / c.c) % c.r;
    const std::size_t b = index / (std::size_t{c.r} * c.c);
    return (b * (c.r / kTile) * (c.c / kTile)) + ((row / kTile) * (c.c / kTile)) + (col / kTile);
}

std::string hex(std::uint32_t value) {
    std::ostringstream s;
    s << "0x" << std::hex << value;
    return s.str();
}

// tt-metal's pages of the case's input against numpy's, and tt-metal's unpacking of
// numpy's pages against numpy's values. Returns the first mismatch, if any.
std::optional<std::string> compare(const Case& c, const Format& fmt) {
    const auto input = read_words(cases_dir() / (c.name + ".f32"));
    if (input.size() != std::size_t{c.b} * c.r * c.c) {
        return "input sizes differ: " + c.name + ".f32 has " + std::to_string(input.size()) + " values, expected " +
               std::to_string(std::size_t{c.b} * c.r * c.c);
    }
    std::vector<float> values(input.size());
    for (std::size_t i = 0; i < input.size(); ++i) {
        values[i] = std::bit_cast<float>(input[i]);
    }
    const auto pages = fmt.pack(relayout(values, c, TensorLayoutType::LIN_ROW_MAJOR, TensorLayoutType::TILED_NFACES));

    const auto numpy_pages = read_bytes(cases_dir() / (c.name + "." + fmt.name));
    if (numpy_pages.size() != c.tiles() * fmt.tile_bytes || pages.size() * 4 != numpy_pages.size()) {
        return "page sizes differ: tt-metal " + std::to_string(pages.size() * 4) + " B, numpy " +
               std::to_string(numpy_pages.size()) + " B, expected " + std::to_string(c.tiles() * fmt.tile_bytes);
    }
    for (std::size_t i = 0; i < numpy_pages.size(); ++i) {
        const auto ours = (pages[i / 4] >> (8 * (i % 4))) & 0xFFU;
        if (ours != numpy_pages[i]) {
            return "pages: tile " + std::to_string(i / fmt.tile_bytes) + " byte " + std::to_string(i % fmt.tile_bytes) +
                   ": tt-metal " + hex(ours) + ", numpy " + hex(numpy_pages[i]);
        }
    }

    const auto unpacked =
        relayout(fmt.unpack(words_of(numpy_pages)), c, TensorLayoutType::TILED_NFACES, TensorLayoutType::LIN_ROW_MAJOR);
    const auto numpy_values = read_words(cases_dir() / (c.name + "." + fmt.name + ".f32"));
    if (unpacked.size() != numpy_values.size() || unpacked.size() != c.tiles() * kTileElements) {
        return "unpacked sizes differ: tt-metal " + std::to_string(unpacked.size()) + ", numpy " +
               std::to_string(numpy_values.size());
    }
    for (std::size_t i = 0; i < unpacked.size(); ++i) {
        const auto ours = std::bit_cast<std::uint32_t>(unpacked[i]);
        if (ours != numpy_values[i]) {
            return "values: tile " + std::to_string(tile_of(c, i)) + " element " + std::to_string(i) + ": tt-metal " +
                   hex(ours) + ", numpy " + hex(numpy_values[i]);
        }
    }
    return std::nullopt;
}

void check_format(const Format& fmt) {
    const auto cases = read_index();
    REQUIRE_FALSE(cases.empty());
    std::size_t total = 0;
    for (const auto& c : cases) {
        INFO("case " << c.name << " " << fmt.name);
        const auto mismatch = compare(c, fmt);
        CHECK_MESSAGE(!mismatch, (mismatch ? *mismatch : std::string()));
        std::cout << "bfp: " << c.name << " " << fmt.name << ": " << c.tiles() << " tiles\n";
        total += c.tiles();
    }
    CHECK(total >= 10'240);
}

}  // namespace

TEST_SUITE("bfp") {
    TEST_CASE("bfp8_b: tt-metal's pages and unpacked values equal numpy's") { check_format(kBfp8); }
    TEST_CASE("bfp4_b: tt-metal's pages and unpacked values equal numpy's") { check_format(kBfp4); }
}
