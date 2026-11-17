// SPDX-License-Identifier: Apache-2.0

// mxfp4_matmul's tests. host: the testkit's decode of Coded Form pages against the fixture oracle's values
// (test/ops/mxfp4_fixture.py, written to TTIOM_MXFP4_INPUTS), and make_coded_pages' properties.

#include <doctest/doctest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

#include "coded.hpp"

using namespace ttiom::test::devexp;

namespace {

const std::filesystem::path kInputs = TTIOM_MXFP4_INPUTS;

std::vector<std::byte> read_bytes(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    REQUIRE_MESSAGE(in, "cannot open " << path.string());
    std::vector<char> raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    std::vector<std::byte> out(raw.size());
    std::memcpy(out.data(), raw.data(), raw.size());
    return out;
}

// The magnitude of v over 2^(s - 127) is one of the FP4 magnitudes.
bool fp4_at(float v, int s) {
    const float m = std::ldexp(std::fabs(v), 127 - s);
    for (const float q : {0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F}) {
        if (m == q) {
            return true;
        }
    }
    return false;
}

}  // namespace

TEST_SUITE("host") {
    TEST_CASE("decode_coded equals the oracle's values bitwise") {
        std::ifstream in(kInputs / "cases.json");
        REQUIRE_MESSAGE(in, "cannot open " << (kInputs / "cases.json").string());
        const auto cases = nlohmann::json::parse(in);
        REQUIRE(cases.size() >= 2);
        for (const auto& c : cases) {
            const auto name = c.at("name").get<std::string>();
            const int rows = c.at("rows").get<int>();
            const int cols = c.at("cols").get<int>();
            CAPTURE(name);
            const auto pages = read_bytes(kInputs / (name + ".pages"));
            const auto want = read_bytes(kInputs / (name + ".values"));
            const Matrix w = decode_coded(pages, rows, cols);
            REQUIRE(w.rows == rows);
            REQUIRE(w.cols == cols);
            REQUIRE(w.data->size() * sizeof(float) == want.size());
            CHECK(std::memcmp(w.data->data(), want.data(), want.size()) == 0);
        }
    }

    TEST_CASE("make_coded_pages is deterministic") {
        const auto a = make_coded_pages(64, 128, 7);
        CHECK(a == make_coded_pages(64, 128, 7));
        CHECK(a != make_coded_pages(64, 128, 8));
    }

    TEST_CASE("make_coded_pages holds FP4 values of one scale per block, no -0") {
        constexpr int kRows = 64, kCols = 128;
        const Matrix w = decode_coded(make_coded_pages(kRows, kCols, 11), kRows, kCols);
        int nonzero = 0;
        for (int r = 0; r < kRows; ++r) {
            for (int b = 0; b < kCols / 32; ++b) {
                const float* blk = w.row(r) + std::ptrdiff_t{32} * b;
                bool some_s = false;
                for (int s = 117; s <= 127 && !some_s; ++s) {
                    bool all = true;
                    for (int j = 0; j < 32; ++j) {
                        all = all && fp4_at(blk[j], s);
                    }
                    some_s = all;
                }
                CAPTURE(r);
                CAPTURE(b);
                CHECK(some_s);
                for (int j = 0; j < 32; ++j) {
                    if (blk[j] == 0) {
                        CHECK_FALSE(std::signbit(blk[j]));
                    } else {
                        ++nonzero;
                    }
                }
            }
        }
        CHECK(nonzero > kRows * kCols / 2);
    }

    TEST_CASE("make_coded_pages of a real matrix shape") {
        // gate/up [kInter, kDim]: 5,760 pages, ~6.3 MB in memory
        CHECK(make_coded_pages(kInter, kDim, 1).size() == std::size_t{5760} * 1088);
    }

    TEST_CASE("the size checks throw") {
        const auto pages = make_coded_pages(32, 64, 1);
        REQUIRE(pages.size() == 1088);
        CHECK_THROWS_AS(decode_coded(std::span(pages).first(1087), 32, 64), std::invalid_argument);
        CHECK_THROWS_AS(decode_coded(pages, 48, 64), std::invalid_argument);
        CHECK_THROWS_AS(decode_coded(pages, 32, 96), std::invalid_argument);
        CHECK_THROWS_AS(decode_coded(pages, 0, 64), std::invalid_argument);
        CHECK_THROWS_AS(make_coded_pages(48, 64, 1), std::invalid_argument);
        CHECK_THROWS_AS(make_coded_pages(32, 96, 1), std::invalid_argument);
        CHECK_THROWS_AS(make_coded_pages(0, 64, 1), std::invalid_argument);
    }
}
