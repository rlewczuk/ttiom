// SPDX-License-Identifier: Apache-2.0

// RUNTIME on the host: ModelArgs' keys of RUNTIME, the embedding gather on the synthetic Device Pack and the
// E0 region plan. Expected bytes come from record.json's offsets, never from the PackTensor under test.

#include <doctest/doctest.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "dense/embedding.hpp"
#include "dense/model_args.hpp"
#include "dense/testing.hpp"
#include "dense_model_config.hpp"
#include "loader_test.hpp"
#include "ttiom/loader/device_pack.hpp"
#include "ttiom/loader/io.hpp"

using ttiom::DevicePack;
using ttiom::dense::Config;
using ttiom::dense::e0_regions;
using ttiom::dense::E0Region;
using ttiom::dense::EmbeddingTable;
using ttiom::dense::ModelArgs;
using ttiom::dense::testing::check_open;
using ttiom::test::dense::kModelConfigJson;
using ttiom::test::loader::fixture;
using ttiom::test::loader::record;

namespace {

const DevicePack& synthetic_pack() {
    static const DevicePack pack = DevicePack::open(fixture("model/device-pack.gguf"));
    return pack;
}

const nlohmann::json& record_tensor(const std::string& name) {
    for (const auto& t : record()["pack"]["tensors"]) {
        if (t["name"] == name) {
            return t;
        }
    }
    throw std::runtime_error("no tensor " + name + " in record.json");
}

}  // namespace

TEST_CASE("ModelArgs parses RUNTIME's keys") {
    const ModelArgs args = ModelArgs::parse(kModelConfigJson);
    CHECK(args.n_activated_experts == 6);
    CHECK(args.route_scale == 1.5);
    CHECK(args.engram_layer_ids == std::vector<int>{1, 14});

    const auto full = nlohmann::json::parse(kModelConfigJson);
    for (const char* key : {"n_activated_experts", "route_scale", "engram_layer_ids"}) {
        CAPTURE(key);
        auto config = full;
        config.erase(key);
        try {
            ModelArgs::parse(config.dump());
            FAIL("no exception");
        } catch (const std::invalid_argument& e) {
            CHECK(std::string(e.what()).find(key) != std::string::npos);
        }
    }
}

TEST_CASE("EmbeddingTable::gather returns each token's row of the Pack") {
    const DevicePack& pack = synthetic_pack();
    const auto& rec = record_tensor("embed.weight");
    const auto vocab = record()["pack"]["vocab"].get<int>();
    const auto width = rec["shape"][2].get<std::size_t>();
    const std::size_t row = width * 2;
    REQUIRE(rec["size"].get<std::size_t>() == static_cast<std::size_t>(vocab) * row);

    const EmbeddingTable table(pack, *pack.find("embed.weight"));
    CHECK(table.vocab() == vocab);
    CHECK(table.width() == static_cast<int>(width));

    const std::vector<std::int32_t> tokens{0, 7, vocab - 1, 7, 513};
    std::vector<std::byte> out(tokens.size() * row);
    table.gather(tokens, out);
    ttiom::io::AlignedBuffer buf;
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        CAPTURE(i);
        const ttiom::FileRange range{
            .file = 0, .offset = rec["offset"].get<std::uint64_t>() + tokens[i] * row, .size = row};
        const auto expected = pack.read(range, buf);
        CHECK(std::memcmp(out.data() + i * row, expected.data(), row) == 0);
    }

    CHECK_THROWS_AS(table.gather(std::vector<std::int32_t>{vocab}, std::span(out).first(row)), std::out_of_range);
    CHECK_THROWS_AS(table.gather(std::vector<std::int32_t>{-1}, std::span(out).first(row)), std::out_of_range);
    CHECK_THROWS_AS(table.gather(tokens, std::span(out).first(row)), std::out_of_range);
}

TEST_CASE("The E0 region plan zeroes the rows that turned into padding") {
    CHECK(e0_regions(16, 1) == std::vector<E0Region>{{0, 1, false}, {1, 15, true}});
    CHECK(e0_regions(1, 16) == std::vector<E0Region>{{0, 16, false}});
    CHECK(e0_regions(20, 20) == std::vector<E0Region>{{0, 20, false}});
    CHECK(e0_regions(0, 1) == std::vector<E0Region>{{0, 1, false}});
}

TEST_CASE("open's first check refuses a Config or a model DENSE does not run") {
    const ModelArgs args = ModelArgs::parse(kModelConfigJson);
    CHECK_NOTHROW(check_open(Config{}, args));
    CHECK_NOTHROW(check_open(Config{.context_length = 1, .chunk_tokens = 32}, args));
    for (const Config& c : {
             Config{.chunk_tokens = 48},
             Config{.chunk_tokens = 0},
             Config{.chunk_tokens = 16},
             Config{.context_length = 0},
             Config{.context_length = 131'073},
         }) {
        CAPTURE(c.context_length);
        CAPTURE(c.chunk_tokens);
        CHECK_THROWS_AS(check_open(c, args), std::invalid_argument);
    }
    ModelArgs layers = args;
    layers.n_layers = 39;
    CHECK_THROWS_AS(check_open(Config{}, layers), std::invalid_argument);
    ModelArgs dim = args;
    dim.dim = 4096;
    CHECK_THROWS_AS(check_open(Config{}, dim), std::invalid_argument);
}
