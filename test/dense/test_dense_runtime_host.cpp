// SPDX-License-Identifier: Apache-2.0

// RUNTIME on the host: ModelArgs' keys of RUNTIME, the embedding gather on the synthetic Device Pack, the
// E0 region plan and BLOCKS-ENTRY's per-layer choice of real or identity stages. Expected bytes come from
// record.json's offsets, never from the PackTensor under test.

#include <doctest/doctest.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "dense/embedding.hpp"
#include "dense/model_args.hpp"
#include "dense/stages/layer_stages.hpp"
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
using ttiom::dense::LayerStages;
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

TEST_CASE("ModelArgs parses RUNTIME's, FFN's and HC's keys") {
    const ModelArgs args = ModelArgs::parse(kModelConfigJson);
    CHECK(args.n_activated_experts == 6);
    CHECK(args.route_scale == 1.5);
    CHECK(args.engram_layer_ids == std::vector<int>{1, 14});
    CHECK(args.n_routed_experts == 384);
    CHECK(args.moe_inter_dim == 2304);
    CHECK(args.swiglu_limit == 10.0);
    CHECK(args.norm_eps == 1e-20);
    CHECK(args.hc_eps == 1e-6);
    CHECK(args.hc_mult == 4);
    CHECK(args.hc_sinkhorn_iters == 20);

    const auto full = nlohmann::json::parse(kModelConfigJson);
    for (const char* key :
         {"n_activated_experts",
          "route_scale",
          "engram_layer_ids",
          "n_routed_experts",
          "moe_inter_dim",
          "swiglu_limit",
          "norm_eps",
          "hc_eps",
          "hc_mult",
          "hc_sinkhorn_iters"}) {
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
    for (const int chunk : {32, 224, 256, 512, 1'024, 4'096}) {
        CAPTURE(chunk);
        CHECK_NOTHROW(check_open(Config{.context_length = 1, .chunk_tokens = chunk}, args));
    }
    for (const Config& c : {
             Config{.chunk_tokens = 48},
             Config{.chunk_tokens = 288},  // over 256 rows: whole 256-row indexer blocks only
             Config{.chunk_tokens = 1'056},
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

TEST_CASE("open's first check: sessions outside [1, 32] throw, 2 to 32 throw logic_error until KV") {
    const ModelArgs args = ModelArgs::parse(kModelConfigJson);
    CHECK(Config{}.sessions == 1);
    CHECK_NOTHROW(check_open(Config{.sessions = 1}, args));
    for (const int sessions : {0, -1, 33}) {
        CAPTURE(sessions);
        CHECK_THROWS_AS(check_open(Config{.sessions = sessions}, args), std::invalid_argument);
    }
    // std::invalid_argument is a std::logic_error too: the guard must throw the base class itself.
    const auto thrown = [&](int sessions) -> std::string {
        try {
            check_open(Config{.sessions = sessions}, args);
        } catch (const std::invalid_argument&) {
            return "invalid_argument";
        } catch (const std::logic_error&) {
            return "logic_error";
        }
        return "nothing";
    };
    CHECK(thrown(2) == "logic_error");
    CHECK(thrown(32) == "logic_error");
}

namespace {

// What the fakes saw: per (layer, real), the calls of the eleven kinds; layer -1 is the head.
using Calls = std::map<std::pair<int, bool>, std::multiset<std::string>>;

struct FakeStage : ttiom::dense::Stage {
    FakeStage(Calls& calls, const char* kind, bool real) : calls(calls), kind(kind), real(real) {}
    void run(int layer) override { calls[{layer, real}].insert(kind); }
    Calls& calls;
    const char* kind;
    bool real;
};

struct FakeRouter : ttiom::dense::RouterStage {
    FakeRouter(Calls& calls, bool real) : calls(calls), real(real) {}
    void run(int layer) override { calls[{layer, real}].insert("router"); }
    void pick(int layer, std::span<const float>, int, std::span<std::int32_t>, std::span<float>) override {
        calls[{layer, real}].insert("pick");
    }
    Calls& calls;
    bool real;
};

struct FakeHead : ttiom::dense::HeadStage {
    FakeHead(Calls& calls, bool real) : calls(calls), real(real) {}
    void run(int) override { calls[{-1, real}].insert("head"); }
    std::span<const float> logits(const ttiom::dense::Step&) override {
        calls[{-1, real}].insert("logits");
        return {};
    }
    void sample(
        std::span<const ttiom::dense::RowSample>, const ttiom::dense::SampleReads&, std::span<std::int32_t>) override {
        calls[{-1, real}].insert("sample");
    }
    Calls& calls;
    bool real;
};

ttiom::dense::StageSet fakes(Calls& calls, bool real) {
    return {
        .ffn_add = std::make_unique<FakeStage>(calls, "ffn_add", real),
        .ffn_hc_post = std::make_unique<FakeStage>(calls, "ffn_hc_post", real),
        .hc_attn = std::make_unique<FakeStage>(calls, "hc_attn", real),
        .attention = std::make_unique<FakeStage>(calls, "attention", real),
        .hc_ffn = std::make_unique<FakeStage>(calls, "hc_ffn", real),
        .router = std::make_unique<FakeRouter>(calls, real),
        .shared_expert = std::make_unique<FakeStage>(calls, "shared_expert", real),
        .head = std::make_unique<FakeHead>(calls, real)};
}

// Every call RUNTIME makes, through the stages' accessors: per layer the eight stage calls, then the head's three.
Calls drive(bool has_top, const std::set<int>& weighted, bool identity_stages) {
    Calls calls;
    const auto choice =
        ttiom::dense::choose_stages(40, [&](int L) { return weighted.contains(L); }, has_top, identity_stages);
    LayerStages stages(fakes(calls, true), fakes(calls, false), choice);
    std::vector<std::int32_t> picks(6);
    std::vector<float> weights(6);
    for (int L = 0; L < 40; ++L) {
        stages.hc_attn(L).run(L);
        stages.attention(L).run(L);
        stages.hc_ffn(L).run(L);
        stages.router(L).run(L);
        stages.router(L).pick(L, {}, 1, picks, weights);
        stages.shared_expert(L).run(L);
        stages.ffn_add(L).run(L);
        stages.ffn_hc_post(L).run(L);
    }
    const std::vector<std::int32_t> token{0};
    stages.head().run(39);
    stages.head().logits(ttiom::dense::Step{
        .mode = ttiom::dense::Mode::Decode, .tokens = token, .start_pos = 0, .logits = ttiom::dense::Logits::None});
    stages.head().sample({}, ttiom::dense::SampleReads{}, {});
    return calls;
}

const std::multiset<std::string> kLayerCalls{
    "attention", "ffn_add", "ffn_hc_post", "hc_attn", "hc_ffn", "pick", "router", "shared_expert"};
const std::multiset<std::string> kHeadCalls{"head", "logits", "sample"};

// The calls expected: a layer's eight at (L, real) for L in `real`, at (L, identity) otherwise; the head's alike.
Calls expected(const std::set<int>& real, bool real_head) {
    Calls want;
    for (int L = 0; L < 40; ++L) {
        want[{L, real.contains(L)}] = kLayerCalls;
    }
    want[{-1, real_head}] = kHeadCalls;
    return want;
}

}  // namespace

TEST_CASE("identity fallback: real stages exactly where the layer's weights are") {
    SUBCASE("layers 0, 2 and 20 with head and norm") {
        CHECK(drive(true, {0, 2, 20}, false) == expected({0, 2, 20}, true));
    }
    SUBCASE("identity_stages: identity at every layer and the head, weights or not") {
        CHECK(drive(true, {0, 2, 20}, true) == expected({}, false));
    }
    SUBCASE("no head or norm: an identity head") {
        CHECK(drive(false, {0, 2, 20}, false) == expected({0, 2, 20}, false));
    }
}
