// SPDX-License-Identifier: Apache-2.0

#include "selection.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace ttiom::test::dense {

namespace {

// The sets' sizes (their manifests' `prompt`; the golden test checks them).
struct SetSize {
    const char* name;
    std::int64_t n_tokens, n_decode, last_n;
    std::int64_t end() const { return n_tokens + n_decode; }
};
constexpr SetSize kS2{"s2", 200, 4, 0};
constexpr SetSize kC1{"c1", 2000, 32, 0};
constexpr SetSize kCs1{"cs1", 3800, 32, 0};
constexpr SetSize kCs2{"cs2", 15217, 32, 256};
constexpr SetSize kL1{"l1", 17000, 4, 64};
constexpr SetSize kL1Inject{"l1-inject", 17000, 32, 0};
constexpr std::int64_t kLongCompared = 1024;  // l1-inject's last rows with every point
// dense-fast's shape boundaries: odd, so a ratio-2 group spans each one; the Score16 step straddles c1's T.
constexpr std::int64_t kS2DecodeFrom = 196;
constexpr std::int64_t kC1Rows32From = 1967;
constexpr std::int64_t kC1Score16From = 1999;
constexpr std::int64_t kC1DecodeFrom = 2015;

std::vector<int> all_layers() {
    std::vector<int> out(40);
    for (int l = 0; l < 40; ++l) {
        out[static_cast<std::size_t>(l)] = l;
    }
    return out;
}

// Chunk [0, T) + Decode [T, D).
Schedule prefill_decode(const SetSize& s, std::int64_t compare_from) {
    return {{{Shape::Chunk, 0, s.n_tokens}, {Shape::Decode, s.n_tokens, s.end()}}, compare_from};
}

Schedule whole(const SetSize& s, Shape shape) { return {{{shape, 0, s.end()}}, 0}; }

Schedule prefill_only(const SetSize& s) { return {{{Shape::Chunk, 0, s.n_tokens}}, 0}; }

Selection make_fast() {
    const std::vector<int> layers{0, 1, 2, 3, 14, 20, 21, 24, 39};
    return {
        "dense-fast",
        "device",
        {
            {kS2.name,
             kS2.name,
             RefMode::PerLayer,
             layers,
             {prefill_only(kS2),
              {{{Shape::Rows32, 0, kS2DecodeFrom}, {Shape::Decode, kS2DecodeFrom, kS2.end()}}, 0},
              whole(kS2, Shape::Score16)},
             true},
            {kC1.name,
             kC1.name,
             RefMode::PerLayer,
             layers,
             {prefill_only(kC1),
              {{{Shape::Chunk, 0, kC1Rows32From},
                {Shape::Rows32, kC1Rows32From, kC1Score16From},
                {Shape::Score16, kC1Score16From, kC1DecodeFrom},
                {Shape::Decode, kC1DecodeFrom, kC1.end()}},
               kC1Rows32From}},
             true},
        },
    };
}

Selection make_full() {
    Selection s{"dense-full", "model", {}};
    for (const SetSize* set : {&kC1, &kCs1}) {
        for (RefMode mode : {RefMode::PerLayer, RefMode::Forced}) {
            s.runs.push_back(
                {set->name,
                 set->name,
                 mode,
                 all_layers(),
                 {prefill_decode(*set, 0), whole(*set, Shape::Rows32), whole(*set, Shape::Score16)},
                 true});
        }
    }
    return s;
}

Selection make_long() {
    const Schedule inject = prefill_decode(kL1Inject, kL1Inject.n_tokens - kLongCompared);
    return {
        "dense-long",
        "model",
        {
            {kL1Inject.name, kCs2.name, RefMode::PerLayer, {2, 3, 8, 14, 20, 21, 24, 39}, {inject}, true},
            {kL1Inject.name, kCs2.name, RefMode::Forced, all_layers(), {inject}, true},
            {kL1.name,
             kCs2.name,
             RefMode::Forced,
             all_layers(),
             {prefill_decode(kL1, kL1.n_tokens - kL1.last_n)},
             false},
            {kCs2.name,
             kCs2.name,
             RefMode::Forced,
             all_layers(),
             {prefill_decode(kCs2, kCs2.n_tokens - kCs2.last_n)},
             false},
        },
    };
}

std::int64_t rows_per_step(Shape shape, int chunk_tokens) {
    switch (shape) {
        case Shape::Chunk: return chunk_tokens;
        case Shape::Rows32: return 32;
        case Shape::Score16: return 16;
        case Shape::Decode: return 1;
    }
    throw std::logic_error("rows_per_step: unknown Shape");
}

}  // namespace

std::string_view name(RefMode mode) { return mode == RefMode::PerLayer ? "per-layer" : "forced"; }

std::vector<PlannedStep> Schedule::steps(int chunk_tokens) const {
    if (chunk_tokens <= 0) {
        throw std::invalid_argument("Schedule::steps: chunk_tokens " + std::to_string(chunk_tokens));
    }
    std::vector<PlannedStep> out;
    for (const Segment& s : segments) {
        const std::int64_t n = rows_per_step(s.shape, chunk_tokens);
        for (std::int64_t p = s.begin; p < s.end; p += n) {
            out.push_back({s.shape, p, std::min(n, s.end - p)});
        }
    }
    return out;
}

Shape Schedule::shape_at(std::int64_t pos) const {
    for (const Segment& s : segments) {
        if (s.begin <= pos && pos < s.end) {
            return s.shape;
        }
    }
    throw std::out_of_range(
        "Schedule::shape_at: position " + std::to_string(pos) + " outside [0, " +
        std::to_string(segments.empty() ? 0 : segments.back().end) + ")");
}

const Selection& dense_fast() {
    static const Selection s = make_fast();
    return s;
}

const Selection& dense_full() {
    static const Selection s = make_full();
    return s;
}

const Selection& dense_long() {
    static const Selection s = make_long();
    return s;
}

const Selection& selection(std::string_view name) {
    for (const Selection* s : {&dense_fast(), &dense_full(), &dense_long()}) {
        if (s->name == name) {
            return *s;
        }
    }
    throw std::runtime_error("no selection " + std::string(name) + "; dense-fast, dense-full or dense-long");
}

}  // namespace ttiom::test::dense
