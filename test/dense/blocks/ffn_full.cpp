// SPDX-License-Identifier: Apache-2.0

// dense_ffn_full (long): FFN's default checks (ffn_checks.hpp) on dense-fast's 9 layers, the _full default: golden
// s2 and c1 at layers 0, 20 and 39 over every dense-fast schedule, and the padding rows at every real layer from 1
// on, so layer 14's Engram add and layer 39's ffn_add in segment H are covered.

#include <doctest/doctest.h>

#include <chrono>
#include <iostream>

#include "ffn_checks.hpp"
#include "fixture.hpp"

using namespace ttiom::test::dense;

namespace {

// Prints the case's time on scope exit.
class Timed {
public:
    explicit Timed(const char* what) : what_(what), start_(std::chrono::steady_clock::now()) {}
    ~Timed() {
        const std::chrono::duration<double> took = std::chrono::steady_clock::now() - start_;
        std::clog << what_ << ": " << took.count() << " s\n";
    }
    Timed(const Timed&) = delete;
    Timed& operator=(const Timed&) = delete;

private:
    const char* what_;
    std::chrono::steady_clock::time_point start_;
};

}  // namespace

TEST_SUITE("ffn") {
    TEST_CASE("FFN full: golden s2 and c1 at 0, 20 and 39") {
        BlocksCase c;
        const Timed t("FFN full: golden");
        for (const Golden* g : {&c->s2, &c->c1}) {
            for (const int layer : {0, 20, 39}) {
                CAPTURE(g->set());
                CAPTURE(layer);
                check_golden(*c, *g, layer, schedules_of(g->set()));
            }
        }
    }

    TEST_CASE("FFN full: padding rows") {
        BlocksCase c;
        const Timed t("FFN full: padding rows");
        check_padding(*c, padding_steps(c->s2), padding_layers(*c));
    }
}
