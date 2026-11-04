// SPDX-License-Identifier: Apache-2.0
#pragma once

// Per-case times (docs/TESTING_MANUAL.md § Measuring): while TTIOM_TEST_TIMES names a
// file, every test case that runs appends "<seconds>\t<ctest name>\t<case>" to it, the
// ctest name coming from TTIOM_TEST_NAME (set by cmake/ttiom-test-guard.sh). Include
// this once per executable, in the file that implements doctest's main.

#include <doctest/doctest.h>

#include <cstdio>
#include <cstdlib>
#include <string>

namespace ttiom::test {

struct TestTimes : doctest::IReporter {
    explicit TestTimes(const doctest::ContextOptions&) {}

    void test_case_start(const doctest::TestCaseData& in) override { current_ = &in; }

    void test_case_end(const doctest::CurrentTestCaseStats& in) override {
        if (path_.empty() || current_ == nullptr) {
            return;
        }
        if (std::FILE* file = std::fopen(path_.c_str(), "a")) {
            std::fprintf(file, "%.3f\t%s\t%s\n", in.seconds, name_.c_str(), current_->m_name);
            std::fclose(file);
        }
    }

    void report_query(const doctest::QueryData&) override {}
    void test_run_start() override {}
    void test_run_end(const doctest::TestRunStats&) override {}
    void test_case_reenter(const doctest::TestCaseData&) override {}
    void test_case_exception(const doctest::TestCaseException&) override {}
    void subcase_start(const doctest::SubcaseSignature&) override {}
    void subcase_end() override {}
    void log_assert(const doctest::AssertData&) override {}
    void log_message(const doctest::MessageData&) override {}
    void test_case_skipped(const doctest::TestCaseData&) override {}

private:
    static std::string env(const char* name) {
        const char* value = std::getenv(name);
        return value != nullptr ? value : "";
    }

    std::string path_ = env("TTIOM_TEST_TIMES");
    std::string name_ = env("TTIOM_TEST_NAME");
    const doctest::TestCaseData* current_ = nullptr;
};

}  // namespace ttiom::test

REGISTER_LISTENER("ttiom_test_times", 1, ttiom::test::TestTimes);
