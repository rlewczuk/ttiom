// SPDX-License-Identifier: Apache-2.0

#include "device_fixture.hpp"

#include <doctest/doctest.h>

#include <memory>

#include "ttiom/dense/device.hpp"

namespace ttiom::test::dense {

namespace {

std::shared_ptr<ttnn::MeshDevice> opened;

// Closes the device once after the run. It sits in this file so that the static library links it
// into every binary that calls device().
struct CloseDeviceAtRunEnd : doctest::IReporter {
    explicit CloseDeviceAtRunEnd(const doctest::ContextOptions&) {}
    void report_query(const doctest::QueryData&) override {}
    void test_run_start() override {}
    void test_run_end(const doctest::TestRunStats&) override { opened.reset(); }
    void test_case_start(const doctest::TestCaseData&) override {}
    void test_case_reenter(const doctest::TestCaseData&) override {}
    void test_case_end(const doctest::CurrentTestCaseStats&) override {}
    void test_case_exception(const doctest::TestCaseException&) override {}
    void subcase_start(const doctest::SubcaseSignature&) override {}
    void subcase_end() override {}
    void log_assert(const doctest::AssertData&) override {}
    void log_message(const doctest::MessageData&) override {}
    void test_case_skipped(const doctest::TestCaseData&) override {}
};

DOCTEST_REGISTER_LISTENER("ttiom_close_device", 1, CloseDeviceAtRunEnd);

}  // namespace

ttnn::MeshDevice& device() {
    if (!opened) {
        opened = ttiom::dense::open_device(ttiom::dense::DeviceConfig{});
    }
    return *opened;
}

}  // namespace ttiom::test::dense
