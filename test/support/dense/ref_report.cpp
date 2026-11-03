// SPDX-License-Identifier: Apache-2.0

#include "ref_report.hpp"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "golden.hpp"

namespace ttiom::test::dense {

namespace {

// REF's report run (docs/REFDATA.md § Noise floor).
constexpr const char* kReportDir = "ref-0ebe2be93af7ceb32af461234dfa48ce35aa7a24";

std::string phase_key(std::optional<int> decode_step) {
    if (!decode_step) {
        return "prefill";
    }
    char key[32];
    std::snprintf(key, sizeof key, "decode/%02d", *decode_step);
    return key;
}

std::string layer_key(int layer) { return layer == kTop ? "top" : std::to_string(layer); }

std::optional<RefPoint> float_point(const nlohmann::json* entry) {
    if (entry == nullptr || !entry->is_object() || !entry->contains("rel_l2")) {
        return std::nullopt;
    }
    return RefPoint{
        entry->at("rel_l2").get<double>(), entry->at("max_abs").get<double>(), entry->at("identical").get<double>()};
}

// report[k0][k1]...: nullptr where a key is missing.
const nlohmann::json* find(const nlohmann::json& j, std::initializer_list<std::string> keys) {
    const nlohmann::json* at = &j;
    for (const std::string& k : keys) {
        if (!at->is_object() || !at->contains(k)) {
            return nullptr;
        }
        at = &at->at(k);
    }
    return at;
}

}  // namespace

std::optional<RefReport> RefReport::open(std::string_view set, std::string_view mode) {
    const auto path = refdata_dir() / "reports" / kReportDir / (std::string(mode) + "-" + std::string(set) + ".json");
    if (!std::filesystem::is_regular_file(path)) {
        return std::nullopt;
    }
    std::ifstream in(path);
    try {
        return RefReport(nlohmann::json::parse(in));
    } catch (const nlohmann::json::exception& e) {
        throw std::runtime_error(path.string() + ": " + e.what());
    }
}

std::optional<RefPoint> RefReport::point(std::optional<int> decode_step, int layer, std::string_view point) const {
    return float_point(find(report_, {"points", phase_key(decode_step), layer_key(layer), std::string(point)}));
}

std::optional<RefPoint> RefReport::decode_max(int layer, std::string_view point) const {
    std::optional<RefPoint> worst;
    const auto* points = find(report_, {"points"});
    if (points == nullptr) {
        return worst;
    }
    for (const auto& [phase, layers] : points->items()) {
        if (phase.rfind("decode/", 0) != 0) {
            continue;
        }
        const auto p = float_point(find(layers, {layer_key(layer), std::string(point)}));
        if (p && (!worst || p->rel_l2 > worst->rel_l2)) {
            worst = p;
        }
    }
    return worst;
}

std::optional<RefLogits> RefReport::logits(bool decode) const {
    const auto& run = report_.at("run");
    const auto& rows = run.at("logits_rows");
    const auto prefill_n =
        static_cast<std::size_t>(rows.is_null() ? run.at("n_tokens").get<std::int64_t>() : rows.get<std::int64_t>());
    const auto kl = report_.at("positions").at("kl").get<std::vector<double>>();
    const auto top1 = report_.at("positions").at("top1").get<std::vector<double>>();
    const std::size_t begin = decode ? std::min(prefill_n, kl.size()) : 0;
    const std::size_t end = decode ? kl.size() : std::min(prefill_n, kl.size());
    if (begin == end) {
        return std::nullopt;
    }
    RefLogits out{static_cast<std::int64_t>(end - begin), 0, 0, 0};
    for (std::size_t i = begin; i < end; ++i) {
        out.mean_kl += kl[i];
        out.max_kl = std::max(out.max_kl, kl[i]);
        out.top1 += top1.at(i);
    }
    out.mean_kl /= static_cast<double>(out.positions);
    out.top1 /= static_cast<double>(out.positions);
    return out;
}

std::optional<SetStats> RefReport::sets(std::string_view point, int layer) const {
    const auto* entry = find(report_, {"sets", std::string(point), layer_key(layer)});
    if (entry == nullptr) {
        return std::nullopt;
    }
    return SetStats{
        entry->at("rows").get<std::int64_t>(),
        entry->at("unequal").get<std::int64_t>(),
        entry->at("untied").get<std::int64_t>(),
        entry->value("gap", 0.0)};
}

std::string report_line(std::string_view what, const Metrics& device, const std::optional<RefPoint>& ref) {
    char buf[256];
    std::snprintf(
        buf, sizeof buf, ": rel_l2 %.3e max_abs %.3e pcc %.6f | REF", device.rel_l2, device.max_abs, device.pcc);
    std::string out = std::string(what) + buf;
    if (!ref) {
        return out + " —";
    }
    std::snprintf(buf, sizeof buf, " rel_l2 %.3e max_abs %.3e", ref->rel_l2, ref->max_abs);
    return out + buf;
}

}  // namespace ttiom::test::dense
