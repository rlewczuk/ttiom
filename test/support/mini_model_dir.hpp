// SPDX-License-Identifier: Apache-2.0

#pragma once

// The mini Model Directory of the ctest fixture convert_mini_dir (its build directory, TTIOM_CONVERT_MINI_DIR in the
// test target): its shape, and a copy without the Host Pack. Header only; the target links libttiom.

#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>

#include "ttiom/loader/model_dir.hpp"

namespace ttiom::test::mini {

inline nlohmann::json read_json(const std::filesystem::path& path) {
    std::ifstream f(path);
    if (!f) {
        throw std::runtime_error(path.string() + ": cannot open; run the convert_mini_dir test");
    }
    return nlohmann::json::parse(f);
}

// mini: the fixture's directory (TTIOM_CONVERT_MINI_DIR); the Model Directory is mini / "model".
inline ModelShape shape(const std::filesystem::path& mini) {
    const nlohmann::json s = read_json(mini / "model_shape.json");
    return {
        .layers = s["layers"].get<int>(),
        .experts = s["experts"].get<int>(),
        .hidden = s["hidden"].get<std::uint32_t>(),
        .intermediate = s["intermediate"].get<std::uint32_t>(),
        .ista_tensors = s["ista_tensors"].get<std::uint32_t>()};
}

// The mini directory without the Host Pack: symlinks to its files under TMPDIR, the manifest without the entry.
// Removed on destruction; only the manifest's KiB are written.
struct NoHostPackDir {
    std::filesystem::path dir;
    explicit NoHostPackDir(const std::filesystem::path& mini, const std::string& tag = "hostform-mini") :
        dir(std::filesystem::temp_directory_path() / ("ttiom-" + tag + "-" + std::to_string(::getpid()))) {
        namespace fs = std::filesystem;
        fs::remove_all(dir);
        fs::create_directories(dir);
        const fs::path src = mini / "model";
        for (const auto& entry : fs::directory_iterator(src)) {
            const auto name = entry.path().filename();
            if (name != "manifest.json" && name != "host-pack.gguf") {
                fs::create_symlink(fs::absolute(entry.path()), dir / name);
            }
        }
        nlohmann::json m = read_json(src / "manifest.json");
        nlohmann::json& files = m["files"];
        files.erase(
            std::remove_if(
                files.begin(), files.end(), [](const nlohmann::json& f) { return f["name"] == "host-pack.gguf"; }),
            files.end());
        std::ofstream(dir / "manifest.json") << m.dump(2);
    }
    ~NoHostPackDir() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
    NoHostPackDir(const NoHostPackDir&) = delete;
    NoHostPackDir& operator=(const NoHostPackDir&) = delete;
};

}  // namespace ttiom::test::mini
