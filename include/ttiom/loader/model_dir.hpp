// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <nlohmann/json_fwd.hpp>
#include <string_view>

#include "ttiom/loader/coded_pack.hpp"
#include "ttiom/loader/device_pack.hpp"
#include "ttiom/loader/engram_file.hpp"
#include "ttiom/loader/host_pack.hpp"
#include "ttiom/loader/ista.hpp"

namespace ttiom {

struct ModelShape {  // the dimensions every file must have; defaults = docs/formats.md
    int layers = 40;
    int experts = 384;
    std::uint32_t hidden = 5120;
    std::uint32_t intermediate = 2304;
    std::uint32_t ista_tensors = 1008;
};

// The Model Directory (docs/formats.md § Model Directory): its manifest, checked
// at open by the quick check, and the readers of its files. Move-only; immutable
// after open and safe to share across threads. References it hands out survive a move.
class ModelDir {
public:
    // The quick check (docs/formats.md § Quick check); throws LoadError naming the
    // file, and the manifest entry, key or tensor, with the found and expected values.
    static ModelDir open(
        const std::filesystem::path& dir, MapMode host_variants = MapMode::none, const ModelShape& shape = {});

    ModelDir(ModelDir&&) noexcept;
    ModelDir& operator=(ModelDir&&) noexcept;
    ~ModelDir();

    // The full check (docs/formats.md § Full check) against the manifest read at open;
    // throws LoadError at the first mismatch. threads 0 = std::thread::hardware_concurrency().
    // progress(file, done): done in [0, 1], never decreasing per file, exactly one 1.0
    // per listed file when the check passes; calls are serialized.
    void verify_full(
        unsigned threads, const std::function<void(std::string_view file, double done)>& progress = {}) const;

    const nlohmann::json& manifest() const;
    std::filesystem::path shipped_profile() const;  // <dir>/usage-profile.shipped
    std::filesystem::path learned_profile() const;  // <dir>/usage-profile.learned, whether or not it exists
    const DevicePack& device_pack() const;
    // The Coded Pack, opened and checked at open like the Device Pack.
    const CodedPack& coded_pack() const;
    // The Host Pack, opened and checked at open whenever the manifest lists it (docs/formats.md § Manifest).
    bool has_host_pack() const;
    // Throws LoadError "<dir>/host-pack.gguf: not in manifest.json; run ttiom-convert host-pack" without it.
    const HostPack& host_pack() const;
    const IstaGguf& ista() const;
    const EngramFile& engram() const;
    const PackTensor& embedding() const;  // the Pack's embed.weight

private:
    struct State;
    explicit ModelDir(std::unique_ptr<State> state);
    std::unique_ptr<State> state_;
};

}  // namespace ttiom
