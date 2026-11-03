// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "ttiom/loader/checksum.hpp"
#include "ttiom/loader/gguf.hpp"
#include "ttiom/loader/io.hpp"

namespace tt::tt_metal {
enum class DataType;  // <tt-metalium/tensor/tensor_types.hpp>
}  // namespace tt::tt_metal

namespace ttiom {

// The ttiom-pack.tensor.format codes (docs/formats.md § Keys).
enum class TensixFormat : std::uint8_t { bf16 = 0, fp32 = 1, bfp8_b = 2, bfp4_b = 3 };

// BFLOAT16, FLOAT32, BFLOAT8_B, BFLOAT4_B. Throw std::invalid_argument outside TensixFormat.
tt::tt_metal::DataType to_data_type(TensixFormat format);
std::uint32_t tile_bytes(TensixFormat format);  // 2048, 4096, 1088, 576

// The ttiom-pack.tensor.orientation codes (docs/formats.md § Layout).
enum class Orientation : std::uint8_t { nk = 0, kn = 1 };

struct Layout {
    Orientation orientation;
    std::uint8_t tile_h, tile_w, face_h, face_w;  // 32, 32, 16, 16, or 0, 0, 0, 0 for row-major
    bool row_major() const { return tile_h == 0; }
    bool operator==(const Layout&) const = default;
};

// Element i of the Pack's per-tensor arrays, with tensor info i's payload range.
struct PackTensor {
    std::string name;
    TensixFormat format;
    std::vector<std::uint32_t> shape, padded_shape;  // always {B, R, C}
    Layout layout;
    FileRange bytes;  // file 0; the payload only, without the alignment padding
    std::string source;
    std::uint16_t source_file;  // index into ttiom-pack.source.files
    Checksum checksum;
};

// One Routed Expert's three adjacent matrices.
struct PackExpert {
    FileRange bytes;                     // gate's start to down's payload end
    std::array<PackTensor, 3> matrices;  // gate, up, down
};

// The Device Pack, device-pack.gguf (docs/formats.md § Device Pack). Move-only;
// immutable and thread-safe after open. References it hands out survive a move.
class DevicePack {
public:
    // Reads the header, never a payload, and checks quick check step 3 for the
    // Pack, except the manifest's parts. Throws LoadError naming the path and the
    // failing key or tensor.
    static DevicePack open(const std::filesystem::path& path);

    DevicePack(DevicePack&&) noexcept;
    DevicePack& operator=(DevicePack&&) noexcept;
    ~DevicePack();

    const gguf::Reader& metadata() const;
    int layers() const;                                   // ttiom-pack.expert.layers
    int experts() const;                                  // ttiom-pack.expert.count
    std::span<const PackTensor> tensors() const;          // file order
    const PackTensor* find(std::string_view name) const;  // nullptr if absent
    // Throws std::out_of_range outside [0, layers()) x [0, experts()).
    const PackExpert& expert(int layer, int expert) const;
    const io::DirectReader& reader(std::uint32_t file) const;  // file 0 only, else std::out_of_range
    // The range's bytes as stored, inside buf; they start 4096-aligned for a payload.
    std::span<const std::byte> read(const FileRange& range, io::AlignedBuffer& buf) const;
    // The payload's pieced checksum equals the header's, read from the file.
    bool verify(const PackTensor& tensor) const;
    // The same over bytes already read: false when their size differs.
    bool verify(const PackTensor& tensor, std::span<const std::byte> bytes) const;

private:
    struct State;
    explicit DevicePack(std::unique_ptr<State> state);
    std::unique_ptr<State> state_;
};

}  // namespace ttiom
