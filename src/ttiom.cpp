#include "ttiom/ttiom.hpp"

#include <array>
#include <stdexcept>

#include <ttnn/operations/eltwise/binary/binary.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/types.hpp>

namespace ttiom {

Device::Device(int device_id)
    : device_(ttnn::open_mesh_device(device_id)) {}

Device::~Device() {
    if (device_) {
        ttnn::close_device(*device_);
    }
}

ttnn::MeshDevice& Device::get() { return *device_; }

std::vector<float> add(Device& device,
                       std::span<const float> a,
                       std::span<const float> b,
                       std::uint32_t rows,
                       std::uint32_t cols) {
    const std::size_t n = static_cast<std::size_t>(rows) * cols;
    if (a.size() != n || b.size() != n) {
        throw std::invalid_argument(
                "ttiom::add: input sizes do not match rows * cols");
    }

    const ttnn::Shape shape(std::array<std::uint32_t, 2>{rows, cols});
    const tt::tt_metal::TensorSpec spec(
            shape,
            tt::tt_metal::TensorLayout(
                    ttnn::DataType::BFLOAT16,
                    tt::tt_metal::PageConfig(ttnn::Layout::TILE),
                    tt::tt_metal::MemoryConfig{}));

    auto* mesh = &device.get();
    const auto ta = ttnn::Tensor::from_vector(
            std::vector<float>(a.begin(), a.end()), spec, mesh);
    const auto tb = ttnn::Tensor::from_vector(
            std::vector<float>(b.begin(), b.end()), spec, mesh);

    const auto result = ttnn::add(ta, tb);
    return result.to_vector<float>();
}

}  // namespace ttiom
