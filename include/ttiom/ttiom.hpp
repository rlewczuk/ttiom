#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include <ttnn/device.hpp>

namespace ttiom {

// Owns an open TTNN mesh device; closes it on destruction.
class Device {
public:
    explicit Device(int device_id = 0);
    ~Device();

    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;

    ttnn::MeshDevice& get();

private:
    std::shared_ptr<ttnn::MeshDevice> device_;
};

// Elementwise a + b computed on the device (in BFLOAT16).
// a and b are row-major with rows * cols elements each.
// Throws std::invalid_argument if sizes don't match the shape.
std::vector<float> add(Device& device,
                       std::span<const float> a,
                       std::span<const float> b,
                       std::uint32_t rows,
                       std::uint32_t cols);

}  // namespace ttiom
