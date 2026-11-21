// SPDX-License-Identifier: Apache-2.0

#include "ttiom/protocol/line_splitter.hpp"

#include <algorithm>
#include <cstring>
#include <utility>

namespace ttiom::protocol {

LineSplitter::LineSplitter(std::size_t max_line_bytes) : max_(max_line_bytes) {}

void LineSplitter::push(std::string_view bytes, std::vector<Line>& out) {
    while (!bytes.empty()) {
        const void* nl = std::memchr(bytes.data(), '\n', bytes.size());
        const std::size_t n = nl ? static_cast<std::size_t>(static_cast<const char*>(nl) - bytes.data()) : bytes.size();
        const std::size_t keep = std::min(n, max_ - std::min(max_, buffer_.size()));
        if (keep > 0) {
            const std::size_t need = buffer_.size() + keep;
            if (need > buffer_.capacity()) {
                // Grown into a fresh string: reserve() on a used one may round a request up to twice its capacity.
                std::string grown;
                grown.reserve(std::min(max_, std::max(need, 2 * buffer_.capacity())));
                grown.append(buffer_);
                buffer_.swap(grown);
            }
            buffer_.append(bytes.data(), keep);  // NOLINT(bugprone-suspicious-stringview-data-usage): with its size
        }
        bytes_ += n;
        if (!nl) {
            return;
        }
        out.push_back(take());
        bytes.remove_prefix(n + 1);
    }
}

std::optional<Line> LineSplitter::finish() {
    if (bytes_ == 0) {
        return std::nullopt;
    }
    return take();
}

Line LineSplitter::take() {
    Line line{.text = std::move(buffer_), .truncated = bytes_ > max_, .bytes = bytes_};
    buffer_ = std::string();
    bytes_ = 0;
    return line;
}

}  // namespace ttiom::protocol
