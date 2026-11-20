// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

// Bytes in, lines out, each capped at max_line_bytes (docs/ENGINE-JSONL.md § Lines and versions, the line limit of
// § Requests). The engine uses it at input.max_line_bytes, the server at 1 MiB.
namespace ttiom::protocol {

struct Line {
    std::string text{};   // without its '\n'; `\r` is kept (parse() treats a lone one as blank)
    bool truncated{};     // text is the first max_line_bytes bytes; the rest up to the newline was skipped
    std::size_t bytes{};  // the line's length without its '\n', whether truncated or not
    bool operator==(const Line&) const = default;
};

class LineSplitter {
public:
    explicit LineSplitter(std::size_t max_line_bytes);
    void push(std::string_view bytes, std::vector<Line>& out);  // appends every line its '\n' completes
    std::optional<Line> finish();                               // at EOF: a last line without '\n', if any bytes
    // The bytes allocated to the line buffer, at most max(max_line_bytes, 30).
    std::size_t capacity() const { return buffer_.capacity(); }

private:
    Line take();

    std::size_t max_;
    std::string buffer_;
    std::size_t bytes_ = 0;  // of the current line, kept or not
};

}  // namespace ttiom::protocol
