// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "server/config.hpp"

namespace ttiom::server {

// A command-line syntax error: exit 2, bad_config; what() names the option.
class CommandLineError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// ttiom-server [--config FILE] [--set KEY=VALUE]... [--print-config] [--version] [--help]
struct CommandLine {
    bool help = false, version = false, print_config = false;
    std::optional<std::filesystem::path> config_file;
    std::vector<std::string> sets;  // in command-line order
};

CommandLine parse_command_line(int argc, char** argv);

// The file, then the sets in command-line order, then finish().
Config build_config(const CommandLine& command_line, const ConfigOptions& options = {});

}  // namespace ttiom::server
