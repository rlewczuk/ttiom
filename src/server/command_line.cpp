// SPDX-License-Identifier: Apache-2.0

#include "server/command_line.hpp"

#include <string_view>
#include <utility>

namespace ttiom::server {

CommandLine parse_command_line(int argc, char** argv) {
    CommandLine c;
    const std::vector<std::string_view> args(argv + 1, argv + argc);
    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string_view opt = args[i];
        const auto value = [&]() -> std::string {
            if (i + 1 >= args.size()) {
                throw CommandLineError(std::string(opt) + ": needs a value");
            }
            return std::string(args[++i]);
        };
        if (opt == "--help") {
            c.help = true;
        } else if (opt == "--version") {
            c.version = true;
        } else if (opt == "--print-config") {
            c.print_config = true;
        } else if (opt == "--config") {
            if (c.config_file) {
                throw CommandLineError("--config: given twice");
            }
            c.config_file = value();
        } else if (opt == "--set") {
            std::string kv = value();
            if (kv.find('=') == std::string::npos) {
                throw CommandLineError("--set " + kv + ": takes KEY=VALUE");
            }
            c.sets.push_back(std::move(kv));
        } else if (opt.starts_with("-")) {
            throw CommandLineError(std::string(opt) + ": unknown option (see --help)");
        } else {
            throw CommandLineError(std::string(opt) + ": unexpected argument (see --help)");
        }
    }
    return c;
}

Config build_config(const CommandLine& command_line, const ConfigOptions& options) {
    Config c(options);
    if (command_line.config_file) {
        c.load_file(*command_line.config_file);
    }
    for (const auto& s : command_line.sets) {
        c.apply_set(s);
    }
    c.finish();
    return c;
}

}  // namespace ttiom::server
