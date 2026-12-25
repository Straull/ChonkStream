// config.h - nc.toml: the configuration file of nc, with named profiles.
//
// A small TOML subset (no third-party parser): `key = "string" | 'literal' | integer | float | true | false |
// ["array", "of", "strings"]`, `[table]` headers, `# comments`. Anything else is an error with its line number.
// Keys are the long option names without "--". Tables: top level (every command), [serve] [run] [bench] (that command
// only), [profile.NAME] and [profile.NAME.serve|run|bench]. `default-profile = "NAME"` is allowed at top level only.
// Precedence: command line > profile command table > profile > command table > top level > built-in default.
// parse_args (main.cpp) merges the file into Args::kv for the keys the command line did not give.
#pragma once
#include <map>
#include <set>
#include <string>
#include <vector>

namespace nc {
namespace config {

struct Value {
    enum Kind { STR, INT, FLOAT, BOOL, ARRAY } kind = STR;
    std::string text;                 // STR: the string; INT / FLOAT: as written; BOOL: "true" / "false"
    std::vector<std::string> items;   // ARRAY
    int line = 0;
};
struct Doc {
    std::map<std::string, std::map<std::string, Value>> tables;   // "" = top level, "serve", "profile.daily.run", ...
    std::map<std::string, int> table_line;                        // the line of each [table] header
};

// Parses the text of a file. Returns "" or "line N: message".
std::string parse(const std::string& text, Doc& out);

// The option names the parser accepts (valued options take a value, flags none).
struct Options { std::set<std::string> valued, flags; };

// One effective option: its value as Args::kv holds it and where it came from: "cli", "profile:NAME", "file", "default".
struct Entry { std::string value, source; };

// Merges a parsed file under the command line options `cli` for command `cmd` with profile `profile` ("" = the file's
// default-profile, if any). Fills `out` (option -> entry, the command line included) and `used_profile`. Returns "" or
// an error message (unknown key, wrong type, unknown profile, ...).
std::string resolve(const Doc& doc, const std::string& file_label, const std::string& cmd, const std::string& profile,
                    const std::map<std::string, std::string>& cli, const Options& opts,
                    std::map<std::string, Entry>& out, std::string& used_profile);

// The folder nc.toml and data\ live in: the folder of nc.exe, or its parent when that folder is named "build".
std::string root_dir();

// parse_args' entry point: reads --config (default <root>\nc.toml when it exists; "off" = none) and --profile from `kv`
// (the command line), merges the file into kv and remembers what it did for `nc config show` and /health. Returns ""
// or an error message for the caller to report.
std::string apply(const std::string& cmd, std::map<std::string, std::string>& kv, const Options& opts);

// Was this option given on the command line (and not by the file)? After apply().
bool on_command_line(const std::string& key);
// What apply() found: the file in use ("" = none) and the profile ("" = none).
const std::string& file_path();
const std::string& profile_name();
// {"file":"nc.toml","profile":"daily"} (file name only; null members when there is none): /health and the run report.
std::string json_object();

// `nc config [show] [run|serve|bench]` (registered as the hook command "config"). Returns the exit code.
int command(const std::map<std::string, std::string>& kv);

} // namespace config
} // namespace nc
