// settings.h - <data>\tools.json, the tool settings of nc serve (contract B3), and the lane's process-wide options.
//
// The file is created with the defaults on first use and written atomically (temporary file + MoveFileEx). Every
// tool is off by default: no folder, no web, no program runner. A file that cannot be parsed turns the tools off
// (load_error() says why) until a valid object is stored with PUT /api/tools/settings.
#pragma once
#include <map>
#include <string>
#include <vector>

#include "tjson.h"

namespace nc::tools {

struct Folder {
    std::string name;      // ^[A-Za-z0-9_-]{1,32}$, what the model sees
    std::string path;      // as the user wrote it (absolute)
    bool write = false;
};

struct Settings {
    int version = 1;
    bool enabled = true;
    std::vector<Folder> folders;
    bool web_fetch = false;
    std::vector<std::string> allowed_hosts;   // lower-case host names, allowed in every conversation
    std::map<std::string, std::vector<std::string>> project_hosts;   // project id -> hosts allowed only there
    std::string search_provider = "none";     // none | searxng | mcp
    std::string search_url, search_tool;
    bool exec_powershell = false, exec_python = false;
    // sandbox of the program runners (nc-sandbox): level 0 by default (no network, writes nowhere); scratch_write
    // gives level 1 (writes in the call's own scratch folder, deleted after the run); read_folders lets the program
    // read the folders above (read-only, even the writable ones)
    bool exec_scratch_write = false, exec_read_folders = false;
    int timeout_s = 30, memory_mb = 1024;
    std::vector<std::string> mcp_trusted;
    bool audit_content = true;

    tj::Value to_json() const;
    const Folder* folder(const std::string& name) const;
    bool host_allowed(const std::string& host) const;
    Settings for_project(const std::string& project) const;   // a copy whose allowed_hosts include that project's
};
bool valid_project_id(const std::string& p);                  // ^[A-Za-z0-9_-]{1,64}$

// Reads a settings object. check_folders: every folder path must be an existing directory. Unknown members are
// ignored (and dropped). Returns false with a message on the first invalid member.
bool settings_from_json(const tj::Value& j, Settings& out, std::string& err, bool check_folders);

// ---- process-wide state (thread-safe)
// The data folder (contract 0.6): set_data_dir() before serving; default <root>\data, where <root> is the folder of
// the executable, or its parent when that folder is named "build".
std::string data_dir();
void set_data_dir(const std::string& dir);
std::string default_data_dir();
// --tools on|off (default on; the tools are still opt-in through tools.json)
bool tools_switch();
void set_tools_switch(bool on);

// The current settings (loads or creates tools.json on first use). load_error() is "" when the file is valid.
Settings settings_get();
std::string load_error();
// Validates (folders must exist) and stores. Returns false with a message (nothing is written then).
bool settings_put(const tj::Value& j, Settings& stored, std::string& err);
// Adds a host to web.allowed_hosts (to web.project_hosts of the project when one is given) or a tool to mcp_trusted, and
// stores the file ("allow always").
bool settings_allow_host(const std::string& host, const std::string& project, std::string& err);
bool settings_trust_tool(const std::string& tool, std::string& err);
// Drops the cached copy (the next settings_get() reads the file again). For tests.
void settings_reset_cache();

// ---- small Win32 helpers shared by the tool modules
std::wstring widen(const std::string& s);
std::string narrow(const std::wstring& s);
// Reads a whole file. A backup or a scan may hold it for a moment: tried again for 0.3 s. false: missing (it does not exist), or it
// cannot be read now; then nothing may be concluded from it, and nothing written over it.
bool read_whole_file(const std::string& path, std::string& out, bool& missing);
bool atomic_write_file(const std::string& path, const std::string& data);
bool make_dirs(const std::string& path);
bool is_directory(const std::string& path);
std::string hex64(unsigned long long v);
unsigned long long fnv1a64(const void* p, size_t n);
// "<prefix><24 hex>" from the system's cryptographic random generator
std::string random_id(const char* prefix);

} // namespace nc::tools
