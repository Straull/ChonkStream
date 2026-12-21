// exec.h - the optional program runners run_powershell and run_python (contract B2). Off by default.
//
// The script is written to <data>\tools\run\<call id>\ and run there, in a job object: wall-clock limit
// (exec.timeout_s, default 30 s), job memory limit (exec.memory_mb, default 1 GB), at most 32 processes, kill on
// close, every UI restriction (no desktop switch, no clipboard, no global atoms, no system settings), no window, stdin
// from NUL. stdout and stderr are read together, at most 1 MB is kept. THERE IS NO NETWORK OR FILE ISOLATION: the
// program runs with the user's rights. Each call is approved by the user first ("always allow" is not offered).
#pragma once
#include <string>

#include "settings.h"
#include "tjson.h"
#include "types.h"

namespace nc::tools {

// full path of python.exe found on PATH (the Microsoft Store alias stub is skipped), or ""
std::string find_python();
std::string powershell_path();

ToolOut run_powershell(const Settings& s, const tj::Value& args, const std::string& call_id);
ToolOut run_python(const Settings& s, const tj::Value& args, const std::string& call_id);

// Runs a command line in dir under the limits above. Returns false with err if it could not start.
struct RunResult { std::string output; unsigned long exit_code = 0; bool timed_out = false, truncated = false, memory_hit = false; double ms = 0; };
bool run_limited(const std::wstring& cmdline, const std::wstring& dir, int timeout_s, int memory_mb, RunResult& r, std::string& err);

} // namespace nc::tools
