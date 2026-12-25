// exec.h - the optional program runners run_powershell and run_python (contract B2). Off by default.
//
// Every run goes through the tool sandbox broker (nc-sandbox.exe next to the executable, src/tools/sandbox_client.h):
//   * a new AppContainer identity per run, in a job object (exec.timeout_s wall and CPU time, exec.memory_mb, at most
//     16 processes, kill on close, every UI restriction), a minimal environment, only the three standard pipes;
//   * level 0 by default: no network (loopback, LAN and internet blocked), nothing writable; exec.scratch_write gives
//     level 1: the run may write in its own scratch folder <data>\tools\run\<call id>, deleted after the run;
//   * readable: what Windows lets every application package read (Windows, Program Files), the interpreter's own
//     folder, and the tools.json folders only when exec.read_folders is on (read-only, even the writable ones);
//   * never granted: the engine folder, the data folder, the user profile, credential folders (the broker's rules);
//   * the fallback token is never used: if the AppContainer cannot be set up, the run is refused (fail closed);
//   * a Python script is given on standard input; a PowerShell script is put by the broker in the run's own scratch
//     folder (read-only at level 0) and deleted with it.
// Each run is approved by the user first ("always allow" is not offered). For run_python of the option "Calculate with Python" the user can
// say "do not ask again in this chat" (chat_permit.h).
#pragma once
#include <functional>
#include <string>
#include <vector>

#include "program_input.h"
#include "settings.h"
#include "tjson.h"
#include "types.h"

namespace nc::tools {

// full path of python.exe found on PATH (the Microsoft Store alias stub is skipped), or ""
std::string find_python();
std::string powershell_path();

// stop: asked while the program runs; true ends it (ToolOut::stopped)
ToolOut run_powershell(const Settings& s, const tj::Value& args, const std::string& call_id, const std::function<bool()>& stop = {});
// in: the texts of the chat for the option "Calculate with Python" (program_input.h). They lie in the run's own folder, the start uses the small
// copy of Python (python_small.h) and the output is cut for the model. Without it: as always.
ToolOut run_python(const Settings& s, const tj::Value& args, const std::string& call_id, const std::function<bool()>& stop = {}, const ProgramInput* in = nullptr);

// What the sandbox of the program runners allows, in one line for the approval card and the tool description.
std::string exec_sandbox_text(const Settings& s);

// Shared with the MCP client: the folders never granted to a sandboxed program (the engine folder, its root when the
// engine runs from <root>\build, and the data folder), and the stale-grant cleanup of the broker, run once per
// process before the first sandboxed program (and by nc::caps::start_mcp at serve start).
std::vector<std::wstring> sandbox_deny_roots();
void sandbox_cleanup_once();
// true when the folder needs no grant to be read from an AppContainer (inside Windows or Program Files)
bool readable_by_app_packages(const std::wstring& dir);
// true for the user profile itself, Desktop, Documents, Downloads, Pictures ... : a program lying directly in one of
// them must not make the whole folder readable to its sandbox (a sub-folder of its own is fine)
bool personal_folder(const std::wstring& dir);

} // namespace nc::tools
