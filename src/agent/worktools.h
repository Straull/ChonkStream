// worktools.h - the programs side of a work copy (worktools.cpp also holds the tools of class Work, see workcopy.h).
#pragma once
#include <string>
#include <vector>

namespace nc::agent {

// Python for the programs of a task: the folder of python.exe on PATH, and the folder its virtual environment comes from.
// Empty: none was found, or it lies directly in a personal folder, which the sandbox does not open.
std::vector<std::wstring> python_folders();
// The folders of PATH that every sandboxed program can read anyway (Program Files), as "a;b;c" for a batch file.
std::wstring readable_path();

// The batch file that runs one command line in the folder "work" next to it. "%" stands for itself, as when the line is typed.
// A command that starts PowerShell runs as the script ps1 ("run.ps1", next to the batch file): PowerShell cannot enter a folder
// whose parents it may not read, so it gets a drive of its own there. ps1 stays empty for every other command.
// What stands behind a quoted PowerShell script or its file (2>&1, > file, | program, && ...) stays with cmd. Several lines run one
// after another; for that, `folder` (where the command will run) tells which words are batch files: they get a "call". A script inside the command, python -c "..." over several lines or python - <<'X', cannot stand
// in a batch file: it becomes input ("in.txt", next to the batch file), the standard input of the command.
std::string batch_file(const std::string& command, const std::wstring& more_path, std::string& ps1, std::string& input, const std::wstring& folder = L"");

// The first and the last characters of a long output.
std::string cut_middle(const std::string& s, size_t head, size_t tail);

} // namespace nc::agent
