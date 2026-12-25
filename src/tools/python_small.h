// python_small.h - a small copy of the installed Python, so that a sandboxed program starts at once.
//
// The sandbox opens the folder of the interpreter file by file for each run: with an installation of 20,000 files that takes
// 10 seconds or more. The copy has about 35 files: python.exe, the DLLs beside it, the modules of DLLs\ without Tcl, Tk and tests, and the
// standard library as one uncompressed zip. No package (NumPy, ...) is in it. Nothing is downloaded and no program is started.
// Place: %LOCALAPPDATA%\Programs\ChonkStream Python\<key>: of the application data of a user, the sandbox opens only the folders for
// programs. The key comes from the path, size and time of python.exe and its DLL; the copies of other keys are deleted.
#pragma once
#include <string>
#include <utility>
#include <vector>

namespace nc::tools {

std::string small_python_base();                            // "" without LOCALAPPDATA
void set_small_python_base_for_tests(const std::string& base);      // "": the usual place again
// The python.exe of the small copy of `exe` in `base`, made now if it is missing; "" and the reason in why.
std::string small_python(const std::string& exe, const std::string& base, std::string& why);
// An uncompressed zip of (name in the zip, file). false: why.
bool zip_store(const std::wstring& zip, const std::vector<std::pair<std::string, std::wstring>>& files, std::string& why);

} // namespace nc::tools
