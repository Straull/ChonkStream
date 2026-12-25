// program_dir.h - the folder of the running program, and the folder that holds its nc.toml and data\ (header only).
//
// One rule for everybody who needs it: `nc config show`, the tools and nc serve must name the same data folder.
#pragma once
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <cwchar>
#include <string>

namespace nc {

inline std::wstring program_dir() {
    std::wstring w(32768, L'\0');                    // the longest path Windows knows
    w.resize(GetModuleFileNameW(nullptr, w.data(), (DWORD)w.size()));
    const size_t cut = w.find_last_of(L"\\/");
    if (cut != std::wstring::npos) w.resize(cut);
    return w;
}

// The folder of the program, or its parent when that folder is named "build" (a build from the sources).
inline std::wstring program_root() {
    std::wstring w = program_dir();
    const size_t cut = w.find_last_of(L"\\/");
    if (cut != std::wstring::npos && _wcsicmp(w.c_str() + cut + 1, L"build") == 0) w.resize(cut);
    return w;
}

} // namespace nc
