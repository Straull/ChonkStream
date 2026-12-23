// files.h - small file helpers of the agent mode. Paths are "\\?\" paths: any length, and no name is changed on the way.
#pragma once
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <string>

namespace nc::agent {

double now_s();
std::string lower_path(const std::string& s);                            // as Windows compares names
std::string sha(const std::string& data);                                // SHA-256, 64 hex digits
std::wstring backslashed(const std::string& rel);                        // "a/b" -> L"a\\b"
std::string slashed(const std::wstring& final_path);                     // "\\?\D:\a" -> "D:/a"
bool file_there(const std::wstring& p);
bool read_handle(HANDLE h, std::string& out, unsigned long long max);    // from the start
bool write_handle(HANDLE h, const std::string& data);                    // the whole content, flushed to the disk
bool read_whole(const std::wstring& p, std::string& out, unsigned long long max = 1ull << 32);
bool write_whole(const std::wstring& p, const std::string& data);        // makes its folders; all or nothing
bool make_folders(const std::wstring& d);
void delete_tree(const std::wstring& d);                                 // never follows a link
std::wstring agent_folder();                                             // <data>\agent as a "\\?\" path

} // namespace nc::agent
