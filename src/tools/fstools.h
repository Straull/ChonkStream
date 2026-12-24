// fstools.h - the folder tools (contract B2): fs_list, fs_read, fs_search, fs_write, confined to tools.json folders.
//
// A tool path is "<folder>/<relative path>", where <folder> is a folder NAME of tools.json: the model never sees an
// absolute path. Confinement:
//   * the relative part is split on '/' and '\'; empty, "." and ".." segments, a ':' (drive letters, alternate data
//     streams), wildcard and control characters, and segments ending with a dot or a space are refused;
//   * the object is opened (without FILE_SHARE_DELETE, so it cannot be renamed while in use) and its final path
//     (GetFinalPathNameByHandle, which resolves junctions, symbolic links, mount points and 8.3 names) must be the
//     folder's own final path or lie below it; the operation then uses that same handle;
//   * a new file is created with CREATE_NEW inside a parent directory that passed the same check, so an existing link
//     can never be followed; overwrite and append open the existing file first and check it before changing a byte;
//   * fs_write needs "write": true on the folder.
// A refusal is a tool error with code "path_not_allowed".
#pragma once
#include <string>
#include <string_view>
#include <vector>

#include "settings.h"
#include "tjson.h"
#include "types.h"

namespace nc::tools {

ToolOut fs_list(const Settings& s, const tj::Value& args);
ToolOut fs_read(const Settings& s, const tj::Value& args);
ToolOut fs_search(const Settings& s, const tj::Value& args);
ToolOut fs_write(const Settings& s, const tj::Value& args);

// Checks a tool path without opening it for an operation (for the approval summary of fs_write). Returns "" when the
// path is acceptable for `write`, else the refusal. display receives the normalised "<folder>/<rel>".
std::string fs_check_path(const Settings& s, std::string_view path, bool write, std::string& display);

// Resolves a tool path that names a folder ("<folder>" or "<folder>/<sub>") to its final path (junctions and links
// resolved, inside the tools.json folder). root_final receives the final path of the tools.json folder itself.
// Returns "" on success, else the refusal (starting with "path_not_allowed" when it is a confinement refusal).
std::string fs_resolve_dir(const Settings& s, std::string_view path, std::wstring& dir_final, std::wstring& root_final,
                           std::string& display);

// Reads a whole file by its tool path, with the same confinement, for the user (freshness.h), not for the model. Returns ""
// or the reason ("not found: ..." when it does not exist); a file above max is an error. size receives the size on disk.
std::string fs_read_bytes(const Settings& s, std::string_view path, size_t max, std::string& out, unsigned long long& size);
// The entries of a folder by its tool path: names, "/" at the end of a folder's name; links are left out.
std::vector<std::string> fs_names(const Settings& s, std::string_view path);

// The text of a file as UTF-8. enc says what it was: "" = UTF-8; "UTF-16" (with its mark, as ">" of Windows PowerShell writes
// it); "Windows-1252" for a file with bytes that are not UTF-8: each line that has some is read as that, like in the chat page.
std::string text_utf8(std::string data, std::string& enc);
// What a call of fs_write does to the text that is there already, for its card and for fs_write itself. refuse: not empty when
// the call would spoil the file.
std::vector<std::string> fs_write_notes(const Settings& s, const tj::Value& args, std::string& refuse);

// Simple wildcard match on a file name (* and ?), case-insensitive (ASCII).
bool glob_match(std::string_view pattern, std::string_view name);

} // namespace nc::tools
