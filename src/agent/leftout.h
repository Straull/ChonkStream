// leftout.h - what a work copy (workcopy.h) leaves out of a folder: what .gitignore names, build, package and version
// control folders, links, files kept in the cloud only, and files that hold secrets, by their name or by their content.
//
// The rules about secrets are lists of usual names and of the usual forms of keys: a signal, not a guarantee. What is left
// out is always listed for the person, never its content.
#pragma once
#include <string>
#include <string_view>
#include <vector>

namespace nc::agent {

struct LeftOut {
    std::string path;            // relative, "/" between the segments
    bool dir = false;
    std::string kind;            // ignored | build | secret | link | cloud | unreadable
    std::string why;             // for the person, one line
};
struct FileEntry { std::string rel; unsigned long long size = 0; };
struct Scan {
    std::vector<FileEntry> files;             // sorted by path
    std::vector<std::string> dirs;            // folders that are copied, parents first
    std::vector<LeftOut> left;                // at most kMaxLeft
    size_t left_more = 0;
    unsigned long long bytes = 0;
    std::string stopped;                      // not empty: the scan ended early (a limit), the counts are "at least"
    static constexpr size_t kMaxLeft = 500;
};
struct ScanLimits { size_t files = 5000; unsigned long long bytes = 200ull << 20; };

// Walks root (a final path, "\\?\C:\...") without following any link. include: paths (as in LeftOut::path) of kind ignored
// or build that are taken all the same ("*": all of them). contents: also look for keys inside the files (reads them all).
Scan scan_folder(const std::wstring& root, const std::vector<std::string>& include, const ScanLimits& lim, bool contents);

// The reason why a file of this relative path is never copied, written or accepted: a name of a secret, or a place of the
// version control ("" = none). Each segment counts.
std::string forbidden_path(std::string_view rel);
// "" or what in the text looks like a key or a password, with its line; never the value itself.
std::string find_secret(std::string_view text);

// One .gitignore: patterns in order, the last match wins.
class IgnoreRules {
  public:
    void add(std::string_view text, const std::string& base);       // base: folder of the file, "" or "a/b"
    bool ignored(const std::string& rel, bool dir) const;           // of this path itself (its parents were tested before)
  private:
    struct Rule { std::string base, pattern; bool negate, dir_only, anchored; };
    std::vector<Rule> rules_;
};

} // namespace nc::agent
