// diff.h - the lines that differ between two texts, in hunks, and a text rebuilt from some of the hunks.
#pragma once
#include <string>
#include <string_view>
#include <vector>

namespace nc::agent {

struct DiffLine { char mark; std::string_view text; };       // ' ' both, '-' old only, '+' new only; text with its line ending
struct Hunk {
    size_t old_start = 0, old_lines = 0, new_start = 0, new_lines = 0;   // first line from 0
    std::vector<DiffLine> lines;                                          // context included
};
struct Diff {
    std::vector<Hunk> hunks;
    size_t added = 0, removed = 0;
    bool whole = false;          // too different or too large to compare line by line: one hunk with everything
};
std::vector<std::string_view> split_lines(std::string_view s);            // each with its ending
// The views point into a and b. context: unchanged lines around each change.
Diff diff_lines(std::string_view a, std::string_view b, size_t context = 3);
// a with only the hunks of `take` (numbers from 0); all of them gives b.
std::string apply_hunks(std::string_view a, const Diff& d, const std::vector<bool>& take);

} // namespace nc::agent
