// jsonl.h - removing lines from the append-only logs of the data folder (one JSON object per line). The caller holds the
// lock of the log: nothing of this process appends while the file is rewritten.
#pragma once
#include <functional>
#include <string>
#include <string_view>

namespace nc {

struct JsonlCount {
    long long lines = 0;             // lines that match
    unsigned long long bytes = 0;    // their size
    bool ok = true;                  // false: a file could not be read or replaced; nothing of that file was removed
    void add(const JsonlCount& o) { lines += o.lines; bytes += o.bytes; ok = ok && o.ok; }
};
using LineTest = std::function<bool(std::string_view)>;

// Removes every line `drop` accepts; dry = count only. The rest is written to a new file that takes the place of the old
// one; a file without lines left is deleted. A file that does not exist counts as empty.
JsonlCount jsonl_remove(const std::string& path, const LineTest& drop, bool dry);

// The time of a line in unix ms: its member "ts", either a number of seconds or an ISO time in UTC. 0 = not found.
long long jsonl_time_ms(std::string_view line);
// The line has the member "key":"value" (value without characters that need an escape).
bool jsonl_has(std::string_view line, std::string_view key, std::string_view value);

} // namespace nc
