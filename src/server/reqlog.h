// reqlog.h — the request log of nc serve (contract A15): one JSON line per job, appended to a file by a thread of its
// own, so that neither the engine nor the I/O threads wait for the disk. The file stays on this machine; it holds token
// counts, times and hashes, and text only with --log-content (the lines are built by api.cpp).
//
// Rotation: when the file would pass max_bytes it becomes <file>.1, the older ones move up (.1 -> .2 ...), and at most
// `files` files are kept in all, the current one included.
#pragma once
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "../common/base.h"
#include "../common/jsonl.h"

namespace nc {

class RequestLog {
  public:
    RequestLog() = default;
    ~RequestLog() { close(); }
    RequestLog(const RequestLog&) = delete;
    RequestLog& operator=(const RequestLog&) = delete;
    // Creates the folder, opens the file for appending and starts the writer. "" or why it cannot.
    std::string open(const std::string& path, u64 max_bytes = (u64)16 << 20, int files = 5);
    void write(std::string line);         // any thread; the newline is added. Ignored when not open.
    void close();                         // writes what is queued, then stops the thread
    // Removes lines from every file of the log ("forget this", retention); any thread, between two batches of the writer.
    JsonlCount remove(const LineTest& drop, bool dry);
  private:
    void run();
    void rotate();
    std::string path_;
    u64 max_ = 0, size_ = 0;
    int files_ = 5;
    FILE* f_ = nullptr;                   // under file_mu_ once the writer runs
    std::mutex mu_, file_mu_;
    std::condition_variable cv_;
    std::vector<std::string> q_;
    bool stop_ = true;
    std::thread th_;
};

} // namespace nc
