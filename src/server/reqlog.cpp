// reqlog.cpp — see reqlog.h.
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include "reqlog.h"

#include <windows.h>

#include <algorithm>

#include "../load/json.h"      // widen_path
#include "sessions.h"          // make_dirs

namespace nc {

static FILE* open_append(const std::string& path, u64& size) {
    FILE* f = _wfopen(widen_path(path).c_str(), L"ab");
    size = 0;
    if (f && _fseeki64(f, 0, SEEK_END) == 0) size = (u64)std::max(0ll, (long long)_ftelli64(f));
    return f;
}

std::string RequestLog::open(const std::string& path, u64 max_bytes, int files) {
    close();
    const size_t cut = path.find_last_of("\\/");
    if (cut != std::string::npos && cut > 0) {
        std::string dir = path.substr(0, cut);
        for (char& c : dir) if (c == '/') c = '\\';
        make_dirs(dir);
    }
    f_ = open_append(path, size_);
    if (!f_) return "cannot open " + path + " for writing";
    path_ = path;
    max_ = max_bytes;
    files_ = std::max(files, 1);
    stop_ = false;
    th_ = std::thread([this] { run(); });
    return "";
}

void RequestLog::write(std::string line) {
    {
        std::lock_guard<std::mutex> g(mu_);
        if (stop_ || q_.size() >= 10000) return;       // 10000 lines behind: the disk does not answer
        q_.push_back(std::move(line));
    }
    cv_.notify_one();
}

void RequestLog::close() {
    if (!th_.joinable()) return;
    { std::lock_guard<std::mutex> g(mu_); stop_ = true; }
    cv_.notify_one();
    th_.join();
}

JsonlCount RequestLog::remove(const LineTest& drop, bool dry) {
    std::lock_guard<std::mutex> fg(file_mu_);
    JsonlCount n;
    if (path_.empty()) return n;
    if (f_ && !dry) { fclose(f_); f_ = nullptr; }
    for (int k = 0; k < files_; k++) n.add(jsonl_remove(k == 0 ? path_ : path_ + "." + std::to_string(k), drop, dry));
    if (!dry && th_.joinable()) f_ = open_append(path_, size_);
    return n;
}

void RequestLog::rotate() {
    if (f_) fclose(f_);
    f_ = nullptr;
    // a file that a reader keeps open may not move: the log then goes on in the current file and tries again later
    auto name = [&](int k) { return widen_path(k == 0 ? path_ : path_ + "." + std::to_string(k)); };
    if (files_ == 1) DeleteFileW(name(0).c_str());
    for (int k = files_ - 1; k >= 1; k--) MoveFileExW(name(k - 1).c_str(), name(k).c_str(), MOVEFILE_REPLACE_EXISTING);
    f_ = open_append(path_, size_);
}

void RequestLog::run() {
    std::vector<std::string> b;
    for (bool stop = false; !stop;) {
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return stop_ || !q_.empty(); });
            b.swap(q_);
            stop = stop_;                // write() refuses lines once stop_ is set: this batch is the last one
        }
        std::lock_guard<std::mutex> fg(file_mu_);
        for (std::string& l : b) {
            l += '\n';
            if (size_ > 0 && size_ + l.size() > max_) rotate();
            if (!f_) f_ = open_append(path_, size_);
            if (f_) size_ += fwrite(l.data(), 1, l.size(), f_);
        }
        b.clear();
        if (f_) fflush(f_);
    }
    if (f_) fclose(f_);
    f_ = nullptr;
}

} // namespace nc
