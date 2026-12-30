// pf_pool.h - the host threads that route the rows of a pass (docs/PREFILL-DESIGN.md, phase P1). They live as long as the pass: a
// long prompt routes once per micro-batch and MoE block, and starting six threads each time cost more than it had to.
//
// run(parts, fn) calls fn(part, parts) once for every part in [0, parts), part 0 on the calling thread, and returns when all of
// them are done. The threads are started when a call first needs them, so a short prompt starts none. One caller at a time, and
// fn must not call run() again. No GPU, no model: tests/t_pfpool.cpp.
#pragma once
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace nc::prefill {

class RoutePool {
  public:
    using Fn = std::function<void(int part, int parts)>;

    RoutePool() = default;
    RoutePool(const RoutePool&) = delete;
    RoutePool& operator=(const RoutePool&) = delete;
    ~RoutePool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        go_.notify_all();
        for (std::thread& t : threads_) t.join();
    }

    void run(int parts, const Fn& fn) {
        if (parts <= 1) { fn(0, 1); return; }
        // a new thread waits for the call after `round_`, which only this thread changes
        while ((int)threads_.size() < parts - 1) threads_.emplace_back([this, part = (int)threads_.size() + 1, seen = round_] { work(part, seen); });
        {
            std::lock_guard<std::mutex> lk(mu_);
            fn_ = &fn;
            parts_ = parts;
            left_ = parts - 1;
            round_++;
        }
        go_.notify_all();
        const Join wait{*this};        // also when fn throws here: the others still use what the caller owns
        fn(0, parts);
    }

    int threads() const { return (int)threads_.size(); }

  private:
    struct Join {
        RoutePool& p;
        ~Join() {
            std::unique_lock<std::mutex> lk(p.mu_);
            p.done_.wait(lk, [&] { return p.left_ == 0; });
        }
    };

    void work(int part, unsigned long long seen) {
        std::unique_lock<std::mutex> lk(mu_);
        for (;;) {
            go_.wait(lk, [&] { return stop_ || round_ != seen; });
            if (stop_) return;
            seen = round_;
            if (part >= parts_) continue;      // a call with fewer parts
            const Fn& fn = *fn_;
            const int parts = parts_;
            lk.unlock();
            fn(part, parts);
            lk.lock();
            if (--left_ == 0) done_.notify_one();
        }
    }

    std::mutex mu_;
    std::condition_variable go_, done_;
    std::vector<std::thread> threads_;
    const Fn* fn_ = nullptr;
    int parts_ = 0, left_ = 0;
    unsigned long long round_ = 0;
    bool stop_ = false;
};

} // namespace nc::prefill
