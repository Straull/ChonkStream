// warmlist.h - memory the idle helpers of an expert pool read ahead into the processor caches (ek::Pool::warm).
//
// The experts evaluated on the processor are read from DRAM at the rate of the bus; a record whose first matrix is in the L3
// already takes about half the time. Between two calls the helpers only spin. They then take pieces of this list, the
// records that the routing prediction expects next, and read them. Nothing is computed and nothing is written: a wrong
// or a late entry costs bus time, never a result (its memory may even be overwritten meanwhile: the bytes are thrown away).
// A new call stops the list: a helper finishes the 4 KB it is at (about half a microsecond) and joins. resume() goes on
// where it stopped (a second call of the same step, a wait for the SSD).
//
// One writer (the thread that calls the pool), any number of readers. The memory must stay mapped until quiesce() or set().
#pragma once
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <immintrin.h>

namespace ek {

struct WarmRange { const uint8_t* p; size_t bytes; };

class WarmList {
  public:
    static constexpr int MAX = 48;
    static constexpr size_t PIECE = 4096;

    // writer
    void set(const WarmRange* r, int n) {
        quiesce();                                  // no reader may see half of a new list
        if (n > MAX) n = MAX;
        int32_t end = 0;
        for (int i = 0; i < n; i++) {
            at_[i] = r[i];
            end += (int32_t)((r[i].bytes + PIECE - 1) / PIECE);
            end_[i] = end;
        }
        n_ = n;
        total_ = end;
        next_.store(0, std::memory_order_relaxed);
        open_.store(end, std::memory_order_release);
    }
    void stop() { open_.store(0, std::memory_order_relaxed); }
    // stops the list and waits until no reader touches its memory any more: before that memory is freed or taken away
    void quiesce() {
        total_ = 0;
        open_.store(0);
        while (busy_.load() != 0) _mm_pause();
    }
    // writer, after stop(): the bytes at the front of entry p that have been read or are being read
    size_t warmed(const uint8_t* p) const {
        const int32_t k = next_.load(std::memory_order_relaxed);
        for (int i = 0, first = 0; i < n_; first = end_[i++])
            if (at_[i].p == p) return k <= first ? 0 : std::min(at_[i].bytes, (size_t)(k - first) * PIECE);
        return 0;
    }
    void resume() { open_.store(total_, std::memory_order_release); }

    // reader, from its spin loop: one piece, false when there is nothing to do
    bool step() {
        if (next_.load(std::memory_order_relaxed) >= open_.load(std::memory_order_acquire)) return false;
        busy_.fetch_add(1);                         // seq_cst, then open_ again: pairs with quiesce()
        if (open_.load() != 0) piece();
        busy_.fetch_sub(1);
        return true;
    }

  private:
    void piece() {
        const int32_t k = next_.fetch_add(1, std::memory_order_relaxed);
        int32_t first = 0;
        for (int i = 0; i < n_; i++) {
            const int32_t e = end_[i];
            if (k < e) {
                const size_t o0 = (size_t)(k - first) * PIECE, o1 = std::min(at_[i].bytes, o0 + PIECE);
                const uint8_t* p = at_[i].p;
                for (size_t o = o0; o < o1; o += 64) (void)*(const volatile uint8_t*)(p + o);      // plain loads: prefetch instructions gave half the gain
                return;
            }
            first = e;
        }
    }
    alignas(64) std::atomic<int32_t> open_{0};      // pieces that may be taken now (0 = stopped)
    int32_t total_ = 0;                             // writer only
    alignas(64) std::atomic<int32_t> next_{0};      // next piece
    alignas(64) std::atomic<int32_t> busy_{0};      // readers inside piece()
    alignas(64) int n_ = 0;                         // the list: written while no reader is inside piece()
    WarmRange at_[MAX] = {};
    int32_t end_[MAX] = {};                         // pieces of the entries 0 .. i
};

} // namespace ek
