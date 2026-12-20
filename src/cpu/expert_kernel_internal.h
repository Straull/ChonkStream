// expert_kernel_internal.h — shared internal structures between expert_kernel.cpp and its SIMD translation units.
#pragma once
#include "expert_kernel.h"

namespace ek {

constexpr int MAX_BPT = 8;                  // max blocks per task

struct XDigits {
    alignas(64) int8_t d[3][NI + 64];
    alignas(64) int32_t corr[3][NB1];       // -12 * sum of the digits of the block (cancels the +12 table offset)
    alignas(64) float half_step[NB1];       // 0.5 * quantisation step of the block
};

struct alignas(64) Worker {
    float out[NO];                          // private output accumulator of this thread
    float acc[NO];                          // partial sums of the W2 block being decoded
    float hg[MAX_BPT * 32];                 // g_e * act(z) of the current task
    uint32_t mask[MAX_BPT];                 // active columns of each block of the current task
    const uint8_t* pf_cur;                  // software prefetch cursor into the next task's W1 stream
    const uint8_t* pf_end;
    uint64_t bytes;
    uint32_t cols, blocks, sink;
    bool dirty;                             // out[] holds contributions of the current call
    // evaluate_each: this worker's task partials (its own memory: written here, read once by the reduce tasks)
    float* lpart;
    int lcap, lused;
    char pad[64];
};

struct KernelOps {
    void (*task_w1)(Worker& w, const XDigits& xq, const float* x, const uint8_t* ex, float g, int b0, int b1, int w1_kernel, bool each);
    void (*task_w2)(Worker& w, const uint8_t* ex, int b0, int b1, float* out, bool touch_w2);
    void (*reduce_each)(float* const* pp, int tpe, int sl, float* out);
    void (*reduce_eval)(Worker* workers, int nthreads, float* out, Stats& st);
};

} // namespace ek
