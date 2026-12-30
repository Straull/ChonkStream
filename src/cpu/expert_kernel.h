// expert_kernel.h - routed-expert (MoE FFN) evaluation on CPU for MXFP4 weights.
//
//   out = sum_e g_e * W2_e . act(W1_e . x)        x: NI fp32, W1_e: NH x NI, W2_e: NO x NH, out: NO fp32
//
// Weights are MXFP4: 4-bit code (bit3 sign, bits2..0 index into {0,.5,1,1.5,2,3,4,6}) times 2^(s-127),
// s = one unsigned byte shared by 32 consecutive INPUT elements of one output row.
//
// Supports AVX-512 F/BW/VL/VBMI/VNNI and an x86-64-v3 AVX2 fallback (selected at runtime via CPUID + XCR0,
// overridable with NC_CPU_KERNEL=avx2). Both kernels compute the exact same canonical arithmetic (canon.h)
// bit for bit. Windows only (thread pool).
//
// ------------------------------------------------------------------------------------------------------------
// IN-RAM EXPERT RECORD  (RECORD_BYTES = 3,342,336 = exactly the checkpoint size, no padding, lossless)
// The record should be 64-byte aligned (it is read with unaligned loads, so misalignment only costs speed).
//
//   [0, W1_BYTES)                 W1: NG1 = NH/16 = 256 "row groups" of W1_GROUP_BYTES = 6528 B (102 lines)
//   [W1_BYTES, RECORD_BYTES)      W2: NB2 = NH/32 = 128 "column blocks" of W2_BLOCK_BYTES = 13056 B (204 lines)
//
//   W1 row group G (hidden rows 16G .. 16G+15) = NB1/4 = 6 "quads" of W1_QUAD_BYTES = 1088 B (17 lines); quad k
//   covers input blocks b = 4k .. 4k+3 (inputs 128k .. 128k+127) and is read strictly front to back:
//     +0   .. +63     scale bytes: byte 16*(b & 3) + L = scale of (row 16G+L, input block b), L = 0..15
//     +64 + 256*(b&3) tile b (inputs 32b .. 32b+31) = 4 cache lines; in line q (0..3), byte 4*L + t (L = 0..15, t = 0..3):
//                        low  nibble = code of W1[16G+L][32b + 8q + t]
//                        high nibble = code of W1[16G+L][32b + 8q + 4 + t]
//                     => every 32-bit lane of a line belongs to ONE row (no horizontal sums; VNNI-capable).
//
//   W2 column block B (hidden units / W2 columns 32B .. 32B+31) -- hidden units 32B..32B+31 are produced by W1 row
//   groups 2B and 2B+1, so a worker computes 32 activations and immediately consumes them:
//     +0   .. +767    scale bytes: byte o = scale of (output row o, column block B)
//     +768 + 384*c    column c (hidden unit 32B+c) = 768 codes = 6 private cache lines; byte 16*m + n (m = 0..23, n = 0..15):
//                        low  nibble = code of W2[32m + n][32B + c]
//                        high nibble = code of W2[32m + 16 + n][32B + c]
//                     => a hidden unit whose activation is 0 skips its 6 lines entirely (never read by the kernel);
//                        a block with no active column is skipped including its scales.
// ------------------------------------------------------------------------------------------------------------
#pragma once
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <immintrin.h>
#include "warmlist.h"

namespace ek {

// ---- dimensions ---------------------------------------------------------------------------------------------
constexpr int NI = 768;    // input width
constexpr int NH = 4096;   // hidden width
constexpr int NO = 768;    // output width
constexpr int NB1 = NI / 32;                 // W1 scale blocks per row      (24)
constexpr int NB2 = NH / 32;                 // W2 scale blocks per row      (128)  == number of W2 column blocks
constexpr int NG1 = NH / 16;                 // W1 row groups                (256)
constexpr int W2_CHUNKS = NO / 32;           // 16-byte chunks per W2 column (24)
constexpr int W2_COL_LINES = NO / 128;       // cache lines per W2 column    (6)

constexpr size_t W1_QUAD_BYTES  = 64 + 4 * 256;                           // 1088: one scale line + 4 tiles
constexpr size_t W1_GROUP_BYTES = (size_t)16 * NB1 + (size_t)256 * NB1;   // 6528 = (NB1/4) quads
constexpr size_t W1_BYTES       = (size_t)NG1 * W1_GROUP_BYTES;           // 1,671,168
constexpr size_t W2_COL_BYTES   = (size_t)NO / 2;                         // 384
constexpr size_t W2_BLOCK_BYTES = (size_t)NO + 32 * W2_COL_BYTES;         // 13056
constexpr size_t W2_BYTES       = (size_t)NB2 * W2_BLOCK_BYTES;           // 1,671,168
constexpr size_t RECORD_BYTES   = W1_BYTES + W2_BYTES;                    // 3,342,336

static_assert(NI % 32 == 0 && NH % 32 == 0, "MXFP4 block size is 32");
static_assert(NB1 % 4 == 0, "W1 scale bytes are stored one cache line per 4 input blocks");
static_assert(NO % 128 == 0, "a W2 column must be a whole number of cache lines");
static_assert(W1_GROUP_BYTES % 64 == 0 && W2_BLOCK_BYTES % 64 == 0, "groups and blocks are cache-line aligned");
static_assert(RECORD_BYTES <= 3500000, "RAM budget: <= 3.5 MB per expert");

// ---- canonical ("checkpoint") form ----------------------------------------------------------------------------
// Row-major. Weight k of a row-major matrix lives in byte k/2 of the nibble array, LOW nibble when k is even.
//   w1_nib  : NH*NI/2 bytes, weight (r, i) is nibble r*NI + i          w1_scale: NH*NB1 bytes, [r*NB1 + i/32]
//   w2_nib  : NO*NH/2 bytes, weight (o, j) is nibble o*NH + j          w2_scale: NO*NB2 bytes, [o*NB2 + j/32]
constexpr size_t CANON_W1_NIB = (size_t)NH * NI / 2, CANON_W1_SCALE = (size_t)NH * NB1;
constexpr size_t CANON_W2_NIB = (size_t)NO * NH / 2, CANON_W2_SCALE = (size_t)NO * NB2;
struct Canonical    { const uint8_t* w1_nib; const uint8_t* w1_scale; const uint8_t* w2_nib; const uint8_t* w2_scale; };
struct CanonicalMut { uint8_t* w1_nib; uint8_t* w1_scale; uint8_t* w2_nib; uint8_t* w2_scale; };

// Position of every weight / scale inside the record (this IS the layout; the converters are built on it).
inline size_t w1_tile_off(int b)  { return (size_t)(b >> 2) * W1_QUAD_BYTES + 64 + (size_t)(b & 3) * 256; }   // within a row group
inline size_t w1_scale_off(int b) { return (size_t)(b >> 2) * W1_QUAD_BYTES + (size_t)(b & 3) * 16; }
inline size_t w1_scale_pos(int r, int b) { return (size_t)(r >> 4) * W1_GROUP_BYTES + w1_scale_off(b) + (r & 15); }
inline void   w1_code_pos(int r, int i, size_t& byte, int& shift) {
    const int b = i >> 5, k = i & 31, q = k >> 3, t = k & 3;
    shift = ((k >> 2) & 1) * 4;
    byte = (size_t)(r >> 4) * W1_GROUP_BYTES + w1_tile_off(b) + q * 64 + (r & 15) * 4 + t;
}
inline size_t w2_scale_pos(int o, int B) { return W1_BYTES + (size_t)B * W2_BLOCK_BYTES + o; }
inline void   w2_code_pos(int o, int j, size_t& byte, int& shift) {
    shift = ((o >> 4) & 1) * 4;
    byte = W1_BYTES + (size_t)(j >> 5) * W2_BLOCK_BYTES + NO + (size_t)(j & 31) * W2_COL_BYTES + (size_t)(o >> 5) * 16 + (o & 15);
}

// Canonical -> record (the offline converter) and its inverse. Both are bijections on bytes (lossless).
// convert_expert returns the number of scale bytes equal to 255: such a scale means 2^128, which the fp32
// kernel cannot represent (it yields Inf/NaN for the affected block); 0 means the expert is fully supported.
size_t convert_expert(const Canonical& src, uint8_t* record);
void   unconvert_expert(const uint8_t* record, const CanonicalMut& dst);

// =================================================================================================================
// ACTIVATION -- the only place where the formula appears. To change it, edit act_ref (scalar, used by the reference)
// and act_ps (16 lanes, used by the kernel) together; test.exe checks one against the other.
//   act(z) = c*c,  c = 16*tanh(max(z,0)/16)
// The kernel is correct for ANY activation; its speed relies on act(z) being exactly 0 for a large share of z
// (here: every z <= 0), because columns of W2 whose activation is exactly 0 are never read.
// =================================================================================================================
inline double act_ref(double z) {
    const double c = 16.0 * std::tanh((z > 0.0 ? z : 0.0) / 16.0);
    return c * c;
}
// fp32, relative error about 3e-7, exactly 0 for z <= 0 (and for NaN, like the scalar max(z,0)).
// tanh(u) = -expm1(-2u) / (2 + expm1(-2u)), expm1 by range reduction (no cancellation for small u).
#if defined(__AVX512F__)
inline __m512 act_ps(__m512 z) {
    const __m512 zero = _mm512_setzero_ps();
    __m512 a = _mm512_min_ps(_mm512_mul_ps(_mm512_max_ps(z, zero), _mm512_set1_ps(0.125f)), _mm512_set1_ps(40.0f)); // a = 2u, u = z/16
    __m512 na = _mm512_sub_ps(zero, a);
    __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(na, _mm512_set1_ps(1.44269504088896341f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693145751953125f), na);
    r = _mm512_fnmadd_ps(n, _mm512_set1_ps(1.428606765330187e-06f), r);
    __m512 q = _mm512_set1_ps(1.0f / 5040);                                   // expm1(r), |r| <= 0.3466
    q = _mm512_fmadd_ps(q, r, _mm512_set1_ps(1.0f / 720));
    q = _mm512_fmadd_ps(q, r, _mm512_set1_ps(1.0f / 120));
    q = _mm512_fmadd_ps(q, r, _mm512_set1_ps(1.0f / 24));
    q = _mm512_fmadd_ps(q, r, _mm512_set1_ps(1.0f / 6));
    q = _mm512_fmadd_ps(q, r, _mm512_set1_ps(0.5f));
    __m512 p = _mm512_fmadd_ps(_mm512_mul_ps(r, r), q, r);
    __m512 s = _mm512_scalef_ps(_mm512_set1_ps(1.0f), n);                     // 2^n, n <= 0
    __m512 em1 = _mm512_fmadd_ps(s, p, _mm512_sub_ps(s, _mm512_set1_ps(1.0f)));   // exp(-2u) - 1  (<= 0)
    __m512 t = _mm512_div_ps(_mm512_sub_ps(zero, em1), _mm512_add_ps(_mm512_set1_ps(2.0f), em1)); // tanh(u)
    __m512 c = _mm512_mul_ps(t, _mm512_set1_ps(16.0f));
    return _mm512_mul_ps(c, c);
}
#endif

// ---- straightforward scalar reference (double accumulation) on the canonical form -----------------------------
// out[NO] = sum_e weights[e] * W2_e . act_ref(W1_e . x).  zero_count (optional) receives the number of hidden
// activations that are exactly 0, summed over the experts.
void reference_evaluate(const float* x, const Canonical* experts, const float* weights, int n, double* out,
                        uint64_t* zero_count = nullptr);

// ---- kernel ----------------------------------------------------------------------------------------------------
struct Tuning {                      // defaults are the measured optimum on the 9800X3D; change between calls only
    int  active_threads   = 0;       // use only the first k pool threads (0 = all); for scaling studies
    int  blocks_per_task  = 2;       // 32-hidden-unit blocks per task (1..8): W1 for them, then W2 for the same columns
    bool touch_w2         = true;    // pull the needed W2 lines into L1/L2 with a dense pass of plain loads before decoding
    int  next_w1_prefetch = 8192;    // bytes of the NEXT task's W1 stream software-prefetched while W2 is decoded (0 = off)
    bool vec_quant        = true;    // evaluate_each: quantise the input with the vectorised loop where the kernel has one (same bits)
    bool spread_warm      = true;    // evaluate_each: tasks whose codes WarmList has read are spread between the others, so that the
                                     // threads do not all wait for the memory at once (same partials, same order of the sums)
    bool tail             = false;   // evaluate_each: the last tasks of a call are claimed only by a thread that is free to run them,
                                     // and an expert's partials are added as soon as ITS tasks are complete (same order, same bits)
    int  w1_kernel        = 1;       // 1 = integer VNNI on 3 base-256 digits of x ("i24", default), 0 = fp32 (vpermps + FMA)
};
// The input x split into 3 balanced base-256 digits per 32-input block (the i24 W1 kernel). evaluate_each fills it with
// the canonical quantisation of src/cpu/canon.h; AltKernel tasks receive it as it is.
struct XDigits {
    alignas(64) int8_t d[3][NI + 64];
    alignas(64) int32_t corr[3][NB1];     // -12 * sum of the digits of the block (cancels the +12 table offset)
    alignas(64) float half_step[NB1];     // 0.5 * quantisation step of the block
};
// A second record layout evaluated by the same pool inside evaluate_each (the compact record of src/cpu/compact.h,
// cx::alt_kernel()). For such a record the canonical task (record, u) computes out[NO] from +0, the partial of hidden
// units 64u .. 64u+63, exactly as the raw record's task (expert, blocks 2u and 2u+1) does; the partials are then added
// in task order by the pool's own second phase, so a call may mix both layouts and every row is bit-identical to what
// the layout's own kernel gives.
struct AltKernel {
    // pf .. pf_end: the next task's W1 stream, to prefetch while this task decodes W2 (null: nothing)
    void (*task)(const XDigits& xq, const uint8_t* rec, int u, float* out, void* scratch, const uint8_t* pf, const uint8_t* pf_end, bool touch_w2);
    const uint8_t* (*w1_stream)(const uint8_t* rec, int u);   // start of task u's W1 codes (the caller's prefetch)
    void (*hint_next)(const uint8_t* rec, int u);             // optional: claimed as the next task (extra prefetch), may be null
    size_t scratch_bytes;                                     // private scratch per worker (64-byte aligned)
};

struct Stats {
    uint64_t weight_bytes;           // weight bytes the kernel read in this call (hardware-prefetch overshoot not counted)
    uint32_t active_columns;         // hidden activations != 0, summed over the experts
    uint32_t active_blocks;          // W2 column blocks with at least one active column
    uint32_t threads_used;           // pool threads that executed at least one task
};

// Persistent pool of worker threads, one per physical core, pinned. Workers spin (pause) while waiting for the
// next call and go to sleep after Options::spin_us of inactivity. The calling thread works as worker 0.
// One evaluate() at a time per pool (not re-entrant); any thread may call it.
//
// Thread placement (Options::leave_first_core):
//   false  the constructing thread (worker 0) on the first logical CPU of physical core 0 of processor group 0, worker k
//          on the first logical CPU of core k, then on the second logical CPUs (fixed CPU numbers, whatever the process
//          affinity mask allows); threads = 0 means one per physical core.
//   true   the usable cores are derived at construction from the process affinity mask and the physical-core topology
//          (GetProcessAffinityMask, GetLogicalProcessorInformationEx; processor group 0): a core is usable when at least
//          one of its logical CPUs is in the mask, and it is represented by the lowest of those. With 3 or more usable
//          cores the first one is left to the system (the engine thread is faster off logical CPU 0; the likely reason,
//          the GPU driver's interrupt work on that CPU, was not measured), the
//          constructing thread - the engine thread - goes to the last one (the last of the most performant class on a
//          hybrid processor) and the helpers to the cores between; threads = 0 then means usable cores - 1. With 1 or 2
//          usable cores no core is left out (threads = 0 means usable cores). An explicit thread count larger than the
//          cores between is placed on the first core next, then on the second logical CPUs of the cores, then on the
//          engine core's sibling; helpers beyond that wrap around. Measured on a 8-core Zen 5 (16 logical CPUs, the
//          engine thread moved from logical CPU 0 to 14 and one helper fewer): -0.6 ms per generated token over the
//          four reference conversations at a 17 GiB arena (two paired series: -0.62 and -0.59), identical generated
//          ids; the gain is the engine thread's move, a helper more or fewer changes nothing measurable
//          (docs/DESIGN.md, "Thread placement" and "Review of the final step").
enum class Kernel { Auto = 0, AVX512 = 1, AVX2 = 2 };

class Pool {
public:
    struct Options {
        int      threads    = 0;      // total threads including the caller; 0 = see "Thread placement" above
        bool     pin        = true;   // pin every worker to one logical CPU (see "Thread placement" above)
        bool     pin_caller = true;   // pin the constructing thread too (restored by the destructor)
        unsigned spin_us    = 20000;  // idle workers spin this long before blocking (0 = block at once)
        bool     leave_first_core = false;   // see "Thread placement" above (nc: --thread-placement on|off, default on)
        Kernel   kernel     = Kernel::Auto;  // Auto: CPUID + XCR0 (+ NC_CPU_KERNEL); AVX512 / AVX2: explicit (tests/bench)
    };
    Pool();
    explicit Pool(const Options& opt);
    ~Pool();
    Pool(const Pool&) = delete;
    Pool& operator=(const Pool&) = delete;

    int threads() const;
    // Active SIMD kernel name: "AVX-512" or "AVX2".
    const char* kernel_name() const;
    // One line describing where the threads were placed (logical CPU numbers of processor group 0), for the load log.
    bool hybrid() const;                  // the usable cores are of more than one efficiency class (placement on; else false)
    const char* placement() const;
    // Affinity mask the pool gave worker t (0 = the constructing thread), whether or not it was applied (tests).
    uint64_t thread_mask(int t) const;

    // out[NO] = sum_{k<n} weights[k] * W2_k . act(W1_k . x), experts[k] = pointer to a record (see layout above).
    // n may be any value >= 0 (n == 0 writes zeros): pass only the experts that are evaluated on the CPU.
    // x and out need no particular alignment; out must not alias x. The records are only read.
    void evaluate(const float* x, const uint8_t* const* experts, const float* weights, int n, float* out,
                  Stats* stats = nullptr);

    // outs[k][NO] = W2_k . act(W1_k . x) for every k < n, UNWEIGHTED, in the canonical arithmetic of
    // src/cpu/canon.h (bit-identical to canon::eval_canonical and to the GPU's experts_run_y): x is quantised with the
    // power-of-two step of canon.h (not quantise_x's), every task (expert, 2 blocks) writes its own partial vector and
    // the partials of an expert are added in task order by a second, parallel phase of the same call, so the result
    // does not depend on which thread ran which task. Always uses the i24 W1 kernel and 2 blocks per task (the
    // canonical task), whatever `tuning` says. The outs rows must not alias x or each other.
    void evaluate_each(const float* x, const uint8_t* const* experts, int n, float* const* outs, Stats* stats = nullptr);
    // The same, where alt[k] != 0 marks experts[k] as a record of the second layout evaluated by `ak` (AltKernel above).
    // alt == nullptr: exactly evaluate_each above. Stats count the raw records only.
    void evaluate_each(const float* x, const uint8_t* const* experts, const uint8_t* alt, const AltKernel* ak, int n, float* const* outs,
                       Stats* stats = nullptr);
    // The same call in two halves (n >= 1): start publishes the call and wakes the helpers, which begin the tasks at once,
    // and returns; join makes the caller work as worker 0 on what is left, waits, and completes the call. Between the
    // two the caller may do other work (the engine queues GPU kernels); x, experts, alt and the out rows must stay valid
    // and unchanged until join returns. Every task still writes its own partial and the partials are added in task
    // order, so the rows are bit-identical to evaluate_each's. A start must be followed by its join before any other
    // call on the pool.
    void evaluate_each_start(const float* x, const uint8_t* const* experts, const uint8_t* alt, const AltKernel* ak, int n, float* const* outs);
    void evaluate_each_join(Stats* stats = nullptr);
    // evaluate_each_start for two inputs (two consecutive tokens): outs[2 k + i] receives expert k's row for input i, null =
    // this input does not use it (at least one of the two is given). An expert both inputs use is one group of tasks: its
    // weights are read from memory once. Joined by evaluate_each_join; the rows are those of two evaluate_each calls.
    void evaluate_pair_start(const float* x0, const float* x1, const uint8_t* const* experts, const uint8_t* alt, const AltKernel* ak, int n,
                             float* const* outs);
    bool started() const;
    // What the helpers prefetch into the caches while they wait for the next call (warmlist.h). warm() replaces the list and
    // starts it; every evaluate call stops it; warm_resume() goes on with what is left of it. Caller's thread. Time only.
    void warm(const WarmRange* r, int n);
    void warm_stop();                // the helpers end the piece they are at, the caller does not wait for them
    void warm_resume();
    void warm_quiesce();             // stops it and waits until no helper reads the memory: before that is freed

    Tuning tuning;

private:
    void start_(const float* x, const float* x1, const uint8_t* const* experts, const uint8_t* alt, const AltKernel* ak, int n, float* const* outs);
    struct Impl;
    Impl* impl_;
};

} // namespace ek
