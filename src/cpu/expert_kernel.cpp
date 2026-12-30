// expert_kernel.cpp - see expert_kernel.h for the layout and the API.
//
// Kernel summary
//   task  = (expert, `blocks_per_task` consecutive 32-hidden-unit blocks), claimed with one fetch_add.
//           A task streams its W1 row groups (13 KB per block), applies act, multiplies by g_e, builds a
//           32-bit "active" mask per block, then evaluates W2 for exactly those columns into a private
//           768-float accumulator. No thread ever waits for another one; the caller sums the accumulators.
//   The SIMD loops live in separate translation units (expert_kernel_avx512.cpp and expert_kernel_avx2.cpp)
//   and are chosen once at Pool construction via CPUID + XCR0 (overridable with NC_CPU_KERNEL=avx2).
#define NOMINMAX
#include "expert_kernel.h"
#include "expert_kernel_internal.h"
#include "expert_kernel_avx512.h"
#include "expert_kernel_avx2.h"
#include "canon.h"
#include "../common/cpudispatch.h"

#include <windows.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace ek {

// ====================================================================================================
// converter, inverse converter, scalar reference
// ====================================================================================================
static inline unsigned canon_get(const uint8_t* nib, size_t k) { return (nib[k >> 1] >> ((k & 1) * 4)) & 15u; }
static inline void canon_or(uint8_t* nib, size_t k, unsigned v) { nib[k >> 1] = (uint8_t)(nib[k >> 1] | (v << ((k & 1) * 4))); }

size_t convert_expert(const Canonical& src, uint8_t* rec) {
    std::memset(rec, 0, RECORD_BYTES);
    size_t bad = 0;
    for (int r = 0; r < NH; r++) {
        for (int b = 0; b < NB1; b++) { const uint8_t s = src.w1_scale[(size_t)r * NB1 + b]; bad += (s == 255); rec[w1_scale_pos(r, b)] = s; }
        for (int i = 0; i < NI; i++) {
            size_t p; int sh; w1_code_pos(r, i, p, sh);
            rec[p] = (uint8_t)(rec[p] | (canon_get(src.w1_nib, (size_t)r * NI + i) << sh));
        }
    }
    for (int o = 0; o < NO; o++) {
        for (int B = 0; B < NB2; B++) { const uint8_t s = src.w2_scale[(size_t)o * NB2 + B]; bad += (s == 255); rec[w2_scale_pos(o, B)] = s; }
        for (int j = 0; j < NH; j++) {
            size_t p; int sh; w2_code_pos(o, j, p, sh);
            rec[p] = (uint8_t)(rec[p] | (canon_get(src.w2_nib, (size_t)o * NH + j) << sh));
        }
    }
    return bad;
}

void unconvert_expert(const uint8_t* rec, const CanonicalMut& dst) {
    std::memset(dst.w1_nib, 0, CANON_W1_NIB);
    std::memset(dst.w2_nib, 0, CANON_W2_NIB);
    for (int r = 0; r < NH; r++) {
        for (int b = 0; b < NB1; b++) dst.w1_scale[(size_t)r * NB1 + b] = rec[w1_scale_pos(r, b)];
        for (int i = 0; i < NI; i++) { size_t p; int sh; w1_code_pos(r, i, p, sh); canon_or(dst.w1_nib, (size_t)r * NI + i, (rec[p] >> sh) & 15u); }
    }
    for (int o = 0; o < NO; o++) {
        for (int B = 0; B < NB2; B++) dst.w2_scale[(size_t)o * NB2 + B] = rec[w2_scale_pos(o, B)];
        for (int j = 0; j < NH; j++) { size_t p; int sh; w2_code_pos(o, j, p, sh); canon_or(dst.w2_nib, (size_t)o * NH + j, (rec[p] >> sh) & 15u); }
    }
}

static const double MAG[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
static inline double code_value(unsigned c) { const double m = MAG[c & 7]; return (c & 8) ? -m : m; }

void reference_evaluate(const float* x, const Canonical* experts, const float* weights, int n, double* out, uint64_t* zero_count) {
    std::vector<double> h(NH);
    uint64_t zc = 0;
    for (int o = 0; o < NO; o++) out[o] = 0.0;
    for (int e = 0; e < n; e++) {
        const Canonical& c = experts[e];
        for (int r = 0; r < NH; r++) {
            double z = 0;
            for (int b = 0; b < NB1; b++) {
                double s = 0;
                for (int i = 0; i < 32; i++) s += code_value(canon_get(c.w1_nib, (size_t)r * NI + 32 * b + i)) * (double)x[32 * b + i];
                z += std::ldexp(s, (int)c.w1_scale[(size_t)r * NB1 + b] - 127);
            }
            h[r] = act_ref(z);
            zc += (h[r] == 0.0);
        }
        const double g = (double)weights[e];
        for (int o = 0; o < NO; o++) {
            double y = 0;
            for (int B = 0; B < NB2; B++) {
                double s = 0;
                for (int j = 0; j < 32; j++) s += code_value(canon_get(c.w2_nib, (size_t)o * NH + 32 * B + j)) * h[32 * B + j];
                y += std::ldexp(s, (int)c.w2_scale[(size_t)o * NB2 + B] - 127);
            }
            out[o] += g * y;
        }
    }
    if (zero_count) *zero_count = zc;
}

// ====================================================================================================
// input quantisation + thread placement helpers
// ====================================================================================================
namespace {

static void quantise_x(const float* x, XDigits& q) {
    const int M = 8355711;                // 127 * (1 + 256 + 65536)
    for (int b = 0; b < NB1; b++) {
        float mx = 0;
        for (int i = 0; i < 32; i++) { const float a = std::fabs(x[32 * b + i]); if (a > mx) mx = a; }
        const double step = (mx > 0 && mx <= 3.0e38f) ? (double)mx / M : 1.0;
        int sum[3] = {0, 0, 0};
        for (int i = 0; i < 32; i++) {
            double v = (double)x[32 * b + i] / step;
            if (!(v > -(double)M)) v = -(double)M;        // also maps NaN to -M (garbage in, garbage out, no UB)
            if (v > (double)M) v = (double)M;
            int X = (int)std::lrint(v);
            for (int d = 0; d < 3; d++) { const int dg = ((X + 128) & 255) - 128; q.d[d][32 * b + i] = (int8_t)dg; sum[d] += dg; X = (X - dg) >> 8; }
        }
        for (int d = 0; d < 3; d++) q.corr[d][b] = -12 * sum[d];
        q.half_step[b] = (float)(step * 0.5);
    }
}

// the canonical quantisation of src/cpu/canon.h (power-of-two step per block), same XDigits layout
static void quantise_x_p2(const float* x, XDigits& q) {
    for (int b = 0; b < NB1; b++) {
        int8_t d[3][32];
        canon::quant_block(x + 32 * b, d, &q.half_step[b]);
        for (int t = 0; t < 3; t++) {
            int s = 0;
            for (int i = 0; i < 32; i++) { q.d[t][32 * b + i] = d[t][i]; s += d[t][i]; }
            q.corr[t][b] = -12 * s;
        }
    }
}

struct alignas(64) PadAtomicI32 { std::atomic<int32_t> v{0}; char pad[60]; };
struct alignas(64) PadAtomicU64 { std::atomic<uint64_t> v{0}; char pad[56]; };

int64_t qpc_now() { LARGE_INTEGER c; QueryPerformanceCounter(&c); return c.QuadPart; }

// first logical CPU of every physical core, then the SMT siblings (processor group 0 only)
std::vector<DWORD_PTR> core_masks(int& physical_cores) {
    std::vector<DWORD_PTR> first, second;
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    std::vector<char> buf(len ? len : 1);
    if (len && GetLogicalProcessorInformationEx(RelationProcessorCore, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)buf.data(), &len)) {
        for (DWORD off = 0; off < len;) {
            auto* p = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)(buf.data() + off);
            if (p->Relationship == RelationProcessorCore && p->Processor.GroupMask[0].Group == 0) {
                const DWORD_PTR m = p->Processor.GroupMask[0].Mask;
                const DWORD_PTR lo = m & (~m + 1);
                if (lo) first.push_back(lo);
                const DWORD_PTR rest = m & ~lo;
                if (rest) second.push_back(rest & (~rest + 1));
            }
            off += p->Size;
        }
    }
    if (first.empty()) first.push_back(1);
    physical_cores = (int)first.size();
    first.insert(first.end(), second.begin(), second.end());
    return first;
}

// ---- placement from the process affinity mask (Pool::Options::leave_first_core)
struct UsableCore {
    DWORD_PTR first = 0;    // the lowest logical CPU of the core that the process may use
    DWORD_PTR rest = 0;     // its other allowed logical CPUs (SMT siblings)
    int eff = 0;            // EfficiencyClass (higher = more performant; 0 everywhere on a homogeneous processor)
};
static inline DWORD_PTR low_bit(DWORD_PTR m) { return m & (~m + 1); }
static int bit_index(DWORD_PTR m) { int i = 0; while (m > 1) { m >>= 1; i++; } return i; }

// Physical cores of processor group 0 that have at least one logical CPU in `allowed`, in the system's order.
static std::vector<UsableCore> usable_cores(DWORD_PTR allowed) {
    std::vector<UsableCore> cores;
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    std::vector<char> buf(len ? len : 1);
    if (len && GetLogicalProcessorInformationEx(RelationProcessorCore, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)buf.data(), &len)) {
        for (DWORD off = 0; off < len;) {
            auto* p = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)(buf.data() + off);
            if (p->Relationship == RelationProcessorCore && p->Processor.GroupMask[0].Group == 0) {
                const DWORD_PTR m = p->Processor.GroupMask[0].Mask & allowed;
                if (m) {
                    UsableCore c;
                    c.first = low_bit(m);
                    c.rest = m & ~c.first;
                    c.eff = (int)p->Processor.EfficiencyClass;
                    cores.push_back(c);
                }
            }
            off += p->Size;
        }
    }
    if (cores.empty())                       // topology unavailable: every allowed logical CPU counts as a core
        for (DWORD_PTR m = allowed; m; m &= m - 1) { UsableCore c; c.first = low_bit(m); cores.push_back(c); }
    return cores;
}

static std::string cpu_list(const std::vector<DWORD_PTR>& v) {
    std::string s;
    for (size_t i = 0; i < v.size(); i++) { if (i) s += ","; s += std::to_string(bit_index(v[i])); }
    return s;
}

static bool select_avx512(Kernel k) {
    if (k == Kernel::AVX2) return false;
    if (k == Kernel::AVX512) return nc::cpu_has_avx512();
    return nc::cpu_use_avx512();
}

} // namespace

// ====================================================================================================
// pool
// ====================================================================================================
struct Pool::Impl {
    // ---- shared, written by the caller only while no worker is inside a call (closed == true and joined == 0)
    struct Job {
        const float* x = nullptr;
        const uint8_t* const* experts = nullptr;
        const float* weights = nullptr;
        int n = 0, bpt = 2, tasks_per_expert = 0, total = 0, active = 0, next_pf = 0, w1_kernel = 0;
        bool touch_w2 = true;
        // evaluate_each: per-task partials part[task][NO], then reduce tasks (expert, 64-output slice)
        bool each = false;
        float* part = nullptr;         // unused since the partials live with their workers (kept for the layout comment)
        float** pptr = nullptr;        // [total] the partial of every task
        float* const* outs = nullptr;  // [n * nin]: the row of expert e for input i at [e * nin + i], null = not wanted
        int nin = 1;                   // inputs: 1, or 2 (evaluate_pair_start)
        int total2 = 0;
        const uint8_t* alt = nullptr;  // evaluate_each: alt[e] != 0 = experts[e] is evaluated by altk
        const AltKernel* altk = nullptr;
        bool tail = false;             // Tuning::tail
        const uint16_t* order = nullptr;   // Tuning::spread_warm: the task behind every claim (null: in their order)
    } job;
    std::unique_ptr<PadAtomicI32[]> edone;   // [edone_cap] evaluate_each with Tuning::tail: tasks completed per expert
    int edone_cap = 0;
    XDigits xq[2];
    KernelOps ops{};
    bool use_avx512 = false;
    size_t part_cap = 0;           // tasks the per-worker partial buffers hold
    std::vector<float*> pptr_mem;  // [part_cap] partial of every task of the current call
    std::vector<uint16_t> order, warm_tasks, cold_tasks;       // Job::order
    void spread_warm();

    WarmList warm;             // what idle workers read ahead
    PadAtomicU64 gen;          // bumped once per evaluate(): "there is work"
    PadAtomicI32 next;         // next unclaimed task
    PadAtomicI32 done;         // tasks completed (evaluate_each)
    PadAtomicI32 next2;        // next unclaimed reduce task
    PadAtomicI32 joined;       // workers currently inside the call
    PadAtomicI32 closed;       // 1 = no worker may enter (Dekker pair with `joined`)
    PadAtomicI32 sleepers;     // workers blocked (or about to block) on `sem`
    std::atomic<bool> quit{false};
    std::atomic_flag in_call = ATOMIC_FLAG_INIT;   // guards against concurrent evaluate() on one pool
    bool started = false;                          // evaluate_each_start returned, evaluate_each_join not yet called

    int nthreads = 1;
    Worker* workers = nullptr;
    std::vector<std::thread> threads;
    std::vector<DWORD_PTR> masks;
    std::vector<DWORD_PTR> tmask;  // [nthreads] the logical CPU of every worker (tmask[0] = the caller's)
    std::string where;             // Pool::placement()
    HANDLE sem = nullptr;
    int64_t spin_ticks = 0;
    bool pin = true, hybrid = false;
    DWORD caller_tid = 0;
    DWORD_PTR caller_old_mask = 0;

    void run_tasks(Worker& w);
    void worker_main(int tid);
    void park(uint64_t last);
};

void Pool::Impl::spread_warm() {
    Job& J = job;
    const int tpe = J.tasks_per_expert;
    warm_tasks.clear();
    cold_tasks.clear();
    for (int e = 0; e < J.n; e++) {
        const size_t have = J.alt[e] ? warm.warmed(J.experts[e]) : 0;
        for (int u = 0; u < tpe; u++) {
            const bool in = have && (size_t)(J.altk->w1_stream(J.experts[e], u) - J.experts[e]) + 8192 <= have;
            (in ? warm_tasks : cold_tasks).push_back((uint16_t)(e * tpe + u));
        }
    }
    const size_t a = warm_tasks.size(), b = cold_tasks.size();
    if (!a || !b) return;
    order.clear();
    for (size_t i = 0, j = 0; i < a || j < b;) order.push_back(j >= b || (i < a && i * b <= j * a) ? warm_tasks[i++] : cold_tasks[j++]);
    J.order = order.data();
}

void Pool::Impl::run_tasks(Worker& w) {
    const int bpt = job.bpt, tpe = job.tasks_per_expert, total = job.total;
    const bool each = job.each;
    // Tuning::tail: a task is claimed ahead (to prefetch it) only while more tasks than threads are left; at the end of a
    // call a thread claims when it is free, so no task waits behind another thread's current one
    const bool tail = each && job.tail;
    const int ahead = tail ? total - job.active : total;
    const uint16_t* const order = job.order;
    auto claim = [&]() { const int c = next.v.fetch_add(1, std::memory_order_relaxed); return order && c < total ? (int)order[c] : c; };
    auto claim_ahead = [&]() { return tail && next.v.load(std::memory_order_relaxed) >= ahead ? -1 : claim(); };
    auto completed = [&](int e) {
        if (tail) edone[(size_t)e].v.fetch_add(1, std::memory_order_release);
        else done.v.fetch_add(1, std::memory_order_release);
    };
    int k = claim();
    // a task with two inputs runs once per input that uses its expert, back to back: the second pass finds the weights in
    // the cache. `last` = the task's last pass (the next task is claimed there)
    const int nin = each ? job.nin : 1;
    for (int in = 0; k < total;) {
        if (nin == 2 && in == 0 && !job.outs[(k / tpe) * 2]) in = 1;
        const bool last = nin == 1 || in == 1 || !job.outs[(k / tpe) * 2 + 1];
        const XDigits& xq = this->xq[in];
        float* out = w.out;
        if (each) {                                          // the task's own partial, from +0, in this worker's memory
            out = w.lpart + (size_t)(w.lused++) * NO;
            job.pptr[nin == 1 ? k : ((k / tpe) * 2 + in) * tpe + k % tpe] = out;
            // (a task of the second layout clears its partial itself)
            if (!(tail && job.alt && job.alt[k / tpe])) std::memset(out, 0, sizeof(float) * NO);
            w.dirty = true;
        } else if (!w.dirty) { std::memset(w.out, 0, sizeof(w.out)); w.dirty = true; }
        const int e = k / tpe, b0 = (k % tpe) * bpt, b1 = (b0 + bpt < NB2) ? b0 + bpt : NB2;
        const uint8_t* ex = job.experts[e];
        if (job.alt && job.alt[e]) {                         // a record of the second layout (evaluate_each only: bpt == 2)
            const int kn = last ? claim_ahead() : -1;
            const uint8_t* pf = nullptr;
            const uint8_t* pfe = nullptr;
            if (kn >= 0 && kn < total && job.next_pf > 0) {
                const int en = kn / tpe;
                if (job.alt[en]) {
                    pf = job.altk->w1_stream(job.experts[en], kn % tpe);
                    if (job.altk->hint_next) job.altk->hint_next(job.experts[en], kn % tpe);
                } else pf = job.experts[en] + (size_t)(2 * ((kn % tpe) * bpt)) * W1_GROUP_BYTES;
                pfe = pf + job.next_pf;
            }
            job.altk->task(xq, ex, k % tpe, out, w.alt_scratch, pf, pfe, job.touch_w2);
            if (!last) { in = 1; continue; }
            in = 0;
            completed(e);
            k = kn >= 0 ? kn : claim();
            continue;
        }
        ops.task_w1(w, xq, job.x, ex, each ? 1.0f : job.weights[e], b0, b1, job.w1_kernel, each);
        // claim the next task now: its W1 stream is prefetched while this task's W2 is decoded
        const int kn = last ? claim_ahead() : -1;
        if (kn >= 0 && kn < total && job.next_pf > 0) {
            const int en = kn / tpe;
            if (job.alt && job.alt[en]) {
                w.pf_cur = job.altk->w1_stream(job.experts[en], kn % tpe);
                if (job.altk->hint_next) job.altk->hint_next(job.experts[en], kn % tpe);
            } else w.pf_cur = job.experts[en] + (size_t)(2 * ((kn % tpe) * bpt)) * W1_GROUP_BYTES;
            w.pf_end = w.pf_cur + job.next_pf;
        } else w.pf_cur = w.pf_end = nullptr;
        ops.task_w2(w, ex, b0, b1, out, job.touch_w2);
        if (!last) { in = 1; continue; }
        in = 0;
        if (each) completed(e);
        k = kn >= 0 ? kn : claim();
    }
    if (!each) return;
    // phase 2: once every task (Tuning::tail: every task of expert e) is complete, outs[e][slice] = +0 + part[e][0] +
    // part[e][1] + ... (task order)
    if (!tail) while (done.v.load(std::memory_order_acquire) < total) _mm_pause();
    const int total2 = job.total2;
    for (int k2 = next2.v.fetch_add(1, std::memory_order_relaxed); k2 < total2; k2 = next2.v.fetch_add(1, std::memory_order_relaxed)) {
        const int e = k2 / (NO / 64), sl = (k2 % (NO / 64)) * 64;         // e: the row, expert * nin + input
        if (!job.outs[e]) continue;
        if (tail) while (edone[(size_t)(e / nin)].v.load(std::memory_order_acquire) < tpe) _mm_pause();
        ops.reduce_each(job.pptr + (size_t)e * tpe, tpe, sl, job.outs[e] + sl);
    }
}

// Block until the caller releases the semaphore. Lost wake-ups are impossible: the worker announces itself
// in `sleepers` and then re-reads `gen`; the caller bumps `gen` and then reads `sleepers` (both seq_cst).
void Pool::Impl::park(uint64_t last) {
    sleepers.v.fetch_add(1);
    if (gen.v.load() != last || quit.load()) {
        int32_t s = sleepers.v.load();
        while (s > 0) { if (sleepers.v.compare_exchange_weak(s, s - 1)) return; }
    }
    WaitForSingleObject(sem, INFINITE);
}

void Pool::Impl::worker_main(int tid) {
    if (pin) SetThreadAffinityMask(GetCurrentThread(), tmask[(size_t)tid]);
    Worker& w = workers[tid];
    uint64_t last = 0;
    for (;;) {
        int64_t t0 = 0;
        unsigned spins = 0;
        uint64_t g;
        for (;;) {                                           // wait for the next call: spin, then block
            g = gen.v.load(std::memory_order_acquire);
            if (g != last) break;
            if (quit.load(std::memory_order_relaxed)) return;
            if (!warm.step()) _mm_pause();
            if ((++spins & 255) == 0) {
                const int64_t now = qpc_now();
                if (!t0) t0 = now;
                if (now - t0 >= spin_ticks) { park(last); t0 = 0; }
            }
        }
        last = g;
        if (quit.load(std::memory_order_relaxed)) return;
        joined.v.fetch_add(1);                               // seq_cst: Dekker pair with the caller's closed=1 / read joined
        if (!closed.v.load() && tid < job.active) run_tasks(w);
        joined.v.fetch_sub(1);
    }
}

Pool::Pool() : Pool(Options{}) {}

Pool::Pool(const Options& opt) : impl_(new Impl) {
    Impl& I = *impl_;
    I.use_avx512 = select_avx512(opt.kernel);
    I.ops = I.use_avx512 ? kernel_ops_avx512() : kernel_ops_avx2();
    int phys = 1;
    I.masks = core_masks(phys);
    I.pin = opt.pin;
    std::string left;                                        // cores left to the system (placement on)
    if (!opt.leave_first_core) {
        I.nthreads = opt.threads > 0 ? opt.threads : phys;
        if (I.nthreads > 64) I.nthreads = 64;
        I.tmask.resize((size_t)I.nthreads);
        for (int t = 0; t < I.nthreads; t++) I.tmask[(size_t)t] = I.masks[(size_t)t % I.masks.size()];
    } else {
        DWORD_PTR proc = 0, sysm = 0;
        if (!GetProcessAffinityMask(GetCurrentProcess(), &proc, &sysm) || !proc) proc = ~(DWORD_PTR)0;
        const std::vector<UsableCore> cores = usable_cores(proc);
        const int C = (int)cores.size();
        for (const UsableCore& c : cores) I.hybrid |= c.eff != cores[0].eff;
        int e = 0;                                           // engine core: the last of the most performant class
        for (int i = 0; i < C; i++) if (cores[(size_t)i].eff >= cores[(size_t)e].eff) e = i;
        const int s = C >= 3 ? (e == 0 ? 1 : 0) : -1;        // the core left to the system
        std::vector<DWORD_PTR> order;                        // helper t (1..) -> order[(t - 1) % size]
        for (int i = 0; i < C; i++) if (i != e && i != s) order.push_back(cores[(size_t)i].first);
        if (I.hybrid) {                                      // the faster cores first: a smaller --threads leaves the slow ones out
            auto eff = [&](DWORD_PTR m) { for (const UsableCore& c : cores) if (c.first == m) return c.eff; return 0; };
            std::stable_sort(order.begin(), order.end(), [&](DWORD_PTR a, DWORD_PTR b) { return eff(a) > eff(b); });
        }
        if (s >= 0) order.push_back(cores[(size_t)s].first);
        auto siblings = [&](int i) { for (DWORD_PTR m = cores[(size_t)i].rest; m; m &= m - 1) order.push_back(low_bit(m)); };
        for (int i = 0; i < C; i++) if (i != e && i != s) siblings(i);
        if (s >= 0) siblings(s);
        siblings(e);
        if (order.empty()) order.push_back(cores[(size_t)e].first);     // one usable logical CPU
        I.nthreads = opt.threads > 0 ? opt.threads : (C >= 3 ? C - 1 : C);
        if (I.nthreads > 64) I.nthreads = 64;
        I.tmask.resize((size_t)I.nthreads);
        I.tmask[0] = cores[(size_t)e].first;
        for (int t = 1; t < I.nthreads; t++) I.tmask[(size_t)t] = order[(size_t)(t - 1) % order.size()];
        bool uses_s = false;
        for (int t = 1; t < I.nthreads; t++)
            if (s >= 0 && (I.tmask[(size_t)t] & (cores[(size_t)s].first | cores[(size_t)s].rest))) uses_s = true;
        const std::string used = " (" + std::to_string(C) + " usable physical cores)";
        left = s < 0 ? "; no core left to the system" + used
             : uses_s ? "; the first core is used too (more threads than the cores between)" + used
                      : "; the core of logical CPU " + cpu_list({cores[(size_t)s].first}) + " is left to the system" + used;
    }
    if (!opt.pin) I.where = std::to_string(I.nthreads) + " threads, not pinned";
    else {
        std::vector<DWORD_PTR> helpers(I.tmask.begin() + 1, I.tmask.end());
        I.where = std::to_string(I.nthreads) + (I.nthreads == 1 ? " thread" : " threads") + ", " +
                  (opt.leave_first_core ? "placed from the process affinity mask" : "fixed logical CPUs") + ": engine thread on logical CPU " +
                  (opt.pin_caller ? cpu_list({I.tmask[0]}) : std::string("(not pinned)")) +
                  (helpers.empty() ? std::string(", no helper") : ", helpers on " + cpu_list(helpers)) + left;
    }
    LARGE_INTEGER f; QueryPerformanceFrequency(&f);
    I.spin_ticks = (int64_t)((double)opt.spin_us * (double)f.QuadPart / 1e6);
    I.sem = CreateSemaphoreW(nullptr, 0, 1 << 20, nullptr);
    I.workers = (Worker*)_aligned_malloc(sizeof(Worker) * (size_t)I.nthreads, 64);
    std::memset((void*)I.workers, 0, sizeof(Worker) * (size_t)I.nthreads);
    I.closed.v.store(1);
    if (opt.pin && opt.pin_caller) {
        I.caller_old_mask = SetThreadAffinityMask(GetCurrentThread(), I.tmask[0]);
        I.caller_tid = GetCurrentThreadId();
        if (!I.caller_old_mask) I.where += " (pinning the engine thread failed: it is not pinned)";
    }
    for (int t = 1; t < I.nthreads; t++) I.threads.emplace_back([this, t] { impl_->worker_main(t); });
}

const char* Pool::kernel_name() const { return impl_->use_avx512 ? "AVX-512" : "AVX2"; }
bool Pool::hybrid() const { return impl_->hybrid; }
const char* Pool::placement() const { return impl_->where.c_str(); }
uint64_t Pool::thread_mask(int t) const { return t >= 0 && t < impl_->nthreads ? (uint64_t)impl_->tmask[(size_t)t] : 0; }

Pool::~Pool() {
    Impl& I = *impl_;
    I.quit.store(true);
    I.gen.v.fetch_add(1);
    ReleaseSemaphore(I.sem, (LONG)I.nthreads, nullptr);
    for (auto& t : I.threads) t.join();
    if (I.caller_old_mask && GetCurrentThreadId() == I.caller_tid) SetThreadAffinityMask(GetCurrentThread(), I.caller_old_mask);
    CloseHandle(I.sem);
    for (int t = 0; t < I.nthreads; t++) if (I.workers[t].lpart) _aligned_free(I.workers[t].lpart);
    for (int t = 0; t < I.nthreads; t++) if (I.workers[t].alt_scratch) _aligned_free(I.workers[t].alt_scratch);
    _aligned_free(I.workers);
    delete impl_;
}

int Pool::threads() const { return impl_->nthreads; }

void Pool::evaluate(const float* x, const uint8_t* const* experts, const float* weights, int n, float* out, Stats* stats) {
    Impl& I = *impl_;
    if (n <= 0) {
        std::memset(out, 0, sizeof(float) * NO);
        if (stats) *stats = Stats{0, 0, 0, 0};
        return;
    }
    if (I.in_call.test_and_set(std::memory_order_acquire)) { std::fputs("ek::Pool::evaluate: concurrent calls on one pool are not allowed\n", stderr); std::abort(); }
    I.warm.stop();
    Impl::Job& J = I.job;
    J.x = x; J.experts = experts; J.weights = weights; J.n = n; J.order = nullptr;
    J.bpt = tuning.blocks_per_task < 1 ? 1 : tuning.blocks_per_task > MAX_BPT ? MAX_BPT : tuning.blocks_per_task;
    J.tasks_per_expert = (NB2 + J.bpt - 1) / J.bpt;
    J.total = n * J.tasks_per_expert;
    J.active = (tuning.active_threads > 0 && tuning.active_threads < I.nthreads) ? tuning.active_threads : I.nthreads;
    J.next_pf = tuning.next_w1_prefetch < 0 ? 0 : tuning.next_w1_prefetch;
    J.w1_kernel = tuning.w1_kernel; J.touch_w2 = tuning.touch_w2;
    if (J.w1_kernel == 1) quantise_x(x, I.xq[0]);
    I.next.v.store(0, std::memory_order_relaxed);
    I.closed.v.store(0);
    I.gen.v.fetch_add(1);
    if (I.sleepers.v.load() > 0) { const int32_t s = I.sleepers.v.exchange(0); if (s > 0) ReleaseSemaphore(I.sem, s, nullptr); }

    I.run_tasks(I.workers[0]);

    I.closed.v.store(1);
    while (I.joined.v.load() != 0) _mm_pause();

    Stats st{0, 0, 0, 0};
    I.ops.reduce_eval(I.workers, I.nthreads, out, st);
    if (stats) *stats = st;
    I.in_call.clear(std::memory_order_release);
}

void Pool::evaluate_each(const float* x, const uint8_t* const* experts, int n, float* const* outs, Stats* stats) {
    evaluate_each(x, experts, nullptr, nullptr, n, outs, stats);
}

void Pool::evaluate_each(const float* x, const uint8_t* const* experts, const uint8_t* alt, const AltKernel* ak, int n, float* const* outs,
                         Stats* stats) {
    if (n <= 0) {
        if (alt && !ak) { std::fputs("ek::Pool::evaluate_each: alt records without an AltKernel\n", stderr); std::abort(); }
        if (stats) *stats = Stats{0, 0, 0, 0};
        return;
    }
    evaluate_each_start(x, experts, alt, ak, n, outs);
    evaluate_each_join(stats);
}

bool Pool::started() const { return impl_->started; }
void Pool::warm(const WarmRange* r, int n) { impl_->warm.set(r, n); }
void Pool::warm_stop() { impl_->warm.stop(); }
void Pool::warm_quiesce() { impl_->warm.quiesce(); }
void Pool::warm_resume() { impl_->warm.resume(); }

void Pool::evaluate_each_start(const float* x, const uint8_t* const* experts, const uint8_t* alt, const AltKernel* ak, int n, float* const* outs) {
    start_(x, nullptr, experts, alt, ak, n, outs);
}
void Pool::evaluate_pair_start(const float* x0, const float* x1, const uint8_t* const* experts, const uint8_t* alt, const AltKernel* ak, int n, float* const* outs) {
    if (!x1) { std::fputs("ek::Pool::evaluate_pair_start: null input\n", stderr); std::abort(); }
    for (int e = 0; e < n; e++) if (!outs[2 * e] && !outs[2 * e + 1]) { std::fputs("ek::Pool::evaluate_pair_start: an expert without a row\n", stderr); std::abort(); }
    start_(x0, x1, experts, alt, ak, n, outs);
}
void Pool::start_(const float* x, const float* x1, const uint8_t* const* experts, const uint8_t* alt, const AltKernel* ak, int n, float* const* outs) {
    Impl& I = *impl_;
    if (alt && !ak) { std::fputs("ek::Pool::evaluate_each: alt records without an AltKernel\n", stderr); std::abort(); }
    if (n <= 0) { std::fputs("ek::Pool::evaluate_each_start: n must be >= 1\n", stderr); std::abort(); }
    if (I.in_call.test_and_set(std::memory_order_acquire)) { std::fputs("ek::Pool::evaluate_each: concurrent calls on one pool are not allowed\n", stderr); std::abort(); }
    I.warm.stop();
    Impl::Job& J = I.job;
    J.x = x; J.experts = experts; J.weights = nullptr; J.n = n;
    J.bpt = 2;                                               // the canonical task (canon.h step 4)
    J.tasks_per_expert = (NB2 + J.bpt - 1) / J.bpt;
    J.total = n * J.tasks_per_expert;
    J.active = (tuning.active_threads > 0 && tuning.active_threads < I.nthreads) ? tuning.active_threads : I.nthreads;
    J.next_pf = tuning.next_w1_prefetch < 0 ? 0 : tuning.next_w1_prefetch;
    J.w1_kernel = 1; J.touch_w2 = tuning.touch_w2;
    J.each = true;
    J.outs = outs;
    J.nin = x1 ? 2 : 1;
    J.total2 = n * J.nin * (NO / 64);
    if ((size_t)(J.total * J.nin) > I.part_cap) {
        I.part_cap = (size_t)(J.total * J.nin);
        I.pptr_mem.assign(I.part_cap, nullptr);
        for (int t = 0; t < I.nthreads; t++) {
            Worker& w = I.workers[t];
            if (w.lpart) _aligned_free(w.lpart);
            w.lpart = (float*)_aligned_malloc(I.part_cap * NO * sizeof(float), 64);
            if (!w.lpart) { std::fputs("ek::Pool::evaluate_each: out of memory\n", stderr); std::abort(); }
            w.lcap = (int)I.part_cap;
        }
    }
    for (int t = 0; t < I.nthreads; t++) I.workers[t].lused = 0;
    J.alt = nullptr;
    J.altk = nullptr;
    if (alt) {
        bool any = false;
        for (int k = 0; k < n; k++) any |= alt[k] != 0;
        if (any) {
            for (int t = 0; t < I.nthreads; t++) {                // worker scratch of the second layout (no worker is inside a call)
                Worker& w = I.workers[t];
                if (w.alt_cap < ak->scratch_bytes) {
                    if (w.alt_scratch) _aligned_free(w.alt_scratch);
                    w.alt_scratch = _aligned_malloc(ak->scratch_bytes, 64);
                    if (!w.alt_scratch) { std::fputs("ek::Pool::evaluate_each: out of memory\n", stderr); std::abort(); }
                    w.alt_cap = ak->scratch_bytes;
                }
            }
            J.alt = alt;
            J.altk = ak;
        }
    }
    J.pptr = I.pptr_mem.data();
    J.tail = tuning.tail;
    J.order = nullptr;
    if (tuning.spread_warm && J.alt && !J.tail && J.total <= 65535) I.spread_warm();
    if (J.tail) {
        if (I.edone_cap < n) { I.edone.reset(new PadAtomicI32[(size_t)n]); I.edone_cap = n; }
        for (int e = 0; e < n; e++) I.edone[(size_t)e].v.store(0, std::memory_order_relaxed);
    }
    for (int i = 0; i < J.nin; i++) {
        if (tuning.vec_quant && I.ops.quantise_p2) I.ops.quantise_p2(i ? x1 : x, I.xq[i]);
        else quantise_x_p2(i ? x1 : x, I.xq[i]);
    }
    I.next.v.store(0, std::memory_order_relaxed);
    I.next2.v.store(0, std::memory_order_relaxed);
    I.done.v.store(0, std::memory_order_relaxed);
    I.closed.v.store(0);
    I.gen.v.fetch_add(1);
    if (I.sleepers.v.load() > 0) { const int32_t s = I.sleepers.v.exchange(0); if (s > 0) ReleaseSemaphore(I.sem, s, nullptr); }
    I.started = true;
}

void Pool::evaluate_each_join(Stats* stats) {
    Impl& I = *impl_;
    if (!I.started) { std::fputs("ek::Pool::evaluate_each_join without evaluate_each_start\n", stderr); std::abort(); }
    Impl::Job& J = I.job;
    I.run_tasks(I.workers[0]);                               // phase 1 + phase 2; returns when every reduce task is claimed

    I.closed.v.store(1);
    while (I.joined.v.load() != 0) _mm_pause();
    J.each = false;
    J.alt = nullptr;
    J.altk = nullptr;
    Stats st{0, 0, 0, 0};
    for (int t = 0; t < I.nthreads; t++) {
        Worker& w = I.workers[t];
        if (!w.dirty) continue;
        st.weight_bytes += w.bytes; st.active_columns += w.cols; st.active_blocks += w.blocks; st.threads_used++;
        w.bytes = 0; w.cols = 0; w.blocks = 0; w.dirty = false;
    }
    if (stats) *stats = st;
    I.started = false;
    I.in_call.clear(std::memory_order_release);
}

} // namespace ek
