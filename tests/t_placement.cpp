// t_placement.cpp — the thread placement of the CPU expert pool (ek::Pool::Options::leave_first_core, "Thread
// placement" in src/cpu/expert_kernel.h) under process affinity masks this test sets on ITSELF: all logical CPUs,
// fewer cores, one logical CPU per core ("hyper-threading off"), only second logical CPUs, two cores, one core, one
// logical CPU, scattered cores; default and explicit thread counts; and the fixed placement (off). No GPU, no model.
// Expected values come from an independent reading of the topology (GetLogicalProcessorInformationEx).
//   build: & .\build.ps1 t_placement   ->  build\t_placement.exe      prints "ALL: PASS"
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <cstdio>
#include <vector>

#include "cpu/expert_kernel.h"

static int g_fail = 0, g_checks = 0;
#define CHECK(c, ...)                                                                \
    do {                                                                             \
        g_checks++;                                                                  \
        if (!(c)) { g_fail++; printf("  FAIL line %d: %s | ", __LINE__, #c); printf(__VA_ARGS__); printf("\n"); } \
    } while (0)

typedef unsigned long long u64;
static int popc(u64 m) { int n = 0; while (m) { m &= m - 1; n++; } return n; }
static u64 low(u64 m) { return m & (~m + 1); }

// physical cores of group 0: their full logical-CPU masks, in the system's order
static std::vector<u64> topo() {
    std::vector<u64> cores;
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    std::vector<char> buf(len);
    GetLogicalProcessorInformationEx(RelationProcessorCore, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)buf.data(), &len);
    for (DWORD off = 0; off < len;) {
        auto* p = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)(buf.data() + off);
        if (p->Processor.GroupMask[0].Group == 0) cores.push_back((u64)p->Processor.GroupMask[0].Mask);
        off += p->Size;
    }
    return cores;
}

static u64 caller_affinity() {        // the calling thread's current mask (read by setting it to the process mask, then back)
    DWORD_PTR proc = 0, sys = 0;
    GetProcessAffinityMask(GetCurrentProcess(), &proc, &sys);
    const u64 m = (u64)SetThreadAffinityMask(GetCurrentThread(), proc);
    SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)m);
    return m;
}

static void one(const std::vector<u64>& cores, u64 proc, int threads, bool on) {
    if (!SetProcessAffinityMask(GetCurrentProcess(), (DWORD_PTR)proc)) { printf("  (mask %llx refused by the system: skipped)\n", proc); return; }
    std::vector<u64> use;                       // usable cores: the allowed part of each
    for (u64 c : cores) if (c & proc) use.push_back(c & proc);
    const int C = (int)use.size();
    const u64 before = caller_affinity();
    ek::Pool::Options o;
    o.threads = threads;
    o.leave_first_core = on;
    {
        ek::Pool pool(o);
        const int n = pool.threads();
        printf("  mask %04llx threads %2d %-3s: %s\n", proc, threads, on ? "on" : "off", pool.placement());
        if (!on) {
            CHECK(n == (threads > 0 ? threads : (int)cores.size()), "off: %d threads", n);
            CHECK(pool.thread_mask(0) == low(cores[0]), "off: engine thread on %llx", pool.thread_mask(0));
            return;
        }
        const int want = threads > 0 ? threads : (C >= 3 ? C - 1 : C);
        CHECK(n == want, "%d threads, expected %d", n, want);
        // every thread on ONE allowed logical CPU
        for (int t = 0; t < n; t++) CHECK(popc(pool.thread_mask(t)) == 1 && (pool.thread_mask(t) & proc), "thread %d mask %llx", t, pool.thread_mask(t));
        // the engine thread: lowest allowed logical CPU of the last usable core (homogeneous processor), and really pinned there
        CHECK(pool.thread_mask(0) == low(use[(size_t)C - 1]), "engine thread %llx, expected %llx", pool.thread_mask(0), low(use[(size_t)C - 1]));
        CHECK(caller_affinity() == pool.thread_mask(0), "the constructing thread runs on %llx", caller_affinity());
        // the first usable core is left free while the threads fit on the cores between (3+ cores)
        if (C >= 3 && n <= C - 1)
            for (int t = 1; t < n; t++) CHECK(!(pool.thread_mask(t) & use[0]), "helper %d on the first core (%llx)", t, pool.thread_mask(t));
        // helpers on distinct cores, none on the engine core, while there are enough cores
        const int distinct_max = C >= 3 ? C - 1 : C;
        if (n <= distinct_max) {
            u64 seen = 0;
            for (int t = 0; t < n; t++) {
                int core = -1;
                for (int k = 0; k < C; k++) if (use[(size_t)k] & pool.thread_mask(t)) core = k;
                CHECK(core >= 0 && !((seen >> core) & 1), "thread %d shares core %d", t, core);
                if (core >= 0) seen |= 1ull << core;
            }
        }
    }
    CHECK(caller_affinity() == before, "the destructor restored the caller's mask (%llx, was %llx)", caller_affinity(), before);
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const std::vector<u64> cores = topo();
    DWORD_PTR proc0 = 0, sys = 0;
    GetProcessAffinityMask(GetCurrentProcess(), &proc0, &sys);
    printf("%zu physical cores in group 0; process mask %llx, system mask %llx\n", cores.size(), (u64)proc0, (u64)sys);
    u64 all = (u64)proc0;
    std::vector<u64> masks = {all};
    auto add = [&](u64 m) { m &= all; if (m) masks.push_back(m); };
    u64 first_lps = 0, second_lps = 0;
    for (u64 c : cores) { first_lps |= low(c); if (c & ~low(c)) second_lps |= low(c & ~low(c)); }
    u64 six = 0;
    for (size_t k = 0; k < cores.size() && k < 6; k++) six |= cores[k];
    add(six);                                    // only 6 cores
    add(first_lps);                              // one logical CPU per core (as with hyper-threading off)
    add(second_lps);                             // only the second logical CPUs
    add(all & ~low(all));                        // the first logical CPU excluded
    if (cores.size() >= 2) add(cores[0] | cores[1]);   // two cores
    add(cores[0]);                               // one core
    add(low(cores[0]));                          // one logical CPU
    if (cores.size() >= 3) add(cores[2]);        // one core that is not the first
    u64 scat = 0;
    for (size_t k = 0; k < cores.size(); k += 3) scat |= cores[k];
    add(scat);                                   // scattered cores
    for (u64 m : masks) one(cores, m, 0, true);
    for (int t : {1, 2, 3, (int)cores.size(), (int)cores.size() + 4, 2 * (int)cores.size() + 3}) one(cores, all, t, true);
    one(cores, six, 9, true);
    one(cores, all, 0, false);
    one(cores, all, 5, false);
    SetProcessAffinityMask(GetCurrentProcess(), proc0);
    printf("%d checks, %d failed\n", g_checks, g_fail);
    printf(g_fail ? "ALL: FAIL\n" : "ALL: PASS\n");
    return g_fail ? 1 : 0;
}
