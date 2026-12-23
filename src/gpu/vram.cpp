#include "vram.h"
#include <windows.h>
#include <algorithm>
#include <mutex>
#include <stdio.h>
#include "nvml.h"

namespace nc::gpu {

static std::mutex g_mu;                  // everything below (the engine thread, and a poll from another one)
static bool g_on = false, g_lost = false;
static int g_budget = 0;                 // depth of VramBudgetRule
static size_t g_floor = 0, g_reserve = 0;
static u64 g_free = 0;                   // the last reading ...
static u64 g_bytes = 0;                  // ... and gpu::device_bytes() at that time
static double g_t = 0, g_tick = 0;       // its time; the last look of vram_low()
static bool (*g_reader)(u64*, u64*) = nullptr;

static double now_ms() {
    static const double k = [] { LARGE_INTEGER f; QueryPerformanceFrequency(&f); return 1e3 / (double)f.QuadPart; }();
    LARGE_INTEGER c;
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart * k;
}

static bool read_card(u64* total, u64* free) { return g_reader ? g_reader(total, free) : nvml::memory(total, free); }

static bool refresh() {
    u64 t = 0, f = 0;
    if (!read_card(&t, &f)) {
        g_on = false;
        g_lost = true;
        fprintf(stderr, "vram: NVML does not answer any more: the slab follows cuMemGetInfo again\n");
        return false;
    }
    g_bytes = device_bytes();
    g_free = f;
    g_t = now_ms();
    return true;
}

static size_t phys_locked() {
    const double t = now_ms();
    if (t - device_alloc_ms() >= 20.0 && t - g_t >= 50.0 && !refresh()) return 0;
    const u64 b = device_bytes();
    if (b >= g_bytes) return g_free > b - g_bytes ? (size_t)(g_free - (b - g_bytes)) : 0;
    return (size_t)(g_free + (g_bytes - b));
}

static void settle() {
    const double left = 20.0 - (now_ms() - device_alloc_ms());
    if (left > 0) Sleep((DWORD)left + 1);
}

std::string vram_phys_open(size_t floor, size_t reserve) {
    std::lock_guard<std::mutex> g(g_mu);
    g_on = g_lost = false;
    if (!g_reader && !nvml::memory_open(pci_bus_id().c_str())) return "NVML is not available for this card";
    u64 t = 0, f = 0;
    settle();
    if (!read_card(&t, &f)) return "NVML does not report the memory of this card";
    const u64 ct = (u64)mem_total();
    if (t < ct - ct / 20 || t > ct + ct / 20 || f > t)
        return strf("NVML and CUDA disagree (%.0f and %.0f MB in all, %.0f MB free)", t / 1048576.0, ct / 1048576.0, f / 1048576.0);
    g_floor = floor;
    g_reserve = reserve;
    g_on = refresh();
    return g_on ? "" : "NVML does not report the memory of this card";
}

void vram_phys_close() { std::lock_guard<std::mutex> g(g_mu); g_on = g_lost = false; }
bool vram_phys_on() { std::lock_guard<std::mutex> g(g_mu); return g_on; }
size_t vram_phys_floor() { std::lock_guard<std::mutex> g(g_mu); return g_on ? g_floor : 0; }
size_t vram_phys_free() { std::lock_guard<std::mutex> g(g_mu); return g_on ? phys_locked() : 0; }

bool vram_phys_check(size_t bytes) {
    std::lock_guard<std::mutex> g(g_mu);
    if (!g_on) return false;
    const u64 before = g_free;
    settle();
    if (!refresh()) return false;
    const u64 seen = before > g_free ? before - g_free : 0;
    if (seen + bytes / 10 >= bytes) return true;
    g_on = false;
    fprintf(stderr, "vram: %.0f MB were allocated and NVML shows %.0f MB less: the slab follows cuMemGetInfo\n", bytes / 1048576.0, seen / 1048576.0);
    return false;
}

size_t vram_free() {
    {
        std::lock_guard<std::mutex> g(g_mu);
        if (g_on && !g_budget) {
            const size_t p = phys_locked();
            if (g_on) return p + g_reserve > g_floor ? p + g_reserve - g_floor : 0;
        }
    }
    return mem_free();
}

bool vram_low() {
    std::lock_guard<std::mutex> g(g_mu);
    if (g_lost) { g_lost = false; return mem_free() < g_reserve; }
    if (!g_on || g_budget) return false;
    const double t = now_ms();
    if (t - g_tick < 250.0) return false;
    g_tick = t;
    const size_t p = phys_locked();
    return g_on && p < g_floor;
}

bool vram_phys_poll(size_t* free_bytes) {
    std::lock_guard<std::mutex> g(g_mu);
    u64 t = 0, f = 0;
    if (!g_on || !read_card(&t, &f)) return false;
    *free_bytes = (size_t)f;
    return true;
}

VramBudgetRule::VramBudgetRule() { std::lock_guard<std::mutex> g(g_mu); g_budget++; }
VramBudgetRule::~VramBudgetRule() { std::lock_guard<std::mutex> g(g_mu); g_budget--; }
VramPhysRule::VramPhysRule() { std::lock_guard<std::mutex> g(g_mu); depth = g_budget; g_budget = 0; }
VramPhysRule::~VramPhysRule() { std::lock_guard<std::mutex> g(g_mu); g_budget = depth; }

void vram_dbg_set_reader(bool (*fn)(u64*, u64*)) { std::lock_guard<std::mutex> g(g_mu); g_reader = fn; }

} // namespace nc::gpu
