// t_vram.cpp - which figure of free VRAM the slab and the caches follow (gpu/vram.h), with a made-up card. A few MB of VRAM.
#include <windows.h>
#include <stdio.h>
#include "../src/gpu/expert.h"
#include "../src/gpu/vram.h"
using namespace nc;

static int g_fail = 0;
#define T(c, ...) do { const bool ok_ = (c); if (!ok_) g_fail++; printf("%s  ", ok_ ? "ok  " : "FAIL"); printf(__VA_ARGS__); printf("\n"); } while (0)
static const size_t MB = (size_t)1 << 20;

// the card: `others` MB held by other programs, this process's bytes show `late` readings after they were taken
static u64 g_total, g_others;
static bool g_dead = false, g_blind = false;
static int g_reads = 0;
static bool card(u64* total, u64* free) {
    g_reads++;
    if (g_dead) return false;
    *total = g_total;
    *free = g_total - g_others - (g_blind ? 0 : gpu::device_bytes());
    return true;
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    gpu::init();
    g_total = gpu::mem_total();
    {
        u64 t = 0, f = 0;
        const std::string why = gpu::vram_phys_open(512 * MB, 256 * MB);
        printf("the real card (bus %s): %s, %.0f MB physically free, %.0f by cuMemGetInfo\n", gpu::pci_bus_id().c_str(), why.empty() ? "on" : why.c_str(),
               gpu::vram_phys_free() / 1048576.0, gpu::mem_free() / 1048576.0);
        (void)t; (void)f;
        gpu::vram_phys_close();
        T(gpu::vram_free() / MB == gpu::mem_free() / MB, "off: vram_free is cuMemGetInfo's figure");
    }
    gpu::vram_dbg_set_reader(card);
    g_total = gpu::mem_total() / 2;
    T(!gpu::vram_phys_open(512 * MB, 256 * MB).empty() && !gpu::vram_phys_on(), "another size of card: refused");
    g_total = gpu::mem_total();
    g_dead = true;
    T(!gpu::vram_phys_open(512 * MB, 256 * MB).empty(), "no answer: refused");
    g_dead = false;

    const int L = 256, H = 512;
    const size_t stride = (gpu::expert_record_bytes(L, H) + 255) & ~(size_t)255;
    gpu::ExpertSlab* s = gpu::slab_create_dims(L, H, 4, 8, nullptr, 8);
    const size_t chunk = 8 * stride;
    g_others = g_total - gpu::device_bytes() - 512 * MB - 5 * chunk - chunk / 2;      // 5.5 chunks above the floor
    T(gpu::vram_phys_open(512 * MB, 256 * MB).empty() && gpu::vram_phys_on(), "on");
    T(gpu::vram_free() == 256 * MB + 5 * chunk + chunk / 2, "vram_free counts from the floor");
    { const gpu::VramBudgetRule b; T(gpu::vram_free() / MB == gpu::mem_free() / MB, "budget rule: cuMemGetInfo again");
      const gpu::VramPhysRule p; T(gpu::vram_free() == 256 * MB + 5 * chunk + chunk / 2, "physical rule inside it"); }
    int r0 = g_reads;
    const int got = gpu::slab_grow(s, 1000, 256 * MB);
    T(got == 40 && g_reads - r0 <= 1, "the slab grows by 5 chunks at once and stops (%d slots, %d readings: its own allocations are counted)", got, g_reads - r0);
    Sleep(60);
    T(gpu::vram_phys_free() == 512 * MB + chunk / 2, "the next reading agrees");
    T(!gpu::vram_low(), "not low");
    g_others += chunk;
    Sleep(260);
    T(gpu::vram_low(), "another program takes a chunk: low");
    T(!gpu::vram_low(), "asked again at once: no second look");
    gpu::slab_shrink(s, gpu::slab_shrink_target(s, 1));
    T(gpu::vram_free() >= 256 * MB, "one chunk back: enough, without waiting for a reading");
    { const gpu::VramBudgetRule b; g_others += 3 * chunk; Sleep(260); T(!gpu::vram_low(), "not looked at under the budget rule"); }
    T(gpu::vram_low(), "but after it");
    g_blind = true;
    T(gpu::vram_phys_open(512 * MB, 256 * MB).empty(), "on again");
    const int before = gpu::slab_slots(s);
    g_others = 0;
    gpu::vram_phys_open(512 * MB, 256 * MB);
    gpu::slab_grow(s, before + 8, 256 * MB);
    T(!gpu::vram_phys_check(chunk) && !gpu::vram_phys_on(), "a figure that does not follow the allocations: off");
    g_blind = false;
    gpu::vram_phys_open(512 * MB, 256 * MB);
    g_dead = true;
    Sleep(260);
    gpu::vram_low();
    T(!gpu::vram_phys_on() && gpu::vram_free() / MB == gpu::mem_free() / MB, "NVML stops answering: cuMemGetInfo again");
    gpu::vram_phys_close();
    gpu::slab_free(s);
    printf("%s\n", g_fail ? "t_vram: FAILED" : "t_vram: all passed");
    return g_fail != 0;
}
