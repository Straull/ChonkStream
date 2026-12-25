// vramhold.cpp - holds a fixed amount of video memory for a fixed time, so that a card looks like a smaller one, and logs the
// lowest amount that was physically free meanwhile (bench/sim12gb.ps1 uses it).
//
//   vramhold --probe                                   prints the card's memory (NVML) and what CUDA reports to a new process
//   vramhold --mb N --seconds S [--parent PID] [--stop FILE] [--keep-mb K]
//   vramhold --mb 0 --seconds S ...                    holds nothing, only watches
//
// The memory goes back in every case: when S seconds are over (a second thread ends the process even while a driver call hangs),
// when the process PID has ended, when FILE exists, and when this process is stopped, since the driver frees what it held.
// N counts everything this program takes, its CUDA context included. It refuses to start when fewer than K MB (default 1536)
// would stay free. A small write every half second keeps the memory in use: Windows moves the memory of an idle program out.
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "gpu/nvml.h"

using namespace nc;

namespace {
using Dptr = unsigned long long;
HMODULE g_cu = nullptr;
template <class F> F sym(const char* n) {
    F f = (F)(void*)GetProcAddress(g_cu, n);
    if (!f) { fprintf(stderr, "vramhold: nvcuda.dll has no %s\n", n); exit(1); }
    return f;
}
void ck(int r, const char* what) { if (r) { fprintf(stderr, "vramhold: CUDA error %d in %s\n", r, what); exit(1); } }

struct Limit { double seconds; };
DWORD WINAPI end_at(void* p) {
    Sleep((DWORD)(((Limit*)p)->seconds * 1000.0) + 3000);     // the main loop ends at S; this one only when it could not
    TerminateProcess(GetCurrentProcess(), 3);
    return 0;
}
double mib(u64 b) { return (double)b / 1048576.0; }
}

int main(int argc, char** argv) {
    double mb = -1, seconds = 0, keep = 1536;
    DWORD parent = 0;
    std::string stop;
    bool probe = false;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--probe") { probe = true; continue; }
        if (i + 1 >= argc) { fprintf(stderr, "vramhold: %s needs a value\n", a.c_str()); return 1; }
        const char* v = argv[++i];
        if (a == "--mb") mb = atof(v);
        else if (a == "--seconds") seconds = atof(v);
        else if (a == "--keep-mb") keep = atof(v);
        else if (a == "--parent") parent = (DWORD)strtoul(v, nullptr, 10);
        else if (a == "--stop") stop = v;
        else { fprintf(stderr, "vramhold: unknown option %s\n", a.c_str()); return 1; }
    }
    if (!probe && (!(mb >= 0) || !(seconds >= 1 && seconds <= 3600))) {
        fprintf(stderr, "usage: vramhold --probe | --mb N --seconds S (1 to 3600) [--parent PID] [--stop FILE] [--keep-mb K]\n");
        return 1;
    }
    Limit lim{probe ? 20.0 : seconds};
    CreateThread(nullptr, 0, end_at, &lim, 0, nullptr);
    const ULONGLONG t0 = GetTickCount64();
    HANDLE par = nullptr;
    if (parent) {
        par = OpenProcess(SYNCHRONIZE, FALSE, parent);
        if (!par) { fprintf(stderr, "vramhold: process %lu is not there\n", parent); return 1; }
    }

    g_cu = LoadLibraryExA("nvcuda.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!g_cu) { fprintf(stderr, "vramhold: nvcuda.dll not found\n"); return 1; }
    const auto cuInit = sym<int (*)(unsigned)>("cuInit");
    const auto cuDeviceGet = sym<int (*)(int*, int)>("cuDeviceGet");
    const auto cuDeviceGetPCIBusId = sym<int (*)(char*, int, int)>("cuDeviceGetPCIBusId");
    const auto cuCtxCreate = sym<int (*)(void**, unsigned, int)>("cuCtxCreate_v2");
    const auto cuCtxSynchronize = sym<int (*)()>("cuCtxSynchronize");
    const auto cuMemGetInfo = sym<int (*)(size_t*, size_t*)>("cuMemGetInfo_v2");
    const auto cuMemAlloc = sym<int (*)(Dptr*, size_t)>("cuMemAlloc_v2");
    const auto cuMemsetD8 = sym<int (*)(Dptr, unsigned char, size_t)>("cuMemsetD8_v2");
    int dev = 0;
    char bus[64] = {};
    ck(cuInit(0), "cuInit");
    ck(cuDeviceGet(&dev, 0), "cuDeviceGet");
    ck(cuDeviceGetPCIBusId(bus, sizeof bus, dev), "cuDeviceGetPCIBusId");
    u64 tot = 0, before = 0, now = 0;
    if (!gpu::nvml::memory_open(bus) || !gpu::nvml::memory(&tot, &before)) { fprintf(stderr, "vramhold: NVML does not report the memory of this card\n"); return 1; }
    void* ctx = nullptr;
    size_t cf = 0, ct = 0;
    if (probe) {
        ck(cuCtxCreate(&ctx, 0, dev), "cuCtxCreate");
        ck(cuMemGetInfo(&cf, &ct), "cuMemGetInfo");
        printf("PROBE total %.0f MB, physically free %.0f MB, CUDA reports %.0f of %.0f MB free\n", mib(tot), mib(before), mib(cf), mib(ct));
        return 0;
    }
    std::vector<Dptr> held;
    if (mb > 0) {
        if (mib(before) < mb + keep) { printf("REFUSED %.0f MB physically free: %.0f MB to hold and %.0f MB to keep do not fit\n", mib(before), mb, keep); return 2; }
        ck(cuCtxCreate(&ctx, 0, dev), "cuCtxCreate");
        const size_t block = (size_t)32 << 20;
        // block by block until NVML shows that N MB less are free (it shows an allocation up to a few ms late)
        for (;;) {
            Sleep(held.empty() ? 200 : 15);
            if (!gpu::nvml::memory(&tot, &now)) { fprintf(stderr, "vramhold: NVML stopped answering\n"); return 1; }
            const double missing = mb - (mib(before) - mib(now));
            if (missing < 16 || (double)held.size() * 32.0 >= mb) break;      // (the second test: another program gave memory back meanwhile)
            for (int k = std::max(1, (int)(missing / 32) - 2); k > 0; k--) {
                Dptr p = 0;
                ck(cuMemAlloc(&p, block), "cuMemAlloc");
                held.push_back(p);
                ck(cuMemsetD8(p, 0x5A, block), "cuMemsetD8");
            }
            ck(cuCtxSynchronize(), "cuCtxSynchronize");
        }
        ck(cuMemGetInfo(&cf, &ct), "cuMemGetInfo");
    }
    gpu::nvml::memory(&tot, &now);
    printf("READY pid %lu holds %.0f MB (%zu blocks of 32 MB and a context); physically free %.0f of %.0f MB\n", GetCurrentProcessId(), mb > 0 ? mib(before) - mib(now) : 0.0,
           held.size(), mib(now), mib(tot));
    fflush(stdout);

    u64 low = now;
    double low_at = 0, touched = 0;
    long long n = 0;
    const char* why = "the time is over";
    for (;;) {
        const double t = (double)(GetTickCount64() - t0) / 1000.0;
        if (t >= seconds) break;
        if (par && WaitForSingleObject(par, 0) == WAIT_OBJECT_0) { why = "the parent process has ended"; break; }
        if (!stop.empty() && n % 5 == 0 && GetFileAttributesA(stop.c_str()) != INVALID_FILE_ATTRIBUTES) { why = "asked to stop"; break; }
        u64 f = 0;
        if (gpu::nvml::memory(&tot, &f)) { n++; if (f < low) { low = f; low_at = t; } }
        if (!held.empty() && t - touched >= 0.5) { ck(cuMemsetD8(held[(size_t)n % held.size()], 0x5A, 4096), "cuMemsetD8"); touched = t; }
        Sleep(20);
    }
    printf("END after %.1f s: %s; lowest physically free VRAM %.0f MB at %.1f s (%lld readings)\n", (double)(GetTickCount64() - t0) / 1000.0, why, mib(low), low_at, n);
    fflush(stdout);
    return 0;                                    // the driver takes the context and its memory back with the process
}
