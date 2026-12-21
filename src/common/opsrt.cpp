#include "opsrt.h"
#include <windows.h>
#include <atomic>
#include <ctime>
#include <mutex>
#include <stdio.h>
#include <thread>
#include "../gpu/cuda.h"
#include "../gpu/nvml.h"
#include "../server/hooks.h"

namespace nc::opsrt {

// ---------------------------------------------------------------------------------------------------------------- GPU
static std::mutex g_gpu_mu;
static gpu::nvml::Sample g_gpu;      // the last reading (g_gpu.ok false until the first one)

void sample_gpu() {
    gpu::nvml::Sample s = gpu::nvml::read();
    std::lock_guard<std::mutex> g(g_gpu_mu);
    g_gpu = s;
}
std::string gpu_health() { std::lock_guard<std::mutex> g(g_gpu_mu); return gpu::nvml::health_json(g_gpu); }
std::string gpu_metrics() { std::lock_guard<std::mutex> g(g_gpu_mu); return gpu::nvml::metrics_text(g_gpu); }

// ---------------------------------------------------------------------------------------------------------- keep-awake
static std::atomic<bool> g_awake{false};
static std::atomic<long long> g_last_suspend{0}, g_last_resume{0};

void keep_awake(bool busy) {
    // per thread (the engine thread both times); ES_CONTINUOUS alone clears this thread's request
    SetThreadExecutionState(busy ? (ES_CONTINUOUS | ES_SYSTEM_REQUIRED) : ES_CONTINUOUS);
    g_awake.store(busy);
}
bool keep_awake_on() { return g_awake.load(); }

// ------------------------------------------------------------------------------------------------------ sleep / resume
void power_event(unsigned long type) {
    const long long now = (long long)time(nullptr);
    if (type == 4 /*PBT_APMSUSPEND*/) {
        g_last_suspend.store(now);
        fprintf(stderr, "power: the system is going to sleep%s\n", g_awake.load() ? " (a job is running; it continues after resume)" : "");
    } else if (type == 7 /*PBT_APMRESUMESUSPEND*/ || type == 18 /*PBT_APMRESUMEAUTOMATIC*/) {
        // both arrive after one wake-up (automatic first, then the user one): record the first only
        const long long prev = g_last_resume.load();
        const long long sus = g_last_suspend.load();
        if (prev >= sus && prev != 0 && sus != 0) return;
        g_last_resume.store(now);
        if (sus) fprintf(stderr, "power: resumed after %lld s of sleep\n", now - sus);
        else fprintf(stderr, "power: resumed\n");
    } else return;
    fflush(stderr);
}

std::string power_json() {
    std::string o = "\"power\":{\"keep_awake\":";
    o += g_awake.load() ? "true" : "false";
    const long long s = g_last_suspend.load(), r = g_last_resume.load();
    o += ",\"last_suspend\":" + (s ? std::to_string(s) : std::string("null"));
    o += ",\"last_resume\":" + (r ? std::to_string(r) : std::string("null"));
    o += '}';
    return o;
}

// DEVICE_NOTIFY_SUBSCRIBE_PARAMETERS and the callback (powerbase.h), declared here so that no extra library is linked
typedef ULONG(CALLBACK* NcDeviceNotifyFn)(PVOID context, ULONG type, PVOID setting);
struct NcNotifyParams { NcDeviceNotifyFn callback; PVOID context; };
static ULONG CALLBACK on_power(PVOID, ULONG type, PVOID) { power_event(type); return 0; }
static NcNotifyParams g_notify = {on_power, nullptr};

static void register_power() {
    HMODULE u = GetModuleHandleW(L"user32.dll");
    if (!u) u = LoadLibraryExW(L"user32.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!u) return;
    typedef PVOID(WINAPI * RegFn)(HANDLE, DWORD);
    RegFn reg = (RegFn)(void*)GetProcAddress(u, "RegisterSuspendResumeNotification");
    if (!reg || !reg((HANDLE)&g_notify, 2 /*DEVICE_NOTIFY_CALLBACK*/))
        fprintf(stderr, "warning: power: no sleep / resume notification on this system\n");
}

// --------------------------------------------------------------------------------------------------------- device loss
void mark_device_lost(int code, const char* what) {
    const bool first = !hooks::device_lost().exchange(true);
    if (!first) return;
    fprintf(stderr, "fatal: the GPU was lost (%s, code %d): requests now get 503 device_lost; the engine exits with code 3 "
                    "in 2 s\n", what ? what : "?", code);
    fflush(stderr);
}

static std::atomic<bool> g_exiting{false};
static void on_device_lost(int code, const char* what) {
    mark_device_lost(code, what);
    if (g_exiting.exchange(true)) { for (;;) Sleep(1000); }      // another thread is ending the process
    Sleep(2000);                                                 // the I/O threads answer 503 device_lost meanwhile
    fflush(stdout);
    fflush(stderr);
    // no destructors or exit handlers: they would call into the lost context
    TerminateProcess(GetCurrentProcess(), 3);
    for (;;) Sleep(1000);
}

// ------------------------------------------------------------------------------------------------------------ start-up
void start_serve() {
    static std::once_flag once;
    std::call_once(once, [] {
        gpu::set_device_lost_handler(on_device_lost);
        register_power();
        std::thread([] {
            SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
            if (!gpu::nvml::open()) return;                      // no NVML: nothing to sample, the members stay absent
            for (;;) { sample_gpu(); Sleep(2000); }
        }).detach();
    });
}

// registrations (src/server/hooks.h); the hooks are only called by nc serve
[[maybe_unused]] static const bool kRegistered =
    hooks::add_on_busy(keep_awake) &&
    hooks::add_health(power_json) &&
    hooks::add_health(gpu_health) &&
    hooks::add_metrics(gpu_metrics) &&
    hooks::add_feature("gpu_status", [] { std::lock_guard<std::mutex> g(g_gpu_mu); return g_gpu.ok; }) &&
    hooks::add_feature("keep_awake", [] { return true; });

} // namespace nc::opsrt
