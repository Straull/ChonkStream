// opsrt.h - the operations side of nc serve: GPU status, keep-awake, sleep / resume, device loss.
//
//  * GPU status: a sampler thread reads NVML (src/gpu/nvml.h) every 2 s; /health gets "gpu":{...} and /metrics the
//    nc_gpu_* lines (through src/server/hooks.h). Without nvml.dll the members are absent.
//  * Keep-awake: hooks::on_busy (called on the engine thread when a job starts and ends) asks Windows not to sleep while
//    a job runs (SetThreadExecutionState ES_CONTINUOUS | ES_SYSTEM_REQUIRED) and lets it sleep again after. The display
//    may still turn off. An explicit sleep (Start menu, lid, power button) is not prevented.
//  * Sleep / resume: a suspend-resume notification (callback form, no window) records the times; /health gets
//    "power":{"keep_awake":..,"last_suspend":..,"last_resume":..} (Unix seconds or null).
//  * Device loss: a sticky CUDA error (gpu::is_device_lost_error) sets hooks::device_lost(), prints one line, and the
//    process exits with code 3 after 2 s (start.ps1 restarts the engine). The thread that saw the error never returns.
// None of this touches what the engine computes.
#pragma once
#include <string>

namespace nc::opsrt {

// nc serve only, before gpu::init (main.cpp, configure_kernel_cache): installs the device-loss handler and the
// suspend-resume notification and starts the GPU sampler thread. Idempotent.
void start_serve();

// The pieces, callable on their own (tests).
void keep_awake(bool busy);                    // the on_busy hook
bool keep_awake_on();
void power_event(unsigned long type);          // PBT_APMSUSPEND (4), PBT_APMRESUMESUSPEND (7), PBT_APMRESUMEAUTOMATIC (18)
std::string power_json();                      // "power":{...}
void sample_gpu();                             // one NVML reading into the cache (the sampler thread calls it)
std::string gpu_health();                      // "gpu":{...} from the cache, or ""
std::string gpu_metrics();                     // nc_gpu_* lines from the cache, or ""
void mark_device_lost(int code, const char* what);   // sets hooks::device_lost() and prints the message; no exit

} // namespace nc::opsrt
