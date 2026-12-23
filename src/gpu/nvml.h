// nvml.h - read-only GPU status (temperature, power, fan, clock, throttle reasons, utilisation) through NVML.
// nvml.dll ships with the NVIDIA driver; it is loaded at run time from the system folder (or the driver's NVSMI folder).
// Without it, or when a value is not supported by the board, the value is simply absent. Nothing here changes any
// setting of the GPU, and nothing here touches the CUDA context: it cannot change what the engine computes.
#pragma once
#include <string>
#include <vector>
#include "../common/base.h"

namespace nc::gpu::nvml {

// One reading of device 0 (the engine uses CUDA device 0; on a one-GPU machine both are the same board).
// A value < 0 = not available.
struct Sample {
    bool ok = false;                 // NVML loaded and device 0 found
    std::string name;
    int temperature_c = -1;
    double power_w = -1, power_limit_w = -1;
    int fan_pct = -1;
    int clock_mhz = -1;              // graphics clock
    int util_pct = -1;               // GPU utilisation over NVML's last sample period
    bool throttle_known = false;
    u64 throttle_bits = 0;           // nvmlClocksThrottleReasons bit mask
};

// Loads NVML and opens device 0 (once; later calls return the first answer). False = not available.
bool open();
// Reads every value once (opens NVML if needed). Thread-safe (one lock).
Sample read();

// ---- memory of the CUDA device's board, found by its PCI bus id (gpu::pci_bus_id): the order of the devices differs
// between NVML and CUDA. memory_open: false = NVML or the board is not available. memory: bytes in all and physically free
// (about 50 us). Thread-safe.
bool memory_open(const char* pci_bus_id);
bool memory(u64* total, u64* free);

// The throttle reasons that slow the clock, in a fixed order: "power", "thermal", "hw_slowdown", "power_brake".
// (Idle and the application / sync-boost / display clock reasons are not slowdowns and are left out.)
std::vector<const char*> throttle_reasons(u64 bits);
const std::vector<const char*>& all_throttle_reasons();

// /health member, without braces: "gpu":{...}, or "" when !s.ok. Only the values that are available are written.
std::string health_json(const Sample& s);
// Prometheus lines (nc_gpu_temperature_celsius, nc_gpu_power_watts, nc_gpu_throttle{reason=".."}), or "".
std::string metrics_text(const Sample& s);

} // namespace nc::gpu::nvml
