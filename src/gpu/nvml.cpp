#include "nvml.h"
#include <windows.h>
#include <mutex>
#include <stdio.h>

namespace nc::gpu::nvml {

typedef int nvmlReturn_t;            // 0 = NVML_SUCCESS
typedef void* nvmlDevice_t;
struct nvmlUtilization_t { unsigned gpu, memory; };

static nvmlReturn_t (*p_init)() = nullptr;
static nvmlReturn_t (*p_handle)(unsigned, nvmlDevice_t*) = nullptr;
static nvmlReturn_t (*p_name)(nvmlDevice_t, char*, unsigned) = nullptr;
static nvmlReturn_t (*p_temp)(nvmlDevice_t, int, unsigned*) = nullptr;
static nvmlReturn_t (*p_power)(nvmlDevice_t, unsigned*) = nullptr;
static nvmlReturn_t (*p_limit)(nvmlDevice_t, unsigned*) = nullptr;
static nvmlReturn_t (*p_fan)(nvmlDevice_t, unsigned*) = nullptr;
static nvmlReturn_t (*p_clock)(nvmlDevice_t, int, unsigned*) = nullptr;
static nvmlReturn_t (*p_util)(nvmlDevice_t, nvmlUtilization_t*) = nullptr;
static nvmlReturn_t (*p_throttle)(nvmlDevice_t, unsigned long long*) = nullptr;

static std::mutex g_mu;
static int g_state = 0;              // 0 = not tried, 1 = open, -1 = not available
static nvmlDevice_t g_dev = nullptr;
static std::string g_name;

template <class T> static void sym(HMODULE h, const char* n, T& fp) { fp = (T)(void*)GetProcAddress(h, n); }

static HMODULE load_dll() {
    // the system folder only (no search of the current or the program folder), then the driver's NVSMI folder
    HMODULE h = LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (h) return h;
    wchar_t path[MAX_PATH];
    const DWORD n = ExpandEnvironmentStringsW(L"%ProgramW6432%\\NVIDIA Corporation\\NVSMI\\nvml.dll", path, MAX_PATH);
    if (n == 0 || n > MAX_PATH || path[0] == L'%') return nullptr;
    return LoadLibraryExW(path, nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
}

static bool open_locked() {
    if (g_state) return g_state > 0;
    g_state = -1;
    HMODULE h = load_dll();
    if (!h) return false;
    sym(h, "nvmlInit_v2", p_init);
    sym(h, "nvmlDeviceGetHandleByIndex_v2", p_handle);
    if (!p_init || !p_handle || p_init() != 0 || p_handle(0, &g_dev) != 0) return false;
    sym(h, "nvmlDeviceGetName", p_name);
    sym(h, "nvmlDeviceGetTemperature", p_temp);
    sym(h, "nvmlDeviceGetPowerUsage", p_power);
    sym(h, "nvmlDeviceGetEnforcedPowerLimit", p_limit);
    sym(h, "nvmlDeviceGetFanSpeed", p_fan);
    sym(h, "nvmlDeviceGetClockInfo", p_clock);
    sym(h, "nvmlDeviceGetUtilizationRates", p_util);
    sym(h, "nvmlDeviceGetCurrentClocksEventReasons", p_throttle);              // newer drivers' name
    if (!p_throttle) sym(h, "nvmlDeviceGetCurrentClocksThrottleReasons", p_throttle);
    char nm[96] = "";
    if (p_name && p_name(g_dev, nm, sizeof nm) == 0) g_name = nm;
    g_state = 1;
    return true;
}

bool open() { std::lock_guard<std::mutex> g(g_mu); return open_locked(); }

Sample read() {
    std::lock_guard<std::mutex> g(g_mu);
    Sample s;
    if (!open_locked()) return s;
    s.ok = true;
    s.name = g_name;
    unsigned v = 0;
    if (p_temp && p_temp(g_dev, 0 /*NVML_TEMPERATURE_GPU*/, &v) == 0) s.temperature_c = (int)v;
    if (p_power && p_power(g_dev, &v) == 0) s.power_w = v / 1000.0;
    if (p_limit && p_limit(g_dev, &v) == 0) s.power_limit_w = v / 1000.0;
    if (p_fan && p_fan(g_dev, &v) == 0) s.fan_pct = (int)v;
    if (p_clock && p_clock(g_dev, 0 /*NVML_CLOCK_GRAPHICS*/, &v) == 0) s.clock_mhz = (int)v;
    nvmlUtilization_t u{};
    if (p_util && p_util(g_dev, &u) == 0) s.util_pct = (int)u.gpu;
    unsigned long long t = 0;
    if (p_throttle && p_throttle(g_dev, &t) == 0) { s.throttle_known = true; s.throttle_bits = t; }
    return s;
}

struct nvmlMemory_v2_t { unsigned version; unsigned long long total, reserved, free, used; };
struct nvmlMemory_t { unsigned long long total, free, used; };
static nvmlReturn_t (*p_handle_bus)(const char*, nvmlDevice_t*) = nullptr;
static nvmlReturn_t (*p_mem2)(nvmlDevice_t, nvmlMemory_v2_t*) = nullptr;
static nvmlReturn_t (*p_mem1)(nvmlDevice_t, nvmlMemory_t*) = nullptr;
static nvmlDevice_t g_mem_dev = nullptr;

bool memory_open(const char* pci_bus_id) {
    std::lock_guard<std::mutex> g(g_mu);
    if (!open_locked()) return false;
    HMODULE h = load_dll();              // (loaded already: the same module)
    if (!h) return false;
    sym(h, "nvmlDeviceGetHandleByPciBusId_v2", p_handle_bus);
    sym(h, "nvmlDeviceGetMemoryInfo_v2", p_mem2);
    sym(h, "nvmlDeviceGetMemoryInfo", p_mem1);
    g_mem_dev = nullptr;
    return p_handle_bus && (p_mem2 || p_mem1) && pci_bus_id && *pci_bus_id && p_handle_bus(pci_bus_id, &g_mem_dev) == 0 && g_mem_dev;
}

bool memory(u64* total, u64* free) {
    std::lock_guard<std::mutex> g(g_mu);
    if (!g_mem_dev) return false;
    nvmlMemory_v2_t m{};
    m.version = (unsigned)(sizeof m | (2u << 24));
    if (p_mem2 && p_mem2(g_mem_dev, &m) == 0) { *total = m.total; *free = m.free; return true; }
    nvmlMemory_t o{};
    if (p_mem1 && p_mem1(g_mem_dev, &o) == 0) { *total = o.total; *free = o.free; return true; }
    return false;
}

// nvmlClocksThrottleReasons: SwPowerCap 0x4, HwSlowdown 0x8, SwThermalSlowdown 0x20, HwThermalSlowdown 0x40,
// HwPowerBrakeSlowdown 0x80
const std::vector<const char*>& all_throttle_reasons() {
    static const std::vector<const char*> v = {"power", "thermal", "hw_slowdown", "power_brake"};
    return v;
}
std::vector<const char*> throttle_reasons(u64 bits) {
    std::vector<const char*> r;
    if (bits & 0x4) r.push_back("power");
    if (bits & 0x60) r.push_back("thermal");
    if (bits & 0x8) r.push_back("hw_slowdown");
    if (bits & 0x80) r.push_back("power_brake");
    return r;
}

static void jstr(std::string& o, const std::string& s) {
    o += '"';
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') { o += '\\'; o += (char)c; }
        else if (c < 0x20 || c == '<' || c == '>' || c == '&') { char b[8]; snprintf(b, sizeof b, "\\u%04x", c); o += b; }
        else o += (char)c;
    }
    o += '"';
}

std::string health_json(const Sample& s) {
    if (!s.ok) return "";
    std::string o = "\"gpu\":{\"name\":";
    jstr(o, s.name);
    char b[64];
    if (s.temperature_c >= 0) { snprintf(b, sizeof b, ",\"temperature_c\":%d", s.temperature_c); o += b; }
    if (s.power_w >= 0) { snprintf(b, sizeof b, ",\"power_w\":%.1f", s.power_w); o += b; }
    if (s.power_limit_w >= 0) { snprintf(b, sizeof b, ",\"power_limit_w\":%.0f", s.power_limit_w); o += b; }
    if (s.fan_pct >= 0) { snprintf(b, sizeof b, ",\"fan_pct\":%d", s.fan_pct); o += b; }
    if (s.clock_mhz >= 0) { snprintf(b, sizeof b, ",\"clock_mhz\":%d", s.clock_mhz); o += b; }
    if (s.throttle_known) {
        o += ",\"throttle\":[";
        bool first = true;
        for (const char* r : throttle_reasons(s.throttle_bits)) { if (!first) o += ','; first = false; o += '"'; o += r; o += '"'; }
        o += ']';
    }
    if (s.util_pct >= 0) { snprintf(b, sizeof b, ",\"util_pct\":%d", s.util_pct); o += b; }
    o += '}';
    return o;
}

std::string metrics_text(const Sample& s) {
    if (!s.ok) return "";
    std::string o;
    char b[128];
    if (s.temperature_c >= 0) {
        o += "# HELP nc_gpu_temperature_celsius GPU core temperature.\n# TYPE nc_gpu_temperature_celsius gauge\n";
        snprintf(b, sizeof b, "nc_gpu_temperature_celsius %d\n", s.temperature_c); o += b;
    }
    if (s.power_w >= 0) {
        o += "# HELP nc_gpu_power_watts GPU board power draw.\n# TYPE nc_gpu_power_watts gauge\n";
        snprintf(b, sizeof b, "nc_gpu_power_watts %.1f\n", s.power_w); o += b;
    }
    if (s.throttle_known) {
        o += "# HELP nc_gpu_throttle 1 while the GPU clock is held down for this reason.\n# TYPE nc_gpu_throttle gauge\n";
        const std::vector<const char*> on = throttle_reasons(s.throttle_bits);
        for (const char* r : all_throttle_reasons()) {
            bool set = false;
            for (const char* x : on) set = set || x == r;
            snprintf(b, sizeof b, "nc_gpu_throttle{reason=\"%s\"} %d\n", r, set ? 1 : 0); o += b;
        }
    }
    return o;
}

} // namespace nc::gpu::nvml
