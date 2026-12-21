// Unit test of the operations runtime (src/common/opsrt.h, src/gpu/nvml.h): GPU status formatting, keep-awake, simulated
// sleep / resume events, device-loss classification and flag. Needs no model and no GPU work; NVML is read once when
// present (read only).
#include <windows.h>
#include <cstdio>
#include <string>

#include "../src/common/opsrt.h"
#include "../src/gpu/cuda.h"
#include "../src/gpu/nvml.h"
#include "../src/server/hooks.h"
using namespace nc;

static int fails = 0;
#define EXPECT(c) do { if (!(c)) { printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); fails++; } } while (0)
static bool has(const std::string& s, const char* x) { return s.find(x) != std::string::npos; }

int main() {
    // device-loss codes
    EXPECT(gpu::is_device_lost_error(700));
    EXPECT(gpu::is_device_lost_error(719));
    EXPECT(gpu::is_device_lost_error(999));
    EXPECT(!gpu::is_device_lost_error(2));       // out of memory: not sticky
    EXPECT(!gpu::is_device_lost_error(600));     // not ready
    EXPECT(!gpu::is_device_lost_error(0));

    // GPU status formatting
    gpu::nvml::Sample s;
    EXPECT(gpu::nvml::health_json(s).empty());
    EXPECT(gpu::nvml::metrics_text(s).empty());
    s.ok = true; s.name = "Test \"GPU\""; s.temperature_c = 61; s.power_w = 182.44; s.power_limit_w = 300; s.fan_pct = 42;
    s.clock_mhz = 2610; s.util_pct = 97; s.throttle_known = true; s.throttle_bits = 0x4 | 0x40 | 0x1;
    const std::string h = gpu::nvml::health_json(s);
    EXPECT(h == "\"gpu\":{\"name\":\"Test \\\"GPU\\\"\",\"temperature_c\":61,\"power_w\":182.4,\"power_limit_w\":300,"
                "\"fan_pct\":42,\"clock_mhz\":2610,\"throttle\":[\"power\",\"thermal\"],\"util_pct\":97}");
    const std::string m = gpu::nvml::metrics_text(s);
    EXPECT(has(m, "nc_gpu_temperature_celsius 61\n"));
    EXPECT(has(m, "nc_gpu_power_watts 182.4\n"));
    EXPECT(has(m, "nc_gpu_throttle{reason=\"power\"} 1\n"));
    EXPECT(has(m, "nc_gpu_throttle{reason=\"thermal\"} 1\n"));
    EXPECT(has(m, "nc_gpu_throttle{reason=\"hw_slowdown\"} 0\n"));
    s.fan_pct = -1; s.throttle_known = false;    // an unsupported value is absent
    EXPECT(!has(gpu::nvml::health_json(s), "fan_pct") && !has(gpu::nvml::health_json(s), "throttle"));

    // NVML on this machine (informational)
    EXPECT(opsrt::gpu_health().empty());         // nothing sampled yet
    opsrt::sample_gpu();
    printf("nvml: %s\n", gpu::nvml::open() ? opsrt::gpu_health().c_str() : "not available");
    EXPECT(gpu::nvml::open() == !opsrt::gpu_health().empty());

    // hooks registered
    EXPECT(hooks::on_busy().size() >= 1);
    EXPECT(hooks::health().size() >= 2);
    EXPECT(hooks::metrics().size() >= 1);
    EXPECT(hooks::features().count("keep_awake") && hooks::features().count("gpu_status"));

    // keep-awake through the hook, as the engine thread calls it
    EXPECT(has(opsrt::power_json(), "\"keep_awake\":false"));
    for (auto& f : hooks::on_busy()) f(true);
    EXPECT(opsrt::keep_awake_on() && has(opsrt::power_json(), "\"keep_awake\":true"));
    for (auto& f : hooks::on_busy()) f(false);
    EXPECT(!opsrt::keep_awake_on());

    // simulated sleep and resume (the notification callback calls power_event)
    EXPECT(opsrt::power_json() == "\"power\":{\"keep_awake\":false,\"last_suspend\":null,\"last_resume\":null}");
    opsrt::power_event(10);                      // PBT_POWERSETTINGCHANGE: ignored
    EXPECT(has(opsrt::power_json(), "\"last_suspend\":null"));
    opsrt::power_event(4);
    EXPECT(!has(opsrt::power_json(), "\"last_suspend\":null") && has(opsrt::power_json(), "\"last_resume\":null"));
    opsrt::power_event(18);
    opsrt::power_event(7);                       // the second resume event of the same wake-up: one line only
    EXPECT(!has(opsrt::power_json(), "\"last_resume\":null"));
    printf("power: %s\n", opsrt::power_json().c_str());

    // the serve start-up: handler, sleep / resume notification, sampler thread (idempotent)
    opsrt::start_serve();
    opsrt::start_serve();
    Sleep(300);
    EXPECT(gpu::nvml::open() == !opsrt::gpu_health().empty());

    // device loss: the flag the api lane reads (the exit after 2 s is not exercised here)
    EXPECT(!hooks::device_lost().load());
    opsrt::mark_device_lost(719, "CUDA error 719 (simulated) in cuLaunchKernel");
    EXPECT(hooks::device_lost().load());

    if (fails) { printf("t_ops_power: %d FAILED\n", fails); return 1; }
    printf("t_ops_power: all passed\n");
    return 0;
}
