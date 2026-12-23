#include "vmode.h"
#include <windows.h>
#include <atomic>
#include <chrono>
#include <cmath>
#include <mutex>
#include <stdio.h>
#include <thread>
#include <vector>

#include "../common/base.h"
#include "../gpu/cuda.h"
#include "../gpu/expert.h"
#include "../gpu/vram.h"
#include "../model/engine.h"
#include "../server/hooks.h"
#include "tier.h"

namespace nc::vmode {

static std::mutex g_mu;                        // g_mode
static std::string g_mode = "normal";
static std::atomic<bool> g_attached{false}, g_auto{false};
static std::atomic<int> g_state{0};            // 0 steady, 1 shrinking, 2 growing
static std::atomic<unsigned long long> g_slab_bytes{0}, g_target_bytes{0};
static std::atomic<bool> g_auto_pending{false}, g_auto_owned{false};
static Engine* g_eng = nullptr;                // engine thread only

static long long now_ms() {
    return (long long)std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void refresh() {
    if (!g_eng || !g_eng->slab()) return;
    g_slab_bytes.store(gpu::slab_bytes(g_eng->slab()));
}

std::string set_vram_mode(Engine& eng, Tiers* tiers, const std::string& mode, double vram_gb) {
    gpu::ExpertSlab* slab = eng.slab();
    if (!slab || eng.slab_target() <= 0) return "game mode needs an expert slab (this engine keeps no expert in VRAM)";
    if (mode == "floor") {
        if (tiers) tiers->promote_drain();
        eng.keep_floor();
        g_slab_bytes.store(gpu::slab_bytes(slab));
        return "";
    }
    const size_t stride = gpu::slab_stride(slab);
    const int full = eng.slab_target();
    int target = 0;
    if (mode == "normal") target = full;
    else if (mode == "freed") target = 0;
    else if (mode == "reduced") {
        if (!(vram_gb >= 0) || !std::isfinite(vram_gb) || vram_gb > 1e4) return "vram_gb must be a number of GB >= 0";
        target = (int)std::min<double>((double)full, std::floor(vram_gb * 1e9 / (double)stride));
    } else return "mode must be normal, reduced or freed";
    const int before = gpu::slab_slots(slab);
    const auto t0 = std::chrono::steady_clock::now();
    g_state.store(target < before ? 1 : target > before ? 2 : 0);
    // promotions and refills write VRAM slots asynchronously: finish them before any slot can go away
    if (tiers) tiers->promote_drain();
    int limit = -1;
    if (target < before) {
        // the largest chunk boundary at or below target (the slab is released in whole chunks)
        const size_t cur = gpu::slab_bytes(slab);
        const int keep = gpu::slab_shrink_target(slab, cur - (size_t)target * stride);
        limit = keep;
        gpu::slab_set_limit(slab, limit);
        eng.slab_to(keep);
    } else {
        limit = mode == "normal" ? -1 : target;
        gpu::slab_set_limit(slab, limit);
        if (target > before) eng.slab_to(target);      // grows only while --vram-reserve-mb stays free
    }
    const int after = gpu::slab_slots(slab);
    {
        std::lock_guard<std::mutex> g(g_mu);
        g_mode = mode;
    }
    g_auto_owned.store(g_auto_pending.exchange(false) && mode == "reduced");
    g_target_bytes.store((unsigned long long)(limit < 0 ? full : limit) * stride);
    g_slab_bytes.store(gpu::slab_bytes(slab));
    g_state.store(0);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (eng.options().verbose)
        fprintf(stderr, "game mode: %s%s: expert slab %d -> %d slots (%.2f GB), %.2f GB VRAM free, %.0f ms\n", mode.c_str(),
                mode == "reduced" ? strf(" (%.2f GB)", vram_gb).c_str() : "", before, after, (double)gpu::slab_bytes(slab) / 1e9,
                (double)gpu::mem_free() / 1e9, ms);
    return "";
}

std::string health_json() {
    if (!g_attached.load()) return "";
    std::string mode;
    {
        std::lock_guard<std::mutex> g(g_mu);
        mode = g_mode;
    }
    static const char* states[] = {"steady", "shrinking", "growing"};
    return strf("\"vram\":{\"mode\":\"%s\",\"state\":\"%s\",\"slab_bytes\":%llu,\"target_bytes\":%llu,\"auto\":%s}", mode.c_str(),
                states[g_state.load() % 3], g_slab_bytes.load(), g_target_bytes.load(), g_auto.load() ? "true" : "false");
}

// ---- automatic trigger
typedef HRESULT(WINAPI* QunsFn)(int*);
static void auto_loop(bool auto_mode, double gb, size_t floor) {
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
    HMODULE sh = LoadLibraryExW(L"shell32.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    QunsFn quns = sh ? (QunsFn)(void*)GetProcAddress(sh, "SHQueryUserNotificationState") : nullptr;
    if (auto_mode && !quns) { fprintf(stderr, "game mode: auto: SHQueryUserNotificationState is not available; the automatic trigger is off\n"); auto_mode = false; }
    // test: with NC_GAME_MODE_TEST=FILE a "full-screen application" runs while FILE exists; Windows is not asked
    wchar_t tf[MAX_PATH] = {};
    const DWORD tn = GetEnvironmentVariableW(L"NC_GAME_MODE_TEST", tf, MAX_PATH);
    const bool test = tn > 0 && tn < MAX_PATH;
    AutoState st;
    bool warned = false;
    int low = 0;                               // polls in a row under the floor; negative: a pause after a request
    for (;;) {
        Sleep(2000);
        size_t fr = 0;
        if (low < 0) low++;
        else if (floor > 0 && g_slab_bytes.load() > 0 && gpu::vram_phys_poll(&fr) && fr < floor) low++;
        else low = 0;
        if (low >= 2 && !g_auto_pending.load() && hooks::request_vram()) {
            hooks::request_vram()("floor", 0.0);
            low = -5;
            continue;
        }
        if (!auto_mode) continue;
        int s = 0;
        const bool full = test ? GetFileAttributesW(tf) != INVALID_FILE_ATTRIBUTES
                               : SUCCEEDED(quns(&s)) && (s == 3 /*QUNS_RUNNING_D3D_FULL_SCREEN*/ || s == 2 /*QUNS_BUSY*/);
        bool normal;
        {
            std::lock_guard<std::mutex> g(g_mu);
            normal = g_mode == "normal";
        }
        const std::string want = auto_decide(st, full, now_ms(), normal, g_auto_owned.load());
        if (want.empty()) continue;
        auto& rq = hooks::request_vram();
        if (!rq) {
            if (!warned) fprintf(stderr, "game mode: auto: the server has no VRAM queue (hooks::request_vram is not set); nothing done\n");
            warned = true;
            st = AutoState();
            continue;
        }
        if (want == "reduced") g_auto_pending.store(true);
        fprintf(stderr, "game mode: auto: %s\n", want == "reduced" ? "a full-screen application runs: asking for the reduced mode"
                                                                     : "no full-screen application for 30 s: asking for the normal mode");
        rq(want, want == "reduced" ? gb : 0.0);
    }
}

void attach(Engine& eng, Tiers* tiers, bool auto_mode, double auto_gb) {
    (void)tiers;
    g_eng = &eng;
    if (eng.slab()) {
        g_target_bytes.store((unsigned long long)eng.slab_target() * gpu::slab_stride(eng.slab()));
        g_slab_bytes.store(gpu::slab_bytes(eng.slab()));
    }
    g_auto.store(auto_mode);
    g_attached.store(true);
    if (auto_mode || eng.options().vram_floor > 0) std::thread(auto_loop, auto_mode, auto_gb, eng.options().vram_floor).detach();
}

std::function<void(int)> test_plan(const std::string& spec, Engine& eng, Tiers* tiers, std::function<void(int)> chain) {
    std::vector<PlanStep> plan;
    std::string err;
    if (!parse_plan(spec, plan, err)) die("--vram-test: %s", err.c_str());
    Engine* e = &eng;
    return [plan, e, tiers, chain](int n) {
        for (const PlanStep& st : plan) {
            if (st.after != n) continue;
            if (st.mode == "regrow") {
                const int before = e->slab_slots();
                if (tiers) tiers->promote_drain();
                e->regrow_slab();
                const int lim = e->slab() ? gpu::slab_limit(e->slab()) : -1;
                fprintf(stderr, "game mode test: regrow after token %d: slab %d -> %d slots (limit %d)\n", n, before, e->slab_slots(), lim);
                if (lim >= 0 && e->slab_slots() > lim) die("--vram-test: the slab grew past the mode's limit (%d > %d)", e->slab_slots(), lim);
                continue;
            }
            const std::string r = set_vram_mode(*e, tiers, st.mode, st.gb);
            if (!r.empty()) die("--vram-test: %s", r.c_str());
            fprintf(stderr, "game mode test: after token %d: %s, slab %d slots (limit %d)\n", n, st.mode.c_str(), e->slab_slots(),
                    e->slab() ? gpu::slab_limit(e->slab()) : -1);
        }
        if (chain) chain(n);
    };
}

[[maybe_unused]] static const bool kRegistered =
    hooks::add_health(health_json) &&
    hooks::add_on_busy([](bool busy) { if (!busy) refresh(); }) &&
    hooks::add_feature("game_mode", [] { return g_attached.load(); });

} // namespace nc::vmode
