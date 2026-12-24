#include "cuda.h"
#include "graph.h"
#include <windows.h>
#include <immintrin.h>
#include <type_traits>
#include <algorithm>
#include <vector>
#include <atomic>
#include <mutex>
#include <unordered_map>
#include <stdlib.h>

namespace nc::gpu {

typedef int CUresult;
typedef int CUdevice;
typedef void* CUcontext;
typedef void* CUmodule;
typedef void* CUstream;
typedef void* nvrtcProgram;

#define CU_FN(ret, name, ...) static ret(__stdcall* name)(__VA_ARGS__) = nullptr
CU_FN(CUresult, cuInit, unsigned);
CU_FN(CUresult, cuDeviceGet, CUdevice*, int);
CU_FN(CUresult, cuDeviceGetName, char*, int, CUdevice);
CU_FN(CUresult, cuDeviceGetAttribute, int*, int, CUdevice);
CU_FN(CUresult, cuCtxCreate_v2, CUcontext*, unsigned, CUdevice);
CU_FN(CUresult, cuMemGetInfo_v2, size_t*, size_t*);
CU_FN(CUresult, cuModuleLoadDataEx, CUmodule*, const void*, unsigned, int*, void**);
CU_FN(CUresult, cuModuleGetFunction, void**, CUmodule, const char*);
CU_FN(CUresult, cuMemAlloc_v2, dptr*, size_t);
CU_FN(CUresult, cuMemFree_v2, dptr);
CU_FN(CUresult, cuMemAllocHost_v2, void**, size_t);
CU_FN(CUresult, cuMemFreeHost, void*);
CU_FN(CUresult, cuMemcpyHtoD_v2, dptr, const void*, size_t);
CU_FN(CUresult, cuMemcpyDtoH_v2, void*, dptr, size_t);
CU_FN(CUresult, cuMemcpyDtoD_v2, dptr, dptr, size_t);
CU_FN(CUresult, cuMemsetD8_v2, dptr, unsigned char, size_t);
CU_FN(CUresult, cuLaunchKernel, void*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, CUstream, void**, void**);
CU_FN(CUresult, cuCtxSetCurrent, CUcontext);
CU_FN(CUresult, cuCtxSynchronize, void);
CU_FN(CUresult, cuGetErrorString, CUresult, const char**);
// streams / events / async copies (additive; bound optionally in init(), checked where used)
CU_FN(CUresult, cuStreamCreateWithPriority, CUstream*, unsigned, int);
CU_FN(CUresult, cuStreamDestroy_v2, CUstream);
CU_FN(CUresult, cuStreamQuery, CUstream);
CU_FN(CUresult, cuStreamSynchronize, CUstream);
CU_FN(CUresult, cuStreamWaitEvent, CUstream, void*, unsigned);
CU_FN(CUresult, cuCtxGetStreamPriorityRange, int*, int*);
CU_FN(CUresult, cuEventCreate, void**, unsigned);
CU_FN(CUresult, cuEventDestroy_v2, void*);
CU_FN(CUresult, cuEventRecord, void*, CUstream);
CU_FN(CUresult, cuEventQuery, void*);
CU_FN(CUresult, cuEventSynchronize, void*);
CU_FN(CUresult, cuEventElapsedTime, float*, void*, void*);
CU_FN(CUresult, cuMemcpyHtoDAsync_v2, dptr, const void*, size_t, CUstream);
CU_FN(CUresult, cuMemcpyDtoHAsync_v2, void*, dptr, size_t, CUstream);
CU_FN(CUresult, cuMemcpyDtoDAsync_v2, dptr, dptr, size_t, CUstream);
CU_FN(CUresult, cuMemsetD8Async, dptr, unsigned char, size_t, CUstream);
CU_FN(CUresult, cuMemHostAlloc, void**, size_t, unsigned);
CU_FN(CUresult, cuMemHostGetDevicePointer_v2, dptr*, void*, unsigned);
CU_FN(CUresult, cuMemHostRegister_v2, void*, size_t, unsigned);
CU_FN(CUresult, cuMemHostUnregister, void*);
static thread_local CUstream g_cur = nullptr;     // the calling thread's current stream (cuda.h); 0 = default stream
static bool g_async_ok = false;                    // every symbol above was found

#define RT_FN(ret, name, ...) static ret(*name)(__VA_ARGS__) = nullptr
RT_FN(int, nvrtcCreateProgram, nvrtcProgram*, const char*, const char*, int, const char* const*, const char* const*);
RT_FN(int, nvrtcCompileProgram, nvrtcProgram, int, const char* const*);
RT_FN(int, nvrtcGetPTXSize, nvrtcProgram, size_t*);
RT_FN(int, nvrtcGetPTX, nvrtcProgram, char*);
RT_FN(int, nvrtcGetProgramLogSize, nvrtcProgram, size_t*);
RT_FN(int, nvrtcGetProgramLog, nvrtcProgram, char*);
RT_FN(int, nvrtcDestroyProgram, nvrtcProgram*);

struct Module { CUmodule mod; std::string name; };

static bool g_init = false;
static char g_name[128] = "";
static std::string g_arch = "sm_120";
static int g_cc = 0;
static size_t g_total = 0;
static CUcontext g_ctx = nullptr;
static thread_local bool g_side = false;           // use_context() was called on this thread

template <class T> static void bind(HMODULE h, const char* n, T& fp) {
    fp = (T)(void*)GetProcAddress(h, n);
    if (!fp) die("CUDA: missing symbol %s", n);
}
#define BIND(h, f) bind(h, #f, f)

// sticky errors (cuda.h): the context is unusable after them
bool is_device_lost_error(int code) {
    switch (code) {
    case 3:     // CUDA_ERROR_NOT_INITIALIZED (the driver was reset under the process)
    case 4:     // CUDA_ERROR_DEINITIALIZED
    case 46:    // CUDA_ERROR_DEVICES_UNAVAILABLE
    case 101:   // CUDA_ERROR_INVALID_DEVICE (the device went away)
    case 214:   // CUDA_ERROR_ECC_UNCORRECTABLE
    case 700:   // CUDA_ERROR_ILLEGAL_ADDRESS
    case 702:   // CUDA_ERROR_LAUNCH_TIMEOUT (watchdog)
    case 709:   // CUDA_ERROR_CONTEXT_IS_DESTROYED
    case 714:   // CUDA_ERROR_HARDWARE_STACK_ERROR
    case 715:   // CUDA_ERROR_ILLEGAL_INSTRUCTION
    case 716:   // CUDA_ERROR_MISALIGNED_ADDRESS
    case 717:   // CUDA_ERROR_INVALID_ADDRESS_SPACE
    case 718:   // CUDA_ERROR_INVALID_PC
    case 719:   // CUDA_ERROR_LAUNCH_FAILED
    case 999:   // CUDA_ERROR_UNKNOWN (what a driver reset usually returns)
        return true;
    default:
        return false;
    }
}
static std::atomic<DeviceLostFn> g_lost_fn{nullptr};
void set_device_lost_handler(DeviceLostFn f) { g_lost_fn.store(f); }

static void ck(CUresult r, const char* what) {
    if (r == 0) return;
    const char* s = nullptr;
    if (cuGetErrorString) cuGetErrorString(r, &s);
    if (is_device_lost_error(r)) {
        if (DeviceLostFn f = g_lost_fn.load()) {
            char msg[512];
            snprintf(msg, sizeof msg, "CUDA error %d (%s) in %s", r, s ? s : "?", what);
            f(r, msg);
        }
    }
    die("CUDA error %d (%s) in %s", r, s ? s : "?", what);
}
#define CK(call) ck((call), #call)
void check(int r, const char* what) { ck(r, what); }

// ---- driver kernel cache (cuda.h, set_kernel_cache)
static std::vector<std::string> g_kc_cand;   // candidate folders, UTF-8; empty = leave the driver's default
static u64 g_kc_max = 0;
static std::string g_kc_dir, g_kc_desc = "driver default (not configured)";

void set_kernel_cache(const std::vector<std::string>& candidates, u64 max_bytes) {
    NC_CHECK(!g_init, "gpu::set_kernel_cache() must be called before gpu::init()");
    g_kc_cand = candidates;
    g_kc_max = max_bytes;
}
std::string kernel_cache_dir() { return g_kc_dir; }
std::string kernel_cache_desc() { return g_kc_desc; }

static std::wstring kc_wide(const std::string& s) {
    if (s.empty()) return std::wstring();
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), nullptr, 0);
    std::wstring w((size_t)(n > 0 ? n : 0), L'\0');
    if (n > 0) MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), w.data(), n);
    return w;
}
static std::string kc_env(const wchar_t* name) {     // the process environment as the driver will see it; "" = not set
    wchar_t buf[2048];
    const DWORD n = GetEnvironmentVariableW(name, buf, 2048);
    if (n == 0 || n >= 2048) return n >= 2048 ? std::string("(long value)") : std::string();
    const int len = WideCharToMultiByte(CP_UTF8, 0, buf, (int)n, nullptr, 0, nullptr, nullptr);
    std::string s((size_t)(len > 0 ? len : 0), '\0');
    if (len > 0) WideCharToMultiByte(CP_UTF8, 0, buf, (int)n, s.data(), len, nullptr, nullptr);
    return s;
}
static void kc_setenv(const wchar_t* name, const std::wstring& value) {
    SetEnvironmentVariableW(name, value.c_str());     // the process environment block (read by the driver)
    _wputenv_s(name, value.c_str());                  // and this module's C runtime copy
}
// creates the folder and its parents, then checks that a file can be written in it
static bool kc_usable(const std::string& dir) {
    std::wstring w = kc_wide(dir);
    while (!w.empty() && (w.back() == L'\\' || w.back() == L'/')) w.pop_back();
    if (w.empty()) return false;
    for (size_t i = 1; i <= w.size(); i++) {
        if (i < w.size() && w[i] != L'\\' && w[i] != L'/') continue;
        const std::wstring part = w.substr(0, i);
        if (part.size() == 2 && part[1] == L':') continue;                    // drive letter
        if (part.back() == L'\\' || part.back() == L'/') continue;               // repeated separator
        if (!CreateDirectoryW(part.c_str(), nullptr) && GetLastError() != ERROR_ALREADY_EXISTS) {
            if (i == w.size()) return false;
        }
    }
    const DWORD at = GetFileAttributesW(w.c_str());
    if (at == INVALID_FILE_ATTRIBUTES || !(at & FILE_ATTRIBUTE_DIRECTORY)) return false;
    const std::wstring probe = w + L"\\.write_test_" + std::to_wstring(GetCurrentProcessId());
    HANDLE h = CreateFileW(probe.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    CloseHandle(h);
    return true;
}
// before nvcuda.dll is loaded: point the driver's cache to the first usable candidate (cuda.h)
static void kc_apply() {
    if (g_kc_cand.empty()) { g_kc_desc = "driver default"; return; }
    const std::string user_path = kc_env(L"CUDA_CACHE_PATH");
    if (!user_path.empty()) { g_kc_desc = "CUDA_CACHE_PATH from the environment: " + user_path + " (left as set)"; return; }
    std::string chosen, refused;
    for (const std::string& c : g_kc_cand) {
        if (c.empty()) continue;
        if (kc_usable(c)) { chosen = c; break; }
        refused += (refused.empty() ? "" : ", ") + c;
    }
    if (chosen.empty()) { g_kc_desc = "driver default (no writable folder: " + refused + ")"; return; }
    while (chosen.size() > 3 && (chosen.back() == '\\' || chosen.back() == '/')) chosen.pop_back();
    kc_setenv(L"CUDA_CACHE_PATH", kc_wide(chosen));
    std::string limit;
    const std::string user_max = kc_env(L"CUDA_CACHE_MAXSIZE");
    if (!user_max.empty()) limit = "limit CUDA_CACHE_MAXSIZE=" + user_max + " from the environment";
    else if (g_kc_max > 0) {
        kc_setenv(L"CUDA_CACHE_MAXSIZE", std::to_wstring(g_kc_max));
        limit = strf("limit %llu MB", (unsigned long long)(g_kc_max >> 20));
    } else limit = "driver's size limit";
    g_kc_dir = chosen;
    g_kc_desc = chosen + " (engine folder, " + limit + ")";
    if (!refused.empty()) g_kc_desc += "; not writable: " + refused;
    const std::string dis = kc_env(L"CUDA_CACHE_DISABLE");
    if (!dis.empty() && dis != "0") g_kc_desc += "; CUDA_CACHE_DISABLE=" + dis + " in the environment: the driver keeps nothing";
}

void init(const char* nvrtc_dll) {
    if (g_init) return;
    kc_apply();
    HMODULE cu = LoadLibraryA("nvcuda.dll");
    if (!cu) die("nvcuda.dll not found: an NVIDIA driver is required");
    BIND(cu, cuInit); BIND(cu, cuDeviceGet); BIND(cu, cuDeviceGetName); BIND(cu, cuDeviceGetAttribute); BIND(cu, cuCtxCreate_v2);
    BIND(cu, cuMemGetInfo_v2); BIND(cu, cuModuleLoadDataEx); BIND(cu, cuModuleGetFunction); BIND(cu, cuMemAlloc_v2);
    BIND(cu, cuMemFree_v2); BIND(cu, cuMemAllocHost_v2); BIND(cu, cuMemFreeHost); BIND(cu, cuMemcpyHtoD_v2);
    BIND(cu, cuMemcpyDtoH_v2); BIND(cu, cuMemcpyDtoD_v2); BIND(cu, cuMemsetD8_v2); BIND(cu, cuLaunchKernel);
    BIND(cu, cuCtxSetCurrent); BIND(cu, cuCtxSynchronize); BIND(cu, cuGetErrorString);
    {   // additive, optional: a driver without them only makes the stream API die when it is used
        auto opt = [&](const char* n, auto& fp) { fp = (std::remove_reference_t<decltype(fp)>)(void*)GetProcAddress(cu, n); return fp != nullptr; };
        bool ok = true;
        ok &= opt("cuStreamCreateWithPriority", cuStreamCreateWithPriority); ok &= opt("cuStreamDestroy_v2", cuStreamDestroy_v2);
        ok &= opt("cuStreamQuery", cuStreamQuery); ok &= opt("cuStreamSynchronize", cuStreamSynchronize);
        ok &= opt("cuStreamWaitEvent", cuStreamWaitEvent); ok &= opt("cuCtxGetStreamPriorityRange", cuCtxGetStreamPriorityRange);
        ok &= opt("cuEventCreate", cuEventCreate); ok &= opt("cuEventDestroy_v2", cuEventDestroy_v2); ok &= opt("cuEventRecord", cuEventRecord);
        ok &= opt("cuEventQuery", cuEventQuery); ok &= opt("cuEventSynchronize", cuEventSynchronize);
        ok &= opt("cuEventElapsedTime", cuEventElapsedTime); ok &= opt("cuMemcpyHtoDAsync_v2", cuMemcpyHtoDAsync_v2);
        ok &= opt("cuMemcpyDtoHAsync_v2", cuMemcpyDtoHAsync_v2); ok &= opt("cuMemcpyDtoDAsync_v2", cuMemcpyDtoDAsync_v2);
        ok &= opt("cuMemsetD8Async", cuMemsetD8Async); ok &= opt("cuMemHostAlloc", cuMemHostAlloc);
        ok &= opt("cuMemHostGetDevicePointer_v2", cuMemHostGetDevicePointer_v2);
        g_async_ok = ok;
        opt("cuMemHostRegister_v2", cuMemHostRegister_v2); opt("cuMemHostUnregister", cuMemHostUnregister);
    }

    std::string path = (nvrtc_dll && *nvrtc_dll) ? nvrtc_dll : "";
    if (path.empty()) {
        const char* e = getenv("NC_NVRTC");
        if (e) path = e;
    }
    if (path.empty()) {   // default: an nvrtc64_*.dll sitting next to the executable (how the engine is distributed)
        char exe[MAX_PATH];
        DWORD n = GetModuleFileNameA(nullptr, exe, MAX_PATH);
        std::string dir(exe, n);
        size_t cut = dir.find_last_of("\\/");
        if (cut != std::string::npos) dir.resize(cut);
        WIN32_FIND_DATAA fd;
        HANDLE h = FindFirstFileA((dir + "\\nvrtc64_*.dll").c_str(), &fd);
        if (h != INVALID_HANDLE_VALUE) {
            do {
                std::string name = fd.cFileName;
                if (name.find(".alt.") == std::string::npos) { path = dir + "\\" + name; break; }
            } while (FindNextFileA(h, &fd));
            FindClose(h);
        }
    }
    if (path.empty())
        die("NVRTC not found: put nvrtc64_*.dll (and nvrtc-builtins64_*.dll) next to the executable, or set NC_NVRTC to its full path");
    {   // nvrtc loads nvrtc-builtins lazily at compile time: its directory must be on the DLL search path
        std::string dir = path;
        size_t cut = dir.find_last_of("\\/");
        if (cut != std::string::npos) { dir.resize(cut); SetDllDirectoryA(dir.c_str()); }
    }
    HMODULE rt = LoadLibraryExA(path.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!rt) die("cannot load NVRTC from %s (error %lu)", path.c_str(), GetLastError());
    BIND(rt, nvrtcCreateProgram); BIND(rt, nvrtcCompileProgram); BIND(rt, nvrtcGetPTXSize); BIND(rt, nvrtcGetPTX);
    BIND(rt, nvrtcGetProgramLogSize); BIND(rt, nvrtcGetProgramLog); BIND(rt, nvrtcDestroyProgram);

    CK(cuInit(0));
    CUdevice dev;
    CK(cuDeviceGet(&dev, 0));
    CK(cuDeviceGetName(g_name, sizeof g_name, dev));
    int maj = 0, min = 0;
    CK(cuDeviceGetAttribute(&maj, 75 /*COMPUTE_CAPABILITY_MAJOR*/, dev));
    CK(cuDeviceGetAttribute(&min, 76 /*COMPUTE_CAPABILITY_MINOR*/, dev));
    if (const std::string e = arch_error(g_name, maj, min); !e.empty()) die("%s", e.c_str());
    g_arch = strf("sm_%d%d", maj, min);
    g_cc = maj * 10 + min;
    CUcontext ctx;
    CK(cuCtxCreate_v2(&ctx, 0, dev));
    g_ctx = ctx;
    size_t fr = 0;
    CK(cuMemGetInfo_v2(&fr, &g_total));
    g_init = true;
}

bool is_init() { return g_init; }
void use_context() {
    NC_CHECK(g_init, "gpu::init() not called");
    CK(cuCtxSetCurrent(g_ctx));
    g_side = true;
}
const char* device_name() { return g_name; }
int arch() { return g_cc; }
size_t mem_free() { size_t f = 0, t = 0; CK(cuMemGetInfo_v2(&f, &t)); return f; }
size_t mem_total() { return g_total; }

std::string pci_bus_id() {
    int(__stdcall* f)(char*, int, CUdevice) = (decltype(f))(void*)GetProcAddress(GetModuleHandleA("nvcuda.dll"), "cuDeviceGetPCIBusId");
    char b[64] = "";
    return f && f(b, sizeof b, 0) == 0 ? b : "";
}

// what this process holds (vram.h)
static std::mutex g_held_mu;
static std::unordered_map<dptr, size_t> g_held;
static std::atomic<u64> g_held_bytes{0};
static std::atomic<double> g_held_ms{0};
u64 device_bytes() { return g_held_bytes.load(); }
double device_alloc_ms() { return g_held_ms.load(); }
static void held_add(size_t bytes) {
    LARGE_INTEGER c, f;
    QueryPerformanceCounter(&c);
    QueryPerformanceFrequency(&f);
    g_held_bytes += bytes;
    g_held_ms.store((double)c.QuadPart * (1e3 / (double)f.QuadPart));
}
void device_note(long long bytes) { if (bytes >= 0) held_add((size_t)bytes); else g_held_bytes -= (u64)-bytes; }

dptr try_alloc(size_t bytes) {
    dptr p = 0;
    CUresult r = cuMemAlloc_v2(&p, bytes ? bytes : 16);
    if (r && is_device_lost_error(r)) ck(r, "cuMemAlloc_v2");
    if (r) return 0;
    { std::lock_guard<std::mutex> g(g_held_mu); g_held[p] = bytes; }
    held_add(bytes);
    return p;
}
dptr alloc(size_t bytes) {
    const dptr p = try_alloc(bytes);
    if (!p) die("GPU out of memory: wanted %.1f MB, %.1f MB free", bytes / 1e6, mem_free() / 1e6);
    return p;
}
// (graph_cut: launches held for a graph go to their stream before anything else does, graph.h)
void release(dptr p) {
    graph_cut();
    if (!p) return;
    CK(cuMemFree_v2(p));
    std::lock_guard<std::mutex> g(g_held_mu);
    auto it = g_held.find(p);
    if (it != g_held.end()) { g_held_bytes -= it->second; g_held.erase(it); }
}
// current stream 0: the original driver calls, unchanged; another current stream: the same contract on that stream (cuda.h)
void upload(dptr dst, const void* src, size_t bytes) {
    if (!bytes) return;
    graph_cut();
    if (!g_cur) { CK(cuMemcpyHtoD_v2(dst, src, bytes)); return; }
    CK(cuMemcpyHtoDAsync_v2(dst, src, bytes, g_cur));
    CK(cuStreamSynchronize(g_cur));
}
void download(void* dst, dptr src, size_t bytes) {
    if (!bytes) return;
    graph_cut();
    if (!g_cur) { CK(cuMemcpyDtoH_v2(dst, src, bytes)); return; }
    CK(cuMemcpyDtoHAsync_v2(dst, src, bytes, g_cur));
    CK(cuStreamSynchronize(g_cur));
}
void copy(dptr dst, dptr src, size_t bytes) {
    if (!bytes) return;
    graph_cut();
    if (!g_cur) CK(cuMemcpyDtoD_v2(dst, src, bytes));
    else CK(cuMemcpyDtoDAsync_v2(dst, src, bytes, g_cur));
}
void fill8(dptr dst, u8 value, size_t bytes) {
    if (!bytes) return;
    graph_cut();
    if (!g_cur) CK(cuMemsetD8_v2(dst, value, bytes));
    else CK(cuMemsetD8Async(dst, value, bytes, g_cur));
}
void sync() { graph_cut(); CK(cuCtxSynchronize()); }

void* alloc_pinned(size_t bytes) { void* p = nullptr; CK(cuMemAllocHost_v2(&p, bytes ? bytes : 16)); return p; }
void free_pinned(void* p) { graph_cut(); if (p) CK(cuMemFreeHost(p)); }

// ---- the working directory of an NVRTC compilation
// NVRTC keeps its own on-disk cache of compiled programs next to the driver's (CUDA_CACHE_PATH), and its key depends on
// the process's current directory at the time of nvrtcCompileProgram: a process started from a folder never used
// before compiled every module again (about 8.6 s of CPU for run / bench with the ingestion pass: ~1 s in the warm-up
// token, 6 to 7 s in the first long prompt), even with a filled cache folder. So every compilation runs with the current
// directory set to one fixed folder: the engine's kernel-cache folder (set_kernel_cache), else a CUDA_CACHE_PATH given in
// the environment, else the folder of the executable. It is restored right after the call, also when it fails. The
// current directory is process-wide: compilations are serialised, and since one may run on a side thread while others open
// files, relative paths are resolved from the folder the process was started in (pin_start_dir, src/load/json.h).
static std::mutex g_compile_mu;
static std::wstring g_compile_cwd;              // "" = not chosen yet
static bool g_compile_cwd_done = false;
static std::wstring compile_cwd() {
    if (g_compile_cwd_done) return g_compile_cwd;
    g_compile_cwd_done = true;
    std::wstring d = kc_wide(g_kc_dir);
    if (d.empty()) {
        const std::string e = kc_env(L"CUDA_CACHE_PATH");
        if (!e.empty() && e != "(long value)") d = kc_wide(e);
    }
    if (!d.empty()) {
        const DWORD at = GetFileAttributesW(d.c_str());
        if (at == INVALID_FILE_ATTRIBUTES || !(at & FILE_ATTRIBUTE_DIRECTORY)) d.clear();
    }
    if (d.empty()) {
        wchar_t buf[MAX_PATH * 4];
        const DWORD n = GetModuleFileNameW(nullptr, buf, (DWORD)(sizeof buf / sizeof buf[0]));
        if (n > 0 && n < sizeof buf / sizeof buf[0]) {
            d.assign(buf, n);
            const size_t k = d.find_last_of(L"\\/");
            d = k == std::wstring::npos ? std::wstring() : d.substr(0, k);
        }
    }
    g_compile_cwd = d;
    return d;
}
struct CompileCwd {                              // sets the fixed folder for one compilation, restores the earlier one
    std::wstring old;
    bool set = false;
    explicit CompileCwd(const std::wstring& dir) {
        if (dir.empty()) return;
        const DWORD n = GetCurrentDirectoryW(0, nullptr);
        if (n == 0) return;
        old.assign((size_t)n, L'\0');
        const DWORD m = GetCurrentDirectoryW(n, old.data());
        if (m == 0 || m >= n) return;
        old.resize(m);
        if (_wcsicmp(old.c_str(), dir.c_str()) == 0) return;          // already there
        set = SetCurrentDirectoryW(dir.c_str()) != 0;
    }
    ~CompileCwd() { if (set) SetCurrentDirectoryW(old.c_str()); }
    CompileCwd(const CompileCwd&) = delete;
    CompileCwd& operator=(const CompileCwd&) = delete;
};

static std::mutex g_ksrc_mu;
static u64 g_ksrc_hash = 0xCBF29CE484222325ull;
u64 kernel_source_hash() { std::lock_guard<std::mutex> lk(g_ksrc_mu); return g_ksrc_hash; }

static std::atomic<SideRule> g_side_rule{SideRule::cached_only};
static thread_local double g_side_sec = 0;        // spent here by this thread: about 1 s for all modules of the pass when they are cached
void set_side_rule(SideRule r) { g_side_rule.store(r); }
void side_wait() {
    if (!g_side) return;
    while (g_side_rule.load() == SideRule::cached_only && g_side_sec > 2.0) Sleep(5);
    if (g_side_rule.load() == SideRule::stop) throw SideStopped();
}

Module* compile(const char* name, const char* source, const std::vector<std::string>& defines) {
    NC_CHECK(g_init, "gpu::init() not called");
    if (g_side && g_side_rule.load() == SideRule::stop) throw SideStopped();
    Timer t_all;
    if (!g_side) {
        std::lock_guard<std::mutex> lk(g_ksrc_mu);
        for (const unsigned char* p = (const unsigned char*)source; *p; p++) g_ksrc_hash = (g_ksrc_hash ^ *p) * 0x100000001B3ull;
    }
    nvrtcProgram prog;
    if (nvrtcCreateProgram(&prog, source, name, 0, nullptr, nullptr)) die("nvrtcCreateProgram failed for %s", name);
    std::vector<std::string> opts = {"--gpu-architecture=" + g_arch, "--std=c++17", "-default-device"};
    for (auto& d : defines) opts.push_back("-D" + d);
    std::vector<const char*> copts;
    for (auto& o : opts) copts.push_back(o.c_str());
    int cr;
    {
        std::lock_guard<std::mutex> lk(g_compile_mu);
        CompileCwd cwd(compile_cwd());                     // see "the working directory of an NVRTC compilation" above
        cr = nvrtcCompileProgram(prog, (int)copts.size(), copts.data());
    }
    size_t ls = 0;
    nvrtcGetProgramLogSize(prog, &ls);
    if (ls > 1) {
        std::string log(ls, 0);
        nvrtcGetProgramLog(prog, log.data());
        if (cr) fprintf(stderr, "---- NVRTC log (%s) ----\n%s\n", name, log.c_str());
    }
    if (cr) die("NVRTC compile failed for %s (code %d)", name, cr);
    size_t ps = 0;
    if (nvrtcGetPTXSize(prog, &ps)) die("nvrtcGetPTXSize failed");
    std::string ptx(ps, 0);
    if (nvrtcGetPTX(prog, ptx.data())) die("nvrtcGetPTX failed");
    nvrtcDestroyProgram(&prog);
    Module* m = new Module;
    m->name = name;
    ck(cuModuleLoadDataEx(&m->mod, ptx.data(), 0, nullptr, nullptr), name);
    device_note(0);
    if (g_side) g_side_sec += t_all.sec();
    return m;
}

// ---- kernel probe (cuda.h kprobe_bytes; measurement only, NC_KPROBE=1)
struct KpRec { void* f; void* e0; void* e1; u64 bytes; u32 thr; };
struct KpAgg { u64 n = 0; double ms = 0, ms_max = 0; u64 bytes = 0; u32 thr = 0; };
static int g_kp = -1;                                       // -1: environment not read yet
static std::mutex g_kp_mu;
static std::vector<KpRec>* g_kp_pend = nullptr;
static std::vector<void*>* g_kp_free = nullptr;
static std::vector<std::pair<void*, std::string>>* g_kp_names = nullptr;
static std::vector<std::pair<void*, KpAgg>>* g_kp_agg = nullptr;
static thread_local u64 g_kp_bytes = 0;
void kprobe_bytes(u64 n) { g_kp_bytes = n; }
static const char* kp_name(void* f) {
    for (auto& p : *g_kp_names) if (p.first == f) return p.second.c_str();
    return "?";
}
static void kp_drain() {                                    // caller holds g_kp_mu
    if (g_kp_pend->empty()) return;
    cuEventSynchronize(g_kp_pend->back().e1);
    for (const KpRec& r : *g_kp_pend) {
        float ms = 0;
        if (cuEventElapsedTime(&ms, r.e0, r.e1)) ms = 0;
        KpAgg* a = nullptr;
        for (auto& p : *g_kp_agg) if (p.first == r.f) { a = &p.second; break; }
        if (!a) { g_kp_agg->push_back({r.f, KpAgg()}); a = &g_kp_agg->back().second; }
        a->n++; a->ms += ms; a->ms_max = std::max(a->ms_max, (double)ms); a->bytes += r.bytes; a->thr = r.thr;
        g_kp_free->push_back(r.e0); g_kp_free->push_back(r.e1);
    }
    g_kp_pend->clear();
}
static void kp_report() {
    std::lock_guard<std::mutex> lk(g_kp_mu);
    kp_drain();
    double tot = 0;
    for (auto& p : *g_kp_agg) tot += p.second.ms;
    fprintf(stderr, "kprobe: %zu kernel entry points, %.3f ms of GPU time in total\n", g_kp_agg->size(), tot);
    fprintf(stderr, "kprobe: %-34s %9s %11s %9s %9s %13s %8s %9s\n", "kernel", "calls", "total ms", "mean us", "max us", "bytes/call", "GB/s", "threads");
    std::vector<std::pair<void*, KpAgg>> v(*g_kp_agg);
    std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.second.ms > b.second.ms; });
    for (auto& p : v) {
        const KpAgg& a = p.second;
        fprintf(stderr, "kprobe: %-34s %9llu %11.3f %9.2f %9.1f %13.0f %8.1f %9u\n", kp_name(p.first), (unsigned long long)a.n, a.ms,
                1000.0 * a.ms / (double)a.n, 1000.0 * a.ms_max, (double)a.bytes / (double)a.n, a.ms > 0 ? (double)a.bytes / (a.ms * 1e6) : 0.0, a.thr);
    }
}
static bool kp_on() {
    if (g_kp < 0) {
        const char* e = getenv("NC_KPROBE");
        g_kp = (e && e[0] == '1' && g_async_ok) ? 1 : 0;
        if (g_kp) {
            g_kp_pend = new std::vector<KpRec>(); g_kp_free = new std::vector<void*>();
            g_kp_agg = new std::vector<std::pair<void*, KpAgg>>();
            if (!g_kp_names) g_kp_names = new std::vector<std::pair<void*, std::string>>();
            atexit(kp_report);
            fprintf(stderr, "kprobe: on (timing events around every kernel launch: measurement only, slower host)\n");
        }
    }
    return g_kp == 1;
}
bool kprobe_active() { return kp_on(); }
static void* kp_event() {
    if (g_kp_free->empty()) { void* e = nullptr; CK(cuEventCreate(&e, 0)); return e; }
    void* e = g_kp_free->back(); g_kp_free->pop_back(); return e;
}

Fn function(Module* m, const char* entry) {
    void* f = nullptr;
    CUresult r = cuModuleGetFunction(&f, m->mod, entry);
    if (r) die("kernel entry '%s' not found in module %s (CUDA error %d)", entry, m->name.c_str(), r);
    {
        std::lock_guard<std::mutex> lk(g_kp_mu);              // names for the kernel probe (cheap: a few hundred entries)
        if (!g_kp_names) g_kp_names = new std::vector<std::pair<void*, std::string>>();
        g_kp_names->push_back({f, m->name + ":" + entry});
    }
    return f;
}

static u64 g_launches = 0;          // kernel launches of the process, for the engine's statistics
u64 launch_count() { return g_launches; }

void launch(Fn f, u32 gx, u32 gy, u32 gz, u32 bx, u32 by, u32 bz, u32 shared_bytes, void** args) {
    g_launches++;
    if (graph_take(f, gx, gy, gz, bx, by, bz, shared_bytes, args)) return;
    launch_now(f, gx, gy, gz, bx, by, bz, shared_bytes, args);
}
void launch_now(Fn f, u32 gx, u32 gy, u32 gz, u32 bx, u32 by, u32 bz, u32 shared_bytes, void** args) {
    if (g_kp != 0 && kp_on()) {                             // kernel probe (measurement only)
        std::lock_guard<std::mutex> lk(g_kp_mu);
        void* e0 = kp_event();
        void* e1 = kp_event();
        CK(cuEventRecord(e0, g_cur));
        CUresult r = cuLaunchKernel(f, gx, gy, gz, bx, by, bz, shared_bytes, g_cur, args, nullptr);
        if (r) ck(r, "cuLaunchKernel");
        CK(cuEventRecord(e1, g_cur));
        g_kp_pend->push_back({f, e0, e1, g_kp_bytes, gx * gy * gz * bx * by * bz});
        g_kp_bytes = 0;
        if (g_kp_pend->size() >= 4096) kp_drain();
        return;
    }
    g_kp_bytes = 0;
    CUresult r = cuLaunchKernel(f, gx, gy, gz, bx, by, bz, shared_bytes, g_cur, args, nullptr);
    if (r) ck(r, "cuLaunchKernel");
}

} // namespace nc::gpu

// ---------------------------------------------------------------------------------------------------------------------
// Virtual memory management (additive; see cuda.h). The symbols are looked up lazily and are optional: a driver without
// them only makes vmm_available() return false.
namespace nc::gpu {

struct CuMemLocation { int type; int id; };                               // CUmemLocation
struct CuMemAllocationProp {                                              // CUmemAllocationProp (32 bytes)
    int type;                                                             // CU_MEM_ALLOCATION_TYPE_PINNED = 1
    int requestedHandleTypes;                                             // 0: not exported to other processes
    CuMemLocation location;                                               // CU_MEM_LOCATION_TYPE_DEVICE = 1, device id
    void* win32HandleMetaData;
    struct { unsigned char compressionType, gpuDirectRDMACapable; unsigned short usage; unsigned char reserved[4]; } allocFlags;
};
struct CuMemAccessDesc { CuMemLocation location; int flags; };            // CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3

static CUresult(__stdcall* cuMemAddressReserve)(dptr*, size_t, size_t, dptr, unsigned long long) = nullptr;
static CUresult(__stdcall* cuMemAddressFree)(dptr, size_t) = nullptr;
static CUresult(__stdcall* cuMemCreate)(u64*, size_t, const CuMemAllocationProp*, unsigned long long) = nullptr;
static CUresult(__stdcall* cuMemRelease)(u64) = nullptr;
static CUresult(__stdcall* cuMemMap)(dptr, size_t, size_t, u64, unsigned long long) = nullptr;
static CUresult(__stdcall* cuMemUnmap)(dptr, size_t) = nullptr;
static CUresult(__stdcall* cuMemSetAccess)(dptr, size_t, const CuMemAccessDesc*, size_t) = nullptr;
static CUresult(__stdcall* cuMemGetAllocationGranularity)(size_t*, const CuMemAllocationProp*, int) = nullptr;

static int g_vmm = -1;              // -1 not probed, 0 unavailable, 1 available
static size_t g_vmm_gran = 0;

static CuMemAllocationProp vmm_prop() {
    CuMemAllocationProp p;
    memset(&p, 0, sizeof p);
    p.type = 1;
    p.location.type = 1;
    p.location.id = 0;              // device 0 (the context of init())
    return p;
}

template <class T> static bool bind_opt(HMODULE h, const char* n, T& fp) {
    fp = (T)(void*)GetProcAddress(h, n);
    return fp != nullptr;
}

bool vmm_available() {
    if (g_vmm >= 0) return g_vmm == 1;
    NC_CHECK(g_init, "gpu::init() not called");
    g_vmm = 0;
    HMODULE cu = GetModuleHandleA("nvcuda.dll");
    if (!cu) return false;
    bool ok = bind_opt(cu, "cuMemAddressReserve", cuMemAddressReserve) && bind_opt(cu, "cuMemAddressFree", cuMemAddressFree) &&
              bind_opt(cu, "cuMemCreate", cuMemCreate) && bind_opt(cu, "cuMemRelease", cuMemRelease) &&
              bind_opt(cu, "cuMemMap", cuMemMap) && bind_opt(cu, "cuMemUnmap", cuMemUnmap) &&
              bind_opt(cu, "cuMemSetAccess", cuMemSetAccess) &&
              bind_opt(cu, "cuMemGetAllocationGranularity", cuMemGetAllocationGranularity);
    if (!ok) return false;
    int sup = 0;
    if (cuDeviceGetAttribute(&sup, 102 /*CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED*/, 0) != 0 || !sup) return false;
    CuMemAllocationProp prop = vmm_prop();
    size_t g = 0;
    if (cuMemGetAllocationGranularity(&g, &prop, 0 /*CU_MEM_ALLOC_GRANULARITY_MINIMUM*/) != 0 || g == 0) return false;
    g_vmm_gran = g;
    g_vmm = 1;
    return true;
}

size_t vmm_granularity() { return vmm_available() ? g_vmm_gran : 0; }

dptr vmm_reserve(size_t bytes) {
    if (!vmm_available()) die("vmm_reserve: CUDA virtual memory management is not available on this driver / device");
    if (bytes == 0 || bytes % g_vmm_gran) die("vmm_reserve: %zu bytes is not a positive multiple of the granularity %zu", bytes, g_vmm_gran);
    dptr p = 0;
    CUresult r = cuMemAddressReserve(&p, bytes, 0, 0, 0);
    if (r) ck(r, "cuMemAddressReserve");
    return p;
}

void vmm_unreserve(dptr p, size_t bytes) {
    if (p) CK(cuMemAddressFree(p, bytes));
}

u64 vmm_commit(dptr p, size_t bytes) {
    if (!vmm_available()) die("vmm_commit: CUDA virtual memory management is not available");
    if (bytes == 0 || bytes % g_vmm_gran || p % g_vmm_gran) die("vmm_commit: address / size not a multiple of the granularity %zu", g_vmm_gran);
    graph_cut();
    CuMemAllocationProp prop = vmm_prop();
    u64 h = 0;
    if (cuMemCreate(&h, bytes, &prop, 0) != 0) return 0;             // out of device memory
    CUresult r = cuMemMap(p, bytes, 0, h, 0);
    if (r) { cuMemRelease(h); ck(r, "cuMemMap"); }
    CuMemAccessDesc acc;
    acc.location.type = 1;
    acc.location.id = 0;
    acc.flags = 3;
    r = cuMemSetAccess(p, bytes, &acc, 1);
    if (r) { cuMemUnmap(p, bytes); cuMemRelease(h); ck(r, "cuMemSetAccess"); }
    held_add(bytes);
    return h;
}

void vmm_decommit(dptr p, size_t bytes, u64 handle) {
    if (!handle) return;
    graph_cut();
    CK(cuMemUnmap(p, bytes));
    CK(cuMemRelease(handle));
    g_held_bytes -= bytes;
}

} // namespace nc::gpu

// ---------------------------------------------------------------------------------------------------------------------
// Streams, events, asynchronous copies, host-mapped memory (additive; see cuda.h).
namespace nc::gpu {

static void need_async(const char* who) {
    NC_CHECK(g_init, "gpu::init() not called");
    if (!g_async_ok) die("%s: the CUDA driver does not export the stream / event / async-copy API", who);
}

Stream stream_create(bool non_blocking, int priority) {
    need_async("stream_create");
    int least = 0, greatest = 0;
    CK(cuCtxGetStreamPriorityRange(&least, &greatest));
    if (priority > least) priority = least;
    if (priority < greatest) priority = greatest;
    CUstream s = nullptr;
    CK(cuStreamCreateWithPriority(&s, non_blocking ? 1u /*CU_STREAM_NON_BLOCKING*/ : 0u, priority));
    return s;
}
void stream_destroy(Stream s) {
    if (!s) return;
    need_async("stream_destroy");
    graph_cut();
    if (g_cur == s) g_cur = nullptr;
    CK(cuStreamDestroy_v2(s));
}
void stream_priority_range(int* least, int* greatest) {
    need_async("stream_priority_range");
    CK(cuCtxGetStreamPriorityRange(least, greatest));
}
Stream current_stream() { return g_cur; }
void set_stream(Stream s) { if (s) need_async("set_stream"); if (s != g_cur) graph_cut(); g_cur = (CUstream)s; }
void stream_sync(Stream s) { need_async("stream_sync"); graph_cut(); CK(cuStreamSynchronize(s)); }
bool stream_done(Stream s) {
    need_async("stream_done");
    graph_cut();
    CUresult r = cuStreamQuery(s);
    if (r == 600 /*CUDA_ERROR_NOT_READY*/) return false;
    ck(r, "cuStreamQuery");
    return true;
}
void flush(Stream s) { (void)stream_done(s); }
void flush() { (void)stream_done(g_cur); }

Event event_create(bool blocking_sync, bool timing) {
    need_async("event_create");
    void* e = nullptr;
    unsigned fl = (blocking_sync ? 1u : 0u) | (timing ? 0u : 2u /*CU_EVENT_DISABLE_TIMING*/);
    CK(cuEventCreate(&e, fl));
    return e;
}
void event_destroy(Event e) { if (e) { need_async("event_destroy"); CK(cuEventDestroy_v2(e)); } }
void record(Event e, Stream s) { need_async("record"); graph_cut(); CK(cuEventRecord(e, s)); }
void record(Event e) { record(e, g_cur); }
bool event_done(Event e) {
    need_async("event_done");
    graph_cut();
    CUresult r = cuEventQuery(e);
    if (r == 600 /*CUDA_ERROR_NOT_READY*/) return false;
    ck(r, "cuEventQuery");
    return true;
}
void event_wait(Event e) { need_async("event_wait"); graph_cut(); CK(cuEventSynchronize(e)); }
u64 event_spin(Event e, double timeout_s) {
    need_async("event_spin");
    u64 n = 0;
    Timer t;
    for (;;) {
        n++;
        if (event_done(e)) return n;
        if ((n & 1023) == 0 && t.sec() > timeout_s) die("event_spin: event not complete after %.1f s (never flushed / recorded?)", timeout_s);
        _mm_pause();
    }
}
void stream_wait(Stream s, Event e) { need_async("stream_wait"); graph_cut(); CK(cuStreamWaitEvent(s, e, 0)); }
float event_ms(Event a, Event b) { need_async("event_ms"); float ms = 0; CK(cuEventElapsedTime(&ms, a, b)); return ms; }

void upload_async(dptr dst, const void* src, size_t bytes, Stream s) {
    need_async("upload_async");
    graph_cut();
    if (bytes) CK(cuMemcpyHtoDAsync_v2(dst, src, bytes, s));
}
void download_async(void* dst, dptr src, size_t bytes, Stream s) {
    need_async("download_async");
    graph_cut();
    if (bytes) CK(cuMemcpyDtoHAsync_v2(dst, src, bytes, s));
}
void upload_async(dptr dst, const void* src, size_t bytes) { upload_async(dst, src, bytes, g_cur); }
void download_async(void* dst, dptr src, size_t bytes) { download_async(dst, src, bytes, g_cur); }

void* alloc_mapped(size_t bytes, dptr* dev, bool write_combined) {
    need_async("alloc_mapped");
    if (!dev) die("alloc_mapped: null dev");
    void* p = nullptr;
    unsigned fl = 1u /*PORTABLE*/ | 2u /*DEVICEMAP*/ | (write_combined ? 4u : 0u);
    CUresult r = cuMemHostAlloc(&p, bytes ? bytes : 16, fl);
    if (r) ck(r, "cuMemHostAlloc");
    CK(cuMemHostGetDevicePointer_v2(dev, p, 0));
    return p;
}

bool host_register(void* p, size_t bytes) {
    if (!cuMemHostRegister_v2 || !cuMemHostUnregister || !p || !bytes) return false;
    return cuMemHostRegister_v2(p, bytes, 0) == 0;
}
void host_unregister(void* p) { CK(cuMemHostUnregister(p)); }

static thread_local dptr g_run_if = 0;
void set_run_if(dptr p) { g_run_if = p; }
dptr run_if() { return g_run_if; }

u64 spin_u32(const volatile u32* p, u32 value, double timeout_s) {
    graph_cut();
    u64 n = 0;
    Timer t;
    for (;;) {
        n++;
        if (*p == value) { std::atomic_thread_fence(std::memory_order_acquire); return n; }
        if ((n & 4095) == 0 && t.sec() > timeout_s) die("spin_u32: flag is %u, expected %u after %.1f s", *p, value, timeout_s);
        _mm_pause();
    }
}

} // namespace nc::gpu

// ---- weight run-ahead (cuda.h)
namespace nc::gpu {
AheadTune ahead_tune;
static thread_local AheadArg g_ahead{};
static thread_local int g_ahead_n = 0;
void run_ahead(dptr p, size_t bytes) {
    if (!p || g_ahead_n >= kAheadRanges) return;
    size_t have = 0;
    for (int i = 0; i < g_ahead_n; i++) have += (size_t)g_ahead.n[i] * 32;
    bytes = std::min(bytes, have < kAheadMaxBytes ? kAheadMaxBytes - have : 0);
    if (bytes < 32) return;
    g_ahead.p[g_ahead_n] = p & ~(dptr)31;
    g_ahead.n[g_ahead_n++] = (u32)(bytes / 32);             // whole sectors inside the range
}
bool ahead_pending() { return g_ahead_n > 0; }
int ahead_take(AheadArg* a, int grid, int threads) {
    memset(a, 0, sizeof *a);
    if (!g_ahead_n) return 0;
    *a = g_ahead;
    size_t lines = 0;
    for (int i = 0; i < g_ahead_n; i++) lines += g_ahead.n[i];
    g_ahead = AheadArg{};
    g_ahead_n = 0;
    a->first = grid;
    a->blocks = (int)std::max<size_t>(1, std::min<size_t>((size_t)std::max(1, ahead_tune.blocks), (lines + (size_t)threads - 1) / (size_t)threads));
    a->loads = std::max(1, ahead_tune.loads);
    return a->blocks;
}
const char* const AHEAD_KSRC = R"KS(
struct AheadArg { unsigned long long p[4]; unsigned n[4]; int first, blocks, loads, pad; };
__device__ __forceinline__ bool ahead_block(const AheadArg& a) {
    if ((int)blockIdx.x < a.first) return false;
    unsigned i = (blockIdx.x - a.first) * blockDim.x + threadIdx.x;
    const unsigned step = a.blocks * blockDim.x;
    for (int r = 0; r < 4; ++r) {
        for (; i < a.n[r]; i += step) asm volatile("prefetch.global.L2 [%0];" :: "l"(a.p[r] + 32ull * i));
        i -= a.n[r];
    }
    return true;
}
)KS";
} // namespace nc::gpu
