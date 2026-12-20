#include "cuda.h"
#include <windows.h>
#include <immintrin.h>
#include <type_traits>
#include <atomic>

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
// CUDA Graphs (optional; bound in init())
CU_FN(CUresult, cuStreamBeginCapture_v2, CUstream, unsigned);
CU_FN(CUresult, cuStreamEndCapture, CUstream, void**);
CU_FN(CUresult, cuGraphInstantiateWithFlags, void**, void*, unsigned long long);
CU_FN(CUresult, cuGraphLaunch, void*, CUstream);
CU_FN(CUresult, cuGraphExecDestroy, void*);
CU_FN(CUresult, cuGraphDestroy, void*);
static thread_local CUstream g_cur = nullptr;     // the calling thread's current stream (cuda.h); 0 = default stream
static thread_local bool g_capturing = false;
static bool g_async_ok = false;                    // every symbol above was found
static bool g_graph_ok = false;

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
static size_t g_total = 0;

template <class T> static void bind(HMODULE h, const char* n, T& fp) {
    fp = (T)(void*)GetProcAddress(h, n);
    if (!fp) die("CUDA: missing symbol %s", n);
}
#define BIND(h, f) bind(h, #f, f)

static void ck(CUresult r, const char* what) {
    if (r == 0) return;
    const char* s = nullptr;
    if (cuGetErrorString) cuGetErrorString(r, &s);
    die("CUDA error %d (%s) in %s", r, s ? s : "?", what);
}
#define CK(call) ck((call), #call)

void init(const char* nvrtc_dll) {
    if (g_init) return;
    HMODULE cu = LoadLibraryA("nvcuda.dll");
    if (!cu) die("nvcuda.dll not found: an NVIDIA driver is required");
    BIND(cu, cuInit); BIND(cu, cuDeviceGet); BIND(cu, cuDeviceGetName); BIND(cu, cuDeviceGetAttribute); BIND(cu, cuCtxCreate_v2);
    BIND(cu, cuMemGetInfo_v2); BIND(cu, cuModuleLoadDataEx); BIND(cu, cuModuleGetFunction); BIND(cu, cuMemAlloc_v2);
    BIND(cu, cuMemFree_v2); BIND(cu, cuMemAllocHost_v2); BIND(cu, cuMemFreeHost); BIND(cu, cuMemcpyHtoD_v2);
    BIND(cu, cuMemcpyDtoH_v2); BIND(cu, cuMemcpyDtoD_v2); BIND(cu, cuMemsetD8_v2); BIND(cu, cuLaunchKernel);
    BIND(cu, cuCtxSynchronize); BIND(cu, cuGetErrorString);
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
        bool gok = ok;
        gok &= opt("cuStreamBeginCapture_v2", cuStreamBeginCapture_v2);
        gok &= opt("cuStreamEndCapture", cuStreamEndCapture);
        gok &= opt("cuGraphInstantiateWithFlags", cuGraphInstantiateWithFlags);
        gok &= opt("cuGraphLaunch", cuGraphLaunch);
        gok &= opt("cuGraphExecDestroy", cuGraphExecDestroy);
        gok &= opt("cuGraphDestroy", cuGraphDestroy);
        g_graph_ok = gok;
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
    g_arch = strf("sm_%d%d", maj, min);
    CUcontext ctx;
    CK(cuCtxCreate_v2(&ctx, 0, dev));
    size_t fr = 0;
    CK(cuMemGetInfo_v2(&fr, &g_total));
    g_init = true;
}

bool is_init() { return g_init; }
const char* device_name() { return g_name; }
size_t mem_free() { size_t f = 0, t = 0; CK(cuMemGetInfo_v2(&f, &t)); return f; }
size_t mem_total() { return g_total; }

dptr alloc(size_t bytes) {
    dptr p = 0;
    CUresult r = cuMemAlloc_v2(&p, bytes ? bytes : 16);
    if (r) die("GPU out of memory: wanted %.1f MB, %.1f MB free", bytes / 1e6, mem_free() / 1e6);
    return p;
}
void release(dptr p) { if (p) CK(cuMemFree_v2(p)); }
// current stream 0: the original driver calls, unchanged; another current stream: the same contract on that stream (cuda.h)
void upload(dptr dst, const void* src, size_t bytes) {
    if (!bytes) return;
    if (!g_cur) { CK(cuMemcpyHtoD_v2(dst, src, bytes)); return; }
    CK(cuMemcpyHtoDAsync_v2(dst, src, bytes, g_cur));
    CK(cuStreamSynchronize(g_cur));
}
void download(void* dst, dptr src, size_t bytes) {
    if (!bytes) return;
    if (!g_cur) { CK(cuMemcpyDtoH_v2(dst, src, bytes)); return; }
    CK(cuMemcpyDtoHAsync_v2(dst, src, bytes, g_cur));
    CK(cuStreamSynchronize(g_cur));
}
void copy(dptr dst, dptr src, size_t bytes) {
    if (!bytes) return;
    if (!g_cur) CK(cuMemcpyDtoD_v2(dst, src, bytes));
    else CK(cuMemcpyDtoDAsync_v2(dst, src, bytes, g_cur));
}
void fill8(dptr dst, u8 value, size_t bytes) {
    if (!bytes) return;
    if (!g_cur) CK(cuMemsetD8_v2(dst, value, bytes));
    else CK(cuMemsetD8Async(dst, value, bytes, g_cur));
}
void sync() { CK(cuCtxSynchronize()); }

void* alloc_pinned(size_t bytes) { void* p = nullptr; CK(cuMemAllocHost_v2(&p, bytes ? bytes : 16)); return p; }
void free_pinned(void* p) { if (p) CK(cuMemFreeHost(p)); }

Module* compile(const char* name, const char* source, const std::vector<std::string>& defines) {
    NC_CHECK(g_init, "gpu::init() not called");
    nvrtcProgram prog;
    if (nvrtcCreateProgram(&prog, source, name, 0, nullptr, nullptr)) die("nvrtcCreateProgram failed for %s", name);
    std::vector<std::string> opts = {"--gpu-architecture=" + g_arch, "--std=c++17", "-default-device"};
    for (auto& d : defines) opts.push_back("-D" + d);
    std::vector<const char*> copts;
    for (auto& o : opts) copts.push_back(o.c_str());
    int cr = nvrtcCompileProgram(prog, (int)copts.size(), copts.data());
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
    return m;
}

Fn function(Module* m, const char* entry) {
    void* f = nullptr;
    CUresult r = cuModuleGetFunction(&f, m->mod, entry);
    if (r) die("kernel entry '%s' not found in module %s (CUDA error %d)", entry, m->name.c_str(), r);
    return f;
}

static u64 g_launches = 0;          // kernel launches of the process, for the engine's statistics
u64 launch_count() { return g_launches; }

void launch(Fn f, u32 gx, u32 gy, u32 gz, u32 bx, u32 by, u32 bz, u32 shared_bytes, void** args) {
    if (!g_capturing) g_launches++;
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
    return h;
}

void vmm_decommit(dptr p, size_t bytes, u64 handle) {
    if (!handle) return;
    CK(cuMemUnmap(p, bytes));
    CK(cuMemRelease(handle));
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
    if (g_cur == s) g_cur = nullptr;
    CK(cuStreamDestroy_v2(s));
}
void stream_priority_range(int* least, int* greatest) {
    need_async("stream_priority_range");
    CK(cuCtxGetStreamPriorityRange(least, greatest));
}
Stream current_stream() { return g_cur; }
void set_stream(Stream s) { if (s) need_async("set_stream"); g_cur = (CUstream)s; }
void stream_sync(Stream s) { need_async("stream_sync"); CK(cuStreamSynchronize(s)); }
bool stream_done(Stream s) {
    need_async("stream_done");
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
void record(Event e, Stream s) { need_async("record"); CK(cuEventRecord(e, s)); }
void record(Event e) { record(e, g_cur); }
bool event_done(Event e) {
    need_async("event_done");
    CUresult r = cuEventQuery(e);
    if (r == 600 /*CUDA_ERROR_NOT_READY*/) return false;
    ck(r, "cuEventQuery");
    return true;
}
void event_wait(Event e) { need_async("event_wait"); CK(cuEventSynchronize(e)); }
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
void stream_wait(Stream s, Event e) { need_async("stream_wait"); CK(cuStreamWaitEvent(s, e, 0)); }
float event_ms(Event a, Event b) { need_async("event_ms"); float ms = 0; CK(cuEventElapsedTime(&ms, a, b)); return ms; }

void upload_async(dptr dst, const void* src, size_t bytes, Stream s) {
    need_async("upload_async");
    if (bytes) CK(cuMemcpyHtoDAsync_v2(dst, src, bytes, s));
}
void download_async(void* dst, dptr src, size_t bytes, Stream s) {
    need_async("download_async");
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

u64 spin_u32(const volatile u32* p, u32 value, double timeout_s) {
    u64 n = 0;
    Timer t;
    for (;;) {
        n++;
        if (*p == value) { std::atomic_thread_fence(std::memory_order_acquire); return n; }
        if ((n & 4095) == 0 && t.sec() > timeout_s) die("spin_u32: flag is %u, expected %u after %.1f s", *p, value, timeout_s);
        _mm_pause();
    }
}

bool graph_available() { return g_graph_ok; }

void graph_begin_capture(Stream s) {
    NC_CHECK(g_init, "gpu::init() not called");
    if (!g_graph_ok) die("graph_begin_capture: the CUDA driver does not export the Graph API");
    if (!s) die("graph_begin_capture: cannot capture on the default stream (0)");
    g_capturing = true;
    CUresult r = cuStreamBeginCapture_v2(s, 1u /*CU_STREAM_CAPTURE_MODE_THREAD_LOCAL*/);
    if (r) { g_capturing = false; ck(r, "cuStreamBeginCapture_v2"); }
}

GraphExec graph_end_capture(Stream s) {
    void* gr = nullptr;
    CUresult r = cuStreamEndCapture(s, &gr);
    g_capturing = false;
    if (r) ck(r, "cuStreamEndCapture");
    void* ex = nullptr;
    r = cuGraphInstantiateWithFlags(&ex, gr, 0ull);
    cuGraphDestroy(gr);
    if (r) ck(r, "cuGraphInstantiateWithFlags");
    return ex;
}

void graph_launch(GraphExec exec) {
    if (!exec) die("graph_launch: null executable graph");
    g_launches++;
    CK(cuGraphLaunch(exec, g_cur));
}

void graph_destroy(GraphExec exec) {
    if (exec) CK(cuGraphExecDestroy(exec));
}

} // namespace nc::gpu
