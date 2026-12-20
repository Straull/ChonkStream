// Hardware probe: validates the toolchain assumptions the engine is built on.
//  1. CPU features (AVX-512 F/BW/VL/VNNI/BF16) and multi-thread memory read bandwidth
//  2. CUDA driver API through nvcuda.dll (ships with the NVIDIA driver, no toolkit needed)
//  3. NVRTC runtime kernel compilation + a kernel launch, and GPU memory read bandwidth
//  4. Latency of a tiny synchronous GPU->CPU readback (the per-MoE-layer sync point)
//
// usage: probe.exe <path-to-nvrtc64_*.dll>
#include <windows.h>
#include <immintrin.h>
#include <cpuid.h>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

using clk = std::chrono::steady_clock;
static double secs(clk::time_point a, clk::time_point b) { return std::chrono::duration<double>(b - a).count(); }

// ---------------------------------------------------------------- CPU
static void cpu_probe() {
    unsigned a, b, c, d;
    __cpuid_count(7, 0, a, b, c, d);
    bool f = b & (1u << 16), bw = b & (1u << 30), vl = b & (1u << 31), vnni = c & (1u << 11), vbmi = c & (1u << 1), vbmi2 = c & (1u << 6);
    unsigned a1, b1, c1, d1;
    __cpuid_count(7, 1, a1, b1, c1, d1);
    bool bf16 = a1 & (1u << 5), avxvnni = a1 & (1u << 4);
    printf("[cpu] avx512f=%d bw=%d vl=%d vnni=%d vbmi=%d vbmi2=%d bf16=%d avx-vnni=%d\n", f, bw, vl, vnni, vbmi, vbmi2, bf16, avxvnni);

    // streaming read bandwidth: each thread sums its own slice of a big buffer
    const size_t total = (size_t)4 << 30;
    uint8_t* buf = (uint8_t*)VirtualAlloc(nullptr, total, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!buf) { printf("[cpu] alloc failed\n"); return; }
    for (int nt : {1, 4, 8, 16}) {
        std::vector<std::thread> th;
        std::atomic<uint64_t> sink{0};
        // first touch + warm
        if (nt == 1) memset(buf, 1, total);
        auto t0 = clk::now();
        const int reps = 3;
        for (int t = 0; t < nt; t++) {
            th.emplace_back([&, t] {
                SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)1 << (nt <= 8 ? 2 * t : t));
                size_t per = total / nt;
                const uint8_t* p = buf + per * t;
#if defined(__AVX512F__)
                __m512i acc = _mm512_setzero_si512();
                for (int r = 0; r < reps; r++)
                    for (size_t i = 0; i < per; i += 64) acc = _mm512_add_epi64(acc, _mm512_load_si512((const void*)(p + i)));
                sink += (uint64_t)_mm512_reduce_add_epi64(acc);
#else
                __m256i acc = _mm256_setzero_si256();
                for (int r = 0; r < reps; r++)
                    for (size_t i = 0; i < per; i += 32) acc = _mm256_add_epi64(acc, _mm256_load_si256((const __m256i*)(p + i)));
                alignas(32) uint64_t tmp[4];
                _mm256_store_si256((__m256i*)tmp, acc);
                sink += tmp[0] + tmp[1] + tmp[2] + tmp[3];
#endif
            });
        }
        for (auto& x : th) x.join();
        double s = secs(t0, clk::now());
        printf("[cpu] read bandwidth %2d threads: %6.1f GB/s  (sink %llu)\n", nt, reps * (double)total / s / 1e9, (unsigned long long)sink.load());
    }
    VirtualFree(buf, 0, MEM_RELEASE);
}

// ---------------------------------------------------------------- CUDA driver API (dynamic)
typedef int CUresult;
typedef int CUdevice;
typedef void* CUcontext;
typedef void* CUmodule;
typedef void* CUfunction;
typedef void* CUstream;
typedef unsigned long long CUdeviceptr;

#define CU_FN(ret, name, ...) static ret(__stdcall* name)(__VA_ARGS__) = nullptr
CU_FN(CUresult, cuInit, unsigned);
CU_FN(CUresult, cuDriverGetVersion, int*);
CU_FN(CUresult, cuDeviceGet, CUdevice*, int);
CU_FN(CUresult, cuDeviceGetName, char*, int, CUdevice);
CU_FN(CUresult, cuDeviceTotalMem_v2, size_t*, CUdevice);
CU_FN(CUresult, cuCtxCreate_v2, CUcontext*, unsigned, CUdevice);
CU_FN(CUresult, cuMemGetInfo_v2, size_t*, size_t*);
CU_FN(CUresult, cuModuleLoadDataEx, CUmodule*, const void*, unsigned, int*, void**);
CU_FN(CUresult, cuModuleGetFunction, CUfunction*, CUmodule, const char*);
CU_FN(CUresult, cuMemAlloc_v2, CUdeviceptr*, size_t);
CU_FN(CUresult, cuMemFree_v2, CUdeviceptr);
CU_FN(CUresult, cuMemAllocHost_v2, void**, size_t);
CU_FN(CUresult, cuMemcpyHtoD_v2, CUdeviceptr, const void*, size_t);
CU_FN(CUresult, cuMemcpyDtoH_v2, void*, CUdeviceptr, size_t);
CU_FN(CUresult, cuMemsetD8_v2, CUdeviceptr, unsigned char, size_t);
CU_FN(CUresult, cuLaunchKernel, CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, CUstream, void**, void**);
CU_FN(CUresult, cuCtxSynchronize, void);
CU_FN(CUresult, cuCtxDestroy_v2, CUcontext);

typedef void* nvrtcProgram;
#define RT_FN(ret, name, ...) static ret(*name)(__VA_ARGS__) = nullptr
RT_FN(int, nvrtcVersion, int*, int*);
RT_FN(int, nvrtcCreateProgram, nvrtcProgram*, const char*, const char*, int, const char* const*, const char* const*);
RT_FN(int, nvrtcCompileProgram, nvrtcProgram, int, const char* const*);
RT_FN(int, nvrtcGetPTXSize, nvrtcProgram, size_t*);
RT_FN(int, nvrtcGetPTX, nvrtcProgram, char*);
RT_FN(int, nvrtcGetProgramLogSize, nvrtcProgram, size_t*);
RT_FN(int, nvrtcGetProgramLog, nvrtcProgram, char*);
RT_FN(int, nvrtcDestroyProgram, nvrtcProgram*);

template <class T> static bool bind(HMODULE h, const char* n, T& fp) {
    fp = (T)(void*)GetProcAddress(h, n);
    if (!fp) printf("  missing symbol %s\n", n);
    return fp != nullptr;
}
#define BIND(h, f) ok &= bind(h, #f, f)
#define CK(call)                                                   \
    do {                                                           \
        int _r = (call);                                           \
        if (_r) { printf("[gpu] %s failed: %d\n", #call, _r); return 1; } \
    } while (0)

static const char* KSRC = R"(
// sum of bytes: pure memory-read benchmark. One thread block per 'chunk' bytes.
extern "C" __global__ void rd(const unsigned int* w, unsigned long long n_words, unsigned long long* out) {
    unsigned long long tid = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    unsigned int acc = 0;
    for (unsigned long long i = tid; i < n_words; i += stride) acc += w[i];
    if (acc == 0xFFFFFFFFu) out[0] = acc; // never true for zeroed memory; keeps the loads alive
}
// y[r] = sum_c W[r,c] * x[c] with W stored as fp8-ish bytes decoded through a 256-entry table (stand-in for the real kernel)
extern "C" __global__ void mv(const unsigned char* W, const float* x, float* y, const float* lut, int rows, int cols) {
    __shared__ float sx[4096];
    __shared__ float sl[256];
    for (int i = threadIdx.x; i < cols; i += blockDim.x) sx[i] = x[i];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) sl[i] = lut[i];
    __syncthreads();
    int row = blockIdx.x;
    const unsigned int* wr = (const unsigned int*)(W + (size_t)row * cols);
    float acc = 0.f;
    for (int c4 = threadIdx.x; c4 < cols / 4; c4 += blockDim.x) {
        unsigned int v = wr[c4];
        int c = c4 * 4;
        acc += sl[v & 255] * sx[c] + sl[(v >> 8) & 255] * sx[c + 1] + sl[(v >> 16) & 255] * sx[c + 2] + sl[v >> 24] * sx[c + 3];
    }
    // block reduce
    __shared__ float red[256];
    red[threadIdx.x] = acc;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) y[row] = red[0];
}
extern "C" __global__ void tiny(float* y) { y[threadIdx.x] += 1.0f; }
)";

static int gpu_probe(const char* nvrtc_path) {
    HMODULE cu = LoadLibraryA("nvcuda.dll");
    if (!cu) { printf("[gpu] nvcuda.dll not found\n"); return 1; }
    bool ok = true;
    BIND(cu, cuInit); BIND(cu, cuDriverGetVersion); BIND(cu, cuDeviceGet); BIND(cu, cuDeviceGetName); BIND(cu, cuDeviceTotalMem_v2);
    BIND(cu, cuCtxCreate_v2); BIND(cu, cuMemGetInfo_v2); BIND(cu, cuModuleLoadDataEx); BIND(cu, cuModuleGetFunction);
    BIND(cu, cuMemAlloc_v2); BIND(cu, cuMemFree_v2); BIND(cu, cuMemAllocHost_v2); BIND(cu, cuMemcpyHtoD_v2); BIND(cu, cuMemcpyDtoH_v2);
    BIND(cu, cuMemsetD8_v2); BIND(cu, cuLaunchKernel); BIND(cu, cuCtxSynchronize); BIND(cu, cuCtxDestroy_v2);
    if (!ok) return 1;

    {   // nvrtc loads nvrtc-builtins lazily at compile time: its directory must be on the DLL search path
        std::string dir(nvrtc_path);
        size_t cut = dir.find_last_of("\\/");
        if (cut != std::string::npos) { dir.resize(cut); SetDllDirectoryA(dir.c_str()); }
    }
    HMODULE rt = LoadLibraryExA(nvrtc_path, nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!rt) { printf("[gpu] cannot load nvrtc at %s (err %lu)\n", nvrtc_path, GetLastError()); return 1; }
    BIND(rt, nvrtcVersion); BIND(rt, nvrtcCreateProgram); BIND(rt, nvrtcCompileProgram); BIND(rt, nvrtcGetPTXSize); BIND(rt, nvrtcGetPTX);
    BIND(rt, nvrtcGetProgramLogSize); BIND(rt, nvrtcGetProgramLog); BIND(rt, nvrtcDestroyProgram);
    if (!ok) return 1;

    CK(cuInit(0));
    int drv = 0; CK(cuDriverGetVersion(&drv));
    CUdevice dev; CK(cuDeviceGet(&dev, 0));
    char name[128]; CK(cuDeviceGetName(name, sizeof name, dev));
    size_t tot = 0; CK(cuDeviceTotalMem_v2(&tot, dev));
    CUcontext ctx; CK(cuCtxCreate_v2(&ctx, 0, dev));
    size_t fr = 0, t2 = 0; CK(cuMemGetInfo_v2(&fr, &t2));
    int maj, min; nvrtcVersion(&maj, &min);
    printf("[gpu] %s  driver-cuda=%d.%d  nvrtc=%d.%d  vram total=%.2f GB free=%.2f GB\n", name, drv / 1000, (drv % 1000) / 10, maj, min, tot / 1e9, fr / 1e9);

    nvrtcProgram prog;
    CK(nvrtcCreateProgram(&prog, KSRC, "probe.cu", 0, nullptr, nullptr));
    const char* opts[] = {"--gpu-architecture=sm_120", "--std=c++17", "-default-device"};
    auto c0 = clk::now();
    int cr = nvrtcCompileProgram(prog, 3, opts);
    size_t ls = 0; nvrtcGetProgramLogSize(prog, &ls);
    if (ls > 1) { std::string log(ls, 0); nvrtcGetProgramLog(prog, log.data()); printf("[gpu] nvrtc log: %s\n", log.c_str()); }
    if (cr) { printf("[gpu] nvrtc compile failed: %d\n", cr); return 1; }
    size_t ps = 0; CK(nvrtcGetPTXSize(prog, &ps));
    std::string ptx(ps, 0); CK(nvrtcGetPTX(prog, ptx.data()));
    printf("[gpu] nvrtc compiled sm_120 PTX: %zu bytes in %.0f ms\n", ps, secs(c0, clk::now()) * 1e3);
    CUmodule mod; CK(cuModuleLoadDataEx(&mod, ptx.data(), 0, nullptr, nullptr));
    CUfunction f_rd, f_mv, f_tiny;
    CK(cuModuleGetFunction(&f_rd, mod, "rd")); CK(cuModuleGetFunction(&f_mv, mod, "mv")); CK(cuModuleGetFunction(&f_tiny, mod, "tiny"));

    // --- raw read bandwidth
    {
        size_t bytes = (size_t)4 << 30;
        if (bytes > fr / 2) bytes = (fr / 2) & ~(size_t)0xFFFFF;
        CUdeviceptr w, o; CK(cuMemAlloc_v2(&w, bytes)); CK(cuMemAlloc_v2(&o, 8));
        CK(cuMemsetD8_v2(w, 0, bytes)); CK(cuCtxSynchronize());
        unsigned long long nw = bytes / 4;
        void* args[] = {&w, &nw, &o};
        for (int rep = 0; rep < 3; rep++) {
            auto t0 = clk::now();
            CK(cuLaunchKernel(f_rd, 8192, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr));
            CK(cuCtxSynchronize());
            printf("[gpu] raw read bandwidth: %.0f GB/s (%.1f GB)\n", bytes / secs(t0, clk::now()) / 1e9, bytes / 1e9);
        }
        cuMemFree_v2(w); cuMemFree_v2(o);
    }
    // --- byte-weight matvec stand-in: rows x 3072 cols
    {
        int cols = 3072, rows = 262144; // unembedding-sized: 805 MB of byte weights
        size_t bytes = (size_t)rows * cols;
        CUdeviceptr W, x, y, lut;
        CK(cuMemAlloc_v2(&W, bytes)); CK(cuMemAlloc_v2(&x, cols * 4)); CK(cuMemAlloc_v2(&y, (size_t)rows * 4)); CK(cuMemAlloc_v2(&lut, 1024));
        CK(cuMemsetD8_v2(W, 3, bytes));
        std::vector<float> hx(cols, 1.0f), hl(256);
        for (int i = 0; i < 256; i++) hl[i] = (float)i;
        CK(cuMemcpyHtoD_v2(x, hx.data(), cols * 4)); CK(cuMemcpyHtoD_v2(lut, hl.data(), 1024));
        void* args[] = {&W, &x, &y, &lut, &rows, &cols};
        for (int rep = 0; rep < 3; rep++) {
            auto t0 = clk::now();
            CK(cuLaunchKernel(f_mv, rows, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr));
            CK(cuCtxSynchronize());
            double s = secs(t0, clk::now());
            printf("[gpu] byte-weight matvec %dx%d: %.2f ms  -> %.0f GB/s of weights\n", rows, cols, s * 1e3, bytes / s / 1e9);
        }
        std::vector<float> hy(4);
        CK(cuMemcpyDtoH_v2(hy.data(), y, 16));
        printf("[gpu] matvec check y[0]=%.1f (expect %.1f)\n", hy[0], 3.0f * cols);
        cuMemFree_v2(W); cuMemFree_v2(x); cuMemFree_v2(y); cuMemFree_v2(lut);
    }
    // --- sync round-trip latency: tiny kernel + 4 KB readback + 4 KB upload, as at every MoE layer
    {
        CUdeviceptr y; CK(cuMemAlloc_v2(&y, 4096));
        CK(cuMemsetD8_v2(y, 0, 4096));
        void* host = nullptr; CK(cuMemAllocHost_v2(&host, 4096));
        void* args[] = {&y};
        const int N = 2000;
        for (int warm = 0; warm < 200; warm++) { CK(cuLaunchKernel(f_tiny, 1, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr)); CK(cuMemcpyDtoH_v2(host, y, 4096)); }
        auto t0 = clk::now();
        for (int i = 0; i < N; i++) {
            CK(cuLaunchKernel(f_tiny, 1, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr));
            CK(cuMemcpyDtoH_v2(host, y, 4096));
            CK(cuMemcpyHtoD_v2(y, host, 4096));
        }
        double s = secs(t0, clk::now());
        printf("[gpu] launch + 4KB readback + 4KB upload round trip: %.1f us\n", s / N * 1e6);
        t0 = clk::now();
        for (int i = 0; i < N; i++) CK(cuLaunchKernel(f_tiny, 1, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr));
        CK(cuCtxSynchronize());
        printf("[gpu] bare kernel launch (queued, no sync): %.1f us\n", secs(t0, clk::now()) / N * 1e6);
        cuMemFree_v2(y);
    }
    nvrtcDestroyProgram(&prog);
    cuCtxDestroy_v2(ctx);
    return 0;
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    cpu_probe();
    if (argc < 2) { printf("usage: probe <nvrtc dll>\n"); return 0; }
    return gpu_probe(argv[1]);
}
