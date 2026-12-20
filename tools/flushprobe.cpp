// flushprobe.cpp — minimal reproduction: do kernels QUEUED with gpu::launch start running before the next
// synchronisation point? (DESIGN.md §2 relies on it: the mixer queued at step 6 must overlap with the CPU experts.)
//
// Queues N mat-vecs on a 12288 x 3072 BF16 matrix, lets the host sleep, then measures how long the following
// gpu::sync() still has to wait:
//   (a) sync immediately                         -> the GPU time of the N launches
//   (b) sleep 60 ms, then sync                   -> ~0 if the work ran during the sleep, ~(a) if it only started at the sync
//   (c) cuStreamQuery(0), sleep 60 ms, then sync -> the same with an explicit non-blocking flush of the driver's queue
// Build: Invoke-NcBuild e_flush.exe tools\flushprobe.cpp src\gpu\cuda.cpp src\gpu\linear.cpp
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include "gpu/linear.h"

using namespace nc;

int main() {
    gpu::init();
    const int rows = 12288, cols = 3072, N = 40;
    HostMat hm;
    hm.kind = MatKind::BF16;
    hm.rows = rows;
    hm.cols = cols;
    hm.w.resize((size_t)rows * cols * 2);
    for (size_t i = 0; i < (size_t)rows * cols; i++) { u16 v = f32_to_bf16((f32)((i * 2654435761u) % 1000) * 1e-3f - 0.5f); memcpy(&hm.w[i * 2], &v, 2); }
    gpu::Mat W = gpu::mat_upload(hm);
    std::vector<f32> x((size_t)cols, 0.01f);
    gpu::dptr dx = gpu::upload_new(x), dy = gpu::alloc_n<f32>((size_t)rows);
    typedef int(__stdcall * StreamQuery)(void*);
    StreamQuery query = (StreamQuery)(void*)GetProcAddress(GetModuleHandleA("nvcuda.dll"), "cuStreamQuery");
    printf("device: %s; cuStreamQuery %s\n", gpu::device_name(), query ? "found" : "NOT found");
    for (int i = 0; i < 5; i++) gpu::mv(W, dx, dy, 1);
    gpu::sync();
    for (int rep = 0; rep < 3; rep++) {
        Timer t;
        for (int i = 0; i < N; i++) gpu::mv(W, dx, dy, 1);
        double q = t.ms();
        t.reset();
        gpu::sync();
        double a = t.ms();
        for (int i = 0; i < N; i++) gpu::mv(W, dx, dy, 1);
        Sleep(60);
        t.reset();
        gpu::sync();
        double b = t.ms();
        double c = -1, qc = 0;
        if (query) {
            for (int i = 0; i < N; i++) gpu::mv(W, dx, dy, 1);
            t.reset();
            query(nullptr);
            qc = t.us();
            Sleep(60);
            t.reset();
            gpu::sync();
            c = t.ms();
        }
        printf("%d launches: queueing %.3f ms; sync wait (a) immediately %.3f ms, (b) after a 60 ms sleep %.3f ms, (c) after cuStreamQuery (%.0f us) + 60 ms sleep %.3f ms\n",
               N, q, a, b, qc, c);
    }
    return 0;
}
