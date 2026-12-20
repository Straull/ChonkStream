// Unit test of the shared primitives: number formats (base.h) and the CUDA loader (cuda.h).
#include "../src/common/base.h"
#include "../src/gpu/cuda.h"
using namespace nc;

static int fails = 0;
#define EXPECT(c) do { if (!(c)) { printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); fails++; } } while (0)

int main() {
    // --- E4M3: every non-NaN code must survive decode -> encode, and encode must be round-to-nearest-even
    std::vector<f32> grid;
    for (int b = 0; b < 256; b++) {
        if ((b & 0x7F) == 0x7F) { EXPECT(e4m3_to_f32((u8)b) != e4m3_to_f32((u8)b)); continue; }
        f32 v = e4m3_to_f32((u8)b);
        EXPECT(f32_to_e4m3(v) == (u8)b);
        if (b < 0x7F) grid.push_back(v);
    }
    EXPECT(e4m3_to_f32(0x7E) == 448.0f);
    EXPECT(e4m3_to_f32(0x08) == 0.015625f);          // smallest normal 2^-6
    EXPECT(e4m3_to_f32(0x01) == 0.001953125f);       // smallest subnormal 2^-9
    EXPECT(f32_to_e4m3(1e9f) == 0x7E && f32_to_e4m3(-1e9f) == 0xFE);
    // brute force: nearest grid point with ties to the even code
    u32 seed = 12345;
    for (int it = 0; it < 200000; it++) {
        seed = seed * 1664525u + 1013904223u;
        f32 x = std::ldexp((f32)(seed >> 8) / 16777216.0f + 0.5f, (int)((seed >> 3) % 22) - 12);
        if (it % 7 == 0) {   // exact midpoints between neighbours
            size_t i = (seed >> 5) % (grid.size() - 1);
            x = 0.5f * (grid[i] + grid[i + 1]);
        }
        size_t best = 0;
        double bd = 1e30;
        for (size_t i = 0; i < grid.size(); i++) {
            double d = std::fabs((double)grid[i] - (double)x);
            if (d < bd || (d == bd && (i & 1) == 0)) { bd = d; best = i; }
        }
        u8 got = f32_to_e4m3(x);
        if (got != (u8)best) { printf("e4m3 rounding mismatch x=%.9g got=%02x want=%02x\n", x, got, (unsigned)best); fails++; if (fails > 10) break; }
    }
    // --- bf16
    for (u32 h = 0; h < 65536; h++) {
        f32 v = bf16_to_f32((u16)h);
        if (v == v) EXPECT(f32_to_bf16(v) == (u16)h);
    }
    EXPECT(f32_to_bf16(bits_f32(0x3F808000u)) == 0x3F80);   // tie -> even (down)
    EXPECT(f32_to_bf16(bits_f32(0x3F818000u)) == 0x3F82);   // tie -> even (up)
    EXPECT(f32_to_bf16(bits_f32(0x3F808001u)) == 0x3F81);
    // --- E8M0
    u8 e = 0;
    EXPECT(f32_pow2_to_e8m0(1.0f, &e) && e == 127);
    EXPECT(f32_pow2_to_e8m0(0.0625f, &e) && e == 123 && e8m0_to_f32(e) == 0.0625f);
    EXPECT(!f32_pow2_to_e8m0(3.0f, &e));
    // --- MXFP4
    u8 codes[2] = {0x9F, 0x21};     // elements: c0 = 0xF, c1 = 0x9, c2 = 0x1, c3 = 0x2
    u8 scales[1] = {128};
    EXPECT(mxfp4_weight(codes, scales, 0) == -12.0f);
    EXPECT(mxfp4_weight(codes, scales, 1) == -1.0f);
    EXPECT(mxfp4_weight(codes, scales, 2) == 1.0f);
    EXPECT(mxfp4_weight(codes, scales, 3) == 2.0f);
    EXPECT(clamped_relu2(-1.0f) == 0.0f && std::fabs(clamped_relu2(1000.0f) - 256.0f) < 1e-3f);
    printf("formats: %s\n", fails ? "FAIL" : "PASS");

    // --- GPU smoke test
    gpu::init();
    printf("gpu: %s, %.2f / %.2f GB free\n", gpu::device_name(), gpu::mem_free() / 1e9, gpu::mem_total() / 1e9);
    auto* m = gpu::compile("smoke", R"(extern "C" __global__ void axpy(float a, const float* x, float* y, int n) {
        int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) y[i] += a * x[i]; })");
    gpu::Fn f = gpu::function(m, "axpy");
    int n = 1000;
    std::vector<f32> x(n), y(n);
    for (int i = 0; i < n; i++) { x[i] = (f32)i; y[i] = 1.0f; }
    gpu::dptr dx = gpu::upload_new(x), dy = gpu::upload_new(y);
    f32 a = 2.0f;
    gpu::launch1(f, (n + 255) / 256, 256, a, dx, dy, n);
    auto out = gpu::download_vec<f32>(dy, n);
    for (int i = 0; i < n; i++) EXPECT(out[i] == 1.0f + 2.0f * i);
    gpu::release(dx); gpu::release(dy);
    printf("ALL: %s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
