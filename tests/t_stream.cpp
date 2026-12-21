// t_stream.cpp — self-checking test of the stream / event / async-copy API of cuda.h and of the fused kernels of
// small.h. Prints "ALL: PASS" and returns 0 on success.
//   build: Invoke-NcBuild str_t_stream.exe tests\t_stream.cpp src\gpu\small.cpp src\gpu\linear.cpp src\gpu\cuda.cpp
//   t_stream.exe               all tests (under 100 MB of VRAM, about 30 s)
//   t_stream.exe --probe-free  no pass/fail: does release() wait for a kernel that still writes the buffer?
// The second half (ADVERSARIAL TESTS): stream / event semantics that cuda.h documents
// (checked) or that a caller could wrongly assume (printed), and the fused kernels against a host reference written
// from the formulas, bit for bit.
#include <algorithm>
#include <random>
#include <thread>
#include "gpu/small.h"

using namespace nc;
using namespace nc::gpu;

static int g_fail = 0, g_checks = 0;
#define CHECK(cond, ...) do { g_checks++; if (!(cond)) { g_fail++; printf("  FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

static std::mt19937 rng(12345);
static std::vector<f32> rnd(size_t n, float lo = -2.f, float hi = 2.f) {
    std::uniform_real_distribution<float> d(lo, hi);
    std::vector<f32> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}
static size_t ndiff_bits(const std::vector<f32>& a, const std::vector<f32>& b) {
    if (a.size() != b.size()) return (size_t)-1;
    size_t n = 0;
    for (size_t i = 0; i < a.size(); i++) n += memcmp(&a[i], &b[i], 4) != 0;
    return n;
}
static double maxrel(const std::vector<f32>& a, const std::vector<double>& ref) {
    double m = 0;
    for (size_t i = 0; i < a.size(); i++) m = std::max(m, std::fabs(a[i] - ref[i]) / (std::fabs(ref[i]) + 1e-3));
    return m;
}

// ------------------------------------------------------------------------------------------- test kernels
static const char* TK_SRC = R"KS(
// slow writer: each thread spins ~`spin` clocks then writes v
extern "C" __global__ void slow_fill(float* y, int n, float v, long long spin) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    long long t0 = clock64();
    while (clock64() - t0 < spin) {}
    if (i < n) y[i] = v;
}
extern "C" __global__ void addk(const float* x, float* y, int n, float k) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = x[i] + k;
}
)KS";
static Fn k_slow, k_add;

static void test_streams() {
    printf("[cuda streams/events]\n");
    const int n = 4096;
    dptr a = alloc_n<f32>(n), b = alloc_n<f32>(n);
    std::vector<f32> h(n), ones(n, 1.0f);
    // 0. default stream is current and unchanged
    CHECK(current_stream() == nullptr, "initial current stream is not the default stream");
    upload_vec(a, ones);
    { float k = 2.f; int nn = n; launch1(k_add, (n + 255) / 256, 256, a, b, nn, k); }
    download(h.data(), b, n * 4);
    CHECK(h[0] == 3.f && h[n - 1] == 3.f, "default stream add: %g", h[0]);

    // 1. a non-default current stream: upload / launch / download keep their contract on it
    Stream s1 = stream_create(), s2 = stream_create();
    int lo = 0, hi = 0;
    stream_priority_range(&lo, &hi);
    printf("  stream priority range: least %d, greatest %d\n", lo, hi);
    {
        StreamScope sc(s1);
        CHECK(current_stream() == s1, "StreamScope did not set the stream");
        float v = 5.f; long long spin = 2000000; int nn = n;   // ~1 ms of spinning before the write
        launch1(k_slow, (n + 255) / 256, 256, a, nn, v, spin);
        float k = 1.f;
        launch1(k_add, (n + 255) / 256, 256, a, b, nn, k);
        download(h.data(), b, n * 4);           // waits for the stream's kernels
        CHECK(h[0] == 6.f && h[n - 1] == 6.f, "download on current stream did not wait for its kernels: %g", h[0]);
        std::vector<f32> up = rnd(n);
        upload(a, up.data(), n * 4);
        copy(b, a, n * 4);
        download(h.data(), b, n * 4);
        CHECK(ndiff_bits(h, up) == 0, "upload/copy/download on a stream");
        fill8(b, 0, n * 4);
        download(h.data(), b, n * 4);
        CHECK(h[0] == 0.f && h[n - 1] == 0.f, "fill8 on a stream");
    }
    CHECK(current_stream() == nullptr, "StreamScope did not restore the default stream");

    // 2. cross-stream ordering with an event: s1 writes slowly, s2 waits for the event and then reads
    Event e = event_create(), eb = event_create(true);
    for (int rep = 0; rep < 3; rep++) {
        float v = 7.f + rep; long long spin = 3000000; int nn = n; float k = 1.f;
        { StreamScope sc(s1); launch1(k_slow, (n + 255) / 256, 256, a, nn, v, spin); record(e); }
        stream_wait(s2, e);
        { StreamScope sc(s2); launch1(k_add, (n + 255) / 256, 256, a, b, nn, k); record(eb); }
        flush(s1); flush(s2);
        CHECK(!event_done(eb), "rep %d: the dependent work finished before the slow kernel could have (event ordering?)", rep);
        if (rep == 0) event_wait(eb);
        else if (rep == 1) event_spin(eb);
        else stream_sync(s2);
        CHECK(event_done(eb) && event_done(e), "rep %d: events not complete after waiting", rep);
        download(h.data(), b, n * 4);
        CHECK(h[0] == v + 1.f && h[n - 1] == v + 1.f, "rep %d: s2 did not see s1's write: %g", rep, h[0]);
    }
    // 3. async copies with pinned memory + event spin
    f32* pin = (f32*)alloc_pinned(n * 4);
    std::vector<f32> src = rnd(n);
    memcpy(pin, src.data(), n * 4);
    upload_async(a, pin, n * 4, s1);
    { StreamScope sc(s1); float k = 0.5f; int nn = n; launch1(k_add, (n + 255) / 256, 256, a, b, nn, k); }
    f32* pout = (f32*)alloc_pinned(n * 4);
    download_async(pout, b, n * 4, s1);
    record(e, s1);
    event_spin(e);
    size_t bad = 0;
    for (int i = 0; i < n; i++) bad += pout[i] != src[i] + 0.5f;
    CHECK(bad == 0, "async upload -> kernel -> async download: %zu wrong", bad);
    // 4. timing events
    Event t0 = event_create(false, true), t1 = event_create(false, true);
    record(t0, s1);
    { StreamScope sc(s1); float v = 1.f; long long spin = 1000000; int nn = 32; launch1(k_slow, 1, 32, a, nn, v, spin); }
    record(t1, s1);
    event_wait(t1);
    float ms = event_ms(t0, t1);
    printf("  timing event: ~1e6-clock spin kernel took %.3f ms\n", ms);
    CHECK(ms > 0.05f && ms < 50.f, "event_ms = %g", ms);
    // 5. host-mapped memory: kernel reads host data and writes host data, flag protocol
    dptr dm = 0, dflag = 0;
    f32* hm = (f32*)alloc_mapped(n * 4, &dm);
    u32* hflag = (u32*)alloc_mapped(64, &dflag);
    *hflag = 0;
    for (int i = 0; i < n; i++) hm[i] = (float)i;
    {   // kernel reads mapped memory (zero-copy upload) into device memory
        StreamScope sc(s2); float k = 1.f; int nn = n;
        launch1(k_add, (n + 255) / 256, 256, dm, b, nn, k);
        to_host(b, dm, n, dflag, 41u);          // and writes it back into the mapped buffer + flag
        flush();
    }
    spin_u32(hflag, 41u);
    bad = 0;
    for (int i = 0; i < n; i++) bad += hm[i] != (float)i + 1.f;
    CHECK(bad == 0, "mapped read -> to_host: %zu wrong", bad);
    { StreamScope sc(s2); float v = 3.f; long long spin = 500000; int nn = 32; launch1(k_slow, 1, 32, a, nn, v, spin); signal_host(dflag, 42u); flush(); }
    CHECK(*(volatile u32*)hflag == 41u, "signal_host fired before the preceding kernel finished");
    spin_u32(hflag, 42u);
    stream_sync(s2);
    // 6. many alternations (stress): s1 and s2 ping-pong through events, values must chain
    {
        float k = 1.f; int nn = n;
        upload_vec(a, std::vector<f32>(n, 0.f));
        sync();
        Event x1 = event_create(), x2 = event_create();
        for (int it = 0; it < 200; it++) {
            { StreamScope sc(s1); stream_wait(s1, x2); launch1(k_add, (n + 255) / 256, 256, a, b, nn, k); record(x1); }
            { StreamScope sc(s2); stream_wait(s2, x1); launch1(k_add, (n + 255) / 256, 256, b, a, nn, k); record(x2); }
        }
        event_wait(x2);
        download(h.data(), a, n * 4);
        CHECK(h[0] == 400.f && h[n - 1] == 400.f, "ping-pong chain: %g (expected 400)", h[0]);
        event_destroy(x1); event_destroy(x2);
    }
    sync();
    free_pinned(pin); free_pinned(pout); free_pinned(hm); free_pinned(hflag);
    event_destroy(e); event_destroy(eb); event_destroy(t0); event_destroy(t1);
    stream_destroy(s1); stream_destroy(s2);
    release(a); release(b);
}

// ------------------------------------------------------------------------------------------- fused kernels
static void test_add_rmsnorm(int n, int B, int mode, bool with_z, Stream s) {
    // mode 0: a + b ; 1: a only ; 2: b only ; gains: with / without (n odd -> no gain)
    const size_t N = (size_t)B * n;
    std::vector<f32> ha = rnd(N), hb = rnd(N), hg = rnd(n, 0.5f, 1.5f);
    dptr a = upload_new(ha), b = upload_new(hb), g = upload_new(hg);
    dptr z = alloc_n<f32>(N), y = alloc_n<f32>(N), z2 = alloc_n<f32>(N), y2 = alloc_n<f32>(N);
    dptr gg = (n % 2) ? 0 : g;
    const f32 eps = 1e-6f;
    dptr pa = mode == 2 ? 0 : a, pb = mode == 1 ? 0 : b;
    StreamScope sc(s);
    // unfused reference sequence (linear.cpp)
    dptr zin;
    if (mode == 0) { axpy2(a, b, z, (int)N); zin = z; }
    else zin = mode == 1 ? a : b;
    rmsnorm(zin, gg, y, B, n, eps);
    add_rmsnorm(pa, pb, gg, with_z ? z2 : 0, y2, B, n, eps);
    std::vector<f32> ry = download_vec<f32>(y, N), fy = download_vec<f32>(y2, N);
    size_t d = ndiff_bits(ry, fy);
    // scalar reference (double)
    std::vector<double> ref(N);
    for (int bb = 0; bb < B; bb++) {
        double ss = 0;
        std::vector<float> zz(n);
        for (int c = 0; c < n; c++) {
            const size_t i = (size_t)bb * n + c;
            zz[c] = mode == 0 ? ha[i] + hb[i] : (mode == 1 ? ha[i] : hb[i]);
            ss += (double)zz[c] * zz[c];
        }
        const double k = 1.0 / std::sqrt(ss / n + eps);
        for (int c = 0; c < n; c++) ref[(size_t)bb * n + c] = zz[c] * k * (gg ? hg[c] : 1.0);
    }
    const double mr = maxrel(fy, ref);
    CHECK(d == 0, "add_rmsnorm n=%d B=%d mode=%d: %zu of %zu values differ from axpy2+rmsnorm", n, B, mode, d, N);
    CHECK(mr < 1e-5, "add_rmsnorm n=%d B=%d mode=%d: max rel err vs scalar %.3g", n, B, mode, mr);
    if (with_z) {
        std::vector<f32> fz = download_vec<f32>(z2, N), rz = mode == 0 ? download_vec<f32>(z, N) : (mode == 1 ? ha : hb);
        CHECK(ndiff_bits(fz, rz) == 0, "add_rmsnorm n=%d B=%d mode=%d: z_out differs", n, B, mode);
    }
    for (dptr p : {a, b, g, z, y, z2, y2}) release(p);
}

static void make_reads(int nr, int B, int H, Read* rd, std::vector<dptr>& outs, std::vector<dptr>& gains, std::vector<std::vector<f32>>& hg) {
    for (int i = 0; i < nr; i++) {
        std::vector<f32> r = rnd(3, -1.f, 1.f);
        memcpy(rd[i].r, r.data(), sizeof(rd[i].r));
        hg.push_back(rnd(H, 0.5f, 1.5f));
        gains.push_back(i == 1 ? 0 : upload_new(hg.back()));     // read 1 without gain
        rd[i].gain = gains.back();
        outs.push_back(alloc_n<f32>((size_t)B * H));
        rd[i].out = outs.back();
    }
}

static void test_residual_n(int H, int B, int nu, int nr, Stream s) {
    const size_t N = (size_t)B * H;
    std::vector<f32> hS = rnd(3 * N), hu = rnd(N), hu2 = rnd(N);
    dptr S1 = upload_new(hS), S2 = upload_new(hS), u = upload_new(hu), u2 = upload_new(hu2);
    const f32 w[3] = {0.7f, 1.3f, -0.4f}, rho[3] = {0.9f, 1.0f, 0.95f};
    Read rd[4];
    std::vector<dptr> outs, gains;
    std::vector<std::vector<f32>> hg;
    make_reads(nr, B, H, rd, outs, gains, hg);
    std::vector<dptr> outs_ref;
    const f32 eps = 1e-6f;
    StreamScope sc(s);
    dptr pu = nu >= 1 ? u : 0, pu2 = nu >= 2 ? u2 : 0;
    // reference: linear's residual. Reads 0..min(nr,2) in the writing pass; reads 2,3 by a read-only pass afterwards.
    {
        Read r2[4];
        for (int i = 0; i < nr; i++) { r2[i] = rd[i]; outs_ref.push_back(alloc_n<f32>(N)); r2[i].out = outs_ref.back(); }
        residual(S1, B, H, pu, pu2, w, rho, r2, std::min(nr, 2), eps);
        if (nr > 2) residual(S1, B, H, 0, 0, nullptr, nullptr, r2 + 2, nr - 2, eps);
    }
    residual_n(S2, B, H, pu, pu2, w, rho, rd, nr, eps);
    std::vector<f32> a = download_vec<f32>(S1, 3 * N), b = download_vec<f32>(S2, 3 * N);
    CHECK(ndiff_bits(a, b) == 0, "residual_n H=%d B=%d nu=%d nr=%d: streams differ", H, B, nu, nr);
    for (int i = 0; i < nr; i++) {
        std::vector<f32> x = download_vec<f32>(outs_ref[i], N), y = download_vec<f32>(outs[i], N);
        size_t d = ndiff_bits(x, y);
        CHECK(d == 0, "residual_n H=%d B=%d nu=%d nr=%d: read %d differs in %zu of %zu", H, B, nu, nr, i, d, N);
    }
    // scalar check of the last read (double)
    if (nr > 0) {
        const int i = nr - 1;
        std::vector<double> ref(N);
        for (int bb = 0; bb < B; bb++) {
            std::vector<double> m(H);
            double ss = 0;
            for (int c = 0; c < H; c++) {
                double sv[3];
                for (int t = 0; t < 3; t++) {
                    double v = hS[(size_t)bb * 3 * H + (size_t)t * H + c];
                    if (nu) v = rho[t] * v + w[t] * (hu[(size_t)bb * H + c] + (nu >= 2 ? hu2[(size_t)bb * H + c] : 0.0));
                    sv[t] = v;
                }
                m[c] = rd[i].r[0] * sv[0] + rd[i].r[1] * sv[1] + rd[i].r[2] * sv[2];
                ss += m[c] * m[c];
            }
            const double k = 1.0 / std::sqrt(ss / H + eps);
            for (int c = 0; c < H; c++) ref[(size_t)bb * H + c] = m[c] * k * (rd[i].gain ? hg[i][c] : 1.0);
        }
        std::vector<f32> y = download_vec<f32>(outs[i], N);
        double mr = maxrel(y, ref);
        CHECK(mr < 2e-4, "residual_n H=%d B=%d nu=%d nr=%d: max rel err vs scalar %.3g", H, B, nu, nr, mr);
    }
    for (dptr p : outs) release(p);
    for (dptr p : outs_ref) release(p);
    for (dptr p : gains) if (p) release(p);
    for (dptr p : {S1, S2, u, u2}) release(p);
}

static void test_streams_init_read(int H, int B, int nr, Stream s) {
    const size_t N = (size_t)B * H;
    std::vector<f32> he = rnd(N);
    dptr e = upload_new(he), S1 = alloc_n<f32>(3 * N), S2 = alloc_n<f32>(3 * N);
    Read rd[4], r2[4];
    std::vector<dptr> outs, gains, outs_ref;
    std::vector<std::vector<f32>> hg;
    make_reads(nr, B, H, rd, outs, gains, hg);
    for (int i = 0; i < nr; i++) { r2[i] = rd[i]; outs_ref.push_back(alloc_n<f32>(N)); r2[i].out = outs_ref.back(); }
    const f32 eps = 1e-6f;
    StreamScope sc(s);
    streams_init(S1, e, B, H);
    if (nr) residual(S1, B, H, 0, 0, nullptr, nullptr, r2, std::min(nr, 2), eps);
    if (nr > 2) residual(S1, B, H, 0, 0, nullptr, nullptr, r2 + 2, nr - 2, eps);
    streams_init_read(S2, e, B, H, rd, nr, eps);
    CHECK(ndiff_bits(download_vec<f32>(S1, 3 * N), download_vec<f32>(S2, 3 * N)) == 0, "streams_init_read H=%d B=%d: streams differ", H, B);
    for (int i = 0; i < nr; i++)
        CHECK(ndiff_bits(download_vec<f32>(outs_ref[i], N), download_vec<f32>(outs[i], N)) == 0, "streams_init_read H=%d B=%d nr=%d: read %d differs", H, B, nr, i);
    for (dptr p : outs) release(p);
    for (dptr p : outs_ref) release(p);
    for (dptr p : gains) if (p) release(p);
    for (dptr p : {e, S1, S2}) release(p);
}

static void test_to_host(int n) {
    std::vector<f32> v = rnd(n);
    dptr d = upload_new(v), dm = 0, df = 0;
    f32* hm = (f32*)alloc_mapped((size_t)n * 4, &dm);
    u32* hf = (u32*)alloc_mapped(64, &df);
    *hf = 7;
    to_host(d, dm, n, df, 8u);
    flush();
    spin_u32(hf, 8u);
    CHECK(memcmp(hm, v.data(), (size_t)n * 4) == 0, "to_host n=%d: data differs", n);
    sync();
    free_pinned(hm); free_pinned(hf);
    release(d);
}

// =====================================================================================================================
// ADVERSARIAL TESTS. The reference below is written from the formulas of linear.h /
// small.h, NOT from the kernels: plain host C++ with the documented operation order (fp32, explicit fma, the
// per-thread channel ownership c = t + k*T, the two-level xor-shuffle tree). CUDA's +, *, /, sqrtf and fmaf are
// correctly rounded, so the fused kernels must match it BIT FOR BIT.
#pragma STDC FP_CONTRACT OFF
static int ref_threads(int width) {
    const int t = linear_tune.resid_threads > 0 ? linear_tune.resid_threads : 1024;
    return std::min(t, (width + 31) / 32 * 32);
}
static float ref_warpsum(const float* in) {
    float t[32], u[32];
    memcpy(t, in, sizeof t);
    for (int o = 16; o > 0; o >>= 1) {
        for (int l = 0; l < 32; l++) u[l] = t[l] + t[l ^ o];
        memcpy(t, u, sizeof t);
    }
    return t[0];
}
// out[c] = m[c] / sqrt(mean(m^2) + eps) * gain[c], with the kernels' summation order for T threads
static void ref_norm(const float* m, const float* gain, int n, int T, float eps, float* out) {
    const int per = (n + T - 1) / T, nw = T / 32;
    std::vector<float> ss((size_t)T, 0.f);
    for (int t = 0; t < T; t++)
        for (int k = 0; k < per; k++) {
            const int c = t + k * T;
            const float v = c < n ? m[c] : 0.f;
            ss[(size_t)t] = std::fmaf(v, v, ss[(size_t)t]);
        }
    float red[32];
    for (int l = 0; l < 32; l++) red[l] = l < nw ? ref_warpsum(&ss[(size_t)l * 32]) : 0.f;
    const float tot = ref_warpsum(red);
    const float mean = tot / (float)n;
    const float kk = 1.0f / std::sqrt(mean + eps);
    for (int c = 0; c < n; c++) {
        const float a = m[c] * kk;
        out[c] = a * (gain ? gain[c] : 1.0f);
    }
}
static std::vector<f32> rnd_adv(size_t n, int flavour) {
    std::vector<f32> v = rnd(n);
    const float sc = flavour % 3 == 0 ? 1.f : (flavour % 3 == 1 ? 1e-3f : 3e2f);
    for (size_t i = 0; i < n; i++) {
        v[i] *= sc;
        if (flavour >= 3 && i % 7 == 3) v[i] = (i % 2) ? 0.f : -0.f;          // exact zeros of both signs
        if (flavour >= 3 && i % 11 == 5) v[i] *= 1e4f;                         // wide dynamic range
    }
    return v;
}

// add_rmsnorm against the host reference; b optionally read from host-mapped memory (the zero-copy z_cpu path)
static void adv_add_rmsnorm(int n, int B, int mode, int flavour, bool mapped_b) {
    const size_t N = (size_t)B * n;
    const f32 eps = flavour % 2 ? 1e-5f : 1e-6f;
    std::vector<f32> ha = rnd_adv(N, flavour), hb = rnd_adv(N, flavour + 1), hg = rnd(n, 0.25f, 4.f);
    dptr a = upload_new(ha), g = upload_new(hg), z = alloc_n<f32>(N), y = alloc_n<f32>(N), bdev = 0, b = 0;
    f32* bmap = nullptr;
    if (mapped_b) { bmap = (f32*)alloc_mapped(N * 4, &b); memcpy(bmap, hb.data(), N * 4); }
    else { bdev = upload_new(hb); b = bdev; }
    const bool gain = (n + B + mode) % 3 != 0;
    add_rmsnorm(mode == 2 ? 0 : a, mode == 1 ? 0 : b, gain ? g : 0, z, y, B, n, eps);
    std::vector<f32> fy = download_vec<f32>(y, N), fz = download_vec<f32>(z, N);
    std::vector<f32> rz(N), ry(N);
    for (size_t i = 0; i < N; i++) rz[i] = mode == 0 ? ha[i] + hb[i] : (mode == 1 ? ha[i] : hb[i]);
    const int T = ref_threads(n);
    for (int bb = 0; bb < B; bb++) ref_norm(&rz[(size_t)bb * n], gain ? hg.data() : nullptr, n, T, eps, &ry[(size_t)bb * n]);
    const size_t dz = ndiff_bits(fz, rz), dy = ndiff_bits(fy, ry);
    CHECK(dz == 0, "adv add_rmsnorm n=%d B=%d mode=%d T=%d mapped=%d: z differs from the host reference in %zu of %zu", n, B, mode, T, (int)mapped_b, dz, N);
    CHECK(dy == 0, "adv add_rmsnorm n=%d B=%d mode=%d T=%d mapped=%d: y differs from the host reference in %zu of %zu", n, B, mode, T, (int)mapped_b, dy, N);
    sync();
    for (dptr p : {a, g, z, y, bdev}) release(p);
    if (bmap) free_pinned(bmap);
}

// residual_n (init = false) / streams_init_read (init = true) against the host reference: streams and every read
static void adv_resn(bool init, int H, int B, int nu, int nr, int flavour) {
    const size_t N = (size_t)B * H;
    const f32 eps = 1e-6f;
    std::vector<f32> hS = rnd_adv(3 * N, flavour), hu = rnd_adv(N, flavour + 1), hu2 = rnd_adv(N, flavour + 2), he = rnd_adv(N, flavour);
    const f32 w[3] = {0.7f, -1.3f, 0.01f}, rho[3] = {0.9f, 1.0f, -0.95f};
    dptr S = upload_new(hS), u = upload_new(hu), u2 = upload_new(hu2), e = upload_new(he);
    Read rd[4];
    std::vector<dptr> outs, gains;
    std::vector<std::vector<f32>> hg;
    make_reads(nr, B, H, rd, outs, gains, hg);
    if (init) streams_init_read(S, e, B, H, rd, nr, eps);
    else residual_n(S, B, H, nu >= 1 ? u : 0, nu >= 2 ? u2 : 0, w, rho, rd, nr, eps);
    std::vector<f32> fS = download_vec<f32>(S, 3 * N);
    // reference streams
    std::vector<f32> rS = hS;
    for (int bb = 0; bb < B; bb++)
        for (int c = 0; c < H; c++)
            for (int s = 0; s < 3; s++) {
                f32& v = rS[(size_t)bb * 3 * H + (size_t)s * H + c];
                if (init) v = he[(size_t)bb * H + c];
                else if (nu) {
                    float d = hu[(size_t)bb * H + c];
                    if (nu >= 2) d = d + hu2[(size_t)bb * H + c];
                    const float p = v * rho[s];
                    v = std::fmaf(d, w[s], p);
                }
            }
    const size_t dS = ndiff_bits(fS, rS);
    CHECK(dS == 0, "adv %s H=%d B=%d nu=%d nr=%d: streams differ from the host reference in %zu of %zu", init ? "streams_init_read" : "residual_n", H, B, nu, nr, dS, 3 * N);
    const int T = ref_threads(H);
    std::vector<f32> m((size_t)H), ro((size_t)H);
    for (int i = 0; i < nr; i++) {
        std::vector<f32> fo = download_vec<f32>(outs[(size_t)i], N);
        size_t d = 0;
        for (int bb = 0; bb < B; bb++) {
            const f32* s0 = &rS[(size_t)bb * 3 * H];
            for (int c = 0; c < H; c++) {
                const float p0 = rd[i].r[0] * s0[c];
                m[(size_t)c] = std::fmaf(rd[i].r[2], s0[2 * (size_t)H + c], std::fmaf(rd[i].r[1], s0[(size_t)H + c], p0));
            }
            ref_norm(m.data(), rd[i].gain ? hg[(size_t)i].data() : nullptr, H, T, eps, ro.data());
            d += memcmp(ro.data(), &fo[(size_t)bb * H], (size_t)H * 4) != 0;
        }
        CHECK(d == 0, "adv %s H=%d B=%d nu=%d nr=%d T=%d: read %d differs from the host reference in %zu of %d rows", init ? "streams_init_read" : "residual_n", H, B, nu, nr, T, i, d, B);
    }
    sync();
    for (dptr p : outs) release(p);
    for (dptr p : gains) if (p) release(p);
    for (dptr p : {S, u, u2, e}) release(p);
}

// Wide rows: linear.cpp's unfused kernels halve their thread count when the compiled kernel uses too many registers
// (norm_geometry); the fused kernels always use the nominal count. Reports whether the two still agree bit for bit and
// checks that they agree within fp32 reordering noise in any case.
static void adv_wide_vs_unfused(int H, int B) {
    const size_t N = (size_t)B * H;
    const f32 eps = 1e-6f;
    std::vector<f32> hS = rnd(3 * N), hu = rnd(N), hu2 = rnd(N);
    dptr S1 = upload_new(hS), S2 = upload_new(hS), u = upload_new(hu), u2 = upload_new(hu2);
    const f32 w[3] = {0.7f, 1.3f, -0.4f}, rho[3] = {0.9f, 1.0f, 0.95f};
    Read rd[2], r2[2];
    std::vector<dptr> outs, gains, outs_ref;
    std::vector<std::vector<f32>> hg;
    make_reads(2, B, H, rd, outs, gains, hg);
    for (int i = 0; i < 2; i++) { r2[i] = rd[i]; outs_ref.push_back(alloc_n<f32>(N)); r2[i].out = outs_ref.back(); }
    residual(S1, B, H, u, u2, w, rho, r2, 2, eps);
    residual_n(S2, B, H, u, u2, w, rho, rd, 2, eps);
    CHECK(ndiff_bits(download_vec<f32>(S1, 3 * N), download_vec<f32>(S2, 3 * N)) == 0, "wide residual_n H=%d B=%d: streams differ", H, B);
    size_t nd = 0;
    double worst = 0;
    for (int i = 0; i < 2; i++) {
        std::vector<f32> x = download_vec<f32>(outs_ref[(size_t)i], N), y = download_vec<f32>(outs[(size_t)i], N);
        nd += ndiff_bits(x, y);
        for (size_t j = 0; j < N; j++) worst = std::max(worst, std::fabs((double)x[j] - y[j]) / (std::fabs((double)x[j]) + 1e-30));
    }
    // rmsnorm too
    dptr y1 = alloc_n<f32>(N), y2 = alloc_n<f32>(N);
    rmsnorm(u, gains[0], y1, B, H, eps);
    add_rmsnorm(u, 0, gains[0], 0, y2, B, H, eps);
    std::vector<f32> x = download_vec<f32>(y1, N), y = download_vec<f32>(y2, N);
    const size_t nd2 = ndiff_bits(x, y);
    for (size_t j = 0; j < N; j++) worst = std::max(worst, std::fabs((double)x[j] - y[j]) / (std::fabs((double)x[j]) + 1e-30));
    printf("  width %5d B=%d: residual_n reads differ from residual() in %zu values, add_rmsnorm from rmsnorm() in %zu; worst relative difference %.2e\n",
           H, B, nd, nd2, worst);
    CHECK(worst < 4e-6, "wide H=%d B=%d: fused and unfused differ by %.3g (beyond fp32 reordering noise)", H, B, worst);
    sync();
    for (dptr p : outs) release(p);
    for (dptr p : outs_ref) release(p);
    for (dptr p : gains) if (p) release(p);
    for (dptr p : {S1, S2, u, u2, y1, y2}) release(p);
}

// Stream / event semantics that the header documents (CHECKed) or that a caller could wrongly assume (reported).
static void adv_streams() {
    printf("[adversarial: stream semantics]\n");
    const int n = 4096;
    dptr a = alloc_n<f32>(n), b = alloc_n<f32>(n);
    std::vector<f32> h(n);
    int nn = n;
    Stream s1 = stream_create(), s2 = stream_create();
    const long long slow = 20000000;        // ~7 ms
    // 1. an event that was never recorded is complete, and waiting for it does not block a stream
    {
        Event e = event_create();
        CHECK(event_done(e), "a never-recorded event is not complete");
        stream_wait(s1, e);
        { StreamScope sc(s1); float v = 2.f; launch1(k_add, (n + 255) / 256, 256, a, b, nn, v); }
        stream_sync(s1);
        event_wait(e);
        event_destroy(e);
    }
    // 2. sync() waits for every stream; download() on the DEFAULT stream does not wait for a non-blocking stream
    {
        upload_vec(a, std::vector<f32>(n, 1.f));
        { StreamScope sc(s1); float v = 9.f; launch1(k_slow, (n + 255) / 256, 256, a, nn, v, slow); flush(); }
        download(h.data(), a, n * 4);                    // default stream
        const bool waited = h[0] == 9.f;
        printf("  download() on the default stream while a non-blocking stream is still writing the buffer: %s\n",
               waited ? "waited for it (not guaranteed)" : "did NOT wait (as documented: only sync()/events order across streams)");
        sync();
        download(h.data(), a, n * 4);
        CHECK(h[0] == 9.f && h[n - 1] == 9.f, "sync() did not wait for a non-blocking stream: %g", h[0]);
    }
    // 3. a BLOCKING stream (non_blocking = false) is serialised with the default stream, both ways
    {
        Stream sb = stream_create(false);
        upload_vec(a, std::vector<f32>(n, 1.f));
        { StreamScope sc(sb); float v = 11.f; launch1(k_slow, (n + 255) / 256, 256, a, nn, v, slow); flush(); }
        download(h.data(), a, n * 4);                    // default stream: must wait for the blocking stream's kernel
        CHECK(h[0] == 11.f && h[n - 1] == 11.f, "the default stream did not wait for a blocking stream: %g", h[0]);
        { float v = 12.f; launch1(k_slow, (n + 255) / 256, 256, a, nn, v, slow); }      // default stream, slow
        { StreamScope sc(sb); float k = 1.f; launch1(k_add, (n + 255) / 256, 256, a, b, nn, k); download(h.data(), b, n * 4); }
        CHECK(h[0] == 13.f && h[n - 1] == 13.f, "a blocking stream did not wait for the default stream: %g", h[0]);
        sync();
        stream_destroy(sb);
    }
    // 4. stream_wait(s, e) refers to the record made BEFORE the call: a record made afterwards is not waited for
    {
        Event e = event_create();
        upload_vec(a, std::vector<f32>(n, 1.f));
        sync();
        stream_wait(s2, e);                                                                     // e not recorded yet
        { StreamScope sc(s1); float v = 21.f; launch1(k_slow, (n + 255) / 256, 256, a, nn, v, slow); record(e); flush(); }
        { StreamScope sc(s2); float k = 1.f; launch1(k_add, (n + 255) / 256, 256, a, b, nn, k); download(h.data(), b, n * 4); }
        printf("  stream_wait() called BEFORE record(): the dependent kernel %s\n",
               h[0] == 22.f ? "still waited (not guaranteed)" : "did NOT wait (as documented: record first, then stream_wait)");
        sync();
        // the right order must wait, also when the event object is re-recorded later (the wait keeps the first record)
        upload_vec(a, std::vector<f32>(n, 1.f));
        sync();
        { StreamScope sc(s1); float v = 31.f; launch1(k_slow, (n + 255) / 256, 256, a, nn, v, slow); record(e); }
        stream_wait(s2, e);
        record(e, s2);                                                                          // re-record on another stream
        { StreamScope sc(s2); float k = 1.f; launch1(k_add, (n + 255) / 256, 256, a, b, nn, k); }
        flush(s1); flush(s2);
        sync();
        download(h.data(), b, n * 4);
        CHECK(h[0] == 32.f && h[n - 1] == 32.f, "stream_wait lost its dependency when the event was re-recorded: %g", h[0]);
        event_destroy(e);
    }
    // 4b. (reported, not checked) do independent streams overtake each other? A fast kernel is queued on one stream
    //     behind nothing, while a ~7 ms kernel runs on another; "overtook" = the fast one completed first.
    {
        Event e1 = event_create(), e2 = event_create();
        for (int which = 0; which < 3; which++) {
            Stream slow_s = which == 2 ? nullptr : s1, fast_s = which == 1 ? nullptr : s2;
            int over = 0;
            double us = 0;
            for (int rep = 0; rep < 10; rep++) {
                sync();
                { StreamScope sc(slow_s); float v = 5.f; launch1(k_slow, (n + 255) / 256, 256, a, nn, v, slow); record(e1); flush(); }
                Timer t;
                { StreamScope sc(fast_s); float k = 1.f; int small = 256; launch1(k_add, 1, 256, b, b, small, k); record(e2); flush(); }
                event_spin(e2);
                us += t.us();
                over += !event_done(e1);
            }
            printf("  fast kernel on %s while a 7 ms kernel runs on %s: overtook it in %d of 10 runs (fast kernel done after %.0f us on average)\n",
                   fast_s ? "a non-blocking stream" : "the default stream", slow_s ? "a non-blocking stream" : "the default stream", over, us / 10);
        }
        sync();
        event_destroy(e1); event_destroy(e2);
    }
    // 4c. (reported, not checked) what a 3 KB upload costs the host while its stream is busy with a ~7 ms kernel:
    //     the engine's "sync B". upload() = today's call; upload_async from pageable / pinned memory = the candidates.
    {
        std::vector<f32> hz(768, 1.5f);
        f32* pz = (f32*)alloc_pinned(768 * 4);
        memcpy(pz, hz.data(), 768 * 4);
        dptr z = alloc_n<f32>(768);
        for (int which = 0; which < 2; which++) {
            Stream st = which ? s1 : nullptr;
            StreamScope sc(st);
            double t_up = 0, t_ap = 0, t_an = 0;
            for (int rep = 0; rep < 5; rep++) {
                float v = 5.f;
                sync(); launch1(k_slow, (n + 255) / 256, 256, a, nn, v, slow); flush();
                { Timer t; upload(z, hz.data(), 768 * 4); t_up += t.us(); }
                sync(); launch1(k_slow, (n + 255) / 256, 256, a, nn, v, slow); flush();
                { Timer t; upload_async(z, hz.data(), 768 * 4); t_ap += t.us(); }
                sync(); launch1(k_slow, (n + 255) / 256, 256, a, nn, v, slow); flush();
                { Timer t; upload_async(z, pz, 768 * 4); t_an += t.us(); }
                sync();
            }
            printf("  3 KB upload behind a running 7 ms kernel, %s: upload() blocks %.0f us, upload_async(pageable) %.0f us, upload_async(pinned) %.0f us\n",
                   which ? "non-blocking stream" : "default stream", t_up / 5, t_ap / 5, t_an / 5);
        }
        sync();
        std::vector<f32> back = download_vec<f32>(z, 768);
        CHECK(ndiff_bits(back, hz) == 0, "uploads behind a running kernel: data differs");
        free_pinned(pz);
        release(z);
    }
    // 5. stream_destroy with work still queued: the work completes (whether or not the call blocks)
    {
        Stream sd = stream_create();
        upload_vec(a, std::vector<f32>(n, 1.f));
        sync();
        Event e = event_create();
        { StreamScope sc(sd); float v = 41.f; launch1(k_slow, (n + 255) / 256, 256, a, nn, v, slow); record(e); flush(); }
        Timer t;
        stream_destroy(sd);
        const double ms = t.ms();
        const bool done = event_done(e);
        printf("  stream_destroy() with a ~7 ms kernel queued returned after %.2f ms, the kernel was %s\n", ms, done ? "complete" : "still running");
        CHECK(current_stream() == nullptr, "stream_destroy left a destroyed stream current");
        sync();
        download(h.data(), a, n * 4);
        CHECK(h[0] == 41.f && h[n - 1] == 41.f, "work queued on a destroyed stream was lost: %g", h[0]);
        event_destroy(e);
    }
    // 6. the current stream is per thread
    {
        StreamScope sc(s1);
        Stream seen = (Stream)(size_t)1;
        std::thread th([&] { seen = current_stream(); });
        th.join();
        CHECK(seen == nullptr, "another thread inherited the current stream");
        CHECK(current_stream() == s1, "the thread changed this thread's current stream");
    }
    // 7. upload() on a stream: the source may be reused as soon as it returns, also for a large pageable buffer
    {
        const size_t big = (size_t)2 << 20;                       // 8 MB
        std::vector<f32> src = rnd(big), keep = src;
        dptr d = alloc_n<f32>(big);
        StreamScope sc(s1);
        upload(d, src.data(), big * 4);
        std::fill(src.begin(), src.end(), -1.f);
        std::vector<f32> back = download_vec<f32>(d, big);
        CHECK(ndiff_bits(back, keep) == 0, "upload() on a stream did not complete before returning (8 MB, pageable)");
        release(d);
    }
    // 8. async copies of a few MB with pinned memory, ordered with kernels on the stream, completion by event
    {
        const int big = 1 << 20;
        f32* pin = (f32*)alloc_pinned((size_t)big * 4);
        f32* pout = (f32*)alloc_pinned((size_t)big * 4);
        dptr d = alloc_n<f32>((size_t)big), d2 = alloc_n<f32>((size_t)big);
        Event e = event_create();
        size_t bad = 0;
        for (int it = 0; it < 20; it++) {
            for (int i = 0; i < big; i += 97) pin[i] = (float)(it * 1000 + i % 1000);
            memset(pout, 0xff, (size_t)big * 4);
            upload_async(d, pin, (size_t)big * 4, s1);
            { StreamScope sc(s1); float k = 0.25f; int nb = big; launch1(k_add, (big + 255) / 256, 256, d, d2, nb, k); }
            download_async(pout, d2, (size_t)big * 4, s1);
            record(e, s1);
            if (it % 2) event_spin(e); else { flush(s1); event_wait(e); }
            for (int i = 0; i < big; i += 97) bad += pout[i] != pin[i] + 0.25f;
        }
        CHECK(bad == 0, "async upload -> kernel -> async download of 4 MB: %zu wrong values", bad);
        sync();
        event_destroy(e);
        free_pinned(pin); free_pinned(pout);
        release(d); release(d2);
    }
    // 9. zero-copy protocol under repetition: host writes mapped memory, a kernel reads it, to_host writes it back
    //    with the flag; at the moment the flag shows the new seq EVERY value must already be visible to the host
    {
        const int NMAX = 5000;
        dptr dm = 0, dout = 0, dflag = 0;
        f32* hm = (f32*)alloc_mapped(NMAX * 4, &dm);
        f32* hout = (f32*)alloc_mapped(NMAX * 4, &dout);
        u32* hflag = (u32*)alloc_mapped(64, &dflag);
        dptr tmp = alloc_n<f32>(NMAX);
        *hflag = 0;
        size_t bad = 0, stale = 0;
        u32 seq = 0;
        for (int it = 0; it < 4000; it++) {
            const int m = it % 5 == 0 ? NMAX : (it % 5 == 1 ? 1 : (it % 5 == 2 ? 1280 : (it % 5 == 3 ? 1025 : 768)));
            const float base = (float)(it % 1000);
            for (int i = 0; i < m; i++) hm[i] = base + (float)i;
            StreamScope sc(it % 2 ? s1 : nullptr);
            float k = 0.5f; int mm = m;
            launch1(k_add, (m + 255) / 256, 256, dm, tmp, mm, k);      // reads what the host wrote just before queueing
            if (*(volatile u32*)hflag != seq) stale++;
            seq++;
            to_host(tmp, dout, m, dflag, seq);
            flush();
            spin_u32(hflag, seq);
            for (int i = 0; i < m; i++) bad += hout[i] != base + (float)i + 0.5f;
        }
        CHECK(bad == 0, "zero-copy round trip: %zu values not visible / wrong when the flag was seen (4000 iterations)", bad);
        CHECK(stale == 0, "to_host flag changed before its kernel was queued (%zu times)", stale);
        sync();
        free_pinned(hm); free_pinned(hout); free_pinned(hflag);
        release(tmp);
    }
    sync();
    stream_destroy(s1); stream_destroy(s2);
    release(a); release(b);
}

// --probe-free (not part of the pass/fail run): does release() wait for a kernel that is still writing the buffer?
static void probe_free() {
    printf("[probe: release() of a buffer that a queued kernel still writes]\n");
    const int n = 4096;
    int nn = n;
    for (int which = 0; which < 2; which++) {
        Stream s = which ? stream_create() : nullptr;
        dptr a = alloc_n<f32>(n);
        { StreamScope sc(s); float v = 1.f; long long spin = 60000000; launch1(k_slow, (n + 255) / 256, 256, a, nn, v, spin); flush(); }
        Timer t;
        release(a);
        const double ms = t.ms();
        sync();
        printf("  %s: release() returned after %.2f ms (the kernel runs ~20 ms)%s\n", which ? "non-blocking stream" : "default stream", ms,
               ms > 10 ? " -> it waits" : " -> it does NOT wait");
        if (s) stream_destroy(s);
    }
}

int main(int argc, char** argv) {
    init();
    printf("device: %s\n", device_name());
    Module* m = compile("t_stream_kernels", TK_SRC);
    k_slow = function(m, "slow_fill");
    k_add = function(m, "addk");
    if (argc > 1 && !strcmp(argv[1], "--probe-free")) { probe_free(); return 0; }
    test_streams();
    adv_streams();
    {
        printf("[adversarial: fused kernels against an independent host reference]\n");
        Stream sa = stream_create();
        int cases = 0;
        const int tunes[] = {0, 32, 96, 512};
        for (int tune : tunes) {
            linear_tune.resid_threads = tune;
            const std::vector<int> widths = tune == 0 ? std::vector<int>{1, 31, 32, 33, 64, 65, 96, 768, 1023, 1024, 1025, 2049, 3072, 4097, 8192, 16384}
                                                      : std::vector<int>{1, 96, 100, 768, 3072};
            int idx = 0;
            for (int n : widths) {
                for (int mode = 0; mode < 3; mode++, idx++) {
                    StreamScope sc(idx % 2 ? sa : nullptr);
                    adv_add_rmsnorm(n, 1 + idx % 4, mode, idx % 6, idx % 3 == 0);
                    if (n == 768 || n == 3072) adv_add_rmsnorm(n, 4, mode, (idx + 3) % 6, mode != 1);
                    cases++;
                }
                for (int nu = 0; nu <= 2; nu++)
                    for (int nr = 0; nr <= 4; nr++, idx++) {
                        if (tune != 0 && (nu + nr) % 2 == 0) continue;     // half of the combinations for the tuned geometries
                        StreamScope sc(idx % 2 ? sa : nullptr);
                        if (nu || nr) adv_resn(false, n, 1 + idx % 4, nu, nr, idx % 6);
                        if (nu == 0) adv_resn(true, n, 1 + (idx + 1) % 4, 0, nr, idx % 6);
                        cases++;
                    }
            }
        }
        linear_tune.resid_threads = 0;
        printf("  %d parameter combinations\n", cases);
        printf("[adversarial: wide rows, fused vs unfused]\n");
        for (int H : {8192, 16384, 32768, 65536}) adv_wide_vs_unfused(H, H == 65536 ? 4 : 2);
        sync();
        stream_destroy(sa);
    }

    printf("[small: add_rmsnorm]\n");
    Stream s = stream_create();
    for (Stream st : {(Stream)nullptr, s})
        for (int n : {32, 33, 768, 1000, 4096, 5000})
            for (int B = 1; B <= 4; B++)
                for (int mode = 0; mode < 3; mode++) test_add_rmsnorm(n, B, mode, mode == 0 || B == 2, st);
    printf("[small: residual_n]\n");
    for (int H : {96, 100, 3072, 5000})
        for (int B = 1; B <= 4; B++)
            for (int nu = 0; nu <= 2; nu++)
                for (int nr = 0; nr <= 4; nr++) {
                    if (nu == 0 && nr == 0) continue;
                    test_residual_n(H, B, nu, nr, (H + B) % 2 ? s : nullptr);
                }
    printf("[small: streams_init_read]\n");
    for (int H : {96, 100, 3072, 5000})
        for (int B = 1; B <= 4; B++)
            for (int nr = 0; nr <= 4; nr++) test_streams_init_read(H, B, nr, B % 2 ? s : nullptr);
    printf("[small: to_host]\n");
    for (int n : {1, 768, 1280, 1792, 5000}) test_to_host(n);
    {   // the largest size to_host accepts: correct, and the single launch stays far below the display watchdog
        const int n = 1 << 20;
        std::vector<f32> v = rnd((size_t)n);
        dptr d = upload_new(v), dm = 0, df = 0;
        f32* hm = (f32*)alloc_mapped((size_t)n * 4, &dm);
        u32* hf = (u32*)alloc_mapped(64, &df);
        *hf = 0;
        Event t0 = event_create(false, true), t1 = event_create(false, true);
        sync();
        record(t0);
        to_host(d, dm, n, df, 77u);
        record(t1);
        flush();
        spin_u32(hf, 77u);
        CHECK(memcmp(hm, v.data(), (size_t)n * 4) == 0, "to_host n=2^20: data differs");
        event_wait(t1);
        const float ms = event_ms(t0, t1);
        printf("  to_host of 2^20 floats (the largest accepted): %.2f ms of GPU time in one launch\n", ms);
        CHECK(ms < 50.f, "to_host of 2^20 floats takes %.1f ms in one launch", ms);
        sync();
        event_destroy(t0); event_destroy(t1);
        free_pinned(hm); free_pinned(hf);
        release(d);
    }
    {   // moe_sum_rmsnorm_batch (B = 2, 4) bit-exact vs B calls to moe_sum_rmsnorm
        const int K = 10, n = 768;
        const f32 eps = 1e-5f;
        std::vector<f32> gain = rnd((size_t)n);
        dptr dgain = upload_new(gain);
        for (int B : {2, 4}) {
            std::vector<f32> yg = rnd((size_t)B * K * n), yc = rnd((size_t)B * K * n);
            std::vector<f32> w = rnd((size_t)B * K);
            u32 masks[4] = {0x155u, 0x2AAu, 0x3FFu, 0x000u};
            dptr dyg = upload_new(yg), dyc = upload_new(yc);
            dptr dy0 = alloc_n<f32>((size_t)B * n), dy1 = alloc_n<f32>((size_t)B * n);
            dptr dz0 = alloc_n<f32>((size_t)B * n), dz1 = alloc_n<f32>((size_t)B * n);
            for (int b = 0; b < B; b++)
                moe_sum_rmsnorm(dyg + (dptr)((size_t)b * K * n * 4), dyc + (dptr)((size_t)b * K * n * 4),
                                masks[b], w.data() + (size_t)b * K, K, dgain,
                                dz0 + (dptr)((size_t)b * n * 4), dy0 + (dptr)((size_t)b * n * 4), n, eps);
            moe_sum_rmsnorm_batch(dyg, dyc, masks, w.data(), B, K, dgain, dz1, dy1, n, eps);
            sync();
            auto y0 = download_vec<f32>(dy0, (size_t)B * n), y1 = download_vec<f32>(dy1, (size_t)B * n);
            auto z0 = download_vec<f32>(dz0, (size_t)B * n), z1 = download_vec<f32>(dz1, (size_t)B * n);
            CHECK(ndiff_bits(y0, y1) == 0 && ndiff_bits(z0, z1) == 0, "moe_sum_rmsnorm_batch B=%d differs from single-row", B);
            release(dyg); release(dyc); release(dy0); release(dy1); release(dz0); release(dz1);
        }
        release(dgain);
        printf("[small: moe_sum_rmsnorm_batch] OK\n");
    }
    sync();
    stream_destroy(s);
    printf("%d checks, %d failed\n", g_checks, g_fail);
    printf("ALL: %s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
