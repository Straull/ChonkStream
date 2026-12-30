// t_compact.cpp — tests of the compact expert record (src/cpu/compact.h): encoder, expander, validator, the scalar
// canonical evaluator and the fast kernels (AVX-512, AVX2), against ek's raw record and canon::eval_canonical, with negative controls.
//
//   t_compact [--real FILE] [--no-real] [--bench]
//
// Synthetic records cover every scale width (0, 1, 2, 3, 4 and raw), tasks with 0, 1, 15, 16, 17, 31, 32, 33, 47, 48, 49,
// 63 and 64 live units, dead units whose W1 rows are large enough to give non-zero activations, and zero codes of both
// signs in the dead columns. Inputs: random, large, tiny (subnormal results), per-block magnitudes 2^-140 .. 2^120, NaN,
// +-inf, +-FLT_MAX, denormals, signed zeros. Real records are read from the version-1 expert file (read-only,
// unbuffered) when it is present: --real FILE, default %NC_ROOT%\data\experts.ncx.
// Exit 0 and "ALL: PASS" when every check passes.
// Every check runs once with each kernel the processor has: AVX-512, then AVX2 as NC_CPU_KERNEL=avx2 selects it (only AVX2 when
// that is already set). --bench: times of the kernel in use, compact records beside raw ones; without the version-1 file on
// synthetic records.
#define NOMINMAX
#include <windows.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "common/cpudispatch.h"
#include "cpu/canon.h"
#include "cpu/compact.h"
#include "cpu/expert_kernel.h"

using namespace nc;
using u8 = uint8_t;
using u64 = uint64_t;

static int g_fail = 0, g_pass = 0;
static void check(bool ok, const char* what) {
    if (ok) g_pass++; else { g_fail++; printf("FAIL: %s\n", what); }
}

struct Rng {
    u64 s;
    explicit Rng(u64 seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) {}
    u64 next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    int below(int n) { return (int)(next() % (u64)n); }
    float unif() { return (float)((next() >> 40) * (1.0 / 16777216.0)) * 2.0f - 1.0f; }
};

static u8* valloc(size_t n) { u8* p = (u8*)VirtualAlloc(nullptr, n, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE); if (!p) { puts("alloc failed"); exit(1); } return p; }

// ---- synthetic canonical experts ------------------------------------------------------------------------------------
struct Canon {
    std::vector<u8> w1n, w1s, w2n, w2s;
    Canon() : w1n(ek::CANON_W1_NIB), w1s(ek::CANON_W1_SCALE), w2n(ek::CANON_W2_NIB), w2s(ek::CANON_W2_SCALE) {}
    ek::Canonical c() const { return {w1n.data(), w1s.data(), w2n.data(), w2s.data()}; }
    std::vector<u8> bytes() const {     // canonical record: w1 codes | w1 scales | w2 codes | w2 scales
        std::vector<u8> b;
        b.insert(b.end(), w1n.begin(), w1n.end()); b.insert(b.end(), w1s.begin(), w1s.end());
        b.insert(b.end(), w2n.begin(), w2n.end()); b.insert(b.end(), w2s.begin(), w2s.end());
        return b;
    }
};
static void set_nib(std::vector<u8>& a, size_t k, unsigned v) { a[k >> 1] = (u8)((a[k >> 1] & ~(15u << ((k & 1) * 4))) | ((v & 15u) << ((k & 1) * 4))); }

// variant: selects the dead pattern and the scale distributions
static void make_expert(int variant, u64 seed, Canon& C, std::vector<u8>& dead) {
    Rng r(seed);
    dead.assign(ek::NH, 0);
    // live counts per task for the structured variants
    const int counts[] = {0, 1, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64};
    for (int u = 0; u < 64; u++) {
        int keep;
        if (variant % 3 == 0) keep = counts[(u + variant) % 13];
        else if (variant % 3 == 1) keep = 64 - (r.below(100) < 30 ? r.below(20) : 0);
        else keep = 64;
        // choose which units die: random subset of size 64 - keep
        std::vector<int> idx(64);
        for (int i = 0; i < 64; i++) idx[i] = i;
        for (int i = 63; i > 0; i--) std::swap(idx[i], idx[r.below(i + 1)]);
        for (int i = 0; i < 64 - keep; i++) dead[64 * u + idx[i]] = 1;
    }
    // scale palettes: width class per group / block varies with the variant
    auto pick = [&](int wclass) -> u8 {
        switch (wclass) {
        case 0: return 120;
        case 1: return (u8)(120 + r.below(2));
        case 2: return (u8)(118 + r.below(4));
        case 3: return (u8)(116 + r.below(8));
        case 4: return (u8)(110 + r.below(16));
        default: return (u8)(r.below(100) < 90 ? 112 + r.below(14) : 60 + r.below(66));   // many values: raw units
        }
    };
    for (int R = 0; R < ek::NH; R++) {
        const int wc = ((R >> 4) + variant) % 6;
        for (int i = 0; i < ek::NI; i++) set_nib(C.w1n, (size_t)R * ek::NI + i, (unsigned)r.below(16));
        for (int b = 0; b < ek::NB1; b++) {
            u8 s = pick(wc);
            if (dead[R] && r.below(3) == 0) s = (u8)(63 + r.below(20));       // the typical tiny scales of a dead row
            C.w1s[(size_t)R * ek::NB1 + b] = s;
        }
    }
    for (int o = 0; o < ek::NO; o++) {
        for (int j = 0; j < ek::NH; j++) {
            unsigned c = (unsigned)r.below(16);
            if (dead[j]) c = r.below(2) ? 8u : 0u;                              // +0 or -0
            set_nib(C.w2n, (size_t)o * ek::NH + j, c);
        }
        for (int B = 0; B < ek::NB2; B++) C.w2s[(size_t)o * ek::NB2 + B] = pick((B + variant) % 6);
    }
    // a live column must have a non-zero code: force one
    for (int j = 0; j < ek::NH; j++) if (!dead[j]) set_nib(C.w2n, (size_t)(j % ek::NO) * ek::NH + j, 1u + (unsigned)r.below(7));
}

// ---- inputs -----------------------------------------------------------------------------------------------------------
static void make_input(int kind, u64 seed, float* x) {
    Rng r(seed);
    for (int i = 0; i < ek::NI; i++) x[i] = r.unif();
    switch (kind) {
    case 0: break;
    case 1: for (int i = 0; i < ek::NI; i++) x[i] = std::ldexp(x[i], 60); break;
    case 2: for (int i = 0; i < ek::NI; i++) x[i] = std::ldexp(x[i], -100); break;
    case 3: for (int b = 0; b < ek::NB1; b++) { const int e = -140 + r.below(261); for (int i = 0; i < 32; i++) x[32 * b + i] = std::ldexp(x[32 * b + i], e); } break;
    case 4: {
        const float sp[] = {NAN, INFINITY, -INFINITY, FLT_MAX, -FLT_MAX, 1e-40f, -1e-40f, 0.0f, -0.0f, 1e-45f};
        for (int k = 0; k < 40; k++) x[r.below(ek::NI)] = sp[r.below(10)];
        break;
    }
    case 5: for (int i = 0; i < ek::NI; i++) x[i] = NAN; break;
    case 6: for (int i = 0; i < ek::NI; i++) x[i] = ((i >> 5) & 1) ? INFINITY : -INFINITY; break;
    case 7: for (int i = 0; i < ek::NI; i++) x[i] = (i & 1) ? -0.0f : 0.0f; break;
    case 8: for (int i = 0; i < ek::NI; i++) x[i] = std::ldexp(std::fabs(x[i]), 20); break;
    default: for (int i = 0; i < ek::NI; i++) x[i] = std::ldexp(x[i], 8); break;
    }
}
constexpr int N_INPUTS = 10;

static bool same_bits(const float* a, const float* b, int n) { return memcmp(a, b, sizeof(float) * n) == 0; }

struct Pools {
    ek::Pool* ekp;
    cx::Pool* cxp;
    explicit Pools(int threads) {
        ek::Pool::Options o;
        o.threads = threads;
        o.leave_first_core = true;
        ekp = new ek::Pool(o);
        cx::Pool::Options c;
        for (int t = 0; t < ekp->threads(); t++) c.masks.push_back(ekp->thread_mask(t));
        cxp = new cx::Pool(c);
    }
    ~Pools() { delete cxp; delete ekp; }
};

// A copy of a compact record whose last byte is the last one before an inaccessible page: a kernel that reads past it faults.
static const u8* guarded(const u8* rec, size_t len) {
    static const size_t room = (cx::MAX_BYTES + 4095) & ~(size_t)4095;
    static u8* const mem = [] {
        u8* p = (u8*)VirtualAlloc(nullptr, room + 4096, MEM_RESERVE, PAGE_NOACCESS);
        if (!p || !VirtualAlloc(p, room, MEM_COMMIT, PAGE_READWRITE)) { puts("alloc failed"); exit(1); }
        return p;
    }();
    return (const u8*)memcpy(mem + room - len, rec, len);
}

// One record: every comparison. Returns the number of evaluations in which a dead unit had a non-zero activation.
static int full_check(const char* label, const u8* raw, const u8* canonical_bytes, Pools& P, u64 seed, int n_inputs) {
    char msg[256];
    std::vector<u8> cxb(cx::MAX_BYTES + 64);
    cx::Info info;
    const size_t len = cx::encode(raw, cxb.data(), &info);
    snprintf(msg, sizeof msg, "%s: encode", label); check(len > 0 && len == cx::encoded_size(raw), msg);
    std::string why;
    snprintf(msg, sizeof msg, "%s: validate", label); check(cx::validate(cxb.data(), len, &why), msg);
    if (!why.empty()) printf("  (%s)\n", why.c_str());
    cx::RawCheck rc;
    snprintf(msg, sizeof msg, "%s: expansion vs raw", label); check(cx::check_against_raw(cxb.data(), raw, &why, &rc), msg);
    int nontrivial = 0;
    std::vector<float> x(ek::NI), y0(ek::NO), y1(ek::NO), y2(ek::NO), y3(ek::NO), y4(ek::NO), h0(ek::NH);
    const u8* rec = guarded(cxb.data(), len);
    u8 dead[ek::NH];
    cx::dead_units(raw, dead);
    for (int k = 0; k < n_inputs; k++) {
        make_input(k, seed * 31 + k, x.data());
        canon::eval_canonical(canonical_bytes, ek::NI, ek::NH, 16.0f, x.data(), y0.data(), h0.data());
        cx::eval_canonical(cxb.data(), x.data(), y1.data());
        const u8* rr[1] = {raw};
        float* o2[1] = {y2.data()};
        P.ekp->evaluate_each(x.data(), rr, 1, o2);
        {
            const u8* cr[1] = {rec};
            float* o3[1] = {y3.data()};
            P.cxp->evaluate_each(x.data(), cr, 1, o3);
            const u8 one = 1;
            float* o4[1] = {y4.data()};
            P.ekp->evaluate_each(x.data(), cr, &one, cx::alt_kernel(), 1, o4);   // the compact record on ek's pool (AltKernel)
            snprintf(msg, sizeof msg, "%s input %d: compact record on ek::Pool (AltKernel) == canon::eval_canonical", label, k); check(same_bits(y0.data(), y4.data(), ek::NO), msg);
        }
        bool nt = false;
        for (int j = 0; j < ek::NH; j++) nt |= dead[j] && h0[j] != 0.0f;
        nontrivial += nt;
        snprintf(msg, sizeof msg, "%s input %d: cx::eval_canonical == canon::eval_canonical", label, k); check(same_bits(y0.data(), y1.data(), ek::NO), msg);
        snprintf(msg, sizeof msg, "%s input %d: ek raw kernel == canon::eval_canonical", label, k); check(same_bits(y0.data(), y2.data(), ek::NO), msg);
        snprintf(msg, sizeof msg, "%s input %d: cx kernel == canon::eval_canonical", label, k); check(same_bits(y0.data(), y3.data(), ek::NO), msg);
    }
    return nontrivial;
}

static int count_diff(const u8* a, const u8* b, const float* x, Pools& P, float* ya, float* yb) {
    const u8* ra[1] = {a}; float* oa[1] = {ya}; P.cxp->evaluate_each(x, ra, 1, oa);
    const u8* rb[1] = {b}; float* ob[1] = {yb}; P.cxp->evaluate_each(x, rb, 1, ob);
    return !same_bits(ya, yb, ek::NO);
}

// --bench: time of evaluate_each on records that are not in the caches (48 in turn), compact ones with the time-only switches
// of the pool and raw ones, with 1, 2, 3 and all threads; then the conversions of a record on one thread. Random inputs: about
// half of the hidden units are active. Synthetic records (no file): 3 % of the units dead, palettes of 2 and 4 scales.
static double ms_now() { LARGE_INTEGER f, c; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&c); return 1e3 * (double)c.QuadPart / (double)f.QuadPart; }
static double median(std::vector<double>& v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
static void bench_record(u64 seed, u8* raw) {
    Rng r(seed);
    Canon C;
    for (auto* a : {&C.w1n, &C.w2n}) for (u8& b : *a) b = (u8)r.next();
    for (int R = 0; R < ek::NH; R++) for (int b = 0; b < ek::NB1; b++) C.w1s[(size_t)R * ek::NB1 + b] = (u8)(118 + r.below(R & 16 ? 2 : 4));
    for (size_t i = 0; i < C.w2s.size(); i++) C.w2s[i] = (u8)(118 + r.below(4));
    for (int j = 0; j < ek::NH; j++) if (r.below(100) < 3) for (int o = 0; o < ek::NO; o++) set_nib(C.w2n, (size_t)o * ek::NH + j, 0);
    ek::convert_expert(C.c(), raw);
}
static void run_bench(const std::string& real) {
    HANDLE f = CreateFileA(real.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING, nullptr);
    const bool file = f != INVALID_HANDLE_VALUE;
    const int R = 48;
    u8* raw = valloc((size_t)R * ek::RECORD_BYTES);
    u8* rec = valloc((size_t)R * cx::MAX_BYTES);
    double bytes = 0;
    for (int i = 0; i < R; i++) {
        u8* r = raw + (size_t)i * ek::RECORD_BYTES;
        if (file) {
            LARGE_INTEGER off; off.QuadPart = 1048576 + (long long)(i * 293 % 14336) * (long long)ek::RECORD_BYTES;
            SetFilePointerEx(f, off, nullptr, FILE_BEGIN);
            DWORD got = 0;
            if (!ReadFile(f, r, (DWORD)ek::RECORD_BYTES, &got, nullptr) || got != ek::RECORD_BYTES) { printf("bench: read failed\n"); CloseHandle(f); return; }
        } else bench_record((u64)i + 1, r);
        bytes += (double)cx::encode(r, rec + (size_t)i * cx::MAX_BYTES);
    }
    if (file) CloseHandle(f);
    printf("bench: %s kernel, %s records, compact form %.2f %% of raw\n", nc::cpu_kernel_name(), file ? "real" : "synthetic", 100.0 * bytes / R / ek::RECORD_BYTES);
    std::vector<float> x(ek::NI), y(10 * ek::NO);
    const std::vector<u8> alt(10, 1);
    struct Cfg { const char* name; bool compact, quant, tail; } cf[6] = {{"none", true, false, false}, {"quant", true, true, false}, {"tail", true, false, true},
                                                                         {"both", true, true, true}, {"| raw: none", false, false, false}, {"both", false, true, true}};
    for (int threads : {1, 2, 3, 0}) {
        ek::Pool::Options po;
        po.threads = threads;
        po.leave_first_core = true;
        ek::Pool P(po);
        for (int n : {1, 3, 5}) {
            std::vector<std::vector<double>> t(6);
            int r = 0;
            for (int it = 0; it < 1200; it++) {
                const int c = it % 12 < 6 ? it % 12 : 11 - it % 12;
                P.tuning.vec_quant = cf[c].quant; P.tuning.tail = cf[c].tail;
                Rng rng(it / 12);
                for (float& v : x) v = (float)((double)(rng.next() % 20001) / 10000.0 - 1.0);
                const u8* rr[10]; float* oo[10];
                for (int i = 0; i < n; i++, r++) { rr[i] = cf[c].compact ? rec + (size_t)(r % R) * cx::MAX_BYTES : raw + (size_t)(r % R) * ek::RECORD_BYTES; oo[i] = y.data() + i * ek::NO; }
                const double t0 = ms_now();
                if (cf[c].compact) P.evaluate_each(x.data(), rr, alt.data(), cx::alt_kernel(), n, oo);
                else P.evaluate_each(x.data(), rr, n, oo);
                t[(size_t)c].push_back(1e3 * (ms_now() - t0));
            }
            printf("bench: %d expert(s) per call, %d thread(s), median us per call:", n, P.threads());
            for (int c = 0; c < 6; c++) printf("  %s %.1f", cf[c].name, median(t[(size_t)c]));
            printf("\n");
        }
    }
    std::vector<double> te, tc;
    u8* one = valloc(ek::RECORD_BYTES);
    for (int i = 0; i < 2 * R; i++) {                      // records far apart, so that none is still in the caches
        double t0 = ms_now();
        cx::encode(raw + (size_t)(i % R) * ek::RECORD_BYTES, rec + (size_t)(i % R) * cx::MAX_BYTES);
        te.push_back(ms_now() - t0);
        t0 = ms_now();
        cx::to_canonical(rec + (size_t)((i + R / 2) % R) * cx::MAX_BYTES, one);
        tc.push_back(ms_now() - t0);
    }
    VirtualFree(one, 0, MEM_RELEASE);
    printf("bench: one record, one thread, median ms: encode %.2f, to_canonical %.2f\n", median(te), median(tc));
    VirtualFree(raw, 0, MEM_RELEASE);
    VirtualFree(rec, 0, MEM_RELEASE);
}

static void run_checks(const std::string& real, bool no_real) {
    printf("---- kernel: %s\n", nc::cpu_kernel_name());
    u8* raw = valloc(ek::RECORD_BYTES);
    int nontrivial = 0, evals = 0;
    int widths1[9] = {}, widths2[9] = {};
    // ---------------------------------------------------------------- 1. synthetic records, three thread counts
    for (int threads : {1, 3, 7}) {
        Pools P(threads);
        for (int v = 0; v < (threads == 7 ? 9 : 3); v++) {
            Canon C; std::vector<u8> dead;
            make_expert(v, 1000 + v, C, dead);
            ek::convert_expert(C.c(), raw);
            const std::vector<u8> cb = C.bytes();
            cx::Info info;
            cx::encoded_size(raw, &info);
            for (int k = 0; k < 9; k++) { widths1[k] += info.w1_w[k]; widths2[k] += info.w2_w[k]; }
            int nd = 0; for (u8 d : dead) nd += d;
            check(info.n_dead == nd, "synthetic: measured dead units == constructed dead units");
            char label[64]; snprintf(label, sizeof label, "synthetic v%d t%d", v, threads);
            nontrivial += full_check(label, raw, cb.data(), P, 77 + v, N_INPUTS);
            evals += N_INPUTS;
        }
    }
    printf("synthetic: W1 units by width 0/1/2/3/4/8: %d %d %d %d %d %d; W2: %d %d %d %d %d %d\n", widths1[0], widths1[1], widths1[2], widths1[3], widths1[4],
           widths1[8], widths2[0], widths2[1], widths2[2], widths2[3], widths2[4], widths2[8]);
    for (int k : {0, 1, 2, 3, 4, 8}) check(widths1[k] > 0 && widths2[k] > 0, "every scale width occurs in the synthetic records");
    // ---------------------------------------------------------------- 2. batches: several experts in one call, duplicates
    {
        Pools P(7);
        std::vector<u8*> raws, cxs;
        for (int v = 0; v < 6; v++) {
            Canon C; std::vector<u8> dead;
            make_expert(v * 5 + 2, 5000 + v, C, dead);
            u8* r = valloc(ek::RECORD_BYTES); ek::convert_expert(C.c(), r); raws.push_back(r);
            u8* c = valloc(cx::MAX_BYTES); cx::encode(r, c); cxs.push_back(c);
        }
        const int order[10] = {0, 1, 2, 3, 4, 5, 2, 0, 5, 3};
        std::vector<float> x(ek::NI), ya(10 * ek::NO), yb(10 * ek::NO), yc(ek::NO);
        bool ok = true;
        for (int k = 0; k < N_INPUTS; k++) {
            make_input(k, 900 + k, x.data());
            const u8* rr[10]; const u8* cr[10]; float* oa[10]; float* ob[10];
            for (int i = 0; i < 10; i++) { rr[i] = raws[order[i]]; cr[i] = cxs[order[i]]; oa[i] = ya.data() + i * ek::NO; ob[i] = yb.data() + i * ek::NO; }
            P.ekp->evaluate_each(x.data(), rr, 10, oa);
            P.cxp->evaluate_each(x.data(), cr, 10, ob);
            ok &= same_bits(ya.data(), yb.data(), 10 * ek::NO);
            for (int i = 0; i < 10; i++) { cx::eval_canonical(cr[i], x.data(), yc.data()); ok &= same_bits(yc.data(), ob[i], ek::NO); }
        }
        check(ok, "batch of 10 (duplicates): cx kernel == ek kernel == cx::eval_canonical, every row");
        // the same batch on ek's pool with compact records mixed in (AltKernel), in every mixing pattern of a few seeds,
        // with 1 / 4 / 7 / 10 experts per call; and a negative control: one compact record NOT marked as such
        bool okm = true;
        int neg_diff = 0;
        int mixed_calls = 0;
        std::vector<float> ym(10 * ek::NO);
        for (int k = 0; k < N_INPUTS; k++) {
            make_input(k, 1900 + k, x.data());
            const u8* rr[10]; float* oa[10];
            for (int i = 0; i < 10; i++) { rr[i] = raws[order[i]]; oa[i] = ya.data() + i * ek::NO; }
            P.ekp->evaluate_each(x.data(), rr, 10, oa);              // reference: raw records only
            for (int pat = 0; pat < 6; pat++) {
                const int n = pat == 0 ? 1 : pat == 1 ? 4 : pat == 2 ? 7 : 10;
                Rng rp((u64)(k * 16 + pat + 5));
                const u8* mr[10]; float* om[10]; u8 alt[10];
                for (int i = 0; i < n; i++) {
                    alt[i] = pat == 5 ? 1 : (u8)(rp.next() & 1);
                    mr[i] = alt[i] ? cxs[order[i]] : raws[order[i]];
                    om[i] = ym.data() + i * ek::NO;
                }
                P.ekp->evaluate_each(x.data(), mr, alt, cx::alt_kernel(), n, om);
                okm &= same_bits(ya.data(), ym.data(), n * ek::NO);
                mixed_calls++;
            }
            {   // negative control: a compact record evaluated as a raw one (alt flag cleared) gives other rows
                const u8* mr[2] = {cxs[1], raws[2]}; float* om[2] = {ym.data(), ym.data() + ek::NO}; u8 alt[2] = {0, 0};
                P.ekp->evaluate_each(x.data(), mr, alt, cx::alt_kernel(), 2, om);
                neg_diff += !same_bits(ya.data() + 1 * ek::NO, ym.data(), ek::NO);
            }
        }
        printf("mixed raw / compact calls on ek::Pool: %d calls\n", mixed_calls);
        check(okm, "mixed raw / compact records on ek::Pool (AltKernel): every row bit-identical to the raw-only call");
        printf("negative control: a compact record passed as a raw one: %d of %d inputs give another row\n", neg_diff, N_INPUTS);
        check(neg_diff >= N_INPUTS / 2, "negative control: a compact record passed as a raw one changes its row");
        for (u8* p : raws) VirtualFree(p, 0, MEM_RELEASE);
        for (u8* p : cxs) VirtualFree(p, 0, MEM_RELEASE);
    }
    // ---------------------------------------------------------------- 3. negative controls
    {
        Pools P(7);
        Canon C; std::vector<u8> dead;
        make_expert(1, 4242, C, dead);
        ek::convert_expert(C.c(), raw);
        std::vector<u8> good(cx::MAX_BYTES), bad(cx::MAX_BYTES);
        const size_t len = cx::encode(raw, good.data());
        std::vector<float> x(ek::NI), ya(ek::NO), yb(ek::NO);
        std::string why;
        // (a) a mask that drops one LIVE unit
        int caught_bytes = 0, caught_out = 0, trials = 0;
        for (int t = 0; t < 8; t++) {
            std::vector<u8> drop(dead.begin(), dead.end());
            int j = (int)(Rng(t + 11).next() % ek::NH);
            while (dead[j]) j = (j + 1) % ek::NH;
            drop[j] = 1;
            const size_t l2 = cx::encode(raw, bad.data(), nullptr, drop.data());
            trials++;
            caught_bytes += !cx::check_against_raw(bad.data(), raw, &why);
            int d = 0;
            for (int k = 0; k < 4; k++) { make_input(k == 3 ? 8 : k, 31 * t + k, x.data()); d += count_diff(good.data(), bad.data(), x.data(), P, ya.data(), yb.data()); }
            caught_out += d > 0;
            check(cx::validate(bad.data(), l2, &why), "negative control (a): the mutated record is structurally valid (only the values can tell)");
        }
        printf("negative control (a) live unit dropped: caught by the byte check %d / %d, by the outputs %d / %d\n", caught_bytes, trials, caught_out, trials);
        check(caught_bytes == trials, "negative control (a): a dropped live unit is caught by the expansion check");
        check(caught_out == trials, "negative control (a): a dropped live unit changes the outputs");
        // (b) a corrupted scale table: one palette byte, one index field, one raw scale byte
        int cb = 0, co = 0, nb = 0;
        cx::Header h; memcpy(&h, good.data(), 64);
        const u8* sc0 = good.data() + h.scales_off;
        for (int t = 0; t < 24; t++) {
            bad = good;
            u8* sc = bad.data() + h.scales_off;
            // walk to a random unit and corrupt it
            size_t off = 0; int target = t * 7 % (int)(h.w1_units + h.w2_units), uix = 0;
            bool w1 = true; int u = 0, g = 0;
            u64 m = 0; int n = 0;
            for (u = 0; u < 64; u++) {
                memcpy(&m, good.data() + cx::MASK_OFF + 8 * u, 8); n = __builtin_popcountll(m);
                bool stop = false;
                for (g = 0; g < (n + 15) / 16; g++, uix++) { if (uix == target) { w1 = true; stop = true; break; } const int w = sc0[off]; off += 1 + (w == 0 ? 1 : w == 8 ? 0 : (1 << w)) + (w == 8 ? 16 * 24 : 2 * w * 24); }
                if (stop) break;
                for (int hb = 0; hb < 2 && !stop; hb++) {
                    if (!((m >> (32 * hb)) & 0xFFFFFFFFull)) continue;
                    if (uix == target) { w1 = false; stop = true; break; }
                    const int w = sc0[off]; off += 1 + (w == 0 ? 1 : w == 8 ? 0 : (1 << w)) + (w == 8 ? 16 * 48 : 2 * w * 48); uix++;
                }
                if (stop) break;
            }
            const int w = sc[off];
            if (t % 3 == 0 || w == 0) sc[off + 1] ^= 1;                                   // palette byte (or the single value)
            else if (w == 8) sc[off + 1 + 5] ^= 2;                                         // a raw scale byte
            else sc[off + 1 + (1 << w) + 1] ^= 0x10;                                       // an index field
            nb++;
            cb += !cx::check_against_raw(bad.data(), raw, &why);
            int d = 0;
            for (int k = 0; k < 4; k++) { make_input(k == 3 ? 8 : k, 77 * t + k, x.data()); d += count_diff(good.data(), bad.data(), x.data(), P, ya.data(), yb.data()); }
            co += d > 0;
            (void)w1;
        }
        printf("negative control (b) corrupted scale table: caught by the byte check %d / %d, by the outputs %d / %d\n", cb, nb, co, nb);
        check(cb == nb, "negative control (b): a corrupted scale table is caught by the expansion check");
        check(co >= nb * 3 / 4, "negative control (b): a corrupted scale table changes the outputs (most cases)");
        // (c) structural corruption is refused by validate
        int vc = 0, vn = 0;
        auto refuse = [&](size_t pos, u8 x) { bad = good; bad[pos] ^= x; vn++; vc += !cx::validate(bad.data(), len, &why); };
        refuse(0, 1); refuse(4, 1); refuse(12, 1); refuse(16, 64); refuse(20, 64); refuse(24, 1); refuse(cx::MASK_OFF + 3, 4);
        refuse(cx::PREFIX_OFF + 10, 1); refuse(cx::SOFF_OFF + 40, 1); refuse(h.scales_off, 7); refuse(len - 1, 1); refuse(40, 1);
        printf("negative control (c) structural corruption refused by validate: %d / %d\n", vc, vn);
        check(vc == vn, "negative control (c): every structural corruption is refused");
        // (c2) a header that is consistent in itself but describes more than the buffer holds: every live-unit count and
        // offset agrees (4096 live units, sections where they belong), only the record is 1152 bytes long. The record is
        // the last thing in mapped memory (the pages behind it are reserved, not committed), so a validator that follows
        // the offsets before checking them against the length does not return: it faults.
        {
            u8* region = (u8*)VirtualAlloc(nullptr, (size_t)8 << 20, MEM_RESERVE, PAGE_NOACCESS);
            u8* rec = region ? (u8*)VirtualAlloc(region, 4096, MEM_COMMIT, PAGE_READWRITE) : nullptr;
            check(rec != nullptr, "negative control (c2): scratch pages");
            if (rec) {
                memset(rec, 0, 4096);
                cx::Header fh{};
                fh.magic = cx::MAGIC; fh.layout_version = cx::LAYOUT_VERSION; fh.header_bytes = 64; fh.total_bytes = 1152;
                fh.n_live = (uint16_t)ek::NH; fh.n_dead = 0; fh.codes_off = cx::CODES_OFF; fh.w2_off = cx::CODES_OFF + 384u * ek::NH;
                fh.scales_off = cx::CODES_OFF + 768u * ek::NH; fh.scale_bytes = 768; fh.w1_units = 256; fh.w2_units = 128;
                memcpy(rec, &fh, sizeof fh);
                for (int u = 0; u < cx::NTASK; u++) {
                    const u64 all = ~0ull; const uint16_t pre = (uint16_t)(64 * u); const uint32_t so = 12u * (uint32_t)u;
                    memcpy(rec + cx::MASK_OFF + 8 * u, &all, 8); memcpy(rec + cx::PREFIX_OFF + 2 * u, &pre, 2); memcpy(rec + cx::SOFF_OFF + 4 * u, &so, 4);
                }
                const uint16_t pre = (uint16_t)ek::NH; const uint32_t so = 768;
                memcpy(rec + cx::PREFIX_OFF + 2 * cx::NTASK, &pre, 2); memcpy(rec + cx::SOFF_OFF + 4 * cx::NTASK, &so, 4);
                check(!cx::validate(rec, 4096, &why), "negative control (c2): sections beyond the end of the record are refused without reading them");
                check(!cx::validate(rec, 1152, &why), "negative control (c2): the same with the exact length");
            }
            if (region) VirtualFree(region, 0, MEM_RELEASE);
        }
        // (d) a dead column that is not all zero codes is refused by the expansion check
        bad = good;
        u8 dd[ek::NH]; cx::dead_units(raw, dd);
        int j0 = 0; while (!dd[j0]) j0++;
        std::vector<u8> raw2(raw, raw + ek::RECORD_BYTES);
        raw2[ek::W1_BYTES + (size_t)(j0 >> 5) * ek::W2_BLOCK_BYTES + ek::NO + (size_t)(j0 & 31) * 384 + 100] |= 0x01;
        check(!cx::check_against_raw(good.data(), raw2.data(), &why), "negative control (d): a dropped column with a non-zero code is refused");
        // and the sign of a zero code is NOT a difference (+0 <-> -0 in a dead column)
        raw2.assign(raw, raw + ek::RECORD_BYTES);
        raw2[ek::W1_BYTES + (size_t)(j0 >> 5) * ek::W2_BLOCK_BYTES + ek::NO + (size_t)(j0 & 31) * 384 + 100] ^= 0x88;
        check(cx::check_against_raw(good.data(), raw2.data(), &why), "zero codes of either sign in a dead column are accepted");
    }
    // ---------------------------------------------------------------- 4. real records of the version-1 file
    if (!no_real) {
        HANDLE f = CreateFileA(real.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING, nullptr);
        if (f == INVALID_HANDLE_VALUE) { printf("real records: %s not found (skipped; --no-real to silence)\n", real.c_str()); g_fail++; }
        else {
            Pools P(7);
            const int gs[] = {0, 7, 287, 488, 511, 512 + 3, 3 * 512 + 466, 6 * 512 + 100, 10 * 512 + 0, 14 * 512 + 497, 20 * 512 + 5, 27 * 512 + 303, 28 * 512 + 212, 28 * 512 + 511};
            std::vector<u8> cb(ek::RECORD_BYTES);
            for (int g : gs) {
                LARGE_INTEGER off; off.QuadPart = 1048576 + (long long)g * (long long)ek::RECORD_BYTES;
                SetFilePointerEx(f, off, nullptr, FILE_BEGIN);
                DWORD got = 0;
                if (!ReadFile(f, raw, (DWORD)ek::RECORD_BYTES, &got, nullptr) || got != ek::RECORD_BYTES) { check(false, "real record read"); continue; }
                ek::unconvert_expert(raw, {cb.data(), cb.data() + ek::CANON_W1_NIB, cb.data() + ek::CANON_W1_NIB + ek::CANON_W1_SCALE,
                                           cb.data() + ek::CANON_W1_NIB + ek::CANON_W1_SCALE + ek::CANON_W2_NIB});
                cx::Info info;
                const size_t len = cx::encoded_size(raw, &info);
                char label[64]; snprintf(label, sizeof label, "real g=%d", g);
                printf("%s: %d dead units, compact %zu bytes (%.2f %% of raw), W1 units by width 0/1/2/3/4/8 %d/%d/%d/%d/%d/%d\n", label, info.n_dead, len,
                       100.0 * len / ek::RECORD_BYTES, info.w1_w[0], info.w1_w[1], info.w1_w[2], info.w1_w[3], info.w1_w[4], info.w1_w[8]);
                nontrivial += full_check(label, raw, cb.data(), P, 3000 + g, N_INPUTS);
                evals += N_INPUTS;
            }
            CloseHandle(f);
        }
    }
    printf("evaluations in which a dead unit had a non-zero activation: %d of %d\n", nontrivial, evals);
    check(nontrivial > 0, "the comparisons are not trivial (dead units with non-zero activations occur)");
    VirtualFree(raw, 0, MEM_RELEASE);
}

int main(int argc, char** argv) {
    std::string real;
    bool no_real = false, bench = false;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--real") && i + 1 < argc) real = argv[++i];
        else if (!strcmp(argv[i], "--no-real")) no_real = true;
        else if (!strcmp(argv[i], "--bench")) bench = true;
    }
    if (real.empty() && getenv("NC_ROOT")) real = std::string(getenv("NC_ROOT")) + "\\data\\experts.ncx";
    if (bench) { run_bench(real); return 0; }
    run_checks(real, no_real);
    if (cpu_use_avx512()) {
        _putenv_s("NC_CPU_KERNEL", "avx2");
        cpu_refresh_dispatch();
        run_checks(real, no_real);
    }
    printf("%d checks passed, %d failed\n", g_pass, g_fail);
    puts(g_fail ? "ALL: FAIL" : "ALL: PASS");
    return g_fail ? 1 : 0;
}
