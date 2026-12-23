// t_mix11 â€” the 11.35-bit form of the mixer matrices (src/gpu/mix11.h) against the 12-bit form it is made from.
//   t_mix11.exe                      synthetic matrices: every value read back, mat-vecs with 1 to 4 rows and gemm_range bit
//                                    for bit against the 12-bit matrix, the limits (what must be refused), injected faults
//   t_mix11.exe --real CKPT          every GDP mixer of the checkpoint: fits, conversion time, mat-vecs of 1 and 2 rows
//   t_mix11.exe --bench CKPT [reps]  time of the product alone and in a chain like the engine's (weights read ahead)
#include "../src/gpu/gemm.h"
#include "../src/gpu/mix11.h"
#include "../src/gpu/small.h"
#include "../src/load/ckpt.h"
#include "../src/load/dense.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
using namespace nc;

static int fails = 0, checks = 0;
static void check(bool ok, const std::string& s) { checks++; if (!ok) fails++; printf("%s %s\n", ok ? "  ok  " : "  FAIL", s.c_str()); fflush(stdout); }
struct Rng {
    u64 s;
    u64 next() { s += 0x9E3779B97F4A7C15ull; u64 z = s; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return z ^ (z >> 31); }
    double uni() { return (double)(next() >> 11) / 9007199254740992.0; }
    double gauss() { return std::sqrt(-2.0 * std::log(uni() + 1e-300)) * std::cos(6.283185307179586 * uni()); }
};
static u16 bf(f32 v) { u32 b; memcpy(&b, &v, 4); return (u16)(b >> 16); }
static HostMat gauss(int rows, int cols, u64 seed) {
    HostMat m; m.kind = MatKind::BF16; m.rows = rows; m.cols = cols; m.w.resize((size_t)rows * cols * 2);
    Rng r{seed}; u16* w = (u16*)m.w.data();
    for (size_t i = 0; i < (size_t)rows * cols; i++) w[i] = bf((f32)(0.02 * r.gauss()));
    return m;
}
static u16* row(HostMat& m, int r) { return (u16*)m.w.data() + (size_t)r * m.cols; }
static u16 ex(int e, int mant = 5, int sign = 0) { return (u16)(sign << 15 | e << 7 | mant); }

static std::vector<u32> run_mv(const gpu::Mat& W, gpu::dptr x, int B) {
    const size_t n = (size_t)B * W.rows;
    gpu::dptr y = gpu::alloc((n + 16) * 4);
    gpu::fill8(y, 0xFF, (n + 16) * 4);
    gpu::mv(W, x, y, B);
    std::vector<u32> o = gpu::download_vec<u32>(y, n + 16);
    gpu::release(y);
    return o;
}
static gpu::dptr make_x(int n, u64 seed) {
    Rng r{seed}; std::vector<f32> x((size_t)n);
    for (auto& v : x) v = (f32)r.gauss();
    return gpu::upload_new(x);
}
// the same matrix in both forms: rows opened again, mat-vecs, gemm_range
static bool same(const gpu::Mat& a, const gpu::Mat& b, const std::vector<int>& Bs, bool gemm, std::string* what) {
    const size_t nb = gpu::mix11_open_bytes(b);
    gpu::dptr x = make_x(320 * b.cols, 11), buf = gpu::alloc(nb);
    const gpu::Mat o = gpu::mix11_open(b, buf);
    bool ok = gpu::download_vec<u8>(a.w, nb - 64) == gpu::download_vec<u8>(o.w, nb - 64);
    if (!ok) *what += " rows";
    for (int B : Bs) if (run_mv(a, x, B) != run_mv(b, x, B)) { ok = false; *what += strf(" mv%d", B); }
    if (b.rows > 5) { gpu::Mat va = a, vb = b; va.rows = vb.rows = b.rows - 3; if (run_mv(va, x, 1) != run_mv(vb, x, 1)) { ok = false; *what += " view"; } }
    if (gemm) {
        const size_t n = (size_t)320 * b.rows;
        gpu::dptr y0 = gpu::alloc(n * 4), y1 = gpu::alloc(n * 4);
        gpu::gemm_range(a, 0, a.rows, x, a.cols, y0, a.rows, 320, gpu::GEMM_MV, 0.0f);
        gpu::gemm_range(o, 0, o.rows, x, o.cols, y1, o.rows, 320, gpu::GEMM_MV, 0.0f);
        if (gpu::download_vec<u32>(y0, n) != gpu::download_vec<u32>(y1, n)) { ok = false; *what += " gemm"; }
        gpu::release(y0); gpu::release(y1);
    }
    gpu::mix11_forget(buf); gpu::release(buf); gpu::release(x);
    return ok;
}
static void one(const char* tag, const HostMat& h, bool fits, bool gemm = false) {
    gpu::Mat a = gpu::mat_upload(h), b = gpu::mat_upload(h);
    if (!gpu::mat_is_p12(a)) { check(false, strf("%s: not packed to 12 bits", tag)); return; }
    std::string why, what;
    const size_t v0 = gpu::mat_vram_bytes(b);
    const bool c = gpu::mix11_close(b, &why);
    bool ok = c == fits && gpu::mat_is_mix11(b) == fits && gpu::mat_is_p12(b);
    if (c) ok = same(a, b, {1, 2, 3, 4}, gemm, &what) && ok;
    else { gpu::dptr x = make_x(h.cols, 1); ok = ok && gpu::mat_vram_bytes(b) == v0 && run_mv(a, x, 1) == run_mv(b, x, 1); gpu::release(x); }
    check(ok, strf("%-44s %5d x %4d  %s%s%s", tag, h.rows, h.cols, c ? strf("%.3f bits", 8.0 * (double)gpu::mat_vram_bytes(b) / h.rows / h.cols).c_str() : ("refused: " + why).c_str(),
                   what.empty() ? "" : "  DIFFERENT:", what.c_str()));
    if (c) { gpu::mix11_reopen(b); check(!gpu::mat_is_mix11(b) && gpu::mat_vram_bytes(b) == v0 && gpu::download_vec<u8>(a.w, v0 / 2) == gpu::download_vec<u8>(b.w, v0 / 2), strf("%s: opened again in place", tag)); }
    gpu::mat_release(a); gpu::mat_release(b);
}

static void synthetic() {
    for (int c : {1024, 2048, 3072, 4096}) for (int r : {1, 7, 33, 600}) one("gaussian", gauss(r, c, (u64)(r * 10 + c)), true, r == 600 && c == 3072);
    one("gaussian, 1536 columns", gauss(64, 1536, 3), false);
    { HostMat m = gauss(300, 3072, 5); u16* w = row(m, 0); Rng r{9};      // zeros, subnormals, inf, NaN, far weights, blocks without a regular weight
      for (int i = 0; i < 300 * 3072; i++) { const double u = r.uni(); if (u < 0.002) w[i] = (u16)(u < 0.0005 ? 0 : u < 0.001 ? 0x8003 : u < 0.0012 ? 0x7F80 : u < 0.0014 ? 0x7FC1 : ex(40)); }
      for (int b : {0, 31, 32, 95}) for (int k = 0; k < 32; k++) { row(m, 7)[32 * b + k] = 0; row(m, 299)[32 * b + k] = 0; }
      for (int k = 0; k < 1024; k++) row(m, 8)[1024 + k] = 0;              // a whole group
      one("exceptions, empty blocks, an empty group", m, false);           // (an empty block has 32 escapes)
      one("the same, blocks of at most 16", [&] { HostMat q = gauss(300, 3072, 5); u16* z = row(q, 0); for (int i = 0; i < 300 * 3072; i += 97) z[i] = (u16)(i % 3 ? 0 : 0x7FC1); return q; }(), true, true); }
    auto flat = [](int rows) { HostMat m = gauss(rows, 3072, 1); for (int r = 0; r < rows; r++) for (int c = 0; c < 3072; c++) row(m, r)[c] = ex(120 - (c % 7), c & 127, r & 1); return m; };
    one("no escape at all", flat(40), true);
    { HostMat m = flat(40); for (int k = 0; k < 16; k++) row(m, 39)[3040 + 2 * k] = ex(120 - 7 - k % 8); one("16 escapes in the last block", m, true);
      row(m, 39)[3041] = ex(110); one("17 escapes in the last block", m, false); }
    { HostMat m = flat(40); for (int g = 0; g < 3; g++) for (int b = 0; b < 12; b++) for (int k = 0; k < 16; k++) row(m, 11)[1024 * g + 32 * (2 * b + 7) + k] = ex(113 - (k + b) % 8); one("a pool of 192 entries", m, true);
      for (int k = 0; k < 16; k++) row(m, 11)[k] = ex(112); one("a pool of 208 entries", m, false); }
    { HostMat m = flat(40); for (int k = 0; k < 32; k++) row(m, 3)[2048 + 32 * 9 + k] = ex(105 - k % 7); one("exponent offset 15", m, true);
      for (int k = 0; k < 32; k++) row(m, 3)[2048 + 32 * 9 + k] = ex(104 - k % 7); one("exponent offset 16", m, false); }
    { HostMat m = flat(40); for (int k = 0; k < 32; k++) { row(m, 3)[k] = ex(254 - k % 8); row(m, 4)[k] = ex(1 + k % 3); } for (int b = 1; b < 32; b++) for (int k = 0; k < 32; k++) { row(m, 3)[32 * b + k] = ex(240 - k % 8); row(m, 4)[32 * b + k] = ex(1 + k % 8); } one("exponents 254 and 1", m, true); }
    const HostMat h = gauss(200, 3072, 77);
    for (int f = 1; f <= 5; f++) {
        gpu::Mat b = gpu::mat_upload(h);
        gpu::mix11_tune.fault = f;
        const bool c = gpu::mix11_close(b);
        gpu::mix11_tune.fault = 0;
        check(!c && !gpu::mat_is_mix11(b), strf("fault %d is found by the check, the matrix stays at 12 bits", f));
        gpu::mat_release(b);
    }
}

static HostMat mixer(const Checkpoint& ck, int b) { BlockHost hb = load_block(ck, b); return concat_rows({&hb.gdp.wqkvg, &hb.gdp.wdb}); }
static void real(const char* dir) {
    Checkpoint ck = Checkpoint::open(dir);
    double bits = 0; int n = 0; gpu::dptr x = make_x(2 * ck.cfg.dim, 3);
    for (int b = 0; b < ck.cfg.n_blocks; b++) {
        if (ck.cfg.blocks[(size_t)b].mixer != 'M') continue;
        const HostMat h = mixer(ck, b);
        gpu::Mat m = gpu::mat_upload(h);
        const auto y1 = run_mv(m, x, 1), y2 = run_mv(m, x, 2);
        std::string why;
        const double s0 = gpu::mix11_stats().sec;
        const bool c = gpu::mix11_close(m, &why);
        const double ms = 1e3 * (gpu::mix11_stats().sec - s0), bt = 8.0 * (double)gpu::mat_vram_bytes(m) / h.rows / h.cols;
        const bool ok = c && run_mv(m, x, 1) == y1 && run_mv(m, x, 2) == y2;
        check(ok, strf("block %2d mixer %d x %d: %.3f bits, converted in %.1f ms %s", b, h.rows, h.cols, bt, ms, why.c_str()));
        bits += bt; n++;
        gpu::mat_release(m);
    }
    const gpu::Mix11Stats s = gpu::mix11_stats();
    printf("%d matrices, mean %.3f bits, %.1f MB less, largest pool %d, most escapes in a block %d, largest offset %d, conversion %.3f s in all\n", n, bits / n,
           (double)(s.bytes12 - s.bytes11) / 1e6, s.max_pool, s.max_block, s.max_off, s.sec);
}

static double med(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
static void bench(const char* dir, int reps) {
    Checkpoint ck = Checkpoint::open(dir);
    const int bl[3] = {8, 19, 30};
    gpu::Mat a[3], b[3], gd[3], wo[3];
    for (int i = 0; i < 3; i++) {
        BlockHost hb = load_block(ck, bl[i]);
        const HostMat h = concat_rows({&hb.gdp.wqkvg, &hb.gdp.wdb});
        a[i] = gpu::mat_upload(h); b[i] = gpu::mat_upload(h); gpu::mix11_close(b[i]);
        gd[i] = gpu::mat_upload(hb.moe.gate_down); wo[i] = gpu::mat_upload(hb.gdp.wo);
    }
    const int n = ck.cfg.dim, E = gd[0].rows;
    gpu::dptr x = make_x(4 * n, 3), y = gpu::alloc((size_t)4 * a[0].rows * 4), z = gpu::alloc((size_t)4 * 65536), hd = 0, fd = 0, xo = make_x(4 * wo[0].cols, 4);
    gpu::alloc_mapped((size_t)4 * E * 4, &hd); gpu::alloc_mapped(64, &fd);
    gpu::Event e0 = gpu::event_create(false, true), e1 = gpu::event_create(false, true);
    {
        gpu::dptr buf = gpu::alloc(gpu::mix11_open_bytes(b[0]));
        std::vector<double> to;
        for (int r = 0; r < 24; r++) { gpu::mix11_open(b[r % 3], buf); gpu::record(e0); gpu::mix11_open(b[(r + 1) % 3], buf); gpu::record(e1); gpu::event_wait(e1); to.push_back(1e3 * (double)gpu::event_ms(e0, e1)); }
        printf("BENCH opening one matrix to its 12-bit rows: %.1f us\n", med(to));
        gpu::mix11_forget(buf); gpu::release(buf);
    }
    struct C { std::string name; int B, form, rows, mb; };      // mb -1: products alone; else the chain with mb MB read ahead
    std::vector<C> cs;
    for (int B = 1; B <= 4; B++)
        for (int mb : {-1, 8, 24}) {
            if (B > 1 && mb == 8) continue;
            cs.push_back({"12 bits", B, 0, 0, mb});
            for (int r : {4, 8, 16, 32, 64}) if (B > 1 || r <= 8) cs.push_back({strf("11 bits, %d rows", r), B, 1, r, mb});
        }
    std::vector<std::vector<double>> t(cs.size());
    u32 seq = 0; Rng rg{5};
    for (int rep = 0; rep <= reps; rep++) {
        std::vector<size_t> o(cs.size());
        for (size_t i = 0; i < o.size(); i++) o[i] = i;
        for (size_t i = o.size(); i > 1; i--) std::swap(o[i - 1], o[(size_t)(rg.next() % i)]);
        for (size_t q : o) {
            const C& c = cs[q];
            if (c.form) gpu::mix11_tune.rows[c.B] = c.rows;
            gpu::Mat* W = c.form ? b : a;
            for (int k = 0; k < 12; k++) {
                if (k == 3) gpu::record(e0);                    // three products first: the L2 holds other weights
                const int i = k % 3;
                if (c.mb >= 0) { gpu::mv(gd[i], x, z, c.B); gpu::run_ahead_mat(W[i], (size_t)c.mb << 20); gpu::to_host(z, hd, c.B * E, fd, ++seq); }
                gpu::mv(W[i], x, y, c.B);
                if (c.mb >= 0) gpu::mv(wo[i], xo, z, c.B);
            }
            gpu::record(e1); gpu::event_wait(e1);
            if (rep) t[q].push_back(1e3 * (double)gpu::event_ms(e0, e1) / 9);
        }
    }
    size_t base = 0;
    for (size_t q = 0; q < cs.size(); q++) {
        if (!cs[q].form) base = q;
        std::vector<double> d; for (size_t i = 0; i < t[q].size(); i++) d.push_back(t[q][i] - t[base][i]);
        std::sort(d.begin(), d.end());
        printf("BENCH B=%d %-22s %-26s %7.2f us  %+6.2f [%+.2f %+.2f]  %s\n", cs[q].B, cs[q].mb < 0 ? "alone" : strf("chain, %d MB ahead", cs[q].mb).c_str(), cs[q].name.c_str(), med(t[q]), d[d.size() / 2],
               d[d.size() / 4], d[d.size() * 3 / 4], cs[q].form ? [&] { gpu::mix11_tune.rows[cs[q].B] = cs[q].rows; return strf("%d registers", gpu::mix11_kernel(cs[q].B).regs); }().c_str() : "");
    }
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 1 << 12);
    gpu::init();
    gpu::linear_set_pack12(true);
    if (argc > 1 && !strcmp(argv[1], "--refuse")) {          // child: gemm_range must not read the 11-bit rows
        gpu::linear_tune.p12_min_weights = 0;
        gpu::Mat m = gpu::mat_upload(gauss(300, 3072, 1)); gpu::mix11_close(m);
        gpu::dptr x = make_x(4 * 3072, 1), y = gpu::alloc(300 * 16);
        gpu::gemm_range(m, 0, 300, x, 3072, y, 300, 4, gpu::GEMM_MV, 0.0f);
        printf("not refused\n");
        return 0;
    }
    if (argc > 2 && !strcmp(argv[1], "--bench")) { bench(argv[2], argc > 3 ? atoi(argv[3]) : 15); return 0; }
    if (argc > 2 && !strcmp(argv[1], "--real")) real(argv[2]);
    else {
        gpu::linear_tune.p12_min_weights = 0; gpu::linear_tune.p12_max_exc = 1.0;
        synthetic();
        const int rc = system(strf("\"\"%s\" --refuse >nul 2>nul\"", argv[0]).c_str());
        check(rc != 0, strf("gemm_range refuses the 11-bit rows (exit %d)", rc));
    }
    printf("t_mix11: %d checks, %d failed\nALL: %s\n", checks, fails, fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
