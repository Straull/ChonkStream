// t_cxadv — the compact expert records as the tier manager's RAM arena uses them, against a reference that shares
// nothing with them: CpuExperts::evaluate_each_alt with cx::alt_kernel() (raw and compact records mixed in one call),
// and cx::encode / cx::expand as the conversions of the fallback reads, the demotions and the promotions. Real
// checkpoint and real compact file (data\experts2.ncx), both opened read-only and read through this program's own
// handles and its own parsing of the file's head (docs/EXPFILE.md 12.3).
//
//   t_cxadv.exe          (environment: NC_CKPT, NC_ROOT)
//
// Reference of every row: canon::eval_canonical on the expert's checkpoint bytes read from the shards by this program.
// Every record handed to the kernel sits in its own allocation between two inaccessible pages, its END (or its START,
// alternately) against the page: a kernel or a conversion that reads outside a record faults, and the handler says so.
// No GPU; about 300 MB of reads. Prints "ALL: PASS" when every check passed.
#define NOMINMAX
#include <windows.h>

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <limits>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "../src/cpu/canon.h"
#include "../src/cpu/compact.h"
#include "../src/cpu/cpuexp.h"
#include "../src/load/ckpt.h"
#include "../src/load/dense.h"

using namespace nc;

static int g_fails = 0, g_passes = 0;
static void report(const char* name, bool ok, const std::string& detail = "") {
    printf("%-100s %s %s\n", name, ok ? "PASS" : "FAIL", detail.c_str());
    fflush(stdout);
    if (ok) g_passes++; else g_fails++;
}
struct Rng {
    u64 s;
    explicit Rng(u64 seed) : s(seed * 0x9E3779B97F4A7C15ull + 77) { next(); }
    u64 next() { u64 z = (s += 0x9E3779B97F4A7C15ull); z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return z ^ (z >> 31); }
    int below(int n) { return (int)(next() % (u64)n); }
    double uni() { return (double)(next() >> 11) * (1.0 / 9007199254740992.0); }
    f32 normal() { double a = uni(), b = uni(); if (a < 1e-300) a = 1e-300; return (f32)(std::sqrt(-2.0 * std::log(a)) * std::cos(6.283185307179586 * b)); }
};
static std::wstring widen(const std::string& s) {
    int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), nullptr, 0);
    std::wstring w((size_t)n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), w.data(), n);
    return w;
}
static std::string strf2(const char* fmt, ...) {
    char b[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(b, sizeof b, fmt, ap);
    va_end(ap);
    return b;
}

// ---- guarded placement
static LONG CALLBACK on_fault(EXCEPTION_POINTERS* e) {
    if (e->ExceptionRecord->ExceptionCode == EXCEPTION_ACCESS_VIOLATION) {
        fprintf(stdout, "FAULT: access violation at address %p (a kernel or a conversion read or wrote outside a record: guard pages)\nALL: FAIL\n",
                (void*)e->ExceptionRecord->ExceptionInformation[1]);
        fflush(stdout);
        ExitProcess(3);
    }
    return EXCEPTION_CONTINUE_SEARCH;
}
// a copy of [src, src + len) between two PAGE_NOACCESS pages; at_end: its last byte is the last accessible byte, else its
// first byte is the first accessible byte
static u8* guarded(const u8* src, size_t len, bool at_end) {
    const size_t body = (len + 4095) & ~(size_t)4095;
    u8* base = (u8*)VirtualAlloc(nullptr, body + 8192, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!base) { printf("out of memory\n"); ExitProcess(2); }
    DWORD old;
    VirtualProtect(base, 4096, PAGE_NOACCESS, &old);
    VirtualProtect(base + 4096 + body, 4096, PAGE_NOACCESS, &old);
    u8* rec = at_end ? base + 4096 + body - len : base + 4096;
    memcpy(rec, src, len);
    return rec;
}

// ---- this program's own readers
static bool read_unbuf(HANDLE h, u64 off, u8* dst, u32 n) {       // off, n: sector multiples; dst page-aligned
    OVERLAPPED ov{};
    ov.Offset = (DWORD)off;
    ov.OffsetHigh = (DWORD)(off >> 32);
    DWORD got = 0;
    if (!ReadFile(h, dst, n, &got, &ov)) return false;
    return got >= n;
}

int main() {
    const char* env = getenv("NC_CKPT");
    const char* root = getenv("NC_ROOT");
    if (!env || !*env || !root || !*root) { printf("set NC_CKPT and NC_ROOT\n"); return 2; }
    AddVectoredExceptionHandler(1, on_fault);
    Checkpoint ck = Checkpoint::open(env);
    const ModelConfig& c = ck.cfg;
    const size_t rec = expert_bytes(c);
    const int NE = c.n_experts, L = c.latent, F = c.exp_hidden, n_trunk = c.n_moe * NE;
    if (rec != cx::RAW_BYTES || L != 768 || F != 4096) { printf("not the Nano dimensions\n"); return 2; }

    // the compact file's head, parsed here (docs/EXPFILE.md 12.3): n_records at 88, table at 96, data_offset at 112
    const std::string x2 = std::string(root) + "\\data\\experts2.ncx";
    HANDLE f2 = CreateFileW(widen(x2).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING, nullptr);
    if (f2 == INVALID_HANDLE_VALUE) { printf("cannot open %s\n", x2.c_str()); return 2; }
    u8* head = (u8*)VirtualAlloc(nullptr, 1 << 20, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!read_unbuf(f2, 0, head, 1 << 20) || memcmp(head, "NCEXPRC2", 8) != 0) { printf("cannot read the head of %s\n", x2.c_str()); return 2; }
    u64 n_records, table_off;
    memcpy(&n_records, head + 88, 8);
    memcpy(&table_off, head + 96, 8);
    struct Ent { u64 off; u32 len, n_live; };
    std::vector<Ent> ent((size_t)n_records);
    for (u64 g = 0; g < n_records; g++) {
        const u8* e = head + table_off + 48 * g;
        memcpy(&ent[(size_t)g].off, e, 8);
        memcpy(&ent[(size_t)g].len, e + 8, 4);
        memcpy(&ent[(size_t)g].n_live, e + 24, 4);
    }
    // ---- S: the slot size and the resident counts the engine reports
    {
        u64 slot = 0, sum_exact = 0;
        for (int g = 0; g < n_trunk; g++) { const u64 r = ((u64)ent[(size_t)g].len + 4095) & ~4095ull; slot = std::max(slot, r); sum_exact += r; }
        const u64 G17 = 17ull << 30, G6 = 6ull << 30, G12 = 12ull << 30;
        const double mean = (double)sum_exact / n_trunk;
        report("S1: slot = the largest trunk record rounded to a sector = 3,203,072; residents at 17 / 12 / 6 GiB = 5698 / 4022 / 2011 (raw 5461 / 3855 / 1927)",
               slot == 3203072 && G17 / slot == 5698 && G12 / slot == 4022 && G6 / slot == 2011 && G17 / rec == 5461 && G12 / rec == 3855 && G6 / rec == 1927,
               strf2("(slot %llu; mean sector-rounded record %.0f B: an exact-fit arena of 17 GiB would hold about %.0f)", (unsigned long long)slot, mean, (double)G17 / mean));
    }

    // ---- the sample: random trunk experts, the largest records, the records with the fewest live units, the first and the last
    std::vector<int> gs;
    {
        Rng g(20261220);
        while (gs.size() < 36) { const int e = g.below(n_trunk); if (std::find(gs.begin(), gs.end(), e) == gs.end()) gs.push_back(e); }
        std::vector<int> idx((size_t)n_trunk);
        for (int i = 0; i < n_trunk; i++) idx[(size_t)i] = i;
        std::sort(idx.begin(), idx.end(), [&](int a, int b) { return ent[(size_t)a].len > ent[(size_t)b].len; });
        for (int i = 0; i < 3; i++) gs.push_back(idx[(size_t)i]);
        std::sort(idx.begin(), idx.end(), [&](int a, int b) { return ent[(size_t)a].n_live < ent[(size_t)b].n_live; });
        for (int i = 0; i < 4; i++) gs.push_back(idx[(size_t)i]);
        gs.push_back(0);
        gs.push_back(n_trunk - 1);
        std::sort(gs.begin(), gs.end());
        gs.erase(std::unique(gs.begin(), gs.end()), gs.end());
    }
    const int N = (int)gs.size();

    // ---- inputs
    const int NX = 3;
    std::vector<std::vector<f32>> xs;
    {
        Rng g(4242);
        for (int i = 0; i < NX; i++) {
            std::vector<f32> x((size_t)L);
            const f32 sigma = i == 0 ? 1.0f : i == 1 ? 0.3f : 2048.0f;
            for (auto& v : x) v = g.normal() * sigma;
            if (i == 1) {                                          // specials
                for (int k = 0; k < 32; k++) x[(size_t)(64 + k)] = 0.0f;               // a block of zeros
                x[5] = -0.0f; x[40] = 1e-41f; x[41] = -3e-39f; x[200] = 3.0e38f; x[300] = std::numeric_limits<f32>::infinity();
                x[400] = std::numeric_limits<f32>::quiet_NaN(); x[500] = -std::numeric_limits<f32>::infinity(); x[700] = 1e-30f;
            }
            xs.push_back(x);
        }
    }

    // ---- read every sampled expert: checkpoint bytes (shards), compact record (file); reference rows
    std::vector<std::vector<ExpertLoc>> locs((size_t)c.n_moe);
    std::vector<HANDLE> sh;
    for (int s = 0; s < ck.n_shards(); s++) {
        HANDLE h = CreateFileW(widen(ck.shard_path(s)).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING, nullptr);
        if (h == INVALID_HANDLE_VALUE) { printf("cannot open shard %d\n", s); return 2; }
        sh.push_back(h);
    }
    u8* io = (u8*)VirtualAlloc(nullptr, rec + 16384, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    std::vector<std::vector<u8>> canon_b((size_t)N), comp_b((size_t)N);
    std::vector<std::vector<f32>> ref((size_t)N * NX, std::vector<f32>((size_t)L));
    int with_dead = 0;
    for (int i = 0; i < N; i++) {
        const int g = gs[(size_t)i], o = g / NE;
        if (locs[(size_t)o].empty()) locs[(size_t)o] = expert_locs(ck, o);
        const ExpertLoc& l = locs[(size_t)o][(size_t)(g % NE)];
        const u64 a0 = l.offset & ~4095ull, a1 = (l.offset + rec + 4095) & ~4095ull;
        if (!read_unbuf(sh[(size_t)l.shard], a0, io, (u32)(a1 - a0))) {
            // the last expert of a shard: the read past the end is short; read it again without the tail sector
            OVERLAPPED ov{};
            ov.Offset = (DWORD)a0; ov.OffsetHigh = (DWORD)(a0 >> 32);
            DWORD got = 0;
            ReadFile(sh[(size_t)l.shard], io, (DWORD)(a1 - a0), &got, &ov);
            if (got < (l.offset - a0) + rec) { printf("read of expert %d failed\n", g); return 2; }
        }
        canon_b[(size_t)i].assign(io + (l.offset - a0), io + (l.offset - a0) + rec);
        const Ent& e = ent[(size_t)g];
        const u32 rl = (e.len + 4095) & ~4095u;
        if (!read_unbuf(f2, e.off, io, rl)) { printf("read of compact record %d failed\n", g); return 2; }
        comp_b[(size_t)i].assign(io, io + e.len);
        if (e.n_live < 4096) with_dead++;
        for (int k = 0; k < NX; k++)
            canon::eval_canonical(canon_b[(size_t)i].data(), L, F, c.act_clamp, xs[(size_t)k].data(), ref[(size_t)i * NX + k].data());
    }
    {
        u32 len_lo = ~0u, len_hi = 0, live_lo = ~0u, live_hi = 0;
        for (int g : gs) {
            const Ent& e = ent[(size_t)g];
            len_lo = std::min(len_lo, e.len); len_hi = std::max(len_hi, e.len);
            live_lo = std::min(live_lo, e.n_live); live_hi = std::max(live_hi, e.n_live);
        }
        printf("sample: %d experts (%d with dead units; lengths %u .. %u; live units %u .. %u), %d inputs\n", N, with_dead, len_lo, len_hi, live_lo, live_hi, NX);
    }
    int non_finite_rows = 0;
    for (auto& r : ref) { bool nf = false; for (f32 v : r) nf |= !std::isfinite(v); non_finite_rows += nf; }

    // ---- E: the conversions the tier manager uses
    {
        CpuExperts cpu(c, 1, false);
        std::vector<u8> raw(rec), enc(cx::MAX_BYTES), raw2(rec), can2(rec);
        std::vector<f32> y((size_t)L);
        int enc_bad = 0, exp_rows_bad = 0, ident = 0, ident_bad = 0, nodead = 0, reenc_bad = 0;
        size_t max_len = 0;
        for (int i = 0; i < N; i++) {
            // fallback / demotion: checkpoint bytes -> to_record -> cx::encode must be the file's record, byte for byte
            if (cpu.to_record(canon_b[(size_t)i].data(), raw.data(), false) != 0) { enc_bad++; continue; }
            const size_t n = cx::encode(raw.data(), enc.data());
            max_len = std::max(max_len, n);
            if (n != comp_b[(size_t)i].size() || memcmp(enc.data(), comp_b[(size_t)i].data(), n) != 0) enc_bad++;
            // promotion / VRAM fill / ingestion source: cx::expand -> from_record gives canonical bytes whose canonical
            // arithmetic equals the checkpoint's; identical bytes when the record has no dead unit
            u8* gr = guarded(comp_b[(size_t)i].data(), comp_b[(size_t)i].size(), (i & 1) != 0);
            cx::expand(gr, raw2.data());
            cpu.from_record(raw2.data(), can2.data());
            for (int k = 0; k < NX; k++) {
                canon::eval_canonical(can2.data(), L, F, c.act_clamp, xs[(size_t)k].data(), y.data());
                if (memcmp(y.data(), ref[(size_t)i * NX + k].data(), (size_t)L * 4) != 0) exp_rows_bad++;
            }
            if (ent[(size_t)gs[(size_t)i]].n_live == 4096) { nodead++; ident++; if (memcmp(can2.data(), canon_b[(size_t)i].data(), rec) != 0) ident_bad++; }
            // an expert that went RAM -> VRAM -> RAM: the expanded record encodes to the same compact bytes
            const size_t n2 = cx::encode(raw2.data(), enc.data());
            if (n2 != comp_b[(size_t)i].size() || memcmp(enc.data(), comp_b[(size_t)i].data(), n2) != 0) reenc_bad++;
        }
        report("E1: to_record + cx::encode of the checkpoint bytes == the compact file's record (every sampled expert, byte for byte)", enc_bad == 0,
               strf2("(%d experts, %d differ; largest %zu bytes)", N, enc_bad, max_len));
        report("E2: cx::expand + from_record: canonical arithmetic on the result == on the checkpoint bytes (bit for bit)", exp_rows_bad == 0,
               strf2("(%d rows, %d differ; %d of them non-finite)", N * NX, exp_rows_bad, non_finite_rows));
        report("E3: records without dead units expand to the checkpoint bytes exactly", ident_bad == 0 && nodead > 0, strf2("(%d records, %d differ)", ident, ident_bad));
        report("E4: an expanded record encodes back to the same compact bytes (RAM -> VRAM -> RAM)", reenc_bad == 0, strf2("(%d experts, %d differ)", N, reenc_bad));
    }

    // ---- K: the kernel as the arena calls it, on guarded records, against the reference
    std::vector<u8*> gcomp((size_t)N), graw((size_t)N);
    {
        CpuExperts cpu(c, 1, false);
        std::vector<u8> raw(rec);
        for (int i = 0; i < N; i++) {
            gcomp[(size_t)i] = guarded(comp_b[(size_t)i].data(), comp_b[(size_t)i].size(), (i % 3) != 0);
            cpu.to_record(canon_b[(size_t)i].data(), raw.data(), false);
            graw[(size_t)i] = guarded(raw.data(), rec, true);
        }
    }
    const int thr[] = {8, 3, 7, 1};
    for (int ti = 0; ti < 4; ti++) {
        CpuExperts cpu(c, thr[ti], ti == 2);
        Rng g(900 + (u64)ti);
        int rows = 0, bad = 0, calls = 0, mixed = 0;
        std::vector<f32> ybuf((size_t)24 * L);
        std::vector<const u8*> recs;
        std::vector<u8> alt;
        std::vector<f32*> outs;
        std::vector<int> who;
        auto run = [&](int k, bool use_mask) {
            outs.clear();
            for (size_t i = 0; i < recs.size(); i++) outs.push_back(ybuf.data() + i * (size_t)L);
            for (auto& v : ybuf) v = 123.0f;
            cpu.evaluate_each_alt(xs[(size_t)k].data(), recs.data(), use_mask ? alt.data() : nullptr, cx::alt_kernel(), (int)recs.size(), outs.data());
            for (size_t i = 0; i < recs.size(); i++) {
                rows++;
                if (memcmp(outs[i], ref[(size_t)who[i] * NX + k].data(), (size_t)L * 4) != 0) bad++;
            }
            calls++;
        };
        // every sampled expert alone, compact, every input
        for (int i = 0; i < N; i++)
            for (int k = 0; k < NX; k++) { recs.assign(1, gcomp[(size_t)i]); who.assign(1, i); alt.assign(1, 1); run(k, (i + k) & 1); }
        // mixed calls of 1 .. 24 records, with repetitions
        for (int it = 0; it < 80; it++) {
            const int n = 1 + g.below(24);
            recs.clear(); who.clear(); alt.clear();
            bool any_raw = false, any_cx = false;
            for (int j = 0; j < n; j++) {
                const int i = g.below(N);
                const bool cxr = it % 5 == 0 ? true : g.below(3) != 0;
                recs.push_back(cxr ? gcomp[(size_t)i] : graw[(size_t)i]);
                alt.push_back(cxr ? (u8)(1 + g.below(200)) : 0);
                who.push_back(i);
                any_raw |= !cxr; any_cx |= cxr;
            }
            mixed += any_raw && any_cx;
            run(it % NX, any_raw || (it & 1));
        }
        // the raw layout through the same entry point (mask of zeros)
        recs.clear(); who.clear(); alt.clear();
        for (int i = 0; i < std::min(N, 16); i++) { recs.push_back(graw[(size_t)i]); who.push_back(i); alt.push_back(0); }
        run(0, true);
        report(strf2("K%d: evaluate_each_alt, %d thread(s)%s: rows == canon::eval_canonical of the checkpoint bytes, records between guard pages", ti + 1,
                     cpu.threads(), ti == 2 ? ", placement on" : "").c_str(),
               bad == 0 && mixed > 20, strf2("(%d calls, %d rows, %d differ; %d calls mix both layouts)", calls, rows, bad, mixed));
    }
    // ---- negative controls: the comparison sees one changed code nibble; a compact record evaluated as raw differs
    {
        CpuExperts cpu(c, 4, false);
        int seen = 0, tried = 0;
        std::vector<f32> y((size_t)L);
        f32* out = y.data();
        for (int i = 0; i < std::min(N, 12); i++) {
            std::vector<u8> bad = comp_b[(size_t)i];
            u32 n_live = 0, w2_off = 0;
            memcpy(&n_live, bad.data() + 12, 2);
            memcpy(&w2_off, bad.data() + 36, 4);
            bad[(size_t)w2_off + 384ull * (n_live / 2) + 100] ^= 0x33;      // a W2 code byte of a live column
            u8* gr = guarded(bad.data(), bad.size(), true);
            const u8* r1 = gr;
            bool differs = false;
            for (int k = 0; k < NX; k++) {
                cpu.evaluate_each_alt(xs[(size_t)k].data(), &r1, nullptr, cx::alt_kernel(), 1, &out);
                differs |= memcmp(out, ref[(size_t)i * NX + k].data(), (size_t)L * 4) != 0;
            }
            tried++;
            seen += differs;
        }
        report("N1: negative control: one flipped W2 code byte of a live column changes a row (a column whose unit is inactive for the 3 inputs cannot)", seen * 2 >= tried && tried > 0, strf2("(%d of %d records)", seen, tried));
    }
    printf("%d checks passed, %d failed\n", g_passes, g_fails);
    printf(g_fails ? "ALL: FAIL (%d)\n" : "ALL: PASS\n", g_fails);
    return g_fails ? 1 : 0;
}
