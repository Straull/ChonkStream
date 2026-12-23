// t_cxcanon.cpp - cx::to_canonical (compact record -> checkpoint bytes in one pass) against cx::expand followed by
// ek::unconvert_expert, byte for byte, for every way of writing the output.
//   t_cxcanon                        synthetic records: every palette width, short and full groups, dead units and tasks
//   t_cxcanon --real FILE            every record of a compact expert file (45 GB of reads), 4 threads
//   t_cxcanon --encode FILE          every record again from its checkpoint bytes (to_record + cx::encode): the bytes of the file
//   t_cxcanon --benchenc FILE [THREADS] milliseconds per record of that
//   t_cxcanon --bench FILE [THREADS] milliseconds per record with THREADS (4) copies at once, records and destinations cold
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <atomic>
#include <cstdio>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "../src/load/config.h"
#include "../src/common/cpudispatch.h"
#include "../src/cpu/compact.h"
#include "../src/cpu/compact_avx512.h"
#include "../src/cpu/cpuexp_avx512.h"
#include "../src/cpu/expert_kernel.h"
#include "../src/expfile/expfile2.h"

using namespace nc;

namespace {
constexpr size_t REC = ek::RECORD_BYTES;
int bad = 0, done = 0;
void check(bool ok, const std::string& what) { done++; bad += !ok; printf("%s  %s\n", ok ? "ok  " : "FAIL", what.c_str()); fflush(stdout); }
u8* big(size_t n) { u8* p = (u8*)VirtualAlloc(nullptr, n, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE); if (!p) die("out of memory (%zu bytes)", n); return p; }
void old_way(const u8* c, u8* raw, u8* out) {
    cx::expand(c, raw);
    ek::unconvert_expert(raw, {out, out + ek::CANON_W1_NIB, out + ek::CANON_W1_NIB + ek::CANON_W1_SCALE, out + ek::CANON_W1_NIB + ek::CANON_W1_SCALE + ek::CANON_W2_NIB});
}
// cx::encode (the vector form with AVX-512) against its scalar form
bool enc_equal(const u8* raw, u8* a, u8* b) {
    std::vector<u8> dead((size_t)ek::NH);
    cx::dead_units(raw, dead.data());
    cx::Info ia, ib;
    memset(a, 0xEE, 4 << 20);
    memset(b, 0xEE, 4 << 20);
    const size_t na = cx::encode(raw, a, &ia), nb = cx::encode(raw, b, &ib, dead.data());
    return na == nb && !memcmp(a, b, na) && ia.n_live == ib.n_live && ia.n_dead == ib.n_dead && ia.w1_units == ib.w1_units && ia.w2_units == ib.w2_units &&
           !memcmp(ia.w1_w, ib.w1_w, sizeof ia.w1_w) && !memcmp(ia.w2_w, ib.w2_w, sizeof ia.w2_w) && ia.scale_bytes == ib.scale_bytes && ia.total == ib.total;
}
bool all_equal(const u8* c, u8* raw, u8* ref, u8* out) {
    old_way(c, raw, ref);
    bool ok = true;
    memset(out, 0xEE, REC + 128);
    cx::to_canonical(c, out + 64);
    ok = ok && !memcmp(out + 64, ref, REC) && out[63] == 0xEE && out[64 + REC] == 0xEE;
    if (cpu_use_avx512())
        for (int mode = 0; mode < 3; mode++) {
            const int off = mode == 0 ? 17 : 64;                    // (an address that streaming stores refuse)
            memset(out, 0xEE, REC + 128);
            cx::avx512::to_canonical(c, out + off, mode);
            ok = ok && !memcmp(out + off, ref, REC) && out[off - 1] == 0xEE && out[(size_t)off + REC] == 0xEE;
        }
    return ok;
}
struct Recs {
    HANDLE h;
    expfile2::Header hd;
    std::vector<expfile2::Entry> t;
    explicit Recs(const char* path) {
        h = CreateFileW(widen_path(path).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
        if (h == INVALID_HANDLE_VALUE) die("cannot open %s", path);
        u8* b = big(4 << 20);
        read(0, 4096, b);
        memcpy(&hd, b, sizeof hd);
        read(hd.table_offset, (u32)expfile2::round_sector(hd.n_records * sizeof(expfile2::Entry)), b);
        t.resize((size_t)hd.n_records);
        memcpy(t.data(), b, t.size() * sizeof t[0]);
        VirtualFree(b, 0, MEM_RELEASE);
    }
    void read(u64 off, u32 n, u8* dst) const {
        OVERLAPPED ov{};
        ov.Offset = (DWORD)off; ov.OffsetHigh = (DWORD)(off >> 32); ov.hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        DWORD got = 0;
        if (!ReadFile(h, dst, n, nullptr, &ov) && GetLastError() != ERROR_IO_PENDING) die("read failed");
        if (!GetOverlappedResult(h, &ov, &got, TRUE) || got != n) die("read failed");
        CloseHandle(ov.hEvent);
    }
};
double now() { LARGE_INTEGER c, f; QueryPerformanceCounter(&c); QueryPerformanceFrequency(&f); return (double)c.QuadPart / (double)f.QuadPart; }
}

int main(int argc, char** argv) {
    const std::string cmd = argc > 1 ? argv[1] : "";
    if (cmd == "--real" && argc > 2) {
        const Recs R(argv[2]);
        std::atomic<int> next{0}, wrong{0};
        std::vector<std::thread> th;
        const double t0 = now();
        for (int t = 0; t < 6; t++) th.emplace_back([&] {
            u8 *c = big(4 << 20), *raw = big(4 << 20), *ref = big(4 << 20), *out = big(4 << 20);
            for (int g; (g = next.fetch_add(1)) < (int)R.t.size();) {
                R.read(R.t[(size_t)g].offset, (u32)expfile2::round_sector(R.t[(size_t)g].length), c);
                old_way(c, raw, ref);
                cx::to_canonical(c, out);
                if (memcmp(ref, out, REC)) { wrong++; printf("record %d differs\n", g); }
            }
        });
        for (auto& t : th) t.join();
        check(wrong == 0, strf("%zu records of the file, %.0f s", R.t.size(), now() - t0));
    } else if (cmd == "--encode" && argc > 2) {
        const Recs R(argv[2]);
        std::atomic<int> next{0}, wrong{0};
        std::vector<std::thread> th;
        const double t0 = now();
        for (int t = 0; t < 6; t++) th.emplace_back([&] {
            u8 *c = big(4 << 20), *raw = big(4 << 20), *can = big(4 << 20), *out = big(4 << 20);
            for (int g; (g = next.fetch_add(1)) < (int)R.t.size();) {
                R.read(R.t[(size_t)g].offset, (u32)expfile2::round_sector(R.t[(size_t)g].length), c);
                cx::to_canonical(c, can);
                const size_t bad255 = convert_fast_avx512(can, raw, false);
                const size_t n = cx::encode(raw, out);
                if (bad255 || n != R.t[(size_t)g].length || memcmp(c, out, n)) { wrong++; printf("record %d differs\n", g); }
            }
        });
        for (auto& t : th) t.join();
        check(wrong == 0, strf("%zu records of the file encoded again, %.0f s", R.t.size(), now() - t0));
    } else if (cmd == "--benchenc" && argc > 2) {
        const int nt = argc > 3 ? atoi(argv[3]) : 3, nrec = 600, ndst = 192;
        const Recs R(argv[2]);
        u8 *src = big((size_t)nrec * REC), *dst = big((size_t)ndst * REC);
        std::atomic<int> next{0};
        std::vector<std::thread> th;
        for (int t = 0; t < 6; t++) th.emplace_back([&] {
            u8* c = big(4 << 20);
            for (int i; (i = next.fetch_add(1)) < nrec;) {
                R.read(R.t[(size_t)(i * 23)].offset, (u32)expfile2::round_sector(R.t[(size_t)(i * 23)].length), c);
                cx::to_canonical(c, src + (size_t)i * REC);
            }
        });
        for (auto& t : th) t.join();
        memset(dst, 1, (size_t)ndst * REC);
        for (int round = 0; round < 3; round++)
            for (int mode = 0; mode < 2; mode++) {
                next = 0;
                th.clear();
                std::vector<double> rec_s((size_t)nt), enc_s((size_t)nt), copy_s((size_t)nt);
                for (int t = 0; t < nt; t++) th.emplace_back([&, t] {
                    u8 *raw = big(4 << 20), *enc = big(4 << 20);
                    std::vector<u8> dead((size_t)ek::NH);
                    for (int i; (i = next.fetch_add(1)) < nrec;) {
                        const double a = now();
                        convert_fast_avx512(src + (size_t)i * REC, raw, false);
                        const double b = now();
                        if (!mode) cx::dead_units(raw, dead.data());
                        const size_t n = cx::encode(raw, enc, nullptr, mode ? nullptr : dead.data());
                        const double c = now();
                        if (mode) cx::avx512::copy_nt(dst + (size_t)(i % ndst) * REC, enc, n);
                        else memcpy(dst + (size_t)(i % ndst) * REC, enc, n);
                        rec_s[(size_t)t] += b - a; enc_s[(size_t)t] += c - b; copy_s[(size_t)t] += now() - c;
                    }
                });
                for (auto& t : th) t.join();
                double r = 0, e = 0, c = 0;
                for (int t = 0; t < nt; t++) { r += rec_s[(size_t)t]; e += enc_s[(size_t)t]; c += copy_s[(size_t)t]; }
                printf("%-8s %d at once: to_record %.3f + encode %.3f + copy %.3f ms per record\n", mode ? "vector" : "scalar", nt, 1e3 * r / nrec, 1e3 * e / nrec, 1e3 * c / nrec);
                fflush(stdout);
            }
        return 0;
    } else if (cmd == "--bench" && argc > 2) {
        const int nt = argc > 3 ? atoi(argv[3]) : 4, nrec = 900, ndst = 192;
        const Recs R(argv[2]);
        std::vector<u8*> src;
        u8* mem = big((size_t)nrec * (3203072 + 4096));
        std::atomic<int> next{0};
        std::vector<std::thread> th;
        for (int i = 0; i < nrec; i++) src.push_back(mem + (size_t)i * 3203072);
        for (int t = 0; t < 6; t++) th.emplace_back([&] { for (int i; (i = next.fetch_add(1)) < nrec;) R.read(R.t[(size_t)(i * 15)].offset, (u32)expfile2::round_sector(R.t[(size_t)(i * 15)].length), src[(size_t)i]); });
        for (auto& t : th) t.join();
        u8* dst = big((size_t)ndst * REC);
        memset(dst, 1, (size_t)ndst * REC);
        for (int round = 0; round < 3; round++)
            for (int mode = -1; mode < 3; mode++) {
                next = 0;
                th.clear();
                std::vector<double> busy((size_t)nt);
                const double t0 = now();
                for (int t = 0; t < nt; t++) th.emplace_back([&, t] {
                    u8* raw = big(4 << 20);
                    memset(raw, 0, REC);
                    const double a = now();
                    for (int i; (i = next.fetch_add(1)) < nrec;) {
                        u8* d = dst + (size_t)(i % ndst) * REC;
                        if (mode < 0) { cx::expand(src[(size_t)i], raw); unconvert_fast_avx512(raw, d); }
                        else cx::avx512::to_canonical(src[(size_t)i], d, mode);
                    }
                    busy[(size_t)t] = now() - a;
                    VirtualFree(raw, 0, MEM_RELEASE);
                });
                for (auto& t : th) t.join();
                double b = 0;
                for (double x : busy) b += x;
                static const char* const name[4] = {"expand + from_record", "direct, plain stores", "direct, streaming", "direct, streaming, 512-byte tiles"};
                printf("%-34s %d copies at once: %.3f ms per record, %.1f GB/s written in all\n", name[mode + 1], nt, 1e3 * b / nrec, nrec * (double)REC / 1e9 / (now() - t0));
                fflush(stdout);
            }
        return 0;
    } else {
        std::mt19937 rng(11);
        u8 *raw = big(4 << 20), *c = big(5 << 20), *tmp = big(4 << 20), *ref = big(4 << 20), *out = big(4 << 20);
        for (int k = 0; k < 24; k++) {
            // scale bytes from 1, 2, 4 .. 32 distinct values; dead units: none, some, whole blocks and tasks, all but one
            const int vals = 1 << (k % 6), kind = k % 5;
            for (size_t i = 0; i < REC; i++) raw[i] = (u8)rng();
            for (int r = 0; r < ek::NH; r++) for (int b = 0; b < ek::NB1; b++) raw[ek::w1_scale_pos(r, b)] = (u8)(100 + rng() % (u32)vals);
            for (int o = 0; o < ek::NO; o++) for (int b = 0; b < ek::NB2; b++) raw[ek::w2_scale_pos(o, b)] = (u8)(90 + rng() % (u32)vals);
            for (int j = 0; j < ek::NH; j++) {
                const bool dead = kind == 1 ? rng() % 5 == 0 : kind == 2 ? (j / 32) % 3 == 1 || (j / 64) % 7 == 2 : kind == 3 ? j != 777 : kind == 4 ? rng() % 64 < (u32)(j / 64) : false;
                if (!dead) continue;
                u8* p = raw + ek::W1_BYTES + (size_t)(j >> 5) * ek::W2_BLOCK_BYTES + ek::NO + (size_t)(j & 31) * ek::W2_COL_BYTES;
                for (size_t i = 0; i < ek::W2_COL_BYTES; i++) p[i] &= 0x88;
            }
            cx::Info I;
            check(enc_equal(raw, tmp, ref), strf("synthetic record %d: vector encoder", k));
            const size_t n = cx::encode(raw, c, &I, nullptr, k == 23 ? 8 : 0);
            check(n > 0 && all_equal(c, tmp, ref, out), strf("synthetic record %d: %d dead units, %d scale values", k, I.n_dead, vals));
        }
    }
    printf(bad ? "%d of %d FAILED\n" : "ALL PASSED (%d of %d)\n", bad ? bad : done, done);
    return bad != 0;
}
