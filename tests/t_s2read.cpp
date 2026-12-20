// t_s2read.cpp — which SSD source suits the ingestion pass's read pattern: whole banks (or large needed sets) of one
// MoE ordinal read as coalesced runs of 16 records, 4 requests in flight, unbuffered (the pass's ExpertReader geometry),
// from the checkpoint SHARDS (canonical records, offsets not sector-aligned: sector supersets) or from the derived
// expert file data\experts.ncx (CPU-layout records, sector-aligned, contiguous per ordinal). Read-only on both; nothing
// is written anywhere. Run under the GPU lock (several GB of SSD reads).
//   t_s2read.exe <ckpt dir> <experts.ncx> [ordinals per pass, default 4] [passes, default 2]
// Prints GB/s per pass and source, alternating the order (shards, file, file, shards, ...).
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <algorithm>
#include <vector>

#include "../src/expfile/expfile.h"
#include "../src/load/dense.h"

using namespace nc;

struct Req { HANDLE h; u64 off; u32 len; };

static double read_all(const std::vector<Req>& reqs, int inflight, u64* bytes) {
    struct Slot { OVERLAPPED ov{}; HANDLE ev = nullptr; u8* buf = nullptr; bool busy = false; HANDLE f = nullptr; };
    u32 maxlen = 0;
    for (const Req& r : reqs) maxlen = std::max(maxlen, r.len);
    std::vector<Slot> s((size_t)inflight);
    for (Slot& x : s) {
        x.buf = (u8*)VirtualAlloc(nullptr, maxlen, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        x.ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    }
    Timer t;
    size_t next = 0, done = 0;
    *bytes = 0;
    while (done < reqs.size()) {
        for (Slot& x : s) {
            if (x.busy || next >= reqs.size()) continue;
            const Req& r = reqs[next++];
            memset(&x.ov, 0, sizeof x.ov);
            x.ov.Offset = (DWORD)(r.off & 0xFFFFFFFFu);
            x.ov.OffsetHigh = (DWORD)(r.off >> 32);
            ResetEvent(x.ev);
            x.ov.hEvent = x.ev;
            x.f = r.h;
            if (!ReadFile(r.h, x.buf, r.len, nullptr, &x.ov) && GetLastError() != ERROR_IO_PENDING) die("ReadFile failed (%lu)", GetLastError());
            x.busy = true;
        }
        HANDLE hs[64];
        DWORD n = 0;
        for (Slot& x : s) if (x.busy) hs[n++] = x.ev;
        WaitForMultipleObjects(n, hs, FALSE, INFINITE);
        for (Slot& x : s) {
            if (!x.busy) continue;
            DWORD got = 0;
            if (!GetOverlappedResult(x.f, &x.ov, &got, FALSE)) {
                if (GetLastError() == ERROR_IO_INCOMPLETE) continue;
                if (GetLastError() != ERROR_HANDLE_EOF) die("read failed (%lu)", GetLastError());
            }
            *bytes += got;
            x.busy = false;
            done++;
        }
    }
    const double sec = t.sec();
    for (Slot& x : s) { VirtualFree(x.buf, 0, MEM_RELEASE); CloseHandle(x.ev); }
    return sec;
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 3) { printf("usage: t_s2read <ckpt dir> <experts.ncx> [ordinals per pass] [passes]\n"); return 2; }
    Checkpoint ck = Checkpoint::open(argv[1]);
    const ModelConfig& c = ck.cfg;
    const int per = argc >= 4 ? atoi(argv[3]) : 4, passes = argc >= 5 ? atoi(argv[4]) : 2;
    const u64 rec = expert_bytes(c), S = 4096;
    const int RUN = argc >= 6 ? atoi(argv[5]) : 16, INFL = argc >= 7 ? atoi(argv[6]) : 4;
    std::vector<HANDLE> sh;
    for (int s = 0; s < ck.n_shards(); s++) {
        HANDLE f = CreateFileW(widen_path(ck.shard_path(s)).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                               FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
        if (f == INVALID_HANDLE_VALUE) die("cannot open shard %d", s);
        sh.push_back(f);
    }
    HANDLE xf = CreateFileW(widen_path(argv[2]).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
    if (xf == INVALID_HANDLE_VALUE) die("cannot open %s", argv[2]);
    // the file's geometry from its header (sector 0)
    std::vector<u8> hd(4096);
    {
        u8* b = (u8*)VirtualAlloc(nullptr, 4096, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        OVERLAPPED ov{};
        ov.hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        DWORD got = 0;
        if (!ReadFile(xf, b, 4096, nullptr, &ov) && GetLastError() != ERROR_IO_PENDING) die("header read failed");
        GetOverlappedResult(xf, &ov, &got, TRUE);
        memcpy(hd.data(), b, 4096);
        VirtualFree(b, 0, MEM_RELEASE);
        CloseHandle(ov.hEvent);
    }
    const expfile::Header* H = (const expfile::Header*)hd.data();
    printf("file: record stride %llu, data offset %llu, %u experts per ordinal; shard record %llu bytes\n", (unsigned long long)H->record_stride,
           (unsigned long long)H->data_offset, (unsigned)H->n_experts, (unsigned long long)rec);
    for (int p = 0; p < passes; p++) {
        for (int k = 0; k < 2; k++) {
            const bool file = (k == 1) != (p % 2 == 1);
            const int ord0 = (p * per * 2 + (file ? per : 0)) % std::max(1, c.n_moe - per);      // different ordinals for every read
            std::vector<Req> reqs;
            u64 payload = 0;
            for (int o = ord0; o < ord0 + per; o++) {
                if (file) {
                    for (int e = 0; e < c.n_experts; e += RUN) {
                        const int n = std::min(RUN, c.n_experts - e);
                        reqs.push_back({xf, H->data_offset + ((u64)o * H->n_experts + (u64)e) * H->record_stride, (u32)(n * H->record_stride)});
                        payload += (u64)n * rec;
                    }
                } else {
                    std::vector<ExpertLoc> L = expert_locs(ck, o);
                    std::sort(L.begin(), L.end(), [](const ExpertLoc& a, const ExpertLoc& b) { return a.shard != b.shard ? a.shard < b.shard : a.offset < b.offset; });
                    for (size_t i = 0; i < L.size();) {
                        size_t j = i + 1;
                        while (j < L.size() && (int)(j - i) < RUN && L[j].shard == L[i].shard && L[j].offset == L[j - 1].offset + rec) j++;
                        const u64 a = L[i].offset & ~(S - 1), end = L[j - 1].offset + rec;
                        const u64 len = (end - a + S - 1) & ~(S - 1);
                        reqs.push_back({sh[(size_t)L[i].shard], a, (u32)len});
                        payload += (u64)(j - i) * rec;
                        i = j;
                    }
                }
            }
            u64 bytes = 0;
            const double sec = read_all(reqs, INFL, &bytes);
            printf("RESULT pass %d %-6s ordinals %2d..%2d: %zu requests, %.2f GB read (%.2f GB of records) in %.3f s = %.2f GB/s (records %.2f GB/s)\n", p, file ? "file" : "shards",
                   ord0, ord0 + per - 1, reqs.size(), bytes / 1e9, payload / 1e9, sec, bytes / 1e9 / sec, payload / 1e9 / sec);
        }
    }
    for (HANDLE f : sh) CloseHandle(f);
    CloseHandle(xf);
    return 0;
}
