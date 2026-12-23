// t_ckptio.cpp - the unbuffered shard reads of src/load/ckpt.cpp against a plain (cached) read of the same bytes.
//   t_ckptio                a synthetic checkpoint-sized file: odd offsets, odd lengths, the end of the file, 8 threads
//   t_ckptio --real DIR     a checkpoint: every shard header, every tensor that is not an expert, 1,000 rows of the token
//                           embedding, and EmbeddingRows (about 7 GB of reads, no GPU)
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <atomic>
#include <random>
#include <thread>

#include "../src/load/dense.h"

using namespace nc;

namespace {
int bad = 0, done = 0;
void check(bool ok, const std::string& what) {
    done++;
    if (!ok) bad++;
    printf("%s  %s\n", ok ? "ok  " : "FAIL", what.c_str());
}
// the old path: a buffered handle
struct Plain {
    HANDLE h;
    explicit Plain(const std::string& p) : h(CreateFileW(widen_path(p).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr)) {
        if (h == INVALID_HANDLE_VALUE) die("cannot open %s", p.c_str());
    }
    ~Plain() { CloseHandle(h); }
    void read(u64 off, u64 n, u8* dst) const {
        while (n) {
            OVERLAPPED ov{};
            ov.Offset = (DWORD)off;
            ov.OffsetHigh = (DWORD)(off >> 32);
            DWORD got = 0;
            if (!ReadFile(h, dst, (DWORD)std::min<u64>(n, 1 << 28), &got, &ov) || !got) die("plain read failed");
            dst += got; off += got; n -= got;
        }
    }
};
void write_all(const std::string& path, const void* p, size_t n) {
    HANDLE h = CreateFileW(widen_path(path).c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    DWORD w = 0;
    if (h == INVALID_HANDLE_VALUE || !WriteFile(h, p, (DWORD)n, &w, nullptr) || w != n) die("cannot write %s", path.c_str());
    CloseHandle(h);
}
}

int main(int argc, char** argv) {
    if (argc >= 3 && std::string(argv[1]) == "--real") {
        const Checkpoint ck = Checkpoint::open(argv[2]);
        std::vector<Plain*> f;
        for (int s = 0; s < ck.n_shards(); s++) f.push_back(new Plain(ck.shard_path(s)));
        size_t hdr = 0;
        bool ok = true;
        for (int s = 0; s < ck.n_shards(); s++) {
            u64 len = 0;
            f[(size_t)s]->read(0, 8, (u8*)&len);
            std::vector<u8> a((size_t)len + 8), b((size_t)len + 8);
            ck.read_bytes(s, 0, len + 8, a.data());
            f[(size_t)s]->read(0, len + 8, b.data());
            ok = ok && a == b;
            hdr += a.size();
        }
        check(ok, strf("%d shard headers, %zu bytes", ck.n_shards(), hdr));
        std::vector<const TensorInfo*> ts;
        for (const TensorInfo& t : ck.tensors()) if (t.name.find(".experts.") == std::string::npos) ts.push_back(&t);
        std::atomic<size_t> next{0};
        std::atomic<u64> bytes{0};
        std::atomic<int> wrong{0};
        std::vector<std::thread> th;
        for (int t = 0; t < 2; t++) th.emplace_back([&] {
            std::vector<u8> a, b;
            for (size_t k; (k = next.fetch_add(1)) < ts.size();) {
                const TensorInfo& q = *ts[k];
                a.assign((size_t)q.nbytes + 2, 0xA5);
                b.resize((size_t)q.nbytes);
                ck.read(q, a.data() + 1);                 // an odd destination address
                f[(size_t)q.shard]->read(q.offset, q.nbytes, b.data());
                if (q.nbytes && memcmp(a.data() + 1, b.data(), b.size())) { wrong++; printf("differs: %s\n", q.name.c_str()); }
                if (a.front() != 0xA5 || a.back() != 0xA5) { wrong++; printf("written outside: %s\n", q.name.c_str()); }
                bytes += q.nbytes;
            }
        });
        for (auto& t : th) t.join();
        check(wrong == 0, strf("%zu tensors that are not experts, %.3f GB", ts.size(), bytes / 1e9));
        const TensorInfo& e = ck.get("tok_embeddings.weight");
        const int H = ck.cfg.dim;
        std::mt19937 rng(7);
        std::vector<int> ids = {0, 1, 2, ck.cfg.vocab - 1, ck.cfg.vocab - 2};
        while (ids.size() < 1000) ids.push_back(ids.size() % 2 ? (int)(rng() % (u32)ck.cfg.vocab) : (int)(rng() % 3000));
        std::vector<u16> one((size_t)H), ref((size_t)H);
        EmbeddingRows rows;
        rows.need(ck, ids.data(), 700);
        rows.need(ck, ids.data() + 300, 700);
        int w1 = 0;
        for (size_t i = 300; i < 1300; i++) {
            const int id = ids[i % 1000];
            f[(size_t)e.shard]->read(e.offset + (u64)id * H * 2, (u64)H * 2, (u8*)ref.data());
            read_embedding_rows(ck, id, 1, one.data());
            w1 += memcmp(one.data(), ref.data(), (size_t)H * 2) != 0;
            w1 += memcmp(rows.row(id), ref.data(), (size_t)H * 2) != 0;
        }
        check(w1 == 0, strf("1000 rows of the token embedding, one by one and through EmbeddingRows (%zu requests)", rows.reads()));
        for (Plain* p : f) delete p;
    } else {
        char tmp[MAX_PATH];
        GetTempPathA(MAX_PATH, tmp);
        const std::string dir = strf("%st_ckptio_%lu", tmp, GetCurrentProcessId());
        CreateDirectoryA(dir.c_str(), nullptr);
        const size_t data = 9000001;              // the file ends inside a sector
        std::string h = strf("{\"a\":{\"dtype\":\"U8\",\"shape\":[%zu],\"data_offsets\":[0,%zu]}}", data, data);
        std::vector<u8> file(8 + h.size() + data);
        const u64 hl = h.size();
        memcpy(file.data(), &hl, 8);
        memcpy(file.data() + 8, h.data(), h.size());
        std::mt19937 rng(3);
        for (size_t i = 8 + h.size(); i < file.size(); i++) file[i] = (u8)rng();
        write_all(dir + "/m.safetensors", file.data(), file.size());
        const char* params = argc > 1 ? argv[1] : "assets/params.nano.json";
        const Checkpoint ck = Checkpoint::open(dir, params);
        std::vector<std::pair<u64, u64>> q = {{0, file.size()}, {0, 1}, {4095, 2}, {4096, 4096}, {file.size() - 1, 1}, {file.size() - 5000, 5000}, {file.size(), 0}, {1, (2 << 20)}, {4096, 2 << 20}, {123, 8000000}};
        for (int i = 0; i < 3000; i++) { const u64 a = rng() % file.size(); q.push_back({a, std::min<u64>(file.size() - a, i % 10 ? rng() % 20000 : rng() % 6000000)}); }
        std::atomic<size_t> next{0};
        std::atomic<int> wrong{0};
        std::vector<std::thread> th;
        for (int t = 0; t < 8; t++) th.emplace_back([&] {
            std::vector<u8> a;
            for (size_t k; (k = next.fetch_add(1)) < q.size();) {
                a.assign((size_t)q[k].second + 9, 0x5A);
                ck.read_bytes(0, q[k].first, q[k].second, a.data() + 4);
                if (q[k].second && memcmp(a.data() + 4, file.data() + q[k].first, (size_t)q[k].second)) wrong++;
                for (int j = 0; j < 4; j++) if (a[(size_t)j] != 0x5A || a[a.size() - 1 - (size_t)j] != 0x5A) wrong++;
            }
        });
        for (auto& t : th) t.join();
        check(wrong == 0, strf("%zu ranges of a file of %zu bytes on 8 threads", q.size(), file.size()));
        DeleteFileA((dir + "/m.safetensors").c_str());
        RemoveDirectoryA(dir.c_str());
    }
    printf(bad ? "%d of %d FAILED\n" : "ALL PASSED (%d of %d)\n", bad ? bad : done, done);
    return bad != 0;
}
