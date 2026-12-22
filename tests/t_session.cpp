// t_session — self-checking test of src/model/session.* and the cache export / import of src/gpu/attn.*.
//   * attn_export / attn_import: byte-for-byte round trip (fp32 / FP8, full / progressive, chunked, partial overwrite);
//   * continuation: GDP + attention cores driven with random inputs for N tokens, saved, driven M more tokens; a fresh
//     set of cores (dirty first, other max_ctx / reservation mode) loads the file and is driven the same M tokens: every
//     output must be BIT-IDENTICAL, the restored state equal byte for byte. Tiny and Nano dimensions, fp32 and FP8
//     caches, with and without progressive reservation, across the dense/sparse boundary (context > idx_topk);
//   * refusals: truncated / extended / corrupted (header, tokens, GDP, attention, swapped pieces) / wrong model /
//     wrong cache mode / wrong shapes / too small max_ctx / other version / missing file; cores untouched when the
//     refusal comes before streaming, reset (empty) when a corrupted piece is found while streaming, untouched with
//     verify_first; failed saves leave the previous file intact and no temporary file; long paths; identity;
//   * measurements (Nano dimensions, FP8, 32 GDP + 8 attention cores): file sizes, save / load times and MB/s at 2K,
//     16K, 64K tokens (and 256K with --big), unbuffered (the default) and through the OS cache;
//   * review tests (section 7), each against a reference that does not use the code under test: export / import across
//     the chunks of a progressive cache (host hash vs device hash); a save while another stream has queued work; headers
//     with a valid CRC that announce absurd sizes; the payload of one session under the header of another; the file
//     against a reader written from the format description (bitwise CRC, raw cache pointers); an attention core with
//     fewer rows (MTP head cache); a fine-tuned sibling checkpoint must have another identity (--tinyft).
// Prints "ALL: PASS" and returns 0 on success.
// Build: . .\env.ps1; Invoke-NcBuild ses_t_session.exe tests\t_session.cpp src\model\session.cpp src\gpu\attn.cpp
//        src\gpu\gdp.cpp src\gpu\cuda.cpp src\load\ckpt.cpp src\load\config.cpp src\load\json.cpp
// Usage: ses_t_session.exe [--noperf | --perfonly | --advonly] [--big] [--huge] [--tiny DIR --tiny2 DIR --tk8 DIR --tinyft DIR]
//        --big: also the 262,144-token measurement (1.3 GB file, 1.4 GB of VRAM); --huge: also a 4.3 GB session file
//        (fp32 caches, 4.4 GB of VRAM, about 4.3 GB written to the disk once)
//        ses_t_session.exe --identity CKPT_DIR      (identity of a checkpoint and its cost; no GPU)
// --tinyft: a copy of --tiny with one BF16 weight tensor per shard changed, outside the start / middle / end 64 KB of
// its shard (the review made build\ses_rv_tinyft with a 30-line script: copy, parse the safetensors header, XOR 0x10
// into the low byte of every value of the first such tensor).
#include "../src/model/session.h"
#include "../src/load/ckpt.h"
#include "../src/load/json.h"

#include <atomic>
#include <thread>

#include <windows.h>
#include <psapi.h>

using namespace nc;
using gpu::dptr;

static int fails = 0;
#define EXPECT(c) do { if (!(c)) { printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); fflush(stdout); fails++; } } while (0)

static std::string g_dir;     // build\ of the project
static std::string g_tinyft;  // --tinyft: a tiny checkpoint that differs from --tiny in one weight tensor per shard
static std::string shortp(std::string s) {     // messages: the long build directory printed as "build"
    for (size_t p; !g_dir.empty() && (p = s.find(g_dir)) != std::string::npos;) s.replace(p, g_dir.size(), "build");
    return s;
}

struct HRng {
    u64 s;
    explicit HRng(u64 seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) {}
    u64 next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    f32 uni(f32 a, f32 b) { return a + (b - a) * (f32)((next() >> 40) + 0.5) / 16777216.0f; }
};

// ---------------------------------------------------------------------------------------------- device random fill
static const char* FILL_SRC = R"CUDA(
__device__ unsigned long long sm64(unsigned long long x) {
    x += 0x9E3779B97F4A7C15ull; x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull; x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}
extern "C" __global__ void fill_f(float* p, unsigned long long n, unsigned long long seed, float lo, float hi) {
    for (unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x; i < n; i += (unsigned long long)gridDim.x * blockDim.x) {
        const unsigned long long h = sm64(seed ^ (i * 0xD1B54A32D192ED03ull));
        p[i] = lo + (hi - lo) * (float)((h >> 40) + 0.5) * (1.0f / 16777216.0f);
    }
}
extern "C" __global__ void fill_w(unsigned* p, unsigned long long n, unsigned long long seed) {
    for (unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x; i < n; i += (unsigned long long)gridDim.x * blockDim.x)
        p[i] = (unsigned)sm64(seed ^ (i * 0xD1B54A32D192ED03ull));
}
// counts the words that differ from what fill_w(seed) writes (a check that does not go through any host copy)
extern "C" __global__ void check_w(const unsigned* p, unsigned long long n, unsigned long long seed, unsigned* bad) {
    unsigned c = 0;
    for (unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x; i < n; i += (unsigned long long)gridDim.x * blockDim.x)
        c += p[i] != (unsigned)sm64(seed ^ (i * 0xD1B54A32D192ED03ull));
    if (c) atomicAdd(bad, c);
}
)CUDA";
static gpu::Fn g_fill_f = nullptr, g_fill_w = nullptr, g_check_w = nullptr;
static void fill_f(dptr p, u64 n, u64 seed, f32 lo, f32 hi) {
    if (!g_fill_f) {
        gpu::Module* m = gpu::compile("ses_fill", FILL_SRC);
        g_fill_f = gpu::function(m, "fill_f"); g_fill_w = gpu::function(m, "fill_w"); g_check_w = gpu::function(m, "check_w");
    }
    gpu::launch1(g_fill_f, 512u, 256u, p, n, seed, lo, hi);
}
static void fill_w(dptr p, u64 nwords, u64 seed) {
    if (!g_fill_f) fill_f(p, 0, 0, 0, 0);
    gpu::launch1(g_fill_w, 512u, 256u, p, nwords, seed);
}
// Host twin of fill_w (written from the same formula, splitmix64): word i of a buffer filled with `seed`.
static u64 h_sm64(u64 x) {
    x += 0x9E3779B97F4A7C15ull; x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull; x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}
static u32 h_word(u64 seed, u64 i) { return (u32)h_sm64(seed ^ (i * 0xD1B54A32D192ED03ull)); }
// Words of p[0..nwords) that differ from fill_w(seed), counted on the device.
static u32 check_w(dptr p, u64 nwords, u64 seed) {
    if (!g_fill_f) fill_f(p, 0, 0, 0, 0);
    dptr bad = gpu::alloc_n<u32>(1);
    gpu::fill8(bad, 0, 4);
    gpu::launch1(g_check_w, 512u, 256u, p, nwords, seed, bad);
    const u32 n = gpu::download_vec<u32>(bad, 1)[0];
    gpu::release(bad);
    return n;
}
static u64 seed_of(u64 a, u64 b, u64 c) { return (a * 0x100000001B3ull ^ b) * 0x9E3779B97F4A7C15ull + c * 0xC2B2AE3D27D4EB4Full; }

// ---------------------------------------------------------------------------------------------- a set of cores
struct Shape { gpu::GdpDims g; gpu::AttDims a; const char* name; };
static Shape tiny_shape(int topk) { return {{2, 32, 16, 3, 4, 1e-5f}, {96, 2, 32, 2, 32, topk, 1e-6f}, "tiny"}; }
static Shape nano_shape() { return {{24, 128, 64, 3, 4, 1e-5f}, {3072, 16, 256, 4, 128, 2048, 1e-6f}, "Nano"}; }

struct Model {
    Shape sh;
    std::vector<gpu::GdpCore*> g;
    std::vector<gpu::AttCore*> a;
    dptr qkvg = 0, db = 0, y = 0, qkv = 0, ikw = 0, iq = 0, o = 0;
    int pos = 0;
};

// The parameters depend on (shape, pseed) only: two models made with the same pseed are the same model.
static Model make_model(const Shape& sh, int ng, int na, bool fp8, bool grow, int max_ctx, u64 pseed = 7, bool fp8q = false) {
    Model m;
    m.sh = sh;
    const gpu::GdpDims& d = sh.g;
    for (int i = 0; i < ng; i++) {
        HRng r(seed_of(pseed, 1, (u64)i));
        std::vector<f32> conv((size_t)d.channels() * d.conv), negA((size_t)d.heads), dtb((size_t)d.heads), on((size_t)d.heads * d.dv);
        for (auto& x : conv) x = r.uni(-0.6f, 0.6f);
        for (auto& x : negA) x = -std::exp(r.uni(-3.0f, 0.5f));
        for (auto& x : dtb) x = r.uni(-1.0f, 1.0f);
        for (auto& x : on) x = r.uni(0.5f, 1.5f);
        m.g.push_back(gpu::gdp_create(d, conv, negA, dtb, on));
    }
    gpu::AttOpts o;
    o.fp8 = fp8; o.grow = grow; o.fp8_query = fp8q;
    for (int i = 0; i < na; i++) {
        HRng r(seed_of(pseed, 2, (u64)i));
        std::vector<f32> qw((size_t)sh.a.dim), qb((size_t)sh.a.dim), kw((size_t)sh.a.idx_dim), kb((size_t)sh.a.idx_dim);
        for (auto& x : qw) x = r.uni(0.5f, 1.5f);
        for (auto& x : qb) x = r.uni(-0.2f, 0.2f);
        for (auto& x : kw) x = r.uni(0.5f, 1.5f);
        for (auto& x : kb) x = r.uni(-0.2f, 0.2f);
        m.a.push_back(gpu::attn_create(sh.a, qw, qb, kw, kb, max_ctx, o));
    }
    m.qkvg = gpu::alloc_n<f32>((size_t)NC_MAX_B * d.qkvg_cols());
    m.db = gpu::alloc_n<f32>((size_t)NC_MAX_B * d.db_cols());
    m.y = gpu::alloc_n<f32>((size_t)NC_MAX_B * d.out_cols());
    m.qkv = gpu::alloc_n<f32>((size_t)NC_MAX_B * sh.a.qkv_cols());
    m.ikw = gpu::alloc_n<f32>((size_t)NC_MAX_B * sh.a.ikw_cols());
    m.iq = gpu::alloc_n<f32>((size_t)NC_MAX_B * sh.a.iq_cols());
    m.o = gpu::alloc_n<f32>((size_t)NC_MAX_B * sh.a.out_cols());
    return m;
}
static void free_model(Model& m) {
    for (auto* g : m.g) gpu::gdp_destroy(g);
    for (auto* a : m.a) gpu::attn_destroy(a);
    for (dptr p : {m.qkvg, m.db, m.y, m.qkv, m.ikw, m.iq, m.o}) gpu::release(p);
    m = Model{};
}

// Batch size used at a position (the same schedule in every run), never crossing `stop`.
static int batch_at(int pos, int stop) { return std::min(1 + (pos * 5 + pos / 3) % NC_MAX_B, stop - pos); }

// Drives every core from m.pos to `stop`. Inputs depend on (position, core, salt) only. out: the outputs, appended.
static void drive(Model& m, int stop, u64 salt, std::vector<f32>* out) {
    const gpu::GdpDims& d = m.sh.g;
    const gpu::AttDims& ad = m.sh.a;
    while (m.pos < stop) {
        const int B = batch_at(m.pos, stop);
        for (size_t i = 0; i < m.g.size(); i++) {
            fill_f(m.qkvg, (u64)B * d.qkvg_cols(), seed_of(salt, m.pos, 100 + i), -2.0f, 2.0f);
            fill_f(m.db, (u64)B * d.db_cols(), seed_of(salt, m.pos, 200 + i), -3.0f, 3.0f);
            gpu::gdp_step(m.g[i], m.qkvg, m.db, m.y, B);
            if (out) { auto v = gpu::download_vec<f32>(m.y, (size_t)B * d.out_cols()); out->insert(out->end(), v.begin(), v.end()); }
        }
        for (size_t i = 0; i < m.a.size(); i++) {
            fill_f(m.qkv, (u64)B * ad.qkv_cols(), seed_of(salt, m.pos, 300 + i), -1.5f, 1.5f);
            fill_f(m.ikw, (u64)B * ad.ikw_cols(), seed_of(salt, m.pos, 400 + i), -1.5f, 1.5f);
            fill_f(m.iq, (u64)B * ad.iq_cols(), seed_of(salt, m.pos, 500 + i), -1.5f, 1.5f);
            gpu::attn_step(m.a[i], m.qkv, m.ikw, m.iq, m.o, B, m.pos);
            if (out) { auto v = gpu::download_vec<f32>(m.o, (size_t)B * ad.out_cols()); out->insert(out->end(), v.begin(), v.end()); }
        }
        m.pos += B;
    }
}

// CRC of the whole saved state of a model (GDP S | hist, the cached rows of every array), streamed in chunks.
static u32 state_crc(Model& m) {
    u32 c = 0;
    std::vector<u8> buf;
    for (auto* g : m.g) {
        const gpu::GdpDims& d = gpu::gdp_dims(g);
        const size_t sb = (size_t)d.heads * d.dv * d.dk * 4, hb = gpu::gdp_state_floats(g) * 4 - sb;
        buf.resize(std::max(sb, hb));
        gpu::download(buf.data(), gpu::gdp_S(g), sb); c = crc32c(c, buf.data(), sb);
        gpu::download(buf.data(), gpu::gdp_hist(g), hb); c = crc32c(c, buf.data(), hb);
    }
    for (auto* a : m.a) {
        const gpu::AttCacheLayout l = gpu::attn_cache_layout(a);
        const int len = gpu::attn_len(a);
        c = crc32c(c, &len, 4);
        const int R = std::max(1, (int)((8u << 20) / l.bytes_per_token));
        buf.resize((size_t)R * l.bytes_per_token);
        for (int r = 0; r < len; r += R) {
            const int n = std::min(R, len - r);
            void* p[3] = {nullptr, nullptr, nullptr};
            u8* b = buf.data();
            for (int x = 0; x < l.n_arrays; x++) { p[x] = b; b += (size_t)n * l.stride[x]; }
            gpu::attn_export(a, r, n, p);
            c = crc32c(c, buf.data(), (size_t)n * l.bytes_per_token);
        }
    }
    return c;
}
static bool state_is_empty(Model& m) {
    for (auto* a : m.a) if (gpu::attn_len(a) != 0) return false;
    for (auto* g : m.g) {
        const gpu::GdpDims& d = gpu::gdp_dims(g);
        const size_t sf = (size_t)d.heads * d.dv * d.dk;
        auto v = gpu::download_vec<u32>(gpu::gdp_S(g), sf);
        auto w = gpu::download_vec<u32>(gpu::gdp_hist(g), gpu::gdp_state_floats(g) - sf);
        for (u32 x : v) if (x) return false;
        for (u32 x : w) if (x) return false;
    }
    return true;
}

static SessionMeta make_meta(int pos, int salt, size_t extra = 0) {
    SessionMeta m;
    m.pos = pos;
    for (int i = 0; i < pos; i++) m.tokens.push_back((i * 7919 + salt) % 262144);
    m.pending = salt % 3 == 0 ? -1 : 1000 + salt;
    m.has_rng = salt % 2 == 0;
    if (m.has_rng) for (int i = 0; i < 4; i++) m.rng[i] = seed_of(salt, i, 9);
    for (size_t i = 0; i < extra; i++) m.extra.push_back((u8)(i * 31 + salt));
    return m;
}
static bool meta_eq(const SessionMeta& a, const SessionMeta& b) {
    return a.pos == b.pos && a.tokens == b.tokens && a.pending == b.pending && a.has_rng == b.has_rng &&
           memcmp(a.rng, b.rng, sizeof a.rng) == 0 && a.extra == b.extra;
}

// ---------------------------------------------------------------------------------------------- file helpers
static bool read_all(const std::string& p, std::vector<u8>& out) {
    std::vector<char> v;
    if (!read_file(p, v)) return false;
    out.assign(v.begin(), v.end());
    return true;
}
static void write_all(const std::string& p, const std::vector<u8>& d) {
    HANDLE h = CreateFileW(widen_path(p).c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) die("cannot create %s", p.c_str());
    DWORD got = 0;
    if (!d.empty() && (!WriteFile(h, d.data(), (DWORD)d.size(), &got, nullptr) || got != d.size())) die("cannot write %s", p.c_str());
    CloseHandle(h);
}
static void remove_file(const std::string& p) { DeleteFileW(widen_path(p).c_str()); }
static u64 file_size(const std::string& p) {
    WIN32_FILE_ATTRIBUTE_DATA a;
    if (!GetFileAttributesExW(widen_path(p).c_str(), GetFileExInfoStandard, &a)) return 0;
    return ((u64)a.nFileSizeHigh << 32) | a.nFileSizeLow;
}
static int count_tmp(const std::string& dir, const std::string& base) {
    WIN32_FIND_DATAW fd;
    std::wstring pat = widen_path(dir + "\\" + base + ".tmp*");
    HANDLE h = FindFirstFileW(pat.c_str(), &fd);
    if (h == INVALID_HANDLE_VALUE) return 0;
    int n = 0;
    do n++; while (FindNextFileW(h, &fd));
    FindClose(h);
    return n;
}

// ---------------------------------------------------------------------------------------------- 1. export / import
static void test_export_import() {
    printf("-- attn_export / attn_import round trip\n");
    for (int fp8 = 0; fp8 < 2; fp8++)
        for (int grow = 0; grow < 2; grow++) {
            Shape sh = tiny_shape(8);
            Model a = make_model(sh, 0, 1, fp8, grow, 6000);
            drive(a, 37, 11, nullptr);
            const gpu::AttCacheLayout l = gpu::attn_cache_layout(a.a[0]);
            EXPECT(l.fp8 == (bool)fp8);
            EXPECT(l.n_arrays == (fp8 ? 2 : 3));
            EXPECT(l.bytes_per_token == gpu::attn_bytes_per_token(a.a[0]));
            if (fp8) { EXPECT(l.stride[0] == (size_t)gpu::attn_kv8_stride(a.a[0])); EXPECT(l.stride[1] == (size_t)gpu::attn_ik8_stride(a.a[0])); }
            else { EXPECT(l.stride[0] == 32 * 4); EXPECT(l.stride[2] == 32 * 4); }
            // whole export in one call vs in pieces
            std::vector<u8> all((size_t)37 * l.bytes_per_token), part(all.size());
            void* p[3] = {nullptr, nullptr, nullptr};
            u8* b = all.data();
            for (int x = 0; x < l.n_arrays; x++) { p[x] = b; b += (size_t)37 * l.stride[x]; }
            gpu::attn_export(a.a[0], 0, 37, p);
            // fp32: K row 5 equals attn_K row 5
            if (!fp8) {
                auto k = gpu::download_vec<u8>(gpu::attn_K(a.a[0]) + 5 * l.stride[0], l.stride[0]);
                EXPECT(memcmp(k.data(), (u8*)p[0] + 5 * l.stride[0], l.stride[0]) == 0);
            } else {
                auto k = gpu::download_vec<u8>(gpu::attn_IK8(a.a[0]) + 9 * l.stride[1], l.stride[1]);
                EXPECT(memcmp(k.data(), (u8*)p[1] + 9 * l.stride[1], l.stride[1]) == 0);
            }
            // import into a fresh core in 3 uneven pieces (array-major per piece), export again: identical bytes
            Model c = make_model(sh, 0, 1, fp8, !grow, 37);
            int r0 = 0;
            for (int n : {1, 20, 16}) {
                std::vector<u8> piece((size_t)n * l.bytes_per_token);
                void* s[3] = {nullptr, nullptr, nullptr};
                u8* q = piece.data();
                for (int x = 0; x < l.n_arrays; x++) { memcpy(q, (u8*)p[x] + (size_t)r0 * l.stride[x], (size_t)n * l.stride[x]); s[x] = q; q += (size_t)n * l.stride[x]; }
                gpu::attn_import(c.a[0], r0, n, s);
                r0 += n;
                EXPECT(gpu::attn_len(c.a[0]) == r0);
            }
            void* p2[3] = {nullptr, nullptr, nullptr};
            b = part.data();
            for (int x = 0; x < l.n_arrays; x++) { p2[x] = b; b += (size_t)37 * l.stride[x]; }
            gpu::attn_export(c.a[0], 0, 37, p2);
            EXPECT(all == part);
            // partial re-import (rows >= 10 replaced, length shrinks to 15)
            {
                void* s[3] = {nullptr, nullptr, nullptr};
                std::vector<u8> piece((size_t)5 * l.bytes_per_token);
                u8* q = piece.data();
                for (int x = 0; x < l.n_arrays; x++) { memcpy(q, (u8*)p[x] + (size_t)10 * l.stride[x], (size_t)5 * l.stride[x]); s[x] = q; q += (size_t)5 * l.stride[x]; }
                gpu::attn_import(c.a[0], 10, 5, s);
                EXPECT(gpu::attn_len(c.a[0]) == 15);
                gpu::attn_import(c.a[0], 0, 0, nullptr);
                EXPECT(gpu::attn_len(c.a[0]) == 0);
            }
            free_model(a); free_model(c);
        }
}

// ---------------------------------------------------------------------------------------------- 2. continuation
struct ContCase {
    Shape sh; int ng, na; bool fp8, grow_save, grow_load; int ctx_save, ctx_load, N, M; size_t piece; bool fp8q;
    bool buffered = false;     // true: through the OS file cache (the fallback path) instead of unbuffered I/O
};
static void test_continuation(const ContCase& k, const char* label) {
    Timer t;
    const std::string path = g_dir + "\\ses_cont.bin";
    Model a = make_model(k.sh, k.ng, k.na, k.fp8, k.grow_save, k.ctx_save, 7, k.fp8q);
    drive(a, k.N, 1, nullptr);
    const SessionMeta meta = make_meta(k.N, k.N + 3, 77);
    std::string err;
    SessionSaveOpts so; so.piece_bytes = k.piece; so.durable = false; so.unbuffered = !k.buffered;
    SessionStats st, lt;
    const bool saved = session_save(path, 0xABCDEF0123456789ull, meta, a.g, a.a, &err, so, &st);
    EXPECT(saved);
    EXPECT(st.unbuffered == !k.buffered);            // this volume accepts unbuffered I/O: no silent fallback here
    if (!saved) printf("   %s\n", err.c_str());
    const u32 crc_a = state_crc(a);
    EXPECT(file_size(path) == st.file_bytes);
    EXPECT(st.file_bytes == session_file_bytes(a.g, a.a, k.N, meta.tokens.size(), meta.extra.size(), so.piece_bytes));
    std::vector<f32> oa, ob;
    drive(a, k.N + k.M, 2, &oa);
    free_model(a);

    Model b = make_model(k.sh, k.ng, k.na, k.fp8, k.grow_load, k.ctx_load, 7, k.fp8q);
    drive(b, std::min(5, k.ctx_load), 99, nullptr);              // dirty state: load must replace it completely
    SessionMeta got;
    SessionLoadOpts lo; lo.unbuffered = !k.buffered;
    const bool loaded = session_load(path, 0xABCDEF0123456789ull, b.g, b.a, &got, &err, lo, &lt);
    EXPECT(loaded);
    if (!loaded) printf("   %s\n", err.c_str());
    EXPECT(lt.unbuffered == !k.buffered);
    EXPECT(meta_eq(got, meta));
    for (auto* c : b.a) EXPECT(gpu::attn_len(c) == k.N);
    EXPECT(state_crc(b) == crc_a);
    b.pos = got.pos;
    drive(b, k.N + k.M, 2, &ob);
    const bool same = oa.size() == ob.size() && memcmp(oa.data(), ob.data(), oa.size() * 4) == 0;
    EXPECT(same);
    size_t diff = 0;
    for (size_t i = 0; i < std::min(oa.size(), ob.size()); i++) diff += memcmp(&oa[i], &ob[i], 4) != 0;
    printf("   %-60s N=%5d M=%3d  %zu outputs, %zu differ, file %.2f MB  %s (%.1f s)\n", label, k.N, k.M, oa.size(), diff,
           st.file_bytes / 1048576.0, same ? "bit-identical" : "MISMATCH", t.sec());
    free_model(b);
    remove_file(path);
}

static void test_continuations(bool quick_nano) {
    printf("-- continuation after save / load (outputs must be bit-identical)\n");
    const Shape t8 = tiny_shape(8), t2k = tiny_shape(2048);
    //                                      ng na fp8  grow_s grow_l ctx_s ctx_l  N   M  piece
    test_continuation({t8, 3, 2, false, false, false, 64, 64, 5, 12, 4096, false}, "tiny topk 8, fp32 full -> full, dense->sparse");
    test_continuation({t8, 3, 2, false, false, true, 64, 300, 20, 10, 4096, false}, "tiny topk 8, fp32 full -> grow, sparse");
    test_continuation({t8, 3, 2, true, false, false, 64, 64, 5, 12, 4096, false}, "tiny topk 8, FP8 full -> full, dense->sparse");
    test_continuation({t8, 3, 2, true, true, false, 300, 40, 20, 10, 4096, false}, "tiny topk 8, FP8 grow -> full, sparse");
    test_continuation({t8, 3, 2, true, true, true, 300, 300, 33, 10, 4096, true}, "tiny topk 8, FP8 + FP8 query grow -> grow");
    test_continuation({t8, 3, 2, true, false, false, 64, 64, 0, 9, 4096, false}, "tiny topk 8, FP8, empty session (N = 0)");
    test_continuation({t2k, 2, 2, false, false, true, 512, 512, 100, 20, 1 << 20, false}, "tiny topk 2048, fp32 dense");
    test_continuation({t8, 0, 2, false, false, false, 64, 64, 12, 5, 4096, false}, "tiny, attention cores only");
    test_continuation({t8, 3, 0, false, false, false, 64, 64, 12, 5, 4096, false}, "tiny, GDP cores only");
    const Shape nano = nano_shape();
    if (!quick_nano) {
        test_continuation({nano, 2, 2, false, false, true, 4096, 2200, 2040, 16, 16 << 20, false}, "Nano 2+2 cores, fp32 full -> grow, dense->sparse");
        test_continuation({nano, 2, 2, true, true, false, 2100, 4096, 2040, 16, 16 << 20, false}, "Nano 2+2 cores, FP8 grow -> full, dense->sparse");
        test_continuation({nano, 2, 2, true, true, true, 4096, 4096, 2050, 8, 1 << 20, false}, "Nano 2+2 cores, FP8 grow -> grow, sparse, 1 MB pieces");
    }
    test_continuation({nano, 32, 8, true, true, true, 1024, 1024, 61, 4, 16 << 20, false}, "Nano 32+8 cores, FP8 grow -> grow");
    test_continuation({nano, 32, 8, false, false, false, 256, 256, 61, 4, 16 << 20, false}, "Nano 32+8 cores, fp32 full -> full");
    // the buffered path (what a volume that refuses unbuffered access gets)
    test_continuation({t8, 3, 2, true, true, false, 300, 40, 20, 10, 4096, false, true}, "buffered I/O: tiny topk 8, FP8 grow -> full, sparse");
    test_continuation({nano, 32, 8, true, true, true, 1024, 1024, 61, 4, 16 << 20, false, true}, "buffered I/O: Nano 32+8 cores, FP8 grow -> grow");
    if (!quick_nano)
        test_continuation({nano, 2, 2, false, false, true, 4096, 2200, 2040, 16, 1 << 20, false, true}, "buffered I/O: Nano 2+2, fp32 full -> grow, 1 MB pieces");
}

// ---------------------------------------------------------------------------------------------- 3. refusals
static void test_refusals() {
    printf("-- refusals\n");
    const u64 ID = 0x1111222233334444ull;
    const Shape sh = tiny_shape(8);
    const std::string good = g_dir + "\\ses_good.bin", bad = g_dir + "\\ses_bad.bin";
    Model a = make_model(sh, 3, 2, true, false, 64);
    drive(a, 20, 1, nullptr);
    const SessionMeta meta = make_meta(20, 5, 100);
    std::string err;
    SessionSaveOpts so; so.piece_bytes = 4096;
    EXPECT(session_save(good, ID, meta, a.g, a.a, &err, so));
    std::vector<u8> F;
    EXPECT(read_all(good, F));
    printf("   reference file: %zu bytes\n", F.size());

    // peek
    SessionInfo in;
    EXPECT(session_peek(good, &in, &err));
    EXPECT(in.version == SESSION_VERSION && in.identity == ID && in.file_bytes == F.size() && in.n_gdp == 3 && in.n_att == 2);
    EXPECT(in.fp8 && !in.fp8_query && in.n_ctx == 20 && in.pos == 20 && in.n_tokens == 20 && in.pending == meta.pending);
    EXPECT(in.extra_bytes == 100 && in.gdp.heads == 2 && in.att.idx_topk == 8 && in.layout.n_arrays == 2);

    // the loading model: dirty state, its crc
    Model b = make_model(sh, 3, 2, true, false, 64);
    drive(b, 7, 42, nullptr);
    const u32 crc_b = state_crc(b);
    SessionMeta got;
    got.pos = -5;
    auto refused_untouched = [&](const std::string& path, u64 id, const char* what, const SessionLoadOpts& lo = {}) {
        std::string e;
        const bool ok = session_load(path, id, b.g, b.a, &got, &e, lo);
        const bool untouched = state_crc(b) == crc_b && got.pos == -5;
        printf("   %-44s -> %s%s\n", what, ok ? "LOADED" : shortp(e).c_str(), untouched ? "" : "  [STATE CHANGED]");
        EXPECT(!ok);
        EXPECT(untouched);
    };
    auto refused_reset = [&](const std::string& path, const char* what) {
        std::string e;
        const bool ok = session_load(path, ID, b.g, b.a, &got, &e);
        const bool empty = state_is_empty(b);
        printf("   %-44s -> %s%s\n", what, ok ? "LOADED" : shortp(e).c_str(), empty ? "" : "  [NOT RESET]");
        EXPECT(!ok);
        EXPECT(empty);
        EXPECT(got.pos == -5);
        // back to the dirty reference state
        for (auto* g : b.g) gpu::gdp_reset(g);
        for (auto* c : b.a) gpu::attn_reset(c);
        b.pos = 0;
        drive(b, 7, 42, nullptr);
        EXPECT(state_crc(b) == crc_b);
    };
    auto variant = [&](std::vector<u8> v) { write_all(bad, v); return bad; };

    refused_untouched(g_dir + "\\ses_does_not_exist.bin", ID, "missing file");
    refused_untouched(variant({}), ID, "empty file");
    refused_untouched(variant(std::vector<u8>(F.begin(), F.begin() + 100)), ID, "truncated to 100 bytes");
    refused_untouched(variant(std::vector<u8>(F.begin(), F.begin() + F.size() / 2)), ID, "truncated to half");
    refused_untouched(variant(std::vector<u8>(F.begin(), F.end() - 1)), ID, "truncated by 1 byte");
    { auto v = F; v.push_back(0); refused_untouched(variant(v), ID, "one trailing byte"); }
    { auto v = F; v[0] ^= 1; refused_untouched(variant(v), ID, "bad magic"); }
    { auto v = F; v[700] ^= 0x10; refused_untouched(variant(v), ID, "header bit flip (reserved area)"); }
    { auto v = F; v[208] ^= 0x01; refused_untouched(variant(v), ID, "header bit flip (rows of core 0)"); }
    { auto v = F; v[40] ^= 0x01; refused_untouched(variant(v), ID, "header bit flip (GDP core count)"); }
    {   // other version with a valid header CRC
        auto v = F; u32 ver = SESSION_VERSION + 1; memcpy(&v[8], &ver, 4);
        const u32 c = crc32c(0, v.data(), 1020); memcpy(&v[1020], &c, 4);
        refused_untouched(variant(v), ID, "next format version (valid header CRC)");
        ver = SESSION_VERSION - 1; memcpy(&v[8], &ver, 4);
        const u32 c1 = crc32c(0, v.data(), 1020); memcpy(&v[1020], &c1, 4);
        refused_untouched(variant(v), ID, "previous format version (valid header CRC)");
    }
    {   // inconsistent header with a valid CRC: n_tokens != pos
        auto v = F; i32 nt = 19; memcpy(&v[144], &nt, 4);
        const u32 c = crc32c(0, v.data(), 1020); memcpy(&v[1020], &c, 4);
        refused_untouched(variant(v), ID, "inconsistent header (valid header CRC)");
    }
    {   // a core announcing more rows than pos, and rows for a core that does not exist (valid CRC)
        auto v = F; i32 r = 21; memcpy(&v[208 + 4], &r, 4);
        u32 c = crc32c(0, v.data(), 1020); memcpy(&v[1020], &c, 4);
        refused_untouched(variant(v), ID, "core 1 with 21 rows at pos 20 (valid CRC)");
        v = F; r = 20; memcpy(&v[208 + 8], &r, 4);
        c = crc32c(0, v.data(), 1020); memcpy(&v[1020], &c, 4);
        refused_untouched(variant(v), ID, "rows for a third core of two (valid CRC)");
    }
    {   // the same refusals through the buffered path
        SessionLoadOpts lb; lb.unbuffered = false;
        refused_untouched(variant(std::vector<u8>(F.begin(), F.end() - 1)), ID, "truncated by 1 byte, buffered", lb);
        auto v = F; v[v.size() - 10] ^= 0x01; lb.verify_first = true;
        refused_untouched(variant(v), ID, "attention corrupted, verify_first, buffered", lb);
    }
    refused_untouched(good, ID ^ 1, "another checkpoint identity");
    // corrupted payload: found while streaming -> the cores are reset
    { auto v = F; v[1024 + 3] ^= 0x80; refused_reset(variant(v), "token ids corrupted"); }
    { auto v = F; v[1024 + 80 + 4 + 50] ^= 0x01; refused_reset(variant(v), "extra blob corrupted"); }
    { auto v = F; v[1024 + 84 + 104 + 2000] ^= 0x04; refused_reset(variant(v), "GDP state corrupted"); }
    { auto v = F; v[v.size() - 10] ^= 0x01; refused_reset(variant(v), "attention cache corrupted (last piece)"); }
    { auto v = F; v[v.size() - 2] ^= 0x01; refused_reset(variant(v), "CRC of the last piece corrupted"); }
    {   // two GDP pieces of 4096 + 4 bytes swapped (both CRCs are valid for their content)
        auto v = F; const size_t p0 = 1024 + 84 + 104, L = 4100;
        std::vector<u8> t(v.begin() + p0, v.begin() + p0 + L);
        std::copy(v.begin() + p0 + L, v.begin() + p0 + 2 * L, v.begin() + p0);
        std::copy(t.begin(), t.end(), v.begin() + p0 + L);
        refused_reset(variant(v), "two GDP pieces swapped");
    }
    {   // with verify_first the same corruption leaves the cores untouched
        auto v = F; v[v.size() - 10] ^= 0x01;
        SessionLoadOpts lo; lo.verify_first = true;
        refused_untouched(variant(v), ID, "attention corrupted, verify_first", lo);
    }
    // wrong cores
    {
        std::string e;
        Model c = make_model(sh, 3, 2, false, false, 64);                    // fp32 caches
        EXPECT(!session_load(good, ID, c.g, c.a, &got, &e)); printf("   %-44s -> %s\n", "FP8 session into fp32 cores", shortp(e).c_str());
        free_model(c);
        c = make_model(sh, 3, 2, true, false, 64, 7, true);                  // FP8 indexer query
        EXPECT(!session_load(good, ID, c.g, c.a, &got, &e)); printf("   %-44s -> %s\n", "FP8 query mismatch", shortp(e).c_str());
        free_model(c);
        c = make_model(sh, 3, 1, true, false, 64);
        EXPECT(!session_load(good, ID, c.g, c.a, &got, &e)); printf("   %-44s -> %s\n", "one attention core less", shortp(e).c_str());
        free_model(c);
        c = make_model(sh, 4, 2, true, false, 64);
        EXPECT(!session_load(good, ID, c.g, c.a, &got, &e)); printf("   %-44s -> %s\n", "one GDP core more", shortp(e).c_str());
        free_model(c);
        Shape s2 = sh; s2.g.dv = 32;
        c = make_model(s2, 3, 2, true, false, 64);
        EXPECT(!session_load(good, ID, c.g, c.a, &got, &e)); printf("   %-44s -> %s\n", "other GDP dv", shortp(e).c_str());
        free_model(c);
        Shape s3 = tiny_shape(16);
        c = make_model(s3, 3, 2, true, false, 64);
        EXPECT(!session_load(good, ID, c.g, c.a, &got, &e)); printf("   %-44s -> %s\n", "other idx_topk", shortp(e).c_str());
        free_model(c);
        c = make_model(sh, 3, 2, true, false, 19);
        EXPECT(!session_load(good, ID, c.g, c.a, &got, &e)); printf("   %-44s -> %s\n", "max_ctx 19 < 20 tokens", shortp(e).c_str());
        free_model(c);
    }
    // the good file still loads into b, with verify_first too
    {
        std::string e;
        SessionLoadOpts lo; lo.verify_first = true;
        const int top = *std::max_element(meta.tokens.begin(), meta.tokens.end());
        lo.vocab = std::max(1, top);                                         // one id too many
        refused_untouched(good, ID, "a token id outside the vocabulary", lo);
        lo.vocab = std::max(top, meta.pending) + 1;
        EXPECT(session_load(good, ID, b.g, b.a, &got, &e, lo));
        EXPECT(meta_eq(got, meta));
        EXPECT(state_crc(b) == state_crc(a));
    }
    // failed saves: the previous file stays, no temporary file is left
    {
        std::string e;
        SessionSaveOpts f; f.piece_bytes = 4096;
        const SessionMeta m2 = make_meta(7, 1, 0);
        Model c = make_model(sh, 3, 2, true, false, 64);
        drive(c, 7, 3, nullptr);
        const long long total = (long long)session_file_bytes(c.g, c.a, 7, 7, 0, 4096);
        for (int unb = 0; unb < 2; unb++)
            for (long long at : {0ll, 4096ll, 9000ll, 20000ll, total - 1}) {      // first block, a later hand-over, the last block
                f.dbg_fail_after = at; f.unbuffered = unb != 0;
                e.clear();
                EXPECT(!session_save(good, ID, m2, c.g, c.a, &e, f));
                if (at == 20000) printf("   %-44s -> %s\n", unb ? "save failing after 20000 bytes" : "save failing after 20000 bytes, buffered", shortp(e).c_str());
                std::vector<u8> G;
                EXPECT(read_all(good, G) && G == F);
                EXPECT(count_tmp(g_dir, "ses_good.bin") == 0);
            }
        EXPECT(!session_save(g_dir + "\\ses_no_such_dir\\x.bin", ID, m2, c.g, c.a, &e)); printf("   %-44s -> %s\n", "save into a missing directory", shortp(e).c_str());
        // a leftover temporary file of a killed process (even a large or read-protected one is simply replaced)
        write_all(good + ".tmp", std::vector<u8>(5000, 0xEE));
        EXPECT(count_tmp(g_dir, "ses_good.bin") == 1);
        // a successful save replaces the file
        EXPECT(session_save(good, ID, m2, c.g, c.a, &e, so));
        EXPECT(session_peek(good, &in, &e) && in.pos == 7);
        EXPECT(count_tmp(g_dir, "ses_good.bin") == 0);
        free_model(c);
    }
    // no cores at all (meta only)
    {
        std::string e;
        const SessionMeta m3 = make_meta(3, 4, 10);
        EXPECT(session_save(good, 5, m3, {}, {}, &e));
        SessionMeta g3;
        EXPECT(session_load(good, 5, {}, {}, &g3, &e));
        EXPECT(meta_eq(g3, m3));
    }
    free_model(a); free_model(b);
    remove_file(good); remove_file(bad);
}

// ---------------------------------------------------------------------------------------------- 4. long paths
static void test_long_path() {
    printf("-- long path\n");
    std::string dir = g_dir + "\\ses_long";
    CreateDirectoryW(widen_path(dir).c_str(), nullptr);
    for (int i = 0; i < 4; i++) {
        dir += "\\a_rather_long_directory_name_to_exceed_the_windows_path_limit_" + std::to_string(i);
        CreateDirectoryW(widen_path(dir).c_str(), nullptr);
    }
    const std::string path = dir + "\\session_with_a_long_name.bin";
    printf("   path of %zu characters\n", path.size());
    EXPECT(path.size() > 300);
    Model a = make_model(tiny_shape(8), 2, 2, false, false, 64);
    drive(a, 11, 1, nullptr);
    const SessionMeta m = make_meta(11, 2, 5);
    std::string e;
    EXPECT(session_save(path, 1, m, a.g, a.a, &e));
    if (!e.empty()) printf("   %s\n", e.c_str());
    SessionInfo in;
    EXPECT(session_peek(path, &in, &e) && in.pos == 11);
    const u32 c = state_crc(a);
    for (auto* g : a.g) gpu::gdp_reset(g);
    SessionMeta g;
    EXPECT(session_load(path, 1, a.g, a.a, &g, &e));
    EXPECT(meta_eq(g, m) && state_crc(a) == c);
    free_model(a);
    remove_file(path);
    for (int i = 4; i >= 0; i--) { RemoveDirectoryW(widen_path(dir).c_str()); dir = dir.substr(0, dir.rfind('\\')); }
}

// ---------------------------------------------------------------------------------------------- 5. identity + CRC
static void test_identity(const std::string& t1, const std::string& t2, const std::string& tk8) {
    printf("-- CRC32C and checkpoint identity\n");
    EXPECT(crc32c(0, "123456789", 9) == 0xE3069283u);
    {   // unaligned / chunked equals whole
        std::vector<u8> v(100003);
        for (size_t i = 0; i < v.size(); i++) v[i] = (u8)(i * 131 + (i >> 7));
        const u32 whole = crc32c(0, v.data(), v.size());
        EXPECT(crc32c(crc32c(0, v.data(), 13), v.data() + 13, v.size() - 13) == whole);
        u32 bitwise = ~0u;                                   // reference: bitwise CRC32C
        for (u8 x : v) { bitwise ^= x; for (int k = 0; k < 8; k++) bitwise = (bitwise >> 1) ^ (0x82F63B78u & (0u - (bitwise & 1))); }
        EXPECT(~bitwise == whole);
    }
    if (t1.empty() || t2.empty() || tk8.empty()) { printf("   identity: no tiny checkpoints given (--tiny/--tiny2/--tk8): NOT RUN\n"); return; }
    Checkpoint a = Checkpoint::open(t1), b = Checkpoint::open(t2), c = Checkpoint::open(tk8);
    Timer t;
    const u64 ia = session_identity(a);
    const double ms = t.ms();
    const u64 ia2 = session_identity(Checkpoint::open(t1)), ib = session_identity(b), ic = session_identity(c);
    printf("   tiny seed 1 %016llx (%.2f ms), again %016llx, seed 2 %016llx, seed 1 topk 8 %016llx\n", (unsigned long long)ia, ms,
           (unsigned long long)ia2, (unsigned long long)ib, (unsigned long long)ic);
    EXPECT(ia == ia2);
    EXPECT(ia != ib);
    EXPECT(ia != ic);
    // A "fine-tuned sibling": same layout and params, one BF16 weight tensor per shard changed, none of them inside the
    // start / middle / end windows of its shard (made by the review from build\ses_tiny, see the report).
    if (g_tinyft.empty()) { printf("   fine-tuned sibling (--tinyft): NOT RUN\n"); return; }
    const u64 ift = session_identity(Checkpoint::open(g_tinyft));
    printf("   sibling with one changed weight tensor per shard: %016llx %s\n", (unsigned long long)ift,
           ift != ia ? "(differs)" : "(SAME IDENTITY: a session of the other model would be accepted)");
    EXPECT(ift != ia);
}

// ---------------------------------------------------------------------------------------------- 7. review tests
// 7a. Export / import across the chunk boundaries of a progressive cache, against references that do not use the
// functions under test: the caches are filled on the device with a hash of the word index; the exported bytes must be
// that hash computed on the host; imported rows (host hash) are checked by a device kernel.
static void test_vmm_boundaries() {
    printf("-- export / import across the chunks of a progressive cache (host hash vs device hash)\n");
    const Shape nano = nano_shape();
    const int n = 20000;
    for (int fp8 = 0; fp8 < 2; fp8++) {
        Model a = make_model(nano, 0, 1, fp8, true, n + 1);
        gpu::AttCore* c = a.a[0];
        const gpu::AttCacheLayout l = gpu::attn_cache_layout(c);
        const dptr base[3] = {fp8 ? gpu::attn_KV8(c) : gpu::attn_K(c), fp8 ? gpu::attn_IK8(c) : gpu::attn_V(c), fp8 ? 0 : gpu::attn_IK(c)};
        gpu::attn_dbg_set_len(c, n);
        for (int x = 0; x < l.n_arrays; x++) { EXPECT(l.stride[x] % 4 == 0); fill_w(base[x], (u64)n * l.stride[x] / 4, seed_of(fp8, x, 31)); }
        const bool multi = gpu::attn_progressive(c) && gpu::attn_bytes_committed(c) > (size_t)l.n_arrays * (4u << 20);
        // export in uneven pieces (and once as a whole): every word must be the host hash
        size_t bad = 0, words = 0;
        for (int piece : {1777, n}) {
            std::vector<u8> buf((size_t)piece * l.bytes_per_token);
            for (int r0 = 0; r0 < n; r0 += piece) {
                const int m = std::min(piece, n - r0);
                void* p[3] = {nullptr, nullptr, nullptr};
                u8* b = buf.data();
                for (int x = 0; x < l.n_arrays; x++) { p[x] = b; b += (size_t)m * l.stride[x]; }
                gpu::attn_export(c, r0, m, p);
                for (int x = 0; x < l.n_arrays; x++) {
                    const u64 w0 = (u64)r0 * l.stride[x] / 4, nw = (u64)m * l.stride[x] / 4;
                    const u64 sd = seed_of(fp8, x, 31);
                    for (u64 i = 0; i < nw; i++) { u32 v; memcpy(&v, (u8*)p[x] + i * 4, 4); bad += v != h_word(sd, w0 + i); }
                    words += nw;
                }
            }
        }
        EXPECT(bad == 0);
        // import (host hash, another seed) into a fresh progressive core with another chunk size, in uneven pieces
        gpu::AttOpts o; o.fp8 = fp8; o.grow = true; o.chunk_bytes = 6u << 20;
        std::vector<f32> qw((size_t)nano.a.dim, 1.0f), qb((size_t)nano.a.dim, 0.0f), kw((size_t)nano.a.idx_dim, 1.0f), kb((size_t)nano.a.idx_dim, 0.0f);
        gpu::AttCore* d = gpu::attn_create(nano.a, qw, qb, kw, kb, n + 7, o);
        const dptr dbase[3] = {fp8 ? gpu::attn_KV8(d) : gpu::attn_K(d), fp8 ? gpu::attn_IK8(d) : gpu::attn_V(d), fp8 ? 0 : gpu::attn_IK(d)};
        {
            const int piece = 3001;
            std::vector<u8> buf((size_t)piece * l.bytes_per_token);
            for (int r0 = 0; r0 < n; r0 += piece) {
                const int m = std::min(piece, n - r0);
                void* p[3] = {nullptr, nullptr, nullptr};
                u8* b = buf.data();
                for (int x = 0; x < l.n_arrays; x++) {
                    p[x] = b;
                    const u64 w0 = (u64)r0 * l.stride[x] / 4, nw = (u64)m * l.stride[x] / 4;
                    for (u64 i = 0; i < nw; i++) { const u32 v = h_word(seed_of(fp8, x, 77), w0 + i); memcpy(b + i * 4, &v, 4); }
                    b += (size_t)m * l.stride[x];
                }
                gpu::attn_import(d, r0, m, p);
            }
        }
        EXPECT(gpu::attn_len(d) == n);
        u32 dev_bad = 0;
        for (int x = 0; x < l.n_arrays; x++) dev_bad += check_w(dbase[x], (u64)n * l.stride[x] / 4, seed_of(fp8, x, 77));
        EXPECT(dev_bad == 0);
        EXPECT(check_w(dbase[0], (u64)n * l.stride[0] / 4, seed_of(fp8, 0, 78)) != 0);      // the checker itself can fail
        printf("   %s caches, %d rows, %.1f MB committed in %s: export %zu words, %zu differ from the host hash; import: %u words differ on the device\n",
               fp8 ? "FP8 " : "fp32", n, gpu::attn_bytes_committed(c) / 1048576.0, multi ? "several chunks per array" : "ONE CHUNK (VMM unavailable?)",
               words, bad, dev_bad);
        gpu::attn_destroy(d);
        free_model(a);
    }
}

// 7b. Work queued on another (non-blocking) stream when session_save is called: the file must hold the state AFTER it.
static void test_stream_sync() {
    printf("-- session_save while another stream still has queued work\n");
    const std::string path = g_dir + "\\ses_stream.bin";
    const Shape nano = nano_shape();
    int stale = 0;
    for (int rep = 0; rep < 3; rep++) {
        Model a = make_model(nano, 2, 2, true, false, 256);
        drive(a, 40, 1, nullptr);
        gpu::sync();
        const u64 nbig = (u64)48 << 20;                      // 192 MB of floats: the fills below keep the stream busy ~tens of ms
        dptr big = gpu::alloc_n<f32>(nbig);
        gpu::Stream s = gpu::stream_create(true);
        {
            gpu::StreamScope sc(s);
            for (int i = 0; i < 12; i++) fill_f(big, nbig, (u64)i, -1.0f, 1.0f);
            drive(a, 41, 1, nullptr);                        // one more token on every core, queued behind the fills
            gpu::flush();
        }
        std::string e;
        const SessionMeta meta = make_meta(41, 1, 0);
        SessionSaveOpts so; so.durable = false;
        EXPECT(session_save(path, 3, meta, a.g, a.a, &e, so));
        gpu::sync();
        const u32 truth = state_crc(a);                      // the state once everything has run
        Model b = make_model(nano, 2, 2, true, false, 256);
        SessionMeta got;
        EXPECT(session_load(path, 3, b.g, b.a, &got, &e));
        if (state_crc(b) != truth) stale++;
        gpu::stream_destroy(s);
        gpu::release(big);
        free_model(a); free_model(b);
    }
    printf("   %d of 3 saves missed the queued work%s\n", stale, stale ? "  [STALE STATE SAVED]" : "");
    EXPECT(stale == 0);
    remove_file(path);
}

static void put32(std::vector<u8>& v, size_t off, u32 x) { memcpy(&v[off], &x, 4); }
static void put64(std::vector<u8>& v, size_t off, u64 x) { memcpy(&v[off], &x, 8); }
static void reseal(std::vector<u8>& v) { put32(v, 1020, crc32c(0, v.data(), 1020)); }      // header CRC

// 7c. Headers with a VALID CRC announcing absurd sizes (a buggy or hostile writer): refused at once, without building
// anything proportional to the announced sizes; and the payload of one session under the header of another.
static void test_hostile() {
    printf("-- hostile headers (valid CRC) and spliced files\n");
    const u64 ID = 77;
    const Shape sh = tiny_shape(8);
    const std::string fa = g_dir + "\\ses_ha.bin", fb = g_dir + "\\ses_hb.bin", bad = g_dir + "\\ses_hbad.bin";
    Model a = make_model(sh, 3, 2, true, false, 64), b = make_model(sh, 3, 2, true, false, 64);
    drive(a, 20, 1, nullptr);
    drive(b, 20, 2, nullptr);
    std::string e;
    SessionSaveOpts so; so.piece_bytes = 4096;
    EXPECT(session_save(fa, ID, make_meta(20, 5, 100), a.g, a.a, &e, so));
    EXPECT(session_save(fb, ID, make_meta(20, 6, 100), b.g, b.a, &e, so));
    std::vector<u8> A, B;
    EXPECT(read_all(fa, A) && read_all(fb, B) && A.size() == B.size());
    Model c = make_model(sh, 3, 2, true, false, 64);
    drive(c, 7, 42, nullptr);
    const u32 crc_c = state_crc(c);
    SessionMeta got;
    auto refused_fast = [&](std::vector<u8> v, const char* what) {
        reseal(v);
        write_all(bad, v);
        PROCESS_MEMORY_COUNTERS m0, m1;
        K32GetProcessMemoryInfo(GetCurrentProcess(), &m0, sizeof m0);
        Timer t;
        std::string er;
        const bool ok = session_load(bad, ID, c.g, c.a, &got, &er);
        const double ms = t.ms();
        K32GetProcessMemoryInfo(GetCurrentProcess(), &m1, sizeof m1);
        const double grew = ((double)m1.PeakPagefileUsage - (double)m0.PeakPagefileUsage) / 1048576.0;
        const bool cheap = ms < 20.0 && grew < 8.0;
        printf("   %-44s -> %s (%.1f ms, peak commit +%.0f MB)%s\n", what, ok ? "LOADED" : shortp(er).c_str(), ms, grew,
               cheap ? "" : "  [NOT REFUSED AT ONCE]");
        EXPECT(!ok);
        EXPECT(cheap);
        EXPECT(state_crc(c) == crc_c);
    };
    // header offsets (session.cpp Hdr): 32 piece_bytes, 36 rows_per_chunk, 40 n_gdp, 64 g_floats, 72 n_att, 112 a_stride[3],
    // 136 n_ctx, 140 pos, 144 n_tokens, 192 extra_bytes, 208 a_rows[]
    { auto v = A; for (size_t o : {136, 140, 144}) put32(v, o, 200000000u); if (SESSION_VERSION >= 2) for (int i = 0; i < 2; i++) put32(v, 208 + 4 * (size_t)i, 200000000u);
      refused_fast(v, "200 M tokens announced in a 30 KB file"); }
    { auto v = A; put32(v, 72, 6000000u); refused_fast(v, "6 M attention cores announced"); }
    { auto v = A; put32(v, 40, 0x7FFFFFFFu); put64(v, 64, 0); refused_fast(v, "2^31 GDP cores of 0 floats announced"); }
    { auto v = A; put64(v, 64, 0x4000000000000000ull); refused_fast(v, "GDP state of 2^62 floats announced"); }
    { auto v = A; put64(v, 112, 0xFFFFFFFFFFFFFF00ull); put32(v, 36, 1); refused_fast(v, "row stride of 2^64 - 256 bytes announced"); }
    { auto v = A; put64(v, 192, (u64)1 << 30); refused_fast(v, "1 GB extra blob announced"); }
    // payload of B under the header of A (same shapes, same sizes; every piece CRC of B is valid for its content)
    {
        std::vector<u8> v(A.begin(), A.begin() + 1024);
        v.insert(v.end(), B.begin() + 1024, B.end());
        write_all(bad, v);
        std::string er;
        const bool ok = session_load(bad, ID, c.g, c.a, &got, &er);
        printf("   %-44s -> %s\n", "payload of another session under this header", ok ? "LOADED  [state of B with the meta of A]" : shortp(er).c_str());
        EXPECT(!ok);
    }
    free_model(a); free_model(b); free_model(c);
    remove_file(fa); remove_file(fb); remove_file(bad);
}

// 7f. The block writer / reader on many alignments: sessions without cores (tokens + extra blob only) of random sizes
// and piece sizes, unbuffered and buffered; the file size must be the announced one and the meta come back identical.
static void test_pipe_stress() {
    printf("-- block writer / reader: random sizes and piece sizes (meta-only sessions)\n");
    const std::string path = g_dir + "\\ses_stress.bin";
    HRng r(2026);
    int bad = 0, n = 0;
    u64 bytes = 0;
    for (int it = 0; it < 240; it++) {
        const int ntok = it % 7 == 0 ? 0 : (int)(r.next() % 30000);
        const size_t extra = it % 5 == 0 ? 0 : (size_t)(r.next() % 200000);
        size_t piece = 4096 + (size_t)(r.next() % 60000);
        if (it % 3 == 0) piece = (size_t)4096 << (r.next() % 5);          // block multiples too
        if (it % 11 == 0) piece = 16u << 20;
        SessionMeta m = make_meta(ntok, it, extra);
        SessionSaveOpts so; so.piece_bytes = piece; so.durable = false; so.unbuffered = it % 2 == 0;
        SessionLoadOpts lo; lo.unbuffered = it % 4 < 2; lo.verify_first = it % 8 == 3;
        std::string e;
        SessionStats st;
        SessionMeta g;
        const bool ok = session_save(path, (u64)it, m, {}, {}, &e, so, &st) && file_size(path) == st.file_bytes &&
                        st.file_bytes == session_file_bytes({}, {}, 0, (size_t)ntok, extra, piece) && st.unbuffered == so.unbuffered &&
                        session_load(path, (u64)it, {}, {}, &g, &e, lo) && meta_eq(g, m);
        if (!ok) { if (!bad) printf("   FIRST FAILURE: %d tokens, %zu extra bytes, pieces of %zu: %s\n", ntok, extra, piece, shortp(e).c_str()); bad++; }
        n++; bytes += st.file_bytes;
    }
    printf("   %d sessions (%.1f MB), %d wrong\n", n, bytes / 1048576.0, bad);
    EXPECT(bad == 0);
    remove_file(path);
}

// 7d. The file against a reader written from the format description alone (session.h + the header offsets), with a
// bitwise CRC32C and the state fetched through the raw cache pointers (not attn_export): every state component must
// be in the file, at its place, byte for byte — S, the conv history, K / V rows with their FP8 scale bytes, the
// indexer keys, the row counts, tokens, pending token, RNG, extra blob.
static u32 ref_crc32c(u32 crc, const u8* p, size_t n) {
    u32 c = ~crc;
    for (size_t i = 0; i < n; i++) { c ^= p[i]; for (int k = 0; k < 8; k++) c = (c >> 1) ^ (0x82F63B78u & (0u - (c & 1))); }
    return ~c;
}
static u32 get32(const std::vector<u8>& v, size_t off) { u32 x; memcpy(&x, &v[off], 4); return x; }
static u64 get64(const std::vector<u8>& v, size_t off) { u64 x; memcpy(&x, &v[off], 8); return x; }
static void test_format_reference() {
    printf("-- file contents against an independent reader of the format\n");
    for (int fp8 = 0; fp8 < 2; fp8++) {
        const Shape sh = tiny_shape(8);
        const int N = 50, P = 5000;        // pieces that end neither on a block nor on the S / history boundary
        Model a = make_model(sh, 3, 2, fp8, fp8 != 0, 64);
        drive(a, N, 5, nullptr);
        const SessionMeta meta = make_meta(N, 4, 7000);          // has_rng, pending set, extra blob of two pieces
        const std::string path = g_dir + "\\ses_ref.bin";
        std::string e;
        SessionSaveOpts so; so.piece_bytes = P;
        const u64 ID = 0x0123456789ABCDEFull;
        EXPECT(session_save(path, ID, meta, a.g, a.a, &e, so));
        std::vector<u8> F;
        EXPECT(read_all(path, F));
        // ---- header
        const gpu::AttCacheLayout l = gpu::attn_cache_layout(a.a[0]);
        const u32 rpc = std::max<u32>(1, (u32)(P / l.bytes_per_token));
        bool hdr = F.size() >= 1024 && memcmp(F.data(), "NCSESS1\n", 8) == 0 && get32(F, 8) == SESSION_VERSION && get32(F, 12) == 1024 &&
                   get64(F, 16) == ID && get64(F, 24) == F.size() && get32(F, 32) == (u32)P && get32(F, 36) == rpc &&
                   get32(F, 40) == 3 && get32(F, 44) == (u32)sh.g.heads && get32(F, 48) == (u32)sh.g.dk && get32(F, 52) == (u32)sh.g.dv &&
                   get32(F, 56) == (u32)sh.g.r && get32(F, 60) == (u32)sh.g.conv && get64(F, 64) == gpu::gdp_state_floats(a.g[0]) &&
                   get32(F, 72) == 2 && get32(F, 76) == (u32)sh.a.dim && get32(F, 80) == (u32)sh.a.heads && get32(F, 84) == (u32)sh.a.head_dim &&
                   get32(F, 88) == (u32)sh.a.idx_heads && get32(F, 92) == (u32)sh.a.idx_dim && get32(F, 96) == (u32)sh.a.idx_topk &&
                   get32(F, 100) == (u32)fp8 && get32(F, 104) == 0 && get32(F, 108) == (u32)l.n_arrays &&
                   get64(F, 112) == l.stride[0] && get64(F, 120) == l.stride[1] && get64(F, 128) == l.stride[2] &&
                   get32(F, 136) == (u32)N && get32(F, 140) == (u32)N && get32(F, 144) == (u32)N && get32(F, 148) == (u32)meta.pending &&
                   get32(F, 152) == 1 && get64(F, 192) == 7000 && get32(F, 208) == (u32)N && get32(F, 212) == (u32)N && get32(F, 216) == 0 &&
                   get32(F, 1020) == ref_crc32c(0, F.data(), 1020);
        for (int i = 0; i < 4 && hdr; i++) hdr = get64(F, 160 + 8 * (size_t)i) == meta.rng[i];
        EXPECT(hdr);
        // ---- the expected payload, piece by piece, from the raw state
        std::vector<std::vector<u8>> pieces;
        auto blob = [&](const std::vector<u8>& v) {
            for (size_t off = 0; off < v.size(); off += (size_t)P) pieces.emplace_back(v.begin() + off, v.begin() + std::min(v.size(), off + (size_t)P));
        };
        { std::vector<u8> t((size_t)N * 4); memcpy(t.data(), meta.tokens.data(), t.size()); blob(t); }
        blob(meta.extra);
        const size_t sfl = (size_t)sh.g.heads * sh.g.dv * sh.g.dk, cfl = (size_t)sh.g.channels() * (sh.g.conv - 1);
        EXPECT(sfl + cfl == gpu::gdp_state_floats(a.g[0]));
        for (auto* g : a.g) {
            std::vector<u8> st = gpu::download_vec<u8>(gpu::gdp_S(g), sfl * 4), hi = gpu::download_vec<u8>(gpu::gdp_hist(g), cfl * 4);
            st.insert(st.end(), hi.begin(), hi.end());
            blob(st);
        }
        for (auto* c : a.a) {
            const dptr base[3] = {fp8 ? gpu::attn_KV8(c) : gpu::attn_K(c), fp8 ? gpu::attn_IK8(c) : gpu::attn_V(c), fp8 ? 0 : gpu::attn_IK(c)};
            for (int r0 = 0; r0 < N; r0 += (int)rpc) {
                const int m = std::min((int)rpc, N - r0);
                std::vector<u8> piece;
                for (int x = 0; x < l.n_arrays; x++) {
                    const std::vector<u8> rows = gpu::download_vec<u8>(base[x] + (size_t)r0 * l.stride[x], (size_t)m * l.stride[x]);
                    piece.insert(piece.end(), rows.begin(), rows.end());
                }
                pieces.push_back(std::move(piece));
            }
        }
        // ---- compare
        size_t at = 1024, bad_piece = 0, bad_crc = 0;
        const u32 hcrc = F.size() >= 1024 ? get32(F, 1020) : 0;
        for (size_t i = 0; i < pieces.size(); i++) {
            const std::vector<u8>& q = pieces[i];
            if (at + q.size() + 4 > F.size()) { bad_piece++; break; }
            if (memcmp(&F[at], q.data(), q.size()) != 0) bad_piece++;
            const u64 serial = i;
            const u32 seed = ref_crc32c(hcrc ^ 0x5E55105Eu, (const u8*)&serial, 8);
            if (get32(F, at + q.size()) != ref_crc32c(seed, q.data(), q.size())) bad_crc++;
            at += q.size() + 4;
        }
        EXPECT(bad_piece == 0);
        EXPECT(bad_crc == 0);
        EXPECT(at == F.size());
        printf("   %s: %zu bytes, header %s, %zu pieces: %zu with other content, %zu with another CRC, %zu bytes not accounted for\n",
               fp8 ? "FP8 " : "fp32", F.size(), hdr ? "as specified" : "DIFFERENT", pieces.size(), bad_piece, bad_crc, F.size() - std::min(at, F.size()));
        free_model(a);
        remove_file(path);
    }
}

// 7e. An attention core that holds fewer rows than the trunk (the cache of the MTP draft head: one row per true pair,
// pos - 1 rows when the last sampled token was not fed): saved with aux_att, restored with its own row count, and the
// continuation of every core is bit-identical.
static void step_core(Model& m, size_t i, int pos, u64 salt, std::vector<f32>* out) {
    const gpu::AttDims& ad = m.sh.a;
    fill_f(m.qkv, (u64)ad.qkv_cols(), seed_of(salt, (u64)pos, 300 + i), -1.5f, 1.5f);
    fill_f(m.ikw, (u64)ad.ikw_cols(), seed_of(salt, (u64)pos, 400 + i), -1.5f, 1.5f);
    fill_f(m.iq, (u64)ad.iq_cols(), seed_of(salt, (u64)pos, 500 + i), -1.5f, 1.5f);
    gpu::attn_step(m.a[i], m.qkv, m.ikw, m.iq, m.o, 1, pos);
    if (out) { auto v = gpu::download_vec<f32>(m.o, (size_t)ad.out_cols()); out->insert(out->end(), v.begin(), v.end()); }
}
static void test_aux() {
    printf("-- an auxiliary attention core with fewer rows (MTP head cache)\n");
    const Shape sh = tiny_shape(8);
    const std::string path = g_dir + "\\ses_aux.bin";
    const int N = 30, M = 9;
    for (int lag : {1, 30}) {                                // the aux core holds N - lag rows (lag = N: empty)
        Model a = make_model(sh, 2, 3, true, true, 64);
        auto run = [&](Model& m, int from_trunk, int from_aux, int steps, std::vector<f32>* out) {
            for (int t = 0; t < steps; t++) {
                for (size_t i = 0; i < 2; i++) step_core(m, i, from_trunk + t, 7, out);
                step_core(m, 2, from_aux + t, 7, out);
            }
        };
        for (int t = 0; t < N; t++) {
            for (size_t i = 0; i < 2; i++) step_core(a, i, t, 7, nullptr);
            if (t < N - lag) step_core(a, 2, t, 7, nullptr);
        }
        if (lag == 1) {                                      // speculative rows written and dropped again, as the draft head does
            step_core(a, 2, N - 1, 99, nullptr); step_core(a, 2, N, 99, nullptr);
            gpu::attn_truncate(a.a[2], N - 1);
        }
        const SessionMeta meta = make_meta(N, 2, 16);
        std::string e;
        SessionSaveOpts so; so.piece_bytes = 4096; so.aux_att = 1;
        EXPECT(session_save(path, 11, meta, a.g, a.a, &e, so));
        SessionInfo in;
        EXPECT(session_peek(path, &in, &e) && in.n_att == 3 && in.n_ctx == N && in.att_rows.size() == 3 && in.att_rows[0] == N &&
               in.att_rows[1] == N && in.att_rows[2] == N - lag);
        const u32 crc_a = state_crc(a);
        std::vector<f32> oa, ob;
        run(a, N, N - lag, M, &oa);
        Model b = make_model(sh, 2, 3, true, false, 64);
        for (int t = 0; t < 5; t++) for (size_t i = 0; i < 3; i++) step_core(b, i, t, 55, nullptr);      // dirty
        SessionMeta got;
        EXPECT(session_load(path, 11, b.g, b.a, &got, &e));
        EXPECT(meta_eq(got, meta) && state_crc(b) == crc_a);
        EXPECT(gpu::attn_len(b.a[0]) == N && gpu::attn_len(b.a[1]) == N && gpu::attn_len(b.a[2]) == N - lag);
        run(b, N, N - lag, M, &ob);
        const bool same = oa.size() == ob.size() && !oa.empty() && memcmp(oa.data(), ob.data(), oa.size() * 4) == 0;
        EXPECT(same);
        Model s = make_model(sh, 2, 3, true, false, N - 1);          // cores one row too small for the trunk
        EXPECT(!session_load(path, 11, s.g, s.a, &got, &e));
        printf("   trunk %d rows, auxiliary core %d rows: %zu outputs after the reload %s; too small cores -> %s\n", N, N - lag, oa.size(),
               same ? "bit-identical" : "MISMATCH", shortp(e).c_str());
        free_model(a); free_model(b); free_model(s);
    }
    remove_file(path);
}

// ---------------------------------------------------------------------------------------------- 6. measurements
// Lowest "available physical memory" of the machine while it lives (sampled every 5 ms): what a save takes from the
// RAM the other programs can get (dirty file-cache pages are not available until the disk has taken them).
struct AvailDip {
    std::atomic<bool> stop{false};
    u64 start = 0;
    std::atomic<u64> low{~0ull};
    std::thread th;
    static u64 avail() { MEMORYSTATUSEX ms; ms.dwLength = sizeof ms; GlobalMemoryStatusEx(&ms); return ms.ullAvailPhys; }
    AvailDip() {
        start = avail(); low = start;
        th = std::thread([this] { while (!stop) { const u64 a = avail(); if (a < low) low = a; Sleep(5); } });
    }
    double mb() { stop = true; if (th.joinable()) th.join(); return ((double)start - (double)low.load()) / 1048576.0; }
    ~AvailDip() { stop = true; if (th.joinable()) th.join(); }
};

static void bench(int ctx) {
    const Shape nano = nano_shape();
    const std::string path = g_dir + "\\ses_bench.bin";
    {   // leave 1 GB of VRAM to the desktop
        const double need = ((double)ctx * 8 * 648 + 64e6) / 1048576.0, fr = gpu::mem_free() / 1048576.0;
        if (fr < need + 1024.0) { printf("   %6d tokens: NOT RUN (%.0f MB of VRAM free, %.0f MB needed + 1024 MB kept free)\n", ctx, fr, need); return; }
    }
    Model a = make_model(nano, 32, 8, true, true, ctx);
    const u64 sfl = (u64)nano.g.heads * nano.g.dv * nano.g.dk;
    for (size_t i = 0; i < a.g.size(); i++) {
        fill_f(gpu::gdp_S(a.g[i]), sfl, seed_of(ctx, 1, i), -1, 1);
        fill_f(gpu::gdp_hist(a.g[i]), gpu::gdp_state_floats(a.g[i]) - sfl, seed_of(ctx, 2, i), -1, 1);
    }
    for (size_t i = 0; i < a.a.size(); i++) {
        gpu::attn_dbg_set_len(a.a[i], ctx);
        fill_w(gpu::attn_KV8(a.a[i]), (u64)ctx * gpu::attn_kv8_stride(a.a[i]) / 4, seed_of(ctx, 3, i));
        fill_w(gpu::attn_IK8(a.a[i]), (u64)ctx * gpu::attn_ik8_stride(a.a[i]) / 4, seed_of(ctx, 4, i));
        gpu::sync();                                               // short launches, nothing piles up in the queue
    }
    const u32 ca = state_crc(a);
    const SessionMeta m = make_meta(ctx, 1, 0);
    std::string e;
    SessionStats su, sb, lu, lb, lv;
    SessionSaveOpts bu; bu.unbuffered = false;                     // through the OS cache, flushed (what the module did before the review)
    double dip_b, dip_u;
    { AvailDip d; EXPECT(session_save(path, 9, m, a.g, a.a, &e, bu, &sb)); dip_b = d.mb(); }      // first: it gets the SSD at its best
    Sleep(300);
    { AvailDip d; EXPECT(session_save(path, 9, m, a.g, a.a, &e, {}, &su)); dip_u = d.mb(); }      // the default: unbuffered + flush. This is the file loaded below
    EXPECT(su.unbuffered && !sb.unbuffered);
    EXPECT(file_size(path) == su.file_bytes);
    free_model(a);
    Model b = make_model(nano, 32, 8, true, true, ctx);
    SessionMeta g;
    EXPECT(session_load(path, 9, b.g, b.a, &g, &e, {}, &lu));      // unbuffered: read from the SSD (the file is not in the OS cache)
    EXPECT(lu.unbuffered && state_crc(b) == ca && meta_eq(g, m));
    {   // the device-side check of two arrays: what was loaded is what the fill wrote (no host copy involved)
        u32 bad = 0;
        for (size_t i : {(size_t)0, b.a.size() - 1}) {
            bad += check_w(gpu::attn_KV8(b.a[i]), (u64)ctx * gpu::attn_kv8_stride(b.a[i]) / 4, seed_of(ctx, 3, i));
            bad += check_w(gpu::attn_IK8(b.a[i]), (u64)ctx * gpu::attn_ik8_stride(b.a[i]) / 4, seed_of(ctx, 4, i));
        }
        EXPECT(bad == 0);
    }
    SessionLoadOpts vf; vf.verify_first = true;
    for (auto* c : b.a) gpu::attn_reset(c);
    EXPECT(session_load(path, 9, b.g, b.a, &g, &e, vf, &lv));
    EXPECT(state_crc(b) == ca && meta_eq(g, m));
    SessionLoadOpts lbo; lbo.unbuffered = false;
    for (auto* c : b.a) gpu::attn_reset(c);
    EXPECT(session_load(path, 9, b.g, b.a, &g, &e, lbo, &lb));     // buffered, file not cached: the OS reads it into its cache
    EXPECT(!lb.unbuffered && state_crc(b) == ca && meta_eq(g, m));
    const double MB = su.file_bytes / 1048576.0;
    printf("   %6d tokens: file %8.1f MB (GDP %.1f MB + attention %.1f MB = %.0f B/token)\n", ctx, MB, su.gdp_bytes / 1048576.0,
           su.att_bytes / 1048576.0, ctx ? (double)su.att_bytes / ctx : 0.0);
    printf("      save (flushed)  unbuffered %7.3f s (%5.0f MB/s; flush+rename %.3f s) | buffered %7.3f s (%5.0f MB/s; flush+rename %.3f s)\n",
           su.sec, su.mb_s(), su.sec_flush, sb.sec, sb.mb_s(), sb.sec_flush);
    printf("      available RAM of the machine during the save: unbuffered -%.0f MB, buffered -%.0f MB\n", dip_u, dip_b);
    printf("      load (from SSD) unbuffered %7.3f s (%5.0f MB/s) | unbuffered + verify_first %7.3f s (%5.0f MB/s; verify pass %.3f s) | buffered %7.3f s (%5.0f MB/s)\n",
           lu.sec, lu.mb_s(), lv.sec, lv.mb_s(), lv.sec_verify, lb.sec, lb.mb_s());
    fflush(stdout);
    free_model(b);
    remove_file(path);
}

// A session file of more than 4 GB (--huge): the fp32 caches of 8 Nano attention cores at 220,000 tokens (an fp32
// session passes 4 GB at 209,700 tokens). Every offset beyond 2^32 is exercised: preallocation, writes, the final
// size, the block reads, the CRCs. The loaded caches are checked on the device against the hash they were filled with.
static void test_over_4gb() {
    printf("-- a session file larger than 4 GB (fp32 caches, 8 Nano attention cores, 220,000 tokens)\n");
    const Shape nano = nano_shape();
    const int ctx = 220000;
    const std::string path = g_dir + "\\ses_huge.bin";
    const double need = (double)ctx * 8 * 2560 / 1048576.0 + 64, fr = gpu::mem_free() / 1048576.0;
    if (fr < need + 1024.0) { printf("   NOT RUN (%.0f MB of VRAM free, %.0f MB needed + 1024 MB kept free)\n", fr, need); return; }
    auto arrays = [](gpu::AttCore* c, dptr* p) { p[0] = gpu::attn_K(c); p[1] = gpu::attn_V(c); p[2] = gpu::attn_IK(c); };
    Model a = make_model(nano, 0, 8, false, true, ctx);
    const gpu::AttCacheLayout l = gpu::attn_cache_layout(a.a[0]);
    for (size_t i = 0; i < a.a.size(); i++) {
        gpu::attn_dbg_set_len(a.a[i], ctx);
        dptr p[3];
        arrays(a.a[i], p);
        for (int x = 0; x < 3; x++) fill_w(p[x], (u64)ctx * l.stride[x] / 4, seed_of(i, x, 123));
        gpu::sync();
    }
    const SessionMeta m = make_meta(ctx, 2, 0);
    std::string e;
    SessionStats ss, ls;
    double dip;
    { AvailDip d; EXPECT(session_save(path, 4, m, {}, a.a, &e, {}, &ss)); dip = d.mb(); }
    if (!e.empty()) printf("   %s\n", shortp(e).c_str());
    EXPECT(ss.file_bytes > ((u64)1 << 32) && file_size(path) == ss.file_bytes && ss.unbuffered);
    EXPECT(ss.file_bytes == session_file_bytes({}, a.a, ctx, (size_t)ctx, 0));
    free_model(a);
    Model b = make_model(nano, 0, 8, false, true, ctx);
    SessionMeta g;
    const bool loaded = session_load(path, 4, {}, b.a, &g, &e, {}, &ls);
    EXPECT(loaded);
    if (!loaded) printf("   %s\n", shortp(e).c_str());
    EXPECT(meta_eq(g, m));
    u64 bad = 0;
    for (size_t i = 0; i < b.a.size() && loaded; i++) {
        EXPECT(gpu::attn_len(b.a[i]) == ctx);
        dptr p[3];
        arrays(b.a[i], p);
        for (int x = 0; x < 3; x++) bad += check_w(p[x], (u64)ctx * l.stride[x] / 4, seed_of(i, x, 123));
    }
    EXPECT(bad == 0);
    printf("   file %.1f MB: save %.2f s (%.0f MB/s, available RAM -%.0f MB), load %.2f s (%.0f MB/s); %llu words differ on the device\n",
           ss.file_bytes / 1048576.0, ss.sec, ss.mb_s(), dip, ls.sec, ls.mb_s(), (unsigned long long)bad);
    // one bit flipped 5 MB before the end (offset > 4 GB): found by the verification pass, in the last core
    {
        HANDLE h = CreateFileW(widen_path(path).c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        LARGE_INTEGER at; at.QuadPart = (LONGLONG)(ss.file_bytes - 5000000);
        u8 byte = 0; DWORD n = 0;
        bool ok = h != INVALID_HANDLE_VALUE && SetFilePointerEx(h, at, nullptr, FILE_BEGIN) && ReadFile(h, &byte, 1, &n, nullptr) && n == 1;
        byte ^= 0x20;
        ok = ok && SetFilePointerEx(h, at, nullptr, FILE_BEGIN) && WriteFile(h, &byte, 1, &n, nullptr) && n == 1 && FlushFileBuffers(h);
        if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
        EXPECT(ok);
        SessionLoadOpts vf; vf.verify_first = true;
        e.clear();
        EXPECT(!session_load(path, 4, {}, b.a, &g, &e, vf));
        EXPECT(e.find("core 7") != std::string::npos);
        // verify_first: the cores were not touched
        EXPECT(gpu::attn_len(b.a[7]) == ctx && check_w(gpu::attn_K(b.a[7]), (u64)ctx * l.stride[0] / 4, seed_of(7, 0, 123)) == 0);
        printf("   bit flip at offset %lld -> %s\n", (long long)at.QuadPart, shortp(e).c_str());
    }
    free_model(b);
    remove_file(path);
}

int main(int argc, char** argv) {
    bool perf = true, corr = true, big = false, advonly = false, huge = false;
    std::string t1, t2, tk8, ident;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--noperf")) perf = false;
        else if (!strcmp(argv[i], "--perfonly")) corr = false;
        else if (!strcmp(argv[i], "--big")) big = true;
        else if (!strcmp(argv[i], "--huge")) huge = true;
        else if (!strcmp(argv[i], "--tiny") && i + 1 < argc) t1 = argv[++i];
        else if (!strcmp(argv[i], "--tiny2") && i + 1 < argc) t2 = argv[++i];
        else if (!strcmp(argv[i], "--tk8") && i + 1 < argc) tk8 = argv[++i];
        else if (!strcmp(argv[i], "--tinyft") && i + 1 < argc) g_tinyft = argv[++i];
        else if (!strcmp(argv[i], "--advonly")) { advonly = true; perf = false; }
        else if (!strcmp(argv[i], "--identity") && i + 1 < argc) ident = argv[++i];
        else die("usage: t_session [--noperf | --perfonly | --advonly] [--big] [--huge] [--tiny DIR --tiny2 DIR --tk8 DIR --tinyft DIR] | --identity CKPT_DIR");
    }
    {
        char buf[32768];
        DWORD n = GetModuleFileNameA(nullptr, buf, sizeof buf);
        std::string exe(buf, n);
        g_dir = exe.substr(0, exe.find_last_of("\\/"));
    }
    if (!ident.empty()) {                           // identity of a checkpoint and its cost (no GPU): two passes
        Timer to;
        Checkpoint ck = Checkpoint::open(ident);
        const double open_ms = to.ms();
        for (int pass = 0; pass < 2; pass++) {
            Timer ti;
            const u64 id = session_identity(ck);
            printf("identity %016llx  %.1f ms (%s pass; %zu tensors in %d shards; Checkpoint::open %.0f ms)\n", (unsigned long long)id, ti.ms(),
                   pass ? "second" : "first", ck.tensors().size(), ck.n_shards(), open_ms);
        }
        return 0;
    }
    gpu::init();
    if (gpu::mem_free() < ((size_t)3 << 29))        // the correctness tests use < 500 MB; 1 GB stays free for the desktop
        die("t_session: only %.0f MB of VRAM free (1536 MB needed): another program holds the GPU", gpu::mem_free() / 1048576.0);
    printf("device %s, %.0f MB free; files in %s\n", gpu::device_name(), gpu::mem_free() / 1048576.0, g_dir.c_str());
    Timer t;
    if (advonly) {                                  // the review's adversarial tests alone
        test_identity(t1, t2, tk8);
        test_hostile();
        test_vmm_boundaries();
        test_stream_sync();
        test_format_reference();
        test_aux();
        test_pipe_stress();
    } else if (corr) {
        test_identity(t1, t2, tk8);
        test_hostile();                             // first: it watches the peak memory of the process
        test_export_import();
        test_vmm_boundaries();
        test_continuations(false);
        test_stream_sync();
        test_format_reference();
        test_aux();
        test_pipe_stress();
        test_refusals();
        test_long_path();
    }
    if (perf) {
        printf("-- measurements (Nano dimensions, FP8 caches, 32 GDP + 8 attention cores, progressive reservation)\n");
        for (int ctx : {2048, 16384, 65536}) bench(ctx);
        if (big) bench(262144);
    }
    if (huge) test_over_4gb();
    printf("total %.1f s\n", t.sec());
    printf(fails ? "ALL: FAIL (%d)\n" : "ALL: PASS\n", fails);
    return fails ? 1 : 0;
}
