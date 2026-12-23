// session.cpp — see session.h.
#include "session.h"

#include <condition_variable>
#include <ctime>
#include <mutex>
#include <thread>

#include <nmmintrin.h>
#include <windows.h>

#include "../load/ckpt.h"
#include "../load/json.h"

namespace nc {

// ------------------------------------------------------------------------------------------------ CRC32C
u32 crc32c(u32 crc, const void* data, size_t n) {
    const u8* p = (const u8*)data;
    u64 c = (u32)~crc;
    while (n && ((uintptr_t)p & 7)) { c = _mm_crc32_u8((u32)c, *p++); n--; }
    // three independent streams would be faster; one stream runs at ~8 bytes / 3 cycles (~12 GB/s), far above the disk
    while (n >= 8) { u64 v; memcpy(&v, p, 8); c = _mm_crc32_u64(c, v); p += 8; n -= 8; }
    while (n) { c = _mm_crc32_u8((u32)c, *p++); n--; }
    return ~(u32)c;
}
// Seed of a piece's CRC: the header's CRC (which covers the identity, the meta and the creation time) and the piece's
// serial number. A piece only verifies in the file and at the place it was written for.
static u32 piece_seed(u32 hdr_crc, u64 serial) { return crc32c(hdr_crc ^ 0x5E55105Eu, &serial, 8); }

// ------------------------------------------------------------------------------------------------ header
static const char MAGIC[8] = {'N', 'C', 'S', 'E', 'S', 'S', '1', '\n'};
constexpr u32 HDR_BYTES = 1024;
constexpr u64 MAX_EXTRA = (u64)1 << 30;
constexpr i32 MAX_GDP = 65536;                 // plausibility bounds of a header (far above any model)
constexpr u64 MAX_GDP_FLOATS = (u64)1 << 40;
constexpr u64 MAX_STRIDE = (u64)1 << 30;

#pragma pack(push, 1)
struct Hdr {
    char magic[8];                                                              // 0
    u32 version, header_bytes;                                                  // 8
    u64 identity, file_bytes;                                                   // 16
    u32 piece_bytes, rows_per_chunk;                                            // 32
    i32 n_gdp, g_heads, g_dk, g_dv, g_r, g_conv;                                // 40
    u64 g_floats;                                                               // 64
    i32 n_att, a_dim, a_heads, a_hd, a_ih, a_id, a_topk, a_fp8, a_fp8q, a_narr; // 72
    u64 a_stride[3];                                                            // 112
    i32 n_ctx, pos, n_tokens, pending;                                          // 136
    u32 has_rng, flags;                                                         // 152
    u64 rng[4];                                                                 // 160
    u64 extra_bytes, created_unix;                                              // 192
    i32 a_rows[SESSION_MAX_ATT];                                                // 208: rows of every attention core
    u8 pad[HDR_BYTES - 208 - 4 * SESSION_MAX_ATT - 4];
    u32 crc;                                                                    // 1020
};
#pragma pack(pop)
static_assert(sizeof(Hdr) == HDR_BYTES, "session header size");
static_assert(offsetof(Hdr, a_rows) == 208, "session header layout");

// The pieces of a file, in order. kind: 0 tokens, 1 extra, 2 GDP state, 3 attention rows.
struct Piece { int kind, core; u64 off, bytes; int row0, rows; u64 file_off; };

struct Plan {
    std::vector<Piece> pieces;
    u64 file_bytes = HDR_BYTES;
    size_t max_piece = 0;                 // largest payload
    u64 gdp_bytes = 0, att_bytes = 0;
};

static u64 row_bytes(const Hdr& h) {
    u64 bpt = 0;
    for (int x = 0; x < h.a_narr; x++) bpt += h.a_stride[x];
    return bpt;
}

// The file size a header announces, by arithmetic alone (no allocation, no loop over the announced sizes). false: the
// sizes do not fit in 62 bits. The header fields must be within the plausibility bounds of open_checked.
static bool plan_bytes(const Hdr& h, u64* out) {
    typedef unsigned __int128 u128;
    const u128 P = h.piece_bytes;
    u128 t = HDR_BYTES;
    auto blob = [&](u128 total, u128 count) { t += count * (total + 4 * ((total + P - 1) / P)); };
    blob((u128)(u32)h.n_tokens * 4, 1);
    blob(h.extra_bytes, 1);
    blob((u128)h.g_floats * 4, (u128)(u32)h.n_gdp);
    const u128 bpt = row_bytes(h), rpc = h.rows_per_chunk;
    for (int c = 0; c < h.n_att; c++) {
        const u128 rows = (u128)(u32)h.a_rows[c];
        t += rows * bpt + 4 * ((rows + rpc - 1) / rpc);
    }
    if (t >> 62) return false;
    *out = (u64)t;
    return true;
}

// The pieces. Their number is bounded by the file size: every piece but the last of a blob / core is larger than
// piece_bytes / 2 >= 2 KB, so this is only called once plan_bytes() has been compared with the real file size.
static Plan make_plan(const Hdr& h) {
    Plan p;
    const u64 P = h.piece_bytes;
    auto blob = [&](int kind, int core, u64 total) {
        for (u64 off = 0; off < total; off += P) {
            const u64 b = std::min<u64>(P, total - off);
            p.pieces.push_back({kind, core, off, b, 0, 0, 0});
        }
    };
    blob(0, -1, (u64)h.n_tokens * 4);
    blob(1, -1, h.extra_bytes);
    for (int c = 0; c < h.n_gdp; c++) { blob(2, c, h.g_floats * 4); p.gdp_bytes += h.g_floats * 4; }
    const u64 bpt = row_bytes(h);
    for (int c = 0; c < h.n_att; c++)
        for (i64 r = 0; r < h.a_rows[c]; r += h.rows_per_chunk) {
            const int n = (int)std::min<i64>(h.rows_per_chunk, h.a_rows[c] - r);
            p.pieces.push_back({3, c, 0, (u64)n * bpt, (int)r, n, 0});
            p.att_bytes += (u64)n * bpt;
        }
    for (Piece& q : p.pieces) {
        q.file_off = p.file_bytes;
        p.file_bytes += q.bytes + 4;
        p.max_piece = std::max<size_t>(p.max_piece, (size_t)q.bytes);
    }
    return p;
}

// Header of the given cores (everything but identity / meta / row counts / file size / crc).
static bool fill_shape(Hdr& h, const std::vector<gpu::GdpCore*>& gdp, const std::vector<gpu::AttCore*>& att,
                       size_t piece_bytes, std::string* why) {
    memset(&h, 0, sizeof h);
    memcpy(h.magic, MAGIC, 8);
    h.version = SESSION_VERSION;
    h.header_bytes = HDR_BYTES;
    if (piece_bytes < 4096 || piece_bytes > ((size_t)1 << 30)) { *why = strf("piece size %zu outside 4 KB..1 GB", piece_bytes); return false; }
    if (gdp.size() > (size_t)MAX_GDP) { *why = strf("%zu GDP cores (at most %d)", gdp.size(), MAX_GDP); return false; }
    if (att.size() > (size_t)SESSION_MAX_ATT) { *why = strf("%zu attention cores (at most %d)", att.size(), SESSION_MAX_ATT); return false; }
    h.piece_bytes = (u32)(piece_bytes / 4 * 4);
    h.n_gdp = (i32)gdp.size();
    for (size_t i = 0; i < gdp.size(); i++) {
        if (!gdp[i]) die("session: GDP core %zu is null", i);
        const gpu::GdpDims& d = gpu::gdp_dims(gdp[i]);
        const u64 fl = gpu::gdp_state_floats(gdp[i]);
        if (i == 0) { h.g_heads = d.heads; h.g_dk = d.dk; h.g_dv = d.dv; h.g_r = d.r; h.g_conv = d.conv; h.g_floats = fl; }
        else if (d.heads != h.g_heads || d.dk != h.g_dk || d.dv != h.g_dv || d.r != h.g_r || d.conv != h.g_conv || fl != h.g_floats)
            die("session: GDP core %zu has other dimensions than core 0", i);
    }
    h.n_att = (i32)att.size();
    for (size_t i = 0; i < att.size(); i++) {
        if (!att[i]) die("session: attention core %zu is null", i);
        const gpu::AttDims& d = gpu::attn_dims(att[i]);
        const gpu::AttCacheLayout l = gpu::attn_cache_layout(att[i]);
        const gpu::AttOpts& o = gpu::attn_opts(att[i]);
        if (i == 0) {
            h.a_dim = d.dim; h.a_heads = d.heads; h.a_hd = d.head_dim; h.a_ih = d.idx_heads; h.a_id = d.idx_dim;
            h.a_topk = d.idx_topk; h.a_fp8 = l.fp8; h.a_fp8q = o.fp8_query; h.a_narr = l.n_arrays;
            for (int x = 0; x < 3; x++) h.a_stride[x] = l.stride[x];
        } else if (d.dim != h.a_dim || d.heads != h.a_heads || d.head_dim != h.a_hd || d.idx_heads != h.a_ih ||
                   d.idx_dim != h.a_id || d.idx_topk != h.a_topk || (int)l.fp8 != h.a_fp8 || (int)o.fp8_query != h.a_fp8q ||
                   l.n_arrays != h.a_narr || l.stride[0] != h.a_stride[0] || l.stride[1] != h.a_stride[1] || l.stride[2] != h.a_stride[2])
            die("session: attention core %zu has other dimensions or another cache mode than core 0", i);
    }
    const u64 bpt = row_bytes(h);
    h.rows_per_chunk = bpt ? (u32)std::max<u64>(1, h.piece_bytes / bpt) : 1;
    return true;
}

static std::string describe(const Hdr& h) {
    std::string s = strf("%d GDP cores (H %d, dk %d, dv %d, R %d, conv %d)", h.n_gdp, h.g_heads, h.g_dk, h.g_dv, h.g_r, h.g_conv);
    s += strf(", %d attention cores (dim %d, %d heads x %d, indexer %d x %d, topk %d, %s caches%s)", h.n_att, h.a_dim, h.a_heads,
              h.a_hd, h.a_ih, h.a_id, h.a_topk, h.a_fp8 ? "FP8" : "fp32", h.a_fp8q ? ", FP8 indexer query" : "");
    return s;
}

u64 session_file_bytes(const std::vector<gpu::GdpCore*>& gdp, const std::vector<gpu::AttCore*>& att, int n_ctx,
                       size_t n_tokens, size_t extra_bytes, size_t piece_bytes) {
    Hdr h;
    std::string why;
    if (!fill_shape(h, gdp, att, piece_bytes, &why)) die("session_file_bytes: %s", why.c_str());
    if (n_ctx < 0 || n_tokens > 0x7FFFFFFFu || extra_bytes > MAX_EXTRA) die("session_file_bytes: sizes out of range");
    h.n_ctx = n_ctx; h.n_tokens = (i32)n_tokens; h.extra_bytes = extra_bytes;
    for (size_t i = 0; i < att.size(); i++) h.a_rows[i] = n_ctx;
    u64 total = 0;
    if (!plan_bytes(h, &total)) die("session_file_bytes: sizes out of range");
    return total;
}

// ------------------------------------------------------------------------------------------------ files
static std::string win_err(DWORD e) {
    char buf[256] = {0};
    DWORD n = FormatMessageA(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, nullptr, e, 0, buf, sizeof buf, nullptr);
    while (n && (buf[n - 1] == '\n' || buf[n - 1] == '\r' || buf[n - 1] == ' ' || buf[n - 1] == '.')) buf[--n] = 0;
    return strf("error %lu: %s", (unsigned long)e, buf);
}

static u8* host_alloc(size_t n) { return gpu::is_init() ? (u8*)gpu::alloc_pinned(n) : (u8*)aligned_malloc(n, 4096); }
static void host_free(u8* p) { if (!p) return; if (gpu::is_init()) gpu::free_pinned(p); else aligned_free(p); }

// Unit of the file I/O: with FILE_FLAG_NO_BUFFERING every offset, length and buffer address must be a multiple of the
// volume's sector size (512 or 4096 bytes on every disk this can meet; a volume that wants more refuses the first
// access and the caller falls back to buffered I/O). The buffered path uses the same blocks.
constexpr size_t BLK = 4096;
static size_t up_blk(size_t n) { return (n + BLK - 1) / BLK * BLK; }

// Two block-aligned buffers and one I/O thread.
// Writer: the file is one byte stream (header, then the records). The producer appends records to the current buffer
//   (reserve / commit: the GPU downloads go straight into it); when the buffer is half full its whole blocks are handed
//   to the thread, the unfinished block (< BLK bytes) is carried to the start of the other buffer and the producer goes
//   on there while the thread writes. finish() pads the last block with zeros in unbuffered mode (the caller then sets
//   the real file size).
// Reader: the thread reads the records of a known plan in order, each as the whole blocks that contain it, into the
//   free buffer; the consumer takes them in order (next) and gives them back (release).
class Pipe {
  public:
    struct Rec { u64 off, bytes; };

    Pipe(HANDLE h, size_t max_record, bool unbuffered) : h_(h), unbuf_(unbuffered), cap_(up_blk(max_record) + 2 * BLK) {
        for (int i = 0; i < 2; i++) {
            raw_[i] = host_alloc(cap_ + BLK);
            buf_[i] = (u8*)(((uintptr_t)raw_[i] + BLK - 1) & ~(uintptr_t)(BLK - 1));
        }
    }
    ~Pipe() {
        stop();
        for (int i = 0; i < 2; i++) host_free(raw_[i]);
    }
    // ---- writer
    void start_writer(long long fail_after) {
        fail_after_ = fail_after;
        th_ = std::thread([this] { write_loop(); });
    }
    u8* reserve(size_t n) {                            // room for a record of n <= max_record bytes; nullptr after an error
        if (fill_ + n > cap_ && !hand_over(false)) return nullptr;
        NC_ASSERT(fill_ + n <= cap_);
        return buf_[cur_] + fill_;
    }
    bool commit(size_t n) {                            // the record is complete
        fill_ += n;
        return fill_ < cap_ / 2 || hand_over(false);
    }
    bool finish(std::string* err) {                   // waits until everything committed is written
        hand_over(true);
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return (!full_[0] && !full_[1]) || failed_; });
        }
        stop();
        if (failed_) { *err = msg_; return false; }
        return true;
    }
    // ---- reader
    void start_reader(std::vector<Rec> recs) {
        recs_ = std::move(recs);
        th_ = std::thread([this] { read_loop(); });
    }
    const u8* next(size_t* n, std::string* err) {     // the next record; nullptr on a read error
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return full_[cur_] || failed_; });
        if (!full_[cur_]) { *err = msg_; return nullptr; }
        *n = len_[cur_];
        return buf_[cur_] + skip_[cur_];
    }
    void release() {
        std::lock_guard<std::mutex> lk(mu_);
        full_[cur_] = false; cur_ ^= 1;
        cv_.notify_all();
    }

  private:
    // Hands the whole blocks of the current buffer to the thread and moves on to the other buffer (waits until the
    // thread has finished with it), carrying the unfinished block over. last: also the unfinished block, padded.
    bool hand_over(bool last) {
        size_t n = fill_ & ~(BLK - 1), tail = fill_ - n;
        if (last && tail) {
            if (unbuf_) { memset(buf_[cur_] + fill_, 0, BLK - tail); n += BLK; } else n = fill_;
            tail = 0;
        }
        if (n == 0) return true;
        const int other = cur_ ^ 1;
        {
            std::unique_lock<std::mutex> lk(mu_);
            if (failed_) return false;
            len_[cur_] = n; full_[cur_] = true;
            cv_.notify_all();
            cv_.wait(lk, [&] { return !full_[other] || failed_; });
            if (failed_) return false;
        }
        if (tail) memcpy(buf_[other], buf_[cur_] + n, tail);   // the thread only reads the blocks before it
        cur_ = other; fill_ = tail;
        return true;
    }
    void stop() {
        { std::lock_guard<std::mutex> lk(mu_); quit_ = true; cv_.notify_all(); }
        if (th_.joinable()) th_.join();
    }
    void fail(const std::string& m) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!failed_) { failed_ = true; msg_ = m; }
        cv_.notify_all();
    }
    void write_loop() {
        int k = 0;
        u64 done = 0;
        for (;;) {
            size_t n;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return full_[k] || quit_; });
                if (!full_[k]) return;
                n = len_[k];
            }
            size_t at = 0;
            while (at < n) {
                DWORD want = (DWORD)std::min<size_t>(n - at, (size_t)1 << 30), got = 0;
                if (fail_after_ >= 0 && (long long)(done + want) > fail_after_) {
                    fail(strf("write failed after %llu bytes (simulated failure)", (unsigned long long)done));
                    return;
                }
                if (!WriteFile(h_, buf_[k] + at, want, &got, nullptr) || got != want) {
                    fail("write failed: " + win_err(GetLastError()));
                    return;
                }
                at += got; done += got;
            }
            std::lock_guard<std::mutex> lk(mu_);
            full_[k] = false; k ^= 1;
            cv_.notify_all();
        }
    }
    void read_loop() {
        int k = 0;
        for (const Rec& r : recs_) {
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return !full_[k] || quit_; });
                if (quit_) return;
            }
            const u64 a0 = r.off & ~(u64)(BLK - 1);                    // the whole blocks that contain the record
            const size_t need = (size_t)(r.off + r.bytes - a0), want = up_blk(need);
            NC_ASSERT(want <= cap_);
            size_t at = 0;
            while (at < need) {
                const u64 o = a0 + at;
                OVERLAPPED ov;
                memset(&ov, 0, sizeof ov);
                ov.Offset = (DWORD)o; ov.OffsetHigh = (DWORD)(o >> 32);
                DWORD got = 0;
                if (!ReadFile(h_, buf_[k] + at, (DWORD)std::min<size_t>(want - at, (size_t)1 << 30), &got, &ov)) {
                    const DWORD e = GetLastError();
                    if (e != ERROR_HANDLE_EOF) { fail("read failed: " + win_err(e)); return; }
                    got = 0;
                }
                if (got == 0) { fail(strf("unexpected end of file at offset %llu", (unsigned long long)o)); return; }
                at += got;                                             // a short read ends on a sector boundary or at the end of the file
            }
            std::lock_guard<std::mutex> lk(mu_);
            skip_[k] = (size_t)(r.off - a0); len_[k] = (size_t)r.bytes; full_[k] = true; k ^= 1;
            cv_.notify_all();
        }
    }

    HANDLE h_;
    const bool unbuf_;
    const size_t cap_;                   // usable bytes of a buffer (whole blocks)
    u8* raw_[2] = {nullptr, nullptr};
    u8* buf_[2] = {nullptr, nullptr};    // raw_ rounded up to a block boundary
    size_t len_[2] = {0, 0}, skip_[2] = {0, 0};
    bool full_[2] = {false, false};
    int cur_ = 0;                        // buffer the producer / consumer works on
    size_t fill_ = 0;                    // writer: bytes in buf_[cur_] not handed over yet
    bool quit_ = false, failed_ = false;
    std::string msg_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::thread th_;
    long long fail_after_ = -1;
    std::vector<Rec> recs_;
};

// ------------------------------------------------------------------------------------------------ GDP state access
// The state of a GDP core as one byte range: S (H*dv*dk floats) then hist (C*(W-1) floats).
static void gdp_range(gpu::GdpCore* g, u64 off, u64 n, u8* host, bool to_device) {
    const gpu::GdpDims& d = gpu::gdp_dims(g);
    const u64 sb = (u64)d.heads * d.dv * d.dk * 4;
    const u64 total = gpu::gdp_state_floats(g) * 4;
    NC_ASSERT(off + n <= total);
    while (n) {
        const bool inS = off < sb;
        const gpu::dptr base = inS ? gpu::gdp_S(g) + off : gpu::gdp_hist(g) + (off - sb);
        const u64 m = inS ? std::min(n, sb - off) : n;
        if (to_device) gpu::upload(base, host, (size_t)m); else gpu::download(host, base, (size_t)m);
        off += m; n -= m; host += m;
    }
}

static void att_ptrs(const Hdr& h, int rows, u8* base, void** p) {
    for (int x = 0; x < 3; x++) p[x] = nullptr;
    for (int x = 0; x < h.a_narr; x++) { p[x] = base; base += (size_t)rows * h.a_stride[x]; }
}

// ------------------------------------------------------------------------------------------------ save
static bool fail_with(std::string* err, const std::string& m) { if (err) *err = m; return false; }

// Writes the whole temporary file (deleted on failure).
static bool write_tmp(const std::wstring& wtmp, const std::string& tmp, const Hdr& h, const Plan& plan, const SessionMeta& meta,
                      const std::vector<gpu::GdpCore*>& gdp, const std::vector<gpu::AttCore*>& att, bool unbuf,
                      const SessionSaveOpts& opts, std::string* msg, double* sec_flush) {
    HANDLE f = CreateFileW(wtmp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS,
                           FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN | (unbuf ? FILE_FLAG_NO_BUFFERING : 0), nullptr);
    if (f == INVALID_HANDLE_VALUE) { *msg = strf("cannot create %s (%s)", tmp.c_str(), win_err(GetLastError()).c_str()); return false; }
    auto set_size = [&] {
        FILE_END_OF_FILE_INFO eof;
        eof.EndOfFile.QuadPart = (LONGLONG)plan.file_bytes;
        return SetFileInformationByHandle(f, FileEndOfFileInfo, &eof, sizeof eof) != 0;
    };
    // preallocate: fewer metadata updates while writing, and a full disk shows up before anything is written
    bool ok = set_size();
    if (!ok) *msg = strf("cannot size %s to %llu bytes (%s)", tmp.c_str(), (unsigned long long)plan.file_bytes, win_err(GetLastError()).c_str());
    if (ok) {
        Pipe pipe(f, std::max<size_t>(plan.max_piece + 4, HDR_BYTES), unbuf);
        pipe.start_writer(opts.dbg_fail_after);
        u8* b = pipe.reserve(HDR_BYTES);
        bool go = b != nullptr;
        if (go) { memcpy(b, &h, HDR_BYTES); go = pipe.commit(HDR_BYTES); }
        u64 serial = 0;
        for (size_t i = 0; go && i < plan.pieces.size(); i++) {
            const Piece& q = plan.pieces[i];
            b = pipe.reserve((size_t)q.bytes + 4);
            if (!b) break;
            switch (q.kind) {
            case 0: memcpy(b, (const u8*)meta.tokens.data() + q.off, (size_t)q.bytes); break;
            case 1: memcpy(b, meta.extra.data() + q.off, (size_t)q.bytes); break;
            case 2: gdp_range(gdp[(size_t)q.core], q.off, q.bytes, b, false); break;
            case 3: { void* p[3]; att_ptrs(h, q.rows, b, p); gpu::attn_export(att[(size_t)q.core], q.row0, q.rows, p); break; }
            }
            const u32 c = crc32c(piece_seed(h.crc, serial++), b, (size_t)q.bytes);
            memcpy(b + q.bytes, &c, 4);
            go = pipe.commit((size_t)q.bytes + 4);
        }
        ok = pipe.finish(msg);
    }
    // unbuffered: the last block was written whole; cut the padding off
    if (ok && unbuf && !set_size()) { ok = false; *msg = "cannot set the final file size (" + win_err(GetLastError()) + ")"; }
    Timer tf;
    if (ok && opts.durable && !FlushFileBuffers(f)) { ok = false; *msg = "flush failed: " + win_err(GetLastError()); }
    CloseHandle(f);
    *sec_flush = tf.sec();
    if (!ok) DeleteFileW(wtmp.c_str());
    return ok;
}

bool session_save(const std::string& path, u64 identity, const SessionMeta& meta,
                  const std::vector<gpu::GdpCore*>& gdp, const std::vector<gpu::AttCore*>& att, std::string* err,
                  const SessionSaveOpts& opts, SessionStats* stats) {
    Timer tm;
    Hdr h;
    std::string why;
    if (!fill_shape(h, gdp, att, opts.piece_bytes, &why)) return fail_with(err, "session_save: " + why);
    if (meta.pos < 0 || meta.tokens.size() != (size_t)meta.pos)
        die("session_save: meta.tokens holds %zu ids, meta.pos = %d (they must be equal)", meta.tokens.size(), meta.pos);
    if (opts.aux_att < 0 || (size_t)opts.aux_att > att.size()) die("session_save: aux_att = %d with %zu attention cores", opts.aux_att, att.size());
    int n_ctx = 0;
    for (size_t i = 0; i < att.size(); i++) {
        const int len = gpu::attn_len(att[i]);
        const bool aux = i >= att.size() - (size_t)opts.aux_att;
        if (aux ? len > meta.pos : len != meta.pos)
            die("session_save: attention core %zu holds %d rows, meta.pos = %d (%s)", i, len, meta.pos,
                aux ? "an auxiliary core holds at most pos rows: truncate its speculative rows first" : "they must be equal");
        h.a_rows[i] = len;
        n_ctx = std::max(n_ctx, len);
    }
    if (meta.extra.size() > MAX_EXTRA) die("session_save: extra blob of %zu bytes (max %llu)", meta.extra.size(), (unsigned long long)MAX_EXTRA);
    // Everything queued must have run before the state is read: the downloads below only wait for the work of the
    // calling thread's current stream, not for kernels queued on other streams.
    if (gpu::is_init()) gpu::sync();
    h.identity = identity;
    h.n_ctx = n_ctx;
    h.pos = meta.pos;
    h.n_tokens = (i32)meta.tokens.size();
    h.pending = meta.pending;
    h.has_rng = meta.has_rng ? 1 : 0;
    for (int i = 0; i < 4; i++) h.rng[i] = meta.has_rng ? meta.rng[i] : 0;
    h.extra_bytes = meta.extra.size();
    h.created_unix = (u64)time(nullptr);
    const Plan plan = make_plan(h);
    h.file_bytes = plan.file_bytes;
    h.crc = crc32c(0, &h, offsetof(Hdr, crc));

    // One fixed temporary name per session file: a leftover of a killed process is replaced, never accumulated. It is
    // opened without sharing, so two processes saving to the same path at once cannot interleave (the second fails).
    const std::string tmp = path + ".tmp";
    const std::wstring wtmp = widen_path(tmp), wpath = widen_path(path);
    std::string msg;
    double sec_flush = 0;
    bool unbuf = opts.unbuffered;
    bool ok = write_tmp(wtmp, tmp, h, plan, meta, gdp, att, unbuf, opts, &msg, &sec_flush);
    if (!ok && unbuf && opts.dbg_fail_after < 0) {          // a volume may refuse unbuffered access: once more through the cache
        unbuf = false;
        std::string msg2;
        ok = write_tmp(wtmp, tmp, h, plan, meta, gdp, att, false, opts, &msg2, &sec_flush);
        if (!ok) msg = msg2;
    }
    if (!ok) return fail_with(err, "session_save: " + path + ": " + msg);
    Timer tr;
    if (!MoveFileExW(wtmp.c_str(), wpath.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        msg = strf("cannot rename %s to %s (%s)", tmp.c_str(), path.c_str(), win_err(GetLastError()).c_str());
        DeleteFileW(wtmp.c_str());
        return fail_with(err, "session_save: " + path + ": " + msg);
    }
    if (stats) {
        stats->file_bytes = plan.file_bytes; stats->gdp_bytes = plan.gdp_bytes; stats->att_bytes = plan.att_bytes;
        stats->sec_flush = sec_flush + tr.sec(); stats->sec = tm.sec(); stats->sec_verify = 0; stats->unbuffered = unbuf;
    }
    return true;
}

// ------------------------------------------------------------------------------------------------ load
static HANDLE open_read(const std::string& path, bool unbuffered) {
    return CreateFileW(widen_path(path).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                       FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN | (unbuffered ? FILE_FLAG_NO_BUFFERING : 0), nullptr);
}

// Opens the file and validates the header in isolation (magic, version, CRC, sizes, internal consistency). Nothing
// proportional to the sizes the header announces is allocated or looped over before they are known to add up to the
// real file size.
static bool open_checked(const std::string& path, HANDLE* fh, Hdr* h, Plan* plan, std::string* err) {
    HANDLE f = open_read(path, false);
    if (f == INVALID_HANDLE_VALUE) return fail_with(err, strf("cannot open %s (%s)", path.c_str(), win_err(GetLastError()).c_str()));
    auto bad = [&](const std::string& m) { CloseHandle(f); return fail_with(err, path + ": " + m); };
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(f, &sz)) return bad("cannot get the file size (" + win_err(GetLastError()) + ")");
    if ((u64)sz.QuadPart < HDR_BYTES) return bad(strf("not a session file (%lld bytes, shorter than the header)", (long long)sz.QuadPart));
    DWORD got = 0;
    if (!ReadFile(f, h, HDR_BYTES, &got, nullptr) || got != HDR_BYTES) return bad("cannot read the header (" + win_err(GetLastError()) + ")");
    if (memcmp(h->magic, MAGIC, 8) != 0) return bad("not a session file (bad magic)");
    if (h->version != SESSION_VERSION) return bad(strf("session format version %u, this build reads version %u", h->version, SESSION_VERSION));
    if (h->header_bytes != HDR_BYTES) return bad(strf("header of %u bytes, expected %u", h->header_bytes, HDR_BYTES));
    if (crc32c(0, h, offsetof(Hdr, crc)) != h->crc) return bad("corrupted header (CRC mismatch)");
    // plausibility: a header with a valid CRC written by a buggy or hostile tool must not drive anything large
    if (h->piece_bytes < 4096 || h->piece_bytes > (1u << 30) || h->piece_bytes % 4 || h->rows_per_chunk < 1 ||
        h->n_gdp < 0 || h->n_gdp > MAX_GDP || h->g_floats > MAX_GDP_FLOATS || h->n_att < 0 || h->n_att > SESSION_MAX_ATT ||
        h->n_ctx < 0 || h->pos < 0 || h->n_tokens != h->pos || h->extra_bytes > MAX_EXTRA || h->a_narr < 0 || h->a_narr > 3 ||
        (h->n_att > 0 && h->a_narr < 2))
        return bad("inconsistent header");
    int max_rows = 0;
    for (int i = 0; i < SESSION_MAX_ATT; i++) {
        const i32 r = h->a_rows[i];
        if (i < h->n_att ? (r < 0 || r > h->pos) : r != 0) return bad("inconsistent header (attention rows)");
        max_rows = std::max(max_rows, (int)r);
    }
    if (h->n_ctx != max_rows) return bad("inconsistent header (attention rows)");
    for (int x = 0; x < h->a_narr; x++)
        if (h->a_stride[x] < 1 || h->a_stride[x] > MAX_STRIDE) return bad("inconsistent header (row sizes)");
    const u64 bpt = row_bytes(*h);
    if (h->n_att > 0 && h->rows_per_chunk != (u32)std::max<u64>(1, h->piece_bytes / bpt)) return bad("inconsistent header (rows per chunk)");
    u64 total = 0;
    if (!plan_bytes(*h, &total) || total != h->file_bytes) return bad("inconsistent header (file size)");
    if ((u64)sz.QuadPart < h->file_bytes)
        return bad(strf("truncated: %lld bytes, the header announces %llu", (long long)sz.QuadPart, (unsigned long long)h->file_bytes));
    if ((u64)sz.QuadPart > h->file_bytes)
        return bad(strf("%lld bytes, the header announces %llu (trailing data)", (long long)sz.QuadPart, (unsigned long long)h->file_bytes));
    *plan = make_plan(*h);                 // at most ~file size / 2 KB pieces
    NC_ASSERT(plan->file_bytes == h->file_bytes);
    *fh = f;
    return true;
}

static void to_info(const Hdr& h, SessionInfo* in) {
    *in = SessionInfo{};
    in->version = h.version; in->identity = h.identity; in->file_bytes = h.file_bytes;
    in->n_gdp = h.n_gdp; in->gdp = gpu::GdpDims{h.g_heads, h.g_dk, h.g_dv, h.g_r, h.g_conv, 0.0f}; in->gdp_floats = h.g_floats;
    in->n_att = h.n_att; in->att = gpu::AttDims{h.a_dim, h.a_heads, h.a_hd, h.a_ih, h.a_id, h.a_topk, 0.0f};
    in->fp8 = h.a_fp8 != 0; in->fp8_query = h.a_fp8q != 0;
    in->layout.fp8 = in->fp8; in->layout.n_arrays = h.a_narr;
    for (int x = 0; x < 3; x++) { in->layout.stride[x] = (size_t)h.a_stride[x]; in->layout.bytes_per_token += (size_t)h.a_stride[x]; }
    in->n_ctx = h.n_ctx;
    in->att_rows.assign(h.a_rows, h.a_rows + h.n_att);
    in->pos = h.pos; in->n_tokens = h.n_tokens; in->pending = h.pending; in->has_rng = h.has_rng != 0;
    in->extra_bytes = h.extra_bytes; in->created_unix = h.created_unix;
}

bool session_peek(const std::string& path, SessionInfo* info, std::string* err) {
    HANDLE f; Hdr h; Plan plan;
    if (!open_checked(path, &f, &h, &plan, err)) return false;
    CloseHandle(f);
    if (info) to_info(h, info);
    return true;
}

// Streams the pieces; `apply` == false only verifies the CRCs.
static bool stream_pieces(HANDLE f, bool unbuf, const Hdr& h, const Plan& plan, bool apply, const std::vector<gpu::GdpCore*>& gdp,
                          const std::vector<gpu::AttCore*>& att, SessionMeta* m, int vocab, std::string* msg) {
    std::vector<Pipe::Rec> recs;
    recs.reserve(plan.pieces.size());
    for (const Piece& q : plan.pieces) recs.push_back({q.file_off, q.bytes + 4});
    Pipe pipe(f, plan.max_piece + 4, unbuf);
    pipe.start_reader(std::move(recs));
    u64 serial = 0;
    for (const Piece& q : plan.pieces) {
        size_t n = 0;
        const u8* b = pipe.next(&n, msg);
        if (!b) return false;
        NC_ASSERT(n == q.bytes + 4);
        u32 c;
        memcpy(&c, b + q.bytes, 4);
        if (crc32c(piece_seed(h.crc, serial), b, (size_t)q.bytes) != c) {
            static const char* what[4] = {"token ids", "extra data", "GDP state", "attention cache"};
            *msg = strf("corrupted data (CRC mismatch in piece %llu: %s", (unsigned long long)serial, what[q.kind]);
            if (q.kind >= 2) *msg += strf(" of core %d", q.core);
            if (q.kind == 3) *msg += strf(", rows %d..%d", q.row0, q.row0 + q.rows - 1);
            *msg += ")";
            return false;
        }
        serial++;
        if (q.kind == 0 && vocab > 0)                // the first pieces: before any core is touched
            for (size_t i = 0; i + 4 <= (size_t)q.bytes; i += 4) {
                i32 t;
                memcpy(&t, b + i, 4);
                if (t < 0 || t >= vocab) { *msg = strf("token id %d is not in the vocabulary (%d)", t, vocab); return false; }
            }
        if (apply) {
            switch (q.kind) {
            case 0: memcpy((u8*)m->tokens.data() + q.off, b, (size_t)q.bytes); break;
            case 1: memcpy(m->extra.data() + q.off, b, (size_t)q.bytes); break;
            case 2: gdp_range(gdp[(size_t)q.core], q.off, q.bytes, (u8*)b, true); break;
            case 3: if (q.core >= (int)att.size()) break;             // SessionLoadOpts::skip_att
                    { void* p[3]; att_ptrs(h, q.rows, (u8*)b, p); gpu::attn_import(att[(size_t)q.core], q.row0, q.rows, p); break; }
            }
        }
        pipe.release();
    }
    return true;
}

bool session_load(const std::string& path, u64 identity, const std::vector<gpu::GdpCore*>& gdp,
                  const std::vector<gpu::AttCore*>& att, SessionMeta* meta, std::string* err,
                  const SessionLoadOpts& opts, SessionStats* stats) {
    Timer tm;
    HANDLE f; Hdr h; Plan plan;
    std::string e;
    if (!open_checked(path, &f, &h, &plan, &e)) return fail_with(err, "session_load: " + e);
    HANDLE d = INVALID_HANDLE_VALUE;                 // second handle for unbuffered reads (f stays open: it pins the file)
    auto bad = [&](const std::string& m) {
        if (d != INVALID_HANDLE_VALUE) CloseHandle(d);
        CloseHandle(f);
        return fail_with(err, "session_load: " + path + ": " + m);
    };
    if (h.identity != identity)
        return bad(strf("written for another model (checkpoint identity %016llx, this one is %016llx)",
                        (unsigned long long)h.identity, (unsigned long long)identity));
    Hdr mine;
    std::string why;
    if (!fill_shape(mine, gdp, att, h.piece_bytes, &why)) return bad("the model has " + why);
    const bool same_gdp = mine.n_gdp == h.n_gdp && (h.n_gdp == 0 || (mine.g_heads == h.g_heads && mine.g_dk == h.g_dk &&
                          mine.g_dv == h.g_dv && mine.g_r == h.g_r && mine.g_conv == h.g_conv && mine.g_floats == h.g_floats));
    if (opts.skip_att < 0 || opts.skip_att > h.n_att) return bad(strf("skip_att = %d with %d attention caches in the file", opts.skip_att, h.n_att));
    const i32 n_att = h.n_att - opts.skip_att;
    const bool same_att = mine.n_att == n_att && (n_att == 0 || (mine.a_dim == h.a_dim && mine.a_heads == h.a_heads &&
                          mine.a_hd == h.a_hd && mine.a_ih == h.a_ih && mine.a_id == h.a_id && mine.a_topk == h.a_topk &&
                          mine.a_narr == h.a_narr && mine.a_stride[0] == h.a_stride[0] && mine.a_stride[1] == h.a_stride[1] &&
                          mine.a_stride[2] == h.a_stride[2]));
    if (n_att > 0 && mine.n_att == n_att && mine.a_fp8 != h.a_fp8)          // the common mistake: its own message
        return bad(strf("the session has %s attention caches, the model %s (start it with the same KV cache mode)",
                        h.a_fp8 ? "FP8" : "fp32", mine.a_fp8 ? "FP8" : "fp32"));
    if (n_att > 0 && mine.n_att == n_att && mine.a_fp8q != h.a_fp8q)
        return bad(strf("the session was computed %s the FP8 indexer query, the model runs %s it", h.a_fp8q ? "with" : "without",
                        mine.a_fp8q ? "with" : "without"));
    if (!same_gdp || !same_att) return bad("the session holds " + describe(h) + "; the model has " + describe(mine));
    for (size_t i = 0; i < att.size(); i++)
        if (gpu::attn_max_ctx(att[i]) < h.a_rows[i])
            return bad(strf("context of %d tokens, attention core %zu holds at most %d (raise max_ctx)", h.a_rows[i], i, gpu::attn_max_ctx(att[i])));
    if (opts.vocab > 0 && (h.pending < -1 || h.pending >= opts.vocab)) return bad(strf("the pending token %d is not in the vocabulary (%d)", h.pending, opts.vocab));
    SessionMeta m;
    m.pos = h.pos;
    m.pending = h.pending;
    m.has_rng = h.has_rng != 0;
    for (int i = 0; i < 4; i++) m.rng[i] = h.rng[i];
    m.tokens.resize((size_t)h.n_tokens);
    m.extra.resize((size_t)h.extra_bytes);
    // Unbuffered reads go through a second handle; one block is read first (and must be the header just validated) so
    // that a volume that refuses unbuffered access is found out before any core is touched.
    bool unbuf = false;
    if (opts.unbuffered) {
        d = open_read(path, true);
        if (d != INVALID_HANDLE_VALUE) {
            u8* blk = (u8*)aligned_malloc(BLK, BLK);
            OVERLAPPED ov;
            memset(&ov, 0, sizeof ov);
            DWORD got = 0;
            unbuf = ReadFile(d, blk, (DWORD)BLK, &got, &ov) && got >= HDR_BYTES && memcmp(blk, &h, HDR_BYTES) == 0;
            aligned_free(blk);
            if (!unbuf) { CloseHandle(d); d = INVALID_HANDLE_VALUE; }
        }
    }
    const HANDLE src = unbuf ? d : f;
    double sec_verify = 0;
    if (opts.verify_first) {
        Timer tv;
        if (!stream_pieces(src, unbuf, h, plan, false, gdp, att, &m, opts.vocab, &e)) return bad(e);
        sec_verify = tv.sec();
    }
    // from here on the cores change; nothing queued on any stream may still read or write them
    if (gpu::is_init()) gpu::sync();
    for (gpu::AttCore* a : att) gpu::attn_reset(a);
    const bool ok = stream_pieces(src, unbuf, h, plan, true, gdp, att, &m, opts.vocab, &e);     // attn_reset left attn_len = 0 for cores without rows
    if (!ok) {
        for (gpu::GdpCore* g : gdp) gpu::gdp_reset(g);
        for (gpu::AttCore* a : att) gpu::attn_reset(a);
        gpu::sync();
        return bad(e + "; the model state was reset");
    }
    if (d != INVALID_HANDLE_VALUE) CloseHandle(d);
    CloseHandle(f);
    for (size_t i = 0; i < att.size(); i++) NC_ASSERT(gpu::attn_len(att[i]) == h.a_rows[i]);
    if (meta) *meta = std::move(m);
    if (stats) {
        stats->file_bytes = plan.file_bytes; stats->gdp_bytes = plan.gdp_bytes; stats->att_bytes = plan.att_bytes;
        stats->sec = tm.sec(); stats->sec_verify = sec_verify; stats->sec_flush = 0; stats->unbuffered = unbuf;
    }
    return true;
}

// ------------------------------------------------------------------------------------------------ identity
static u64 mix(u64 h, u64 v) {
    h ^= v + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
    h *= 0xFF51AFD7ED558CCDull;
    return h ^ (h >> 33);
}
static u64 mix_str(u64 h, const std::string& s) {
    h = mix(h, s.size());
    for (size_t i = 0; i < s.size(); i += 8) { u64 v = 0; memcpy(&v, s.data() + i, std::min<size_t>(8, s.size() - i)); h = mix(h, v); }
    return h;
}

u64 session_identity(const Checkpoint& ck) {
    const ModelConfig& c = ck.cfg;
    u64 h = 0x6E635F73657373ull;      // "nc_sess"
    const i64 ints[] = {c.dim, c.vocab, c.n_slots, c.n_blocks, c.n_streams, c.ffn_hidden, c.gdp_heads, c.gdp_dk, c.gdp_dv,
                        c.gdp_r, c.gdp_conv, c.att_heads, c.att_head_dim, c.idx_heads, c.idx_dim, c.idx_topk, c.n_experts,
                        c.top_k, c.latent, c.exp_hidden, c.shared_hidden, c.bias_in_score_space, c.has_mtp, c.mtp_depth};
    for (i64 v : ints) h = mix(h, (u64)v);
    const f32 fl[] = {c.norm_eps, c.max_forget, c.act_clamp, c.idx_eps, c.routed_scale};
    for (f32 v : fl) h = mix(h, f32_bits(v));
    h = mix_str(h, c.pattern);
    h = mix(h, (u64)ck.n_shards());
    for (int s = 0; s < ck.n_shards(); s++) h = mix(h, ck.shard_size(s));
    std::vector<u64> data0((size_t)ck.n_shards(), ~0ull);
    std::vector<const TensorInfo*> by_type[4];      // header order, per dtype (DType: BF16, F32, U8, OTHER)
    for (const TensorInfo& t : ck.tensors()) {
        h = mix_str(h, t.name);
        h = mix(h, (u64)t.dtype); h = mix(h, t.shape.size());
        for (i64 d : t.shape) h = mix(h, (u64)d);
        h = mix(h, (u64)t.shard); h = mix(h, t.offset); h = mix(h, t.nbytes);
        if (t.shard >= 0 && t.shard < ck.n_shards()) {
            data0[(size_t)t.shard] = std::min(data0[(size_t)t.shard], t.offset);
            const int cls = (int)t.dtype;
            if (t.nbytes > 0) by_type[cls >= 0 && cls < 3 ? cls : 3].push_back(&t);
        }
    }
    // content 1: 3 x 64 KB per shard (start of the data, middle, end)
    const u64 S = 65536;
    std::vector<u8> buf(S);
    for (int s = 0; s < ck.n_shards(); s++) {
        const u64 size = ck.shard_size(s), d0 = data0[(size_t)s] == ~0ull ? 0 : data0[(size_t)s];
        if (size <= d0) continue;
        const u64 span = size - d0;
        const u64 offs[3] = {d0, d0 + span / 2, size > S ? size - S : 0};
        for (u64 o : offs) {
            const u64 n = std::min<u64>(S, size - o);
            ck.read_bytes(s, o, n, buf.data());
            h = mix(h, o);
            h = mix(h, crc32c(0, buf.data(), (size_t)n));
            u64 lo = 0; memcpy(&lo, buf.data(), std::min<u64>(8, n));
            h = mix(h, lo);
        }
    }
    // content 2: 1 KB from the middle of tensors spread evenly over the header order, per dtype. Every tensor of the
    // small classes (the dense weights, norms and scale tables), 256 of the U8 class (the packed experts): a fine-tune
    // has the layout of its parent, and the three windows above can all fall on tensors it left alone.
    for (int cls = 0; cls < 4; cls++) {
        const std::vector<const TensorInfo*>& v = by_type[cls];
        const size_t n = v.size(), take = std::min<size_t>(n, cls == (int)DType::U8 ? 256 : 4096);
        for (size_t i = 0; i < take; i++) {
            const TensorInfo& t = *v[(size_t)((u64)i * n / take)];
            const u64 nb = std::min<u64>(1024, t.nbytes);
            ck.read_bytes(t.shard, t.offset + (t.nbytes - nb) / 2, nb, buf.data());
            h = mix(h, ((u64)cls << 32) | crc32c((u32)i, buf.data(), (size_t)nb));
        }
    }
    return h;
}

} // namespace nc
