// prefill.cpp — see prefill.h and docs/PREFILL-DESIGN.md.
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include "prefill.h"

#include <algorithm>
#include <condition_variable>
#include <map>
#include <mutex>
#include <thread>

#include "../gpu/mix11.h"
#include "../model/engine.h"     // nc::route_topk: the engine's own routing function
#include "pf_io.h"

namespace nc::prefill {

using gpu::dptr;
using gpu::Mat;

const char* kind_name(int k) {
    static const char* const n[K_COUNT] = {"embedding (host read + upload + streams init)", "dense products (GEMM)", "GDP cores (gdp_prefill)",
                                           "attention cores (layernorm + attn_prefill)", "routed experts (pexp_run)",
                                           "element-wise (residual reads / writes, norms)", "router download + host routing",
                                           "waiting for expert reads / staging", "other"};
    return k >= 0 && k < K_COUNT ? n[k] : "?";
}

int route_follow(const f32* logits, const f32* bias, int n_experts, int top_k, f32 routed_scale, bool score_space, const int* ref, int* ours,
                 f32* w, f32 tol, double* gap_out) {
    bool same = true;
    for (int j = 0; j < top_k; j++) same = same && ref[j] == ours[j];
    if (gap_out) *gap_out = 0;
    if (same) return 0;
    auto key = [&](int e) -> double {
        if (e < 0 || e >= n_experts) return INFINITY;
        f32 v = (score_space ? sigmoidf(logits[e]) : logits[e]) + (bias ? bias[e] : 0.0f);
        return v != v ? (double)INFINITY : (double)v;
    };
    double gap = 0;
    for (int j = 0; j < top_k; j++) {
        const double a = key(ref[j]), b = key(ours[j]);
        gap = std::max(gap, a == b ? 0.0 : std::fabs(a - b));
    }
    if (gap_out) *gap_out = gap;
    if (!(gap <= (double)tol)) return 3;
    bool same_set = true;
    for (int j = 0; j < top_k && same_set; j++) {
        bool found = false;
        for (int i = 0; i < top_k; i++) found = found || ref[j] == ours[i];
        same_set = found;
    }
    // reference ids in the reference's order, weights from OUR logits exactly as route_topk forms them
    f32 sum = 0.0f;
    for (int j = 0; j < top_k; j++) { ours[j] = ref[j]; w[j] = sigmoidf(logits[ref[j]]); sum = sum + w[j]; }
    for (int j = 0; j < top_k; j++) w[j] = (w[j] / sum) * routed_scale;
    return same_set ? 2 : 1;
}

// ------------------------------------------------------------------------------------------------ implementation
namespace {
inline dptr rowp(dptr base, size_t row, size_t cols) { return base + (dptr)(row * cols * sizeof(f32)); }
inline size_t al256(size_t b) { return (b + 255) & ~(size_t)255; }
// Row-major copies of column-stored FFN matrices (gpu::mat_upload_cols): a matrix of at most `cap` bytes
// (Options::col_cap) is copied whole once per block visit; a larger one (the dense FFN's) is copied `cap` at a time,
// rows chunk by rows chunk, for every product (a byte transpose: the products are unchanged). The cap keeps the pass's
// own VRAM small.
inline int cols_chunk_rows(const Mat& W, size_t cap) {
    if (gpu::mat_cols_rows_bytes(W) <= cap) return W.rows;
    const size_t per_row = (size_t)W.cols + (size_t)W.cols / 32;
    const int r = cap > 256 ? (int)std::min<size_t>((cap - 256) / per_row, (size_t)W.rows) / 32 * 32 : 0;
    return std::max(32, std::min(r, W.rows));
}
// bytes of the largest row-major copy (0 when there is no column-stored matrix)
inline size_t cols_row_bytes(const ModelRef& M, size_t cap) {
    size_t b = 0;
    for (const BlockRef& k : M.blk)
        for (const Mat* W : {&k.w2, &k.sw2})
            if (W->w && gpu::mat_is_cols(*W)) b = std::max(b, al256(gpu::mat_cols_rows_bytes(*W, cols_chunk_rows(*W, cap))));
    return b;
}
// bytes of the largest mixer matrix opened to its 12-bit rows (0 when no matrix is in the 11-bit form: gpu/mix11.h)
inline size_t mix11_bytes(const ModelRef& M) {
    size_t b = 0;
    for (const BlockRef& k : M.blk) if (k.wqkvg.w) b = std::max(b, gpu::mix11_open_bytes(k.wqkvg));
    return b;
}
// memory lent to the wide form of the dense products (gpu::gemm_mv_scratch): one micro-batch of the widest input up to 4096
// columns (wider ones, the dense FFN's, go through it a part of the micro-batch at a time); 0 when no product can use it
inline size_t mv_scratch_bytes(const ModelRef& M, int m) {
    int cols = 0;
    for (const BlockRef& k : M.blk)
        for (const Mat* W : {&k.wqkvg, &k.wo, &k.wqkv, &k.idx_wq, &k.w1, &k.w2, &k.gate_down, &k.up, &k.sw1, &k.sw2})
            if (W->w && W->cols % 256 == 0 && W->rows >= 256) cols = std::max(cols, std::min(4096, (W->cols + 1023) / 1024 * 1024));
    return m >= 256 ? al256((size_t)((m + 255) / 256 * 256) * (size_t)cols * 4) : 0;
}
// memory lent for the weights decoded once per block and segment (gpu::gemm_mv_weights): what the mixer of a block uses again
// for every micro-batch. The products of its FFN take the same memory afterwards, a dense one's second matrix as a whole.
inline size_t mv_weights_bytes(const ModelRef& M, const Options& o, int n) {
    if (o.gemm_order != 1 || o.mv_decode_min <= 0 || n < o.mv_decode_min) return 0;
    size_t b = 0;
    for (const BlockRef& k : M.blk) {
        size_t s = 0;
        for (const Mat* W : {&k.wqkvg, &k.wo, &k.wqkv, &k.idx_wq}) if (W->w) s += gpu::gemm_mv_weights_bytes(*W);
        b = std::max(b, s);
        if (k.w2.w) b = std::max(b, gpu::gemm_mv_weights_bytes(k.w2, true));
    }
    return al256(b);
}
// how the bank of a segment of T tokens in runs of C runs its experts
inline gpu::PexpTune bank_tune(const Options& o, int T, int C) {
    gpu::PexpTune t;
    // an expert keeps its slot for the T / C chunks of the segment: from three on, turning its W2 always pays
    t.flip_rows = T > 2 * C ? 1 : std::max(8, (int)(128LL * C / T));
    t.streams = o.two_streams_min > 0 && T >= o.two_streams_min ? 2 : 1;
    return t;
}
// SSD reader geometry: 0 = the schedule's default (schedule 0: 8 records per request, 2 in flight, 8 buffers = 214 MB
// pinned; schedule 1: 16 records, 4 in flight, 12 buffers = 642 MB pinned, measured best at 16K: docs/PREFILL-DESIGN.md 13)
struct IoCfg { int run_records, inflight, buffers; };
inline IoCfg io_cfg(const Options& o) {
    const bool b = o.schedule >= 1;
    return {o.io_run_records > 0 ? o.io_run_records : (b ? 16 : 8), o.io_inflight > 0 ? o.io_inflight : (b ? 4 : 2), o.io_buffers > 0 ? o.io_buffers : (b ? 12 : 8)};
}
}

struct Prefill::Impl {
    Prefill& P;
    const ModelConfig& c;
    const ModelRef& M;
    const Options& o;
    int H, E, K, L, F;
    int nb;
    // geometry of this run
    int T = 0, m = 0, C = 0;
    // device
    std::vector<std::pair<dptr, size_t>> owned;
    size_t owned_bytes = 0;
    dptr S = 0, R = 0, Z = 0, FIN = 0, SEL = 0;
    dptr aX = 0, aXS = 0, aU = 0, aF = 0, aU2 = 0, aRT = 0, aHH = 0, aXN = 0, aLG = 0, aZN = 0, aBIG = 0;
    // Block 0 with a GDP mixer: its input depends on the token id only (the streams hold nothing but the embedding), so
    // the product qkvg | db is computed once per distinct id and copied to the rows that share it. The results are kept in the
    // memory of R and Z, which no block has used yet, until it is full. Rows with an embedding of their own: plain product.
    struct Fold { int fresh = -1, gat = 0, at = 0; };      // micro-batch: ids to compute (-1: plain product), their place in FI, their first slot
    std::vector<Fold> fold;
    std::vector<int> fold_slot, fold_ids, fold_idx;        // [vocab] slot of an id; ids that have one; host copy of FI
    dptr FI = 0;                                           // [T] rows to compute, [T] slot of every row
    int fold_w = 0, fold_cap = 0;                          // floats per slot, slots
    size_t big_floats = 0;                                 // of aBIG
    dptr dec = 0;
    size_t dec_bytes = 0;
    std::vector<std::pair<dptr, gpu::MatF32>> decoded;     // key: Mat::w
    // column-stored second FFN matrix of the current block (engine option ffn1): its row-major copy, made by
    // decode_block into colbuf, is what the GEMMs read (a byte transpose: the products are unchanged)
    dptr colbuf = 0;
    size_t col_bytes = 0;
    dptr col_src = 0;
    bool col_whole = false;     // col_rows holds the whole matrix (else ffn() copies it chunk by chunk)
    Mat col_rows{};
    gpu::PexpBank* bank = nullptr;
    std::vector<int> slot_block;
    ExpertReader* reader = nullptr;
    // host
    std::vector<f32> lg_host;                              // [T][E]
    std::vector<int> ids_host;                             // [T][K]
    std::vector<f32> w_host;                               // [T][K]
    f32* emb_pin = nullptr;                                // [m][H] pinned
    EmbeddingRows emb;                                     // rows of the token embedding read so far in this pass
    std::vector<f32> hh_host;
    // pacing
    std::vector<gpu::Event> ev;
    long long q = 0;
    bool reading = false;
    int cur_moe = -1;
    Stats* st = nullptr;
    Stats local;
    Timer prof_t;

    Impl(Prefill& p) : P(p), c(*p.m_.cfg), M(p.m_), o(p.o_) {
        H = c.dim; E = c.n_experts; K = c.top_k; L = c.latent; F = c.exp_hidden;
        nb = (int)M.blk.size();
    }

    // ---- memory
    void note_mem() {
        const size_t fr = gpu::mem_free(), tot = gpu::mem_total();
        if (st->vram_min_free == 0 || fr < st->vram_min_free) st->vram_min_free = fr;
        st->vram_peak = std::max(st->vram_peak, tot - fr);
    }
    size_t free_now() const { const size_t f = gpu::mem_free(); return f > o.debug_vram_taken ? f - o.debug_vram_taken : 0; }
    // 0 when it does not fit any more (another program took memory after the plan): Stats::no_room, and the pass stops before it
    // has queued anything
    dptr alloc(size_t bytes, const char* what) {
        bytes = al256(std::max<size_t>(bytes, 256));
        if (!st->no_room.empty()) return 0;
        const size_t fr = free_now();
        if (fr < bytes + o.vram_reserve) {
            st->no_room = strf("free VRAM: allocating %s (%.1f MB) would leave %.1f MB, less than the reserve of %.0f MB (free now %.1f MB)", what,
                               bytes / 1048576.0, (double)(fr > bytes ? fr - bytes : 0) / 1048576.0, o.vram_reserve / 1048576.0, fr / 1048576.0);
            return 0;
        }
        dptr p = gpu::alloc(bytes);
        owned.push_back({p, bytes});
        owned_bytes += bytes;
        st->vram_module = std::max(st->vram_module, owned_bytes);
        note_mem();
        return p;
    }
    void free_all() {
        for (auto& pr : owned) gpu::release(pr.first);
        owned.clear();
        owned_bytes = 0;
    }

    // ---- profile (synchronised; timing only)
    void tick(int kind) {
        if (!o.profile) return;
        gpu::sync();
        const double dt = prof_t.sec();
        st->sec_kind[kind] += dt;
        st->max_kind[kind] = std::max(st->max_kind[kind], dt);
        prof_t.reset();
    }

    // ---- products: plain / FP8 row views, decoded packed matrices
    // the mixer matrix of the block as the GEMMs read it: in the 11-bit form (gpu/mix11.h) it is opened to its 12-bit rows
    // once per block and segment, into one buffer for all blocks
    dptr mixbuf = 0, mix_src = 0;
    Mat mix12{};
    const Mat& gmat(const Mat& W) const { return mix_src && W.w == mix_src ? mix12 : W; }
    void decode_block(const BlockRef& k) {
        decoded.clear();
        gpu::gemm_mv_forget();                            // colbuf and mixbuf hold other matrices from here on
        mix_src = 0;
        if (k.wqkvg.w && gpu::mat_is_mix11(k.wqkvg)) {
            if (!mixbuf) die("prefill: no buffer for the 12-bit rows of a mixer matrix");
            Timer t;
            mix12 = gpu::mix11_open(k.wqkvg, mixbuf);
            mix_src = k.wqkvg.w;
            st->sec_decode += t.sec();
        }
        col_src = 0;
        col_whole = false;
        for (const Mat* W : {&k.w2, &k.sw2})
            if (W->w && gpu::mat_is_cols(*W)) {
                const int cr = cols_chunk_rows(*W, o.col_cap);
                if (col_src || !colbuf || gpu::mat_cols_rows_bytes(*W, cr) > col_bytes) die("prefill: no buffer for the row copy of a column-stored FFN matrix");
                col_src = W->w;
                col_whole = cr == W->rows;
                if (!col_whole) continue;                 // copied chunk by chunk in ffn()
                Timer t;
                col_rows = gpu::mat_cols_to_rows(*W, colbuf);
                st->col_copies++;
                st->sec_decode += t.sec();
            }
        if (!o.decode_packed || !dec || o.gemm_order == 1) return;
        size_t off = 0;
        Timer t;
        for (const Mat* W : {&k.wqkvg, &k.wdb, &k.wo, &k.wqkv, &k.idx_wq, &k.idx_wkw, &k.w1, &k.w2, &k.gate_down, &k.up, &k.sw1, &k.sw2}) {
            if (!W->w || !gpu::mat_is_p12(*W)) continue;
            bool dup = false;
            for (auto& d : decoded) dup = dup || d.first == W->w;
            if (dup) continue;
            const size_t b = al256(gpu::mat_f32_bytes(*W));
            if (off + b > dec_bytes) die("prefill: decode buffer too small (%zu + %zu > %zu)", off, b, dec_bytes);
            decoded.push_back({W->w, gpu::mat_decode_f32(gmat(*W), dec + off)});
            off += b;
        }
        st->sec_decode += t.sec();
    }
    void prod(const Mat& W, int r0, int nr, dptr X, int ldx, dptr Y, int ldy, int Mr, unsigned fl = 0, f32 clamp = 0.0f) {
        if (o.gemm_order == 1) {        // [gemm order] gpu::mv's order; packed-12 read packed (exceptions after the chains)
            gpu::gemm_range(gmat(W), r0, nr, X, ldx, Y, ldy, Mr, fl | gpu::GEMM_MV, clamp);
            return;
        }
        if (o.gemm_order != 0) die("prefill: gemm_order = %d (0 = seq, 1 = mv)", o.gemm_order);
        if (gpu::mat_is_p12(W)) {
            for (auto& d : decoded)
                if (d.first == W.w) {
                    gpu::MatF32 v{nr, d.second.cols, d.second.w + (dptr)((size_t)r0 * (size_t)d.second.cols * 4)};
                    gpu::gemm_f32(v, X, ldx, Y, ldy, Mr, fl, clamp);
                    return;
                }
            if (r0 != 0 || nr != W.rows) die("prefill: a row range of a packed-12 matrix needs decode_packed");
            gpu::gemm_ex(gmat(W), X, ldx, Y, ldy, Mr, fl, clamp);
            return;
        }
        Mat v = W;
        if (r0 != 0 || nr != W.rows) {
            if (r0 < 0 || nr < 1 || r0 + nr > W.rows) die("prefill: row view %d+%d of a %d-row matrix", r0, nr, W.rows);
            v.rows = nr;
            const size_t rb = W.kind == MatKind::FP8 ? (size_t)W.cols : 2 * (size_t)W.cols;
            v.w = W.w + (dptr)((size_t)r0 * rb);
            if (v.w & 15) die("prefill: row view %d+%d of a %d x %d matrix is not 16-byte aligned", r0, nr, W.rows, W.cols);
            if (W.kind == MatKind::FP8) v.s = W.s + (dptr)((size_t)r0 * (size_t)(W.cols / 32));
        }
        gpu::gemm_ex(v, X, ldx, Y, ldy, Mr, fl, clamp);
    }
    void prod(const Mat& W, dptr X, dptr Y, int Mr) { prod(W, 0, W.rows, X, W.cols, Y, W.rows, Mr); }
    void ffn(const Mat& W1, const Mat& W2, dptr X, dptr tmp, dptr Y, int Mr) {   // = gemm.cpp ffn_batch, through prod
        if (W2.cols != W1.rows) die("prefill: FFN shapes");
        const bool cs = gpu::mat_is_cols(W2);
        if (cs && W2.w != col_src) die("prefill: column-stored FFN matrix without its row copy (decode_block not run for this block)");
        prod(W1, 0, W1.rows, X, W1.cols, tmp, W1.rows, Mr, gpu::GEMM_ACT, c.act_clamp);
        const unsigned tiny = o.gemm_order == 1 ? gpu::GEMM_TINY : 0u;
        if (!cs || col_whole) { prod(cs ? col_rows : W2, 0, W2.rows, tmp, W2.cols, Y, W2.rows, Mr, tiny); return; }
        const int cr = cols_chunk_rows(W2, o.col_cap), cd = cr / 128 * 128;
        // decoded as a whole when its memory is lent: products of a few rows would leave much of the GPU empty
        const gpu::MvParts have = o.gemm_order == 1 && cd && W2.kind == MatKind::FP8 ? gpu::gemm_mv_parts(W2.w, W2.rows, W2.cols) : gpu::MvParts::None;
        if (have != gpu::MvParts::None) {
            for (int r0 = 0; r0 < W2.rows && have == gpu::MvParts::Empty; r0 += cd) {
                const Mat v = gpu::mat_cols_to_rows(W2, colbuf, r0, std::min(cd, W2.rows - r0));
                st->col_copies++;
                gpu::gemm_mv_part(W2.w, W2.rows, W2.cols, v, r0);
            }
            gpu::gemm_mv_parts_run(W2.w, W2.rows, W2.cols, tmp, W2.cols, Y, W2.rows, Mr);
            return;
        }
        // output rows chunk by chunk: each output is formed by one product over its row, as for the whole matrix
        for (int r0 = 0; r0 < W2.rows; r0 += cr) {
            const int nr = std::min(cr, W2.rows - r0);
            const Mat v = gpu::mat_cols_to_rows(W2, colbuf, r0, nr);
            gpu::gemm_mv_forget_at(colbuf);               // these rows take the place of the ones before
            st->col_copies++;
            prod(v, 0, nr, tmp, W2.cols, Y + (dptr)((size_t)r0 * 4), W2.rows, Mr, tiny);
        }
    }

    // ---- reader callbacks
    void stage(int e, const u8* rec) {
        if (o.fault == 12 || o.fault == 20) {
            // (the dropped expert is removed from the request list; nothing to do here)
        }
        gpu::pexp_stage(bank, e, rec);
        slot_block[(size_t)e] = cur_moe;
    }
    void service() {
        if (o.schedule >= 1) { if (reader) service_b(); return; }
        if (!reading) return;
        reader->service([this](int e, const u8* r) { stage(e, r); }, [this](int e) { return gpu::pexp_stage_done(bank, e); });
    }
    // ---- schedule 1: jobs (one per segment and MoE block of the run, index g = seg * n_moe_run + i), slot = set * E + e
    int sets = 1;
    int n_moe_run = 0, total_jobs = 0;
    std::vector<int> moe_blocks;                           // indices in M.blk of the MoE blocks, in order
    std::vector<int> seg_len;                              // tokens of every segment
    std::vector<int> slot_job;                             // [sets * E] job whose record the slot holds (-1 none)
    std::vector<char> job_queued;                          // a job was queued (read-ahead or exact)
    std::vector<int> job_staged;                           // records staged per job
    double last_frac = -1;                                 // needed share of the last routed job
    f32* lgp[2] = {nullptr, nullptr};                      // pinned router logits, double-buffered by micro-batch
    gpu::Event evp[2] = {};
    int slot_of(int job, int e) const { return (job % sets) * E + e; }
    void stage_b(int job, int e, const u8* rec) {
        const int s = slot_of(job, e);
        gpu::pexp_stage(bank, s, rec);
        slot_job[(size_t)s] = job;
        job_staged[(size_t)job]++;
        handed++;
    }
    // the slots of job j are free once every pexp_run of job j - sets has been queued (pexp orders a staging behind
    // the runs QUEUED before it that read the slot): only then may its records be staged; earlier, a completed read of j
    // is held in its buffer (ExpertReader::Ready), so that the read-ahead of the next block can run during P3 / P4
    std::vector<char> p3_queued;
    bool job_ready(int j) const { return j < sets || (j - sets < (int)p3_queued.size() && p3_queued[(size_t)(j - sets)]); }
    // ---- I/O thread (Options::io_thread). It alone calls service_jobs / wait_any; every other call of the reader, and
    // p3_queued / slot_job / job_staged, are under rmu. pexp_stage (copy stream) and pexp_run (default stream) touch
    // different slots at any time: a slot is staged only once job_ready says its last run is queued, and run only once the
    // pass has seen, under rmu, that every record of its job was staged.
    std::thread iot;
    std::mutex rmu;
    std::condition_variable rcv;       // records were handed over
    HANDLE kick = nullptr;             // auto-reset: something was queued, or became ready, or quit
    bool io_quit = false;
    std::unique_lock<std::mutex> rlock() { return iot.joinable() ? std::unique_lock<std::mutex>(rmu) : std::unique_lock<std::mutex>(); }
    void io_kick() { if (kick) SetEvent(kick); }
    void io_start() {
        typedef int(__stdcall * Ctx)(void*);
        const HMODULE dll = GetModuleHandleA("nvcuda.dll");
        const Ctx get = dll ? (Ctx)(void*)GetProcAddress(dll, "cuCtxGetCurrent") : nullptr, set = dll ? (Ctx)(void*)GetProcAddress(dll, "cuCtxSetCurrent") : nullptr;
        void* ctx = nullptr;
        if (!get || !set || get(&ctx) || !ctx) return;          // the pass's thread serves the reads itself
        kick = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        if (!kick) return;
        io_quit = false;
        iot = std::thread([this, set, ctx] {
            if (set(ctx)) die("prefill: the I/O thread cannot use the CUDA context");
            std::unique_lock<std::mutex> lk(rmu);
            while (!io_quit) {
                const u64 n0 = handed;
                service_now();
                if (handed != n0) rcv.notify_all();
                lk.unlock();
                reader->wait_any(20, kick);
                lk.lock();
            }
        });
    }
    void io_stop() {
        if (iot.joinable()) {
            { std::lock_guard<std::mutex> lk(rmu); io_quit = true; }
            io_kick();
            iot.join();
        }
        if (kick) { CloseHandle(kick); kick = nullptr; }
    }
    u64 handed = 0;
    void service_b() { if (!iot.joinable()) service_now(); }
    void service_now() {
        reader->service_jobs([this](int j, int e, const u8* r) { stage_b(j, e, r); }, [this](int j, int e) { return gpu::pexp_stage_done(bank, slot_of(j, e)); },
                             [this](int j) { return job_ready(j); });
    }
    // ---- the early router (Options::rank_below)
    bool ranking = false;
    int rank_job = -1;                 // job whose margins are, or will be, in rank_h (-1 none)
    dptr rank_bias = 0, rank_d = 0;    // [n_moe_run][E], [E]
    int* rank_h = nullptr;             // [E] pinned
    gpu::Event rank_ev = {};
    // the router of job g's block on the current streams of the segment's Ts rows; uses aXS and aLG
    void rank_queue(int g, int Ts) {
        if (!ranking) return;
        const BlockRef& k = M.blk[(size_t)job_block(g)];
        for (int r0 = 0; r0 < Ts; r0 += m) {
            const int mr = std::min(m, Ts - r0);
            gpu::Read rd;
            memcpy(rd.r, k.r_sc, sizeof rd.r);
            rd.gain = k.g_sc;
            rd.out = aXS;
            gpu::residual_batch(rowp(S, (size_t)r0, 3 * (size_t)H), mr, H, 0, 0, nullptr, nullptr, &rd, 1, c.norm_eps);
            prod(k.gate_down, 0, E, aXS, H, aLG, E, mr);
            gpu::pexp_margins(bank, aLG, rowp(rank_bias, (size_t)(g % n_moe_run), (size_t)E), mr, E, K, c.bias_in_score_space, rank_d, r0 == 0);
        }
        gpu::download_async(rank_h, rank_d, (size_t)E * 4);
        gpu::record(rank_ev);
        gpu::flush();
        rank_job = g;
    }
    // the first MoE block of a segment, whose reads started before the streams existed: the SSD records that its router asks for
    void rank_first(int g, int Ts) {
        if (!ranking) return;
        rank_queue(g, Ts);
        gpu::event_wait(rank_ev);
        const int mo = M.blk[(size_t)job_block(g)].spec.moe_ord;
        {
            const auto lk = rlock();
            std::vector<int> v;
            for (int e = 0; e < E; e++)
                if (rank_h[e] >= 0 && !(P.src_ && P.src_->device_record(mo, e)) && !reader->queued(g, e)) v.push_back(e);
            if (!v.empty()) reader->add(g, mo, v);
        }
        job_queued[(size_t)g] = 1;
        io_kick();
        service_b();
    }
    int job_block(int g) const { return moe_blocks[(size_t)(g % n_moe_run)]; }
    // read-ahead of job g as a whole bank, if the rule says so (docs/PREFILL-DESIGN.md 13.2)
    void maybe_read_ahead(int g) {
        if (g >= total_jobs || job_queued[(size_t)g]) return;
        const int Tg = seg_len[(size_t)(g / n_moe_run)];
        const int b = job_block(g);
        if ((o.fault == 12 || o.fault == 20) && b == o.fault_block) return;    // the negative control needs exact reads
        const bool spec = last_frac < 0 ? Tg >= o.spec_tokens : (last_frac >= o.spec_frac && Tg >= o.spec_min_tokens);
        const bool part = !spec && P.src_ && o.spec_ram_tokens > 0 && Tg >= o.spec_ram_tokens;
        if (!spec && !part) return;
        const int mo = M.blk[(size_t)b].spec.moe_ord;
        std::vector<int> all;
        if (rank_job == g) {
            gpu::event_wait(rank_ev);
            std::vector<std::pair<int, int>> v;                    // (- margin, expert)
            for (int e = 0; e < E; e++)
                if (!(P.src_ && P.src_->device_record(mo, e)) && (rank_h[e] >= 0 || spec || P.src_->host_record(mo, e))) v.push_back({-rank_h[e], e});
            if (v.empty()) return;
            std::sort(v.begin(), v.end());
            std::vector<int> ord;
            for (size_t i = 0; i < v.size(); i++) { all.push_back(v[i].second); ord.push_back(v[i].first <= 0 ? 0 : 1 + (int)i / 8); }
            {
                const auto lk = rlock();
                reader->add(g, mo, all, ord);
            }
            io_kick();
            job_queued[(size_t)g] = 1;
            st->spec_jobs++;
            service_b();
            return;
        }
        std::vector<std::pair<float, int>> cold;
        for (int e = 0; e < E; e++) {
            if (P.src_ && P.src_->device_record(mo, e)) continue;
            if (spec || P.src_->host_record(mo, e)) all.push_back(e);
            else cold.push_back({-P.src_->heat(mo, e), e});
        }
        if (part) {
            const size_t n = std::min(cold.size(), (size_t)std::max(0, o.spec_hot));
            std::partial_sort(cold.begin(), cold.begin() + (long long)n, cold.end());
            for (size_t i = 0; i < n; i++) if (cold[i].first < 0) all.push_back(cold[i].second);
        }
        if (all.empty()) return;
        {
            const auto lk = rlock();
            reader->add(g, mo, all);
        }
        io_kick();
        job_queued[(size_t)g] = 1;
        st->spec_jobs++;
        service_b();
    }
    // ---- pacing: at most inflight_mb submissions queued ahead of the GPU
    void pace_before() {
        const int N = (int)ev.size();
        if (q < N) return;
        gpu::Event e = ev[(size_t)(q % N)];
        while (!gpu::event_done(e)) {
            service();
            SwitchToThread();
        }
    }
    void pace_after() {
        const int N = (int)ev.size();
        gpu::record(ev[(size_t)(q % N)]);
        gpu::flush();
        q++;
        service();
    }

    // fills fold for the segment ids[0, n) and uploads its lists
    void fold_plan(const i32* ids, int n) {
        auto clear = [&] { for (int id : fold_ids) fold_slot[(size_t)id] = -1; fold_ids.clear(); };
        clear();
        fold_idx.assign((size_t)T * 2, 0);
        int nf = 0;
        std::vector<int> one;
        for (int k = 0; k * m < n; k++) {
            const int r0 = k * m, mr = std::min(m, n - r0);
            one.assign(ids + r0, ids + r0 + mr);
            std::sort(one.begin(), one.end());
            one.erase(std::unique(one.begin(), one.end()), one.end());
            if ((int)one.size() > fold_cap) continue;
            size_t fresh = 0;
            for (int id : one) fresh += fold_slot[(size_t)id] < 0;
            if (fold_ids.size() + fresh > (size_t)fold_cap) clear();       // full: the slots start again (the micro-batches run in order)
            Fold& f = fold[(size_t)k];
            f = {0, nf, (int)fold_ids.size()};
            for (int i = r0; i < r0 + mr; i++) {
                int& s = fold_slot[(size_t)ids[i]];
                if (s < 0) { s = (int)fold_ids.size(); fold_ids.push_back(ids[i]); fold_idx[(size_t)nf++] = i - r0; f.fresh++; }
                fold_idx[(size_t)(T + i)] = s;
            }
            st->folded += mr - f.fresh;
        }
        gpu::upload(FI, fold_idx.data(), (size_t)T * 8);
    }

    void run(const Request& rq);
};

std::function<void()> load_kernels(const ModelRef& M, const Options& o) {
    const ModelConfig& c = *M.cfg;
    const bool decoded = o.mv_decode_min > 0;
    std::vector<std::function<void()>> v;
    auto mv = [&](const Mat& W, int rows, bool tiny = false) { v.push_back([f = gpu::gemm_mv_form(W), rows, decoded, tiny] { gpu::gemm_mv_load(f, rows, decoded, tiny); }); };
    v.push_back([H = c.dim, L = c.latent] { gpu::batch_load(H, L); });
    for (const BlockRef& k : M.blk) {
        if (k.gdp) {
            const int q = gpu::gdp_dims(k.gdp).qkvg_cols();
            v.push_back([g = k.gdp] { gpu::gdp_prefill_variant(g); });
            mv(k.wqkvg, q);
            if (k.wdb.w) mv(k.wdb, k.wdb.rows);
            else mv(k.wqkvg, k.wqkvg.rows - q);
        }
        if (k.att) v.push_back([a = k.att] { gpu::attnb_load(a); gpu::layernorm_load(); });
        if (k.spec.ffn == 'E') {
            mv(k.gate_down, c.n_experts);
            mv(k.gate_down, c.latent);
            v.push_back([L = c.latent, h = c.exp_hidden] { gpu::pexp_load(L, h); });
        }
        for (const Mat* W : {&k.wo, &k.wqkv, &k.idx_wq, &k.idx_wkw, &k.w1, &k.w2, &k.up, &k.sw1, &k.sw2})
            if (W->w) mv(*W, W->rows, W == &k.w2 || W == &k.sw2);
    }
    return [v = std::move(v)] { for (const auto& f : v) f(); };
}

Prefill::Prefill(const Checkpoint& ck, const ModelRef& m, ExpertSource* src, const Options& o) : ck_(ck), m_(m), src_(src), o_(o) {
    if (!m_.cfg) die("prefill: ModelRef without config");
    if (m_.blk.empty()) die("prefill: no block");
    if (m_.cfg->n_streams != 3) die("prefill: %d residual streams (kernels built for 3)", m_.cfg->n_streams);
}
Prefill::~Prefill() {}

Plan Prefill::plan(int n, int pos0) const {
    const ModelConfig& c = *m_.cfg;
    Plan p;
    const int H = c.dim;
    const bool has_moe = std::any_of(m_.blk.begin(), m_.blk.end(), [](const BlockRef& k) { return k.spec.ffn == 'E'; });
    const bool has_gdp = std::any_of(m_.blk.begin(), m_.blk.end(), [](const BlockRef& k) { return k.spec.mixer == 'M'; });
    const bool has_att = std::any_of(m_.blk.begin(), m_.blk.end(), [](const BlockRef& k) { return k.spec.mixer == '*'; });
    const bool has_ffn = std::any_of(m_.blk.begin(), m_.blk.end(), [](const BlockRef& k) { return k.spec.ffn == '-'; });
    int m = std::max(1, std::min(o_.micro, n));
    // per-row arena (floats)
    size_t big = 0;
    if (has_gdp) big = std::max(big, (size_t)c.gdp_channels() + (size_t)c.gdp_odim() + (size_t)c.gdp_heads * (1 + c.gdp_r) + (size_t)c.gdp_odim() + 192);
    if (has_att) big = std::max(big, (size_t)c.att_qdim() + 2 * (size_t)c.att_head_dim + (size_t)c.idx_dim + c.idx_heads + (size_t)c.idx_qdim() + (size_t)c.att_qdim() + 256);
    if (has_ffn) big = std::max(big, (size_t)c.ffn_hidden);
    if (has_moe) big = std::max(big, (size_t)c.shared_hidden);
    const size_t row_floats = 8 * (size_t)H + (has_moe ? (size_t)c.n_experts + (size_t)c.latent : 0) + big;
    auto arena = [&](int mm) { return (size_t)mm * row_floats * 4 + 12 * 256; };
    const size_t seg_row = ((size_t)3 * H + (has_moe ? 2 * (size_t)c.latent + 2 : 0)) * 4;
    // decode buffer
    size_t dec = 0;
    if (o_.decode_packed && o_.gemm_order == 0)      // (mv order reads packed matrices packed: no decode buffer)
        for (const BlockRef& k : m_.blk) {
            size_t s = 0;
            for (const Mat* W : {&k.wqkvg, &k.wdb, &k.wo, &k.wqkv, &k.idx_wq, &k.idx_wkw, &k.w1, &k.w2, &k.gate_down, &k.up, &k.sw1, &k.sw2})
                if (W->w && gpu::mat_is_p12(*W)) s += al256(gpu::mat_f32_bytes(*W));
            dec = std::max(dec, s);
        }
    dec += cols_row_bytes(m_, o_.col_cap);                       // row-major copy of a column-stored FFN matrix (gpu::mat_upload_cols)
    dec += al256(mix11_bytes(m_));                               // 12-bit rows of one mixer matrix (gpu/mix11.h)
    const size_t mv_scr = (o_.gemm_order == 1 ? mv_scratch_bytes(m_, m) : 0) + mv_weights_bytes(m_, o_, n);
    size_t gdp_scr = 0;
    for (const BlockRef& k : m_.blk) if (k.gdp) { gdp_scr = 1024 * gpu::gdp_prefill_bytes_per_token(k.gdp); break; }
    size_t att_scr = 0;
    for (const BlockRef& k : m_.blk) if (k.att) { att_scr = gpu::attnb_scratch_bytes(k.att) + (size_t)m * c.idx_topk * 4; break; }
    auto pexp_bytes = [&](int TT, int CC, int sets) {
        const gpu::PexpTune t = bank_tune(o_, TT, CC);
        return has_moe ? gpu::pexp_device_bytes_for(c.latent, c.exp_hidden, sets * c.n_experts, c.top_k * CC, &t) : (size_t)0;
    };
    int T = o_.segment > 0 ? std::min(o_.segment, n) : 0;
    auto total = [&](int TT, int CC, int sets) { return arena(std::min(m, TT)) + (size_t)TT * seg_row + dec + mv_scr + gdp_scr + att_scr + pexp_bytes(TT, CC, sets) + 64 * 256; };
    // tokens of one pexp_run: equal parts of the segment, as few as PEXP_CHUNK allows (three for 65,536 tokens). Larger parts
    // fill the 64-row tiles of the experts better; each token more costs top_k output slots (30,720 bytes).
    auto chunk = [&](int TT) {
        if (o_.pexp_chunk > 0) return std::min(o_.pexp_chunk, TT);
        const int parts = (TT + PEXP_CHUNK - 1) / PEXP_CHUNK;
        return (TT + parts - 1) / parts;
    };
    // attention cache rows that run() will still reserve (progressive caches): the plan must count them, else
    // a plan made before run() (by a caller, or pf_main's printout) overestimates what is left for the module
    size_t att_grow = 0;
    for (const BlockRef& k : m_.blk)
        if (k.att && !(o_.park && o_.park->parked(k.att)) && gpu::attn_progressive(k.att) && gpu::attn_capacity(k.att) < pos0 + n)
            att_grow += (size_t)(pos0 + n - gpu::attn_capacity(k.att)) * gpu::attn_cache_layout(k.att).bytes_per_token;
    const size_t fr0 = gpu::mem_free();
    const size_t fr = fr0 > att_grow ? fr0 - att_grow : 0;
    const size_t avail = fr > o_.vram_reserve + ((size_t)256 << 20) ? fr - o_.vram_reserve - ((size_t)256 << 20) : 0;
    if (T == 0) {
        T = std::min(n, 65536);
        while (T > m && total(T, chunk(T), 1) > avail) T = std::max(m, T / 2 / m * m);
        // balanced segments: as many passes as the greedy plan, of equal length (66,560 = 2 x 33,280 rather
        // than 65,536 + 1,024: the second pass then hides its bank reads behind as much computation as the first)
        if (o_.schedule >= 1 && o_.balance_segments && T < n) {
            const int ns = (n + T - 1) / T;
            T = (n + ns - 1) / ns;
        }
    }
    T = std::max(1, T);
    m = std::min(m, T);
    const int C = chunk(T);
    int sets = 1;
    if (o_.schedule >= 1 && has_moe) {
        if (o_.bank_sets == 1 || o_.bank_sets == 2) sets = o_.bank_sets;
        else if (o_.bank_sets == 0) sets = total(T, C, 2) + o_.bank_margin <= avail ? 2 : 1;
        else die("prefill: bank_sets = %d (0, 1 or 2)", o_.bank_sets);
    }
    p.segment = T; p.micro = m; p.pexp_chunk = C; p.n_segments = (n + T - 1) / T; p.bank_sets = sets;
    if (has_moe) p.pexp_streams = bank_tune(o_, T, C).streams;
    p.terms = {{"micro-batch arena", arena(m)}, {"segment buffers S + R + Z", (size_t)T * seg_row}, {"decode-once buffer + row copy of a column-stored FFN matrix", dec},
               {"rearranged input and decoded weights of the dense products", mv_scr},
               {"gdp_prefill scratch", gdp_scr}, {"attn_prefill scratch + selection capture", att_scr},
               {strf("pexp bank (%d x %d slots + rows + outputs + ring)", sets, c.n_experts), pexp_bytes(T, C, sets)},
               {"(attention cache rows still to reserve; not in vram_total)", att_grow}};
    p.att_grow = att_grow;
    p.vram_total = total(T, C, sets);
    p.vram_needed = att_grow + p.vram_total + o_.vram_reserve;
    p.fits = fr0 >= p.vram_needed;
    const IoCfg io = io_cfg(o_);
    p.pinned = has_moe ? (size_t)io.buffers * ((size_t)io.run_records * expert_bytes(c) + 3 * 4096) + (size_t)c.top_k * C * 52 : 0;
    p.pinned += (size_t)m * H * 4;
    if (o_.schedule >= 1 && has_moe) p.pinned += (size_t)2 * m * c.n_experts * 4;
    return p;
}

void Prefill::run(const Request& rq, Stats* st_out) {
    Impl im(*this);
    im.st = st_out ? st_out : &im.local;
    *im.st = Stats();
    im.run(rq);
}

void Prefill::Impl::run(const Request& rq) {
    Timer t_all;
    const f32 eps = c.norm_eps;
    gpu::sync();          // the token engine leaves the tail of its last step queued on the default stream
    note_mem();
    if (gpu::current_stream() != nullptr) die("prefill: must run on the default stream");
    if (rq.n < 1 || !rq.ids) die("prefill: empty request");
    if (rq.pos0 < 0) die("prefill: pos0 = %d", rq.pos0);
    for (int i = 0; i < rq.n; i++) if (rq.ids[i] < 0 || rq.ids[i] >= c.vocab) die("prefill: token id %d at row %d out of range", rq.ids[i], i);
    for (int i = 0; i < rq.n_h; i++)
        if (rq.h_rows[i] < 0 || rq.h_rows[i] >= rq.n || (i && rq.h_rows[i] <= rq.h_rows[i - 1])) die("prefill: h_rows must be ascending rows of the request");
    if (rq.n_h && !rq.h_out) die("prefill: h_rows without h_out");
    if (o.inflight_mb < 1 || o.submit_mb < 1) die("prefill: inflight_mb = %d, submit_mb = %d", o.inflight_mb, o.submit_mb);
    if (o.fault && (o.fault_block < 0 || o.fault_block >= nb)) die("prefill: fault %d needs fault_block in 0..%d", o.fault, nb - 1);
    // attention cores: positions and memory for the WHOLE request before anything is queued
    for (const BlockRef& k : M.blk)
        if (k.att) {
            if (gpu::attn_len(k.att) != rq.pos0) die("prefill: attention core of block %d holds %d rows, request starts at %d", (int)(&k - &M.blk[0]), gpu::attn_len(k.att), rq.pos0);
            if (rq.pos0 + rq.n > gpu::attn_max_ctx(k.att)) die("prefill: %d + %d tokens exceed max_ctx = %d", rq.pos0, rq.n, gpu::attn_max_ctx(k.att));
            if (!(o.park && o.park->parked(k.att)) && gpu::attn_progressive(k.att) && gpu::attn_capacity(k.att) < rq.pos0 + rq.n) gpu::attn_reserve(k.att, rq.pos0 + rq.n);
        }
    note_mem();
    for (const BlockRef& k : M.blk) if (k.gdp) gpu::gdp_prefill_variant(k.gdp);   // compiles now, not inside the pass

    const Plan pl = P.plan(rq.n, rq.pos0);
    T = pl.segment; m = pl.micro; C = pl.pexp_chunk;
    st->segment = T; st->micro = m; st->pexp_chunk = C;
    const bool has_moe = std::any_of(M.blk.begin(), M.blk.end(), [](const BlockRef& k) { return k.spec.ffn == 'E'; });
    const bool has_att = std::any_of(M.blk.begin(), M.blk.end(), [](const BlockRef& k) { return k.spec.mixer == '*'; });
    if (o.verbose)
        fprintf(stderr, "prefill: %d tokens at %d: %d segment(s) of %d, micro-batch %d, pexp chunk %d; module VRAM planned %.1f MB, %.1f MB free\n", rq.n,
                rq.pos0, pl.n_segments, T, m, C, pl.vram_total / 1048576.0, gpu::mem_free() / 1048576.0);

    // ---- allocations (all checked against the reserve)
    S = alloc((size_t)T * 3 * H * 4, "streams S");
    if (has_moe) {
        const size_t rz = al256((size_t)T * L * 4);
        R = alloc(2 * rz, "router latent R + routed output Z");
        Z = R + (dptr)rz;
        if (M.blk[0].spec.mixer == 'M' && M.blk[0].spec.ffn != 'E' && o.fold_ids && !o.fault) {
            const gpu::GdpDims& d = gpu::gdp_dims(M.blk[0].gdp);
            fold_w = d.qkvg_cols() + d.db_cols();
            fold_cap = (int)(2 * rz / 4 / (size_t)fold_w);
            FI = alloc((size_t)T * 8, "rows of the distinct token ids");
            fold_slot.assign((size_t)c.vocab, -1);
        }
    }
    if (o.fault == 11) FIN = alloc((size_t)T * H * 4, "fault 11 buffer");
    {
        size_t big = 0;
        for (const BlockRef& k : M.blk) {
            if (k.spec.mixer == 'M') big = std::max(big, (size_t)c.gdp_channels() + c.gdp_odim() + 64 + (size_t)c.gdp_heads * (1 + c.gdp_r) + 64 + c.gdp_odim() + 64);
            if (k.spec.mixer == '*') big = std::max(big, (size_t)c.att_qdim() + 2 * c.att_head_dim + 64 + (size_t)c.idx_dim + c.idx_heads + 64 + c.idx_qdim() + 64 + c.att_qdim() + 64);
            if (k.spec.ffn == '-') big = std::max(big, (size_t)c.ffn_hidden);
            if (k.spec.ffn == 'E') big = std::max(big, (size_t)c.shared_hidden);
        }
        auto a = [&](size_t cols, const char* w) { return alloc((size_t)m * cols * 4, w); };
        aX = a(H, "x"); aXS = a(H, "xs"); aU = a(H, "u"); aF = a(H, "f"); aU2 = a(H, "u2"); aRT = a(H, "routed"); aHH = a(H, "h"); aXN = a(H, "xn");
        if (has_moe) { aLG = a(E, "router logits"); aZN = a(L, "latent norm"); }
        aBIG = alloc((size_t)m * big * 4 + 4 * 256 * (size_t)m, "mixer / FFN scratch");
        big_floats = (size_t)m * big;
    }
    if (has_att && rq.on_select) SEL = alloc((size_t)m * c.idx_topk * 4, "selection capture");
    dec_bytes = 0;
    if (o.decode_packed && o.gemm_order == 0)
        for (const BlockRef& k : M.blk) {
            size_t s = 0;
            for (const Mat* W : {&k.wqkvg, &k.wdb, &k.wo, &k.wqkv, &k.idx_wq, &k.idx_wkw, &k.w1, &k.w2, &k.gate_down, &k.up, &k.sw1, &k.sw2})
                if (W->w && gpu::mat_is_p12(*W)) s += al256(gpu::mat_f32_bytes(*W));
            dec_bytes = std::max(dec_bytes, s);
        }
    if (dec_bytes) dec = alloc(dec_bytes, "decode-once buffer");
    col_bytes = cols_row_bytes(M, o.col_cap);
    if (col_bytes) colbuf = alloc(col_bytes, "row-major copy of a column-stored FFN matrix");
    if (const size_t b = mix11_bytes(M)) mixbuf = alloc(b, "12-bit rows of a mixer matrix");
    if (o.gemm_order == 1) {
        const size_t b = mv_scratch_bytes(M, m);
        gpu::gemm_mv_scratch(b ? alloc(b, "rearranged input of the dense products") : 0, b);
        const size_t d = b ? mv_weights_bytes(M, o, rq.n) : 0;
        gpu::gemm_mv_weights(d ? alloc(d, "decoded weights of the dense products") : 0, d);
    }
    sets = pl.bank_sets;
    st->bank_sets = sets;
    // the bricks allocate their own scratch at their first call, outside alloc(): gdp_prefill's module scratch and
    // attn_prefill's (both released at the end of every run(), so neither exists now)
    size_t brick = 0;
    for (const BlockRef& k : M.blk) if (k.gdp) { brick += std::min<size_t>((size_t)1024 * gpu::gdp_prefill_bytes_per_token(k.gdp), (size_t)256 << 20); break; }
    for (const BlockRef& k : M.blk) if (k.att) { brick += gpu::attnb_scratch_bytes(k.att); break; }
    gpu::PexpTune tune = bank_tune(o, T, C);
    auto bank_bytes = [&] { return has_moe ? gpu::pexp_device_bytes_for(L, F, sets * E, K * C, &tune) : (size_t)0; };
    if (tune.streams == 2 && free_now() < bank_bytes() + brick + o.vram_reserve) tune.streams = 1;       // (another program took memory after the plan)
    if (has_moe) st->pexp_streams = tune.streams;
    if (const size_t need = bank_bytes(); st->no_room.empty() && need && free_now() < need + o.vram_reserve)
        st->no_room = strf("free VRAM: the expert bank needs %.1f MB, %.1f MB free, reserve %.0f MB", need / 1048576.0, free_now() / 1048576.0, o.vram_reserve / 1048576.0);
    if (has_moe && st->no_room.empty()) {
        bank = gpu::pexp_create_dims(L, F, sets * E, K * C, &tune);
        st->vram_module = std::max(st->vram_module, owned_bytes + gpu::pexp_device_bytes(bank));
        note_mem();
        slot_block.assign((size_t)E, -1);
        const IoCfg io = io_cfg(o);
        Timer tr;
        reader = new ExpertReader(P.ck_, expert_bytes(c), io.buffers, io.run_records, io.inflight);
        if (o.verbose) fprintf(stderr, "prefill: %d reader buffers page-locked in %.1f ms\n", io.buffers, 1e3 * tr.sec());
        if (o.io_dbg_delay_ms > 0 || o.io_dbg_jitter_ms > 0 || o.io_dbg_fail_request >= 0 || o.io_dbg_short_request >= 0) {
            IoDebug dbg;
            dbg.delay_ms = o.io_dbg_delay_ms; dbg.jitter_ms = o.io_dbg_jitter_ms;
            dbg.fail_request = o.io_dbg_fail_request; dbg.short_request = o.io_dbg_short_request;
            reader->set_debug(dbg);
        }
        if (P.src_) {     // residents of the host tier: converted on the reader's workers instead of read from the SSD
            HostSource hs;
            ExpertSource* src = P.src_;
            hs.is_host = [src](int mo, int e) { return src->host_record(mo, e); };
            hs.fill = [src](int mo, int e, u8* dst) { src->host_fill(mo, e, dst); };
            hs.threads = std::max(1, o.host_threads);
            hs.inflight = std::max(1, o.host_inflight);
            if (o.retain_share > 0 && o.schedule >= 1) {
                hs.keep_buffers = std::max(1, (int)std::lround(io.buffers * o.retain_share));
                hs.want_keep = [this, src](int job, int mo, int e) { return job >= total_jobs - n_moe_run && src->retain_wanted(mo, e); };
                hs.keep = [src](int mo, int e, const u8* rec) { src->retain(mo, e, rec); };
            }
            reader->set_host_source(hs);
        }
    }
    if (o.schedule >= 1) {
        for (int b = 0; b < nb; b++) if (M.blk[(size_t)b].spec.ffn == 'E') moe_blocks.push_back(b);
        n_moe_run = (int)moe_blocks.size();
        for (int s0 = 0; s0 < rq.n; s0 += T) seg_len.push_back(std::min(T, rq.n - s0));
        total_jobs = n_moe_run * (int)seg_len.size();
        slot_job.assign((size_t)sets * E, -1);
        job_queued.assign((size_t)std::max(total_jobs, 1), 0);
        job_staged.assign((size_t)std::max(total_jobs, 1), 0);
        p3_queued.assign((size_t)std::max(total_jobs, 1), 0);
        if (has_moe) {
            lgp[0] = (f32*)gpu::alloc_pinned((size_t)m * E * 4);
            lgp[1] = (f32*)gpu::alloc_pinned((size_t)m * E * 4);
            evp[0] = gpu::event_create();
            evp[1] = gpu::event_create();
            const bool ahead = T >= o.spec_min_tokens || (P.src_ && o.spec_ram_tokens > 0 && T >= o.spec_ram_tokens);
            ranking = ahead && T < o.rank_below && sets == 1 && E <= 1024 && !o.fault;
            if (ranking) {
                std::vector<f32> bias((size_t)n_moe_run * E, 0.0f);
                for (int i = 0; i < n_moe_run; i++) {
                    const std::vector<f32>* rb = M.blk[(size_t)moe_blocks[(size_t)i]].rbias;
                    if (rb && !rb->empty()) memcpy(bias.data() + (size_t)i * E, rb->data(), (size_t)E * 4);
                }
                rank_bias = alloc(bias.size() * 4, "router biases");
                if (rank_bias) gpu::upload(rank_bias, bias.data(), bias.size() * 4);
                rank_d = alloc((size_t)E * 4, "margins of the early router");
                rank_h = (int*)gpu::alloc_pinned((size_t)E * 4);
                rank_ev = gpu::event_create();
            }
        }
    }
    // refuse here, before anything is queued, rather than let a brick allocate into the reserve in the middle of the pass
    if (st->no_room.empty() && free_now() < brick + o.vram_reserve)
        st->no_room = strf("free VRAM: the scratch of gdp_prefill / attn_prefill (%.1f MB) would leave less than the reserve of %.0f MB (free now %.1f MB)", brick / 1048576.0,
                           o.vram_reserve / 1048576.0, free_now() / 1048576.0);
    emb_pin = (f32*)gpu::alloc_pinned((size_t)m * H * 4);
    ev.resize((size_t)o.inflight_mb);
    for (auto& e : ev) e = gpu::event_create();
    lg_host.assign((size_t)T * E, 0.0f);
    ids_host.assign((size_t)T * K, 0);
    w_host.assign((size_t)T * K, 0.0f);
    if (o.verbose) fprintf(stderr, "prefill: buffers allocated: %.1f MB (+ expert bank %.1f MB); %.1f MB free\n", owned_bytes / 1048576.0,
                           bank ? gpu::pexp_device_bytes(bank) / 1048576.0 : 0.0, gpu::mem_free() / 1048576.0);
    prof_t.reset();

    int hpos = 0;               // next wanted h row
    const int n_seg = (rq.n + T - 1) / T;
    st->segments = n_seg;
    // cancellation: polled before every block; once seen, nothing more is queued or read
    bool stop = !st->no_room.empty();
    Timer t_cancel;
    auto cancelled = [&]() {
        if (!stop && rq.cancel && rq.cancel()) {
            stop = true;
            t_cancel.reset();
            st->cancelled = true;
            if (reader) { const auto lk = rlock(); reader->cancel_all(); }
            if (o.verbose) fprintf(stderr, "prefill: cancelled\n");
        }
        return stop;
    };
    if (o.schedule >= 1 && reader && o.io_thread) io_start();
    if (o.schedule >= 1 && reader && !cancelled())
        for (int g = 0; g < sets; g++) maybe_read_ahead(g);
    for (int seg = 0; seg < n_seg && !stop; seg++) {
        const int s0 = seg * T;                       // first row of the segment, relative to pos0
        const int Ts = std::min(T, rq.n - s0);
        const int n_mb = (Ts + m - 1) / m;
        const int p0 = rq.pos0 + s0;                  // absolute position of the segment's first row
        auto mb_rows = [&](int k) { return std::min(m, Ts - k * m); };
        Timer t_seg;
        const double wait0 = st->sec_wait_reads;
        auto io_bytes = [&]() -> u64 { if (!reader) return 0; const auto lk = rlock(); return reader->stats().bytes; };
        const u64 bytes0 = io_bytes();
        const size_t peak_before = st->vram_peak;
        st->vram_peak = 0;
        note_mem();
        if (o.fault == 7 && seg > 0)
            for (const BlockRef& k : M.blk) if (k.gdp) gpu::gdp_reset(k.gdp);
        fold.assign((size_t)n_mb, Fold());
        if (FI && !rq.embed_override) fold_plan(rq.ids + s0, Ts);
        // ---------------- E0: embeddings -> streams
        for (int k = 0; k < n_mb; k++) {
            service();
            const int r0 = k * m, mr = mb_rows(k);
            const int group = std::max(1, EmbeddingRows::MAX_ROWS / m);      // micro-batches whose rows are read together
            if (k % group == 0) {
                std::vector<int> want;
                for (int gi = s0 + r0; gi < s0 + std::min(Ts, r0 + group * m); gi++)
                    if (!rq.embed_override || !rq.embed_override[gi]) want.push_back(rq.ids[gi]);
                std::sort(want.begin(), want.end());
                want.erase(std::unique(want.begin(), want.end()), want.end());
                emb.need(P.ck_, want.data(), (int)want.size());
            }
            for (int i = 0; i < mr; i++) {
                const int gi = s0 + r0 + i;
                if (rq.embed_override && rq.embed_override[gi]) {
                    memcpy(emb_pin + (size_t)i * H, rq.embed_override[gi], (size_t)H * 4);
                } else {
                    const u16* r = emb.row(rq.ids[gi]);
                    f32* d = emb_pin + (size_t)i * H;
                    for (int j = 0; j < H; j++) d[j] = bf16_to_f32(r[j]);
                }
            }
            gpu::upload(aX, emb_pin, (size_t)mr * H * 4);          // synchronous: emb_pin may be reused at once
            gpu::streams_init_batch(rowp(S, (size_t)r0, 3 * (size_t)H), aX, mr, H);
        }
        rank_first(seg * n_moe_run, Ts);
        tick(K_EMBED);
        if (o.verbose) fprintf(stderr, "prefill: segment %d: embeddings done at %.3f s, %.1f ms, %zu requests so far\n", seg, t_all.sec(), 1e3 * t_seg.sec(), emb.reads());
        if (has_moe) st->needed.resize((size_t)(seg + 1) * c.n_moe, 0);

        for (int b = 0; b < nb; b++) {
            if (cancelled()) break;
            const BlockRef& k = M.blk[(size_t)b];
            const bool moe = k.spec.ffn == 'E';
            const bool fb = o.fault && b == o.fault_block;
            decode_block(k);
            tick(K_OTHER);
            auto Smb = [&](int kk) { return rowp(S, (size_t)kk * m, 3 * (size_t)H); };
            auto cap = [&](const char* key, int kk, dptr src, int cols, int ld) {
                if (rq.capture) { gpu::sync(); rq.capture(key, b, s0 + kk * m, mb_rows(kk), src, cols, ld); }
            };

            // ---------------- P1: shortcut read, router logits + latent, host routing, needed set
            const int gjob = moe && o.schedule >= 1 ? seg * n_moe_run + (int)(std::find(moe_blocks.begin(), moe_blocks.end(), b) - moe_blocks.begin()) : -1;
            std::function<void(int, int)> p2;              // the mixer of micro-batches [from, to)
            int mixed = 0;                                 // of which P1 queued this many already
            auto p1b = [&]() {
                // schedule 1: the router logits of micro-batch kk are downloaded asynchronously into a pinned buffer
                // (double-buffered) and routed on the host while the GPU computes micro-batch kk + 1. Same function
                // (route_topk on the same logits), same hook order (rows ascending).
                const f32* bias = k.rbias && !k.rbias->empty() ? k.rbias->data() : nullptr;
                Timer tr_all;
                double sec_route = 0;
                auto route_mb = [&](int kk) {
                    const int mr = mb_rows(kk);
                    gpu::event_wait(evp[kk & 1]);
                    Timer tr;
                    const f32* lgk = lgp[kk & 1];
                    const int r0 = kk * m;
                    const int nt = std::max(1, std::min(o.route_threads, mr / 64));
                    std::vector<std::thread> th;
                    for (int t = 0; t < nt; t++)
                        th.emplace_back([&, t] {
                            for (int i = r0 + t; i < r0 + mr; i += nt) {
                                memcpy(lg_host.data() + (size_t)i * E, lgk + (size_t)(i - r0) * E, (size_t)E * 4);
                                route_topk(lg_host.data() + (size_t)i * E, bias, E, K, c.routed_scale, c.bias_in_score_space, ids_host.data() + (size_t)i * K,
                                           w_host.data() + (size_t)i * K);
                            }
                        });
                    for (auto& x : th) x.join();
                    if (o.fault == 15 && fb)
                        for (size_t i = (size_t)r0 * K; i < (size_t)(r0 + mr) * K; i++) w_host[i] = w_host[i] / c.routed_scale;
                    if (rq.route_hook)
                        for (int i = r0; i < r0 + mr; i++) {
                            int before[64];
                            memcpy(before, ids_host.data() + (size_t)i * K, (size_t)K * 4);
                            rq.route_hook(b, s0 + i, lg_host.data() + (size_t)i * E, ids_host.data() + (size_t)i * K, w_host.data() + (size_t)i * K);
                            if (memcmp(before, ids_host.data() + (size_t)i * K, (size_t)K * 4)) st->followed++;
                        }
                    sec_route += tr.sec();
                };
                for (int kk = 0; kk < n_mb; kk++) {
                    const int mr = mb_rows(kk);
                    gpu::Read rd;
                    memcpy(rd.r, k.r_sc, sizeof rd.r);
                    rd.gain = k.g_sc;
                    rd.out = aXS;
                    gpu::residual_batch(Smb(kk), mr, H, 0, 0, nullptr, nullptr, &rd, 1, eps);
                    tick(K_ELTWISE);
                    cap("xs", kk, aXS, H, H);
                    prod(k.gate_down, 0, E, aXS, H, aLG, E, mr);
                    prod(k.gate_down, E, L, aXS, H, rowp(R, (size_t)kk * m, (size_t)L), L, mr, o.gemm_order == 1 ? gpu::GEMM_SAME_X : 0u);
                    tick(K_DENSE);
                    if (o.fault == 11 && fb) {
                        gpu::Read rf;
                        memcpy(rf.r, k.c_ffn.r, sizeof rf.r);
                        rf.gain = k.g_ffn;
                        rf.out = rowp(FIN, (size_t)kk * m, (size_t)H);
                        gpu::residual_batch(Smb(kk), mr, H, 0, 0, nullptr, nullptr, &rf, 1, eps);
                    }
                    // pinned buffer kk & 1 was last read by route_mb(kk - 2), which has returned
                    gpu::download_async(lgp[kk & 1], aLG, (size_t)mr * E * 4);
                    gpu::record(evp[kk & 1]);
                    gpu::flush();
                    cap("logits", kk, aLG, E, E);
                    cap("r", kk, rowp(R, (size_t)kk * m, (size_t)L), L, L);
                    service();
                    if (kk > 0) route_mb(kk - 1);         // host routing of the previous micro-batch while the GPU runs this one
                    service();
                }
                if ((gjob + 1) % n_moe_run) rank_queue(gjob + 1, Ts);      // (same segment) while the host routes the last micro-batch
                // the first submission of the mixer too: nothing in P1 is left to read those streams
                if (!k.att && n_mb > o.submit_mb && !o.fault && !rq.capture && !o.profile) p2(0, mixed = o.submit_mb);
                route_mb(n_mb - 1);
                tick(K_ROUTE);
                st->sec_route_host += sec_route;
                (void)tr_all;
                if (rq.on_route) rq.on_route(b, s0, Ts, ids_host.data());
                if (rq.expert_counts)
                    for (size_t i = 0; i < (size_t)Ts * K; i++) rq.expert_counts[(size_t)k.spec.moe_ord * E + (size_t)ids_host[i]]++;
            };
            auto p1 = [&]() {
                for (int kk = 0; kk < n_mb; kk++) {
                    const int mr = mb_rows(kk);
                    gpu::Read rd;
                    memcpy(rd.r, k.r_sc, sizeof rd.r);
                    rd.gain = k.g_sc;
                    rd.out = aXS;
                    gpu::residual_batch(Smb(kk), mr, H, 0, 0, nullptr, nullptr, &rd, 1, eps);
                    tick(K_ELTWISE);
                    cap("xs", kk, aXS, H, H);
                    prod(k.gate_down, 0, E, aXS, H, aLG, E, mr);
                    prod(k.gate_down, E, L, aXS, H, rowp(R, (size_t)kk * m, (size_t)L), L, mr, o.gemm_order == 1 ? gpu::GEMM_SAME_X : 0u);
                    tick(K_DENSE);
                    if (o.fault == 11 && fb) {         // shared expert input from the block-INPUT streams (wrong on purpose)
                        gpu::Read rf;
                        memcpy(rf.r, k.c_ffn.r, sizeof rf.r);
                        rf.gain = k.g_ffn;
                        rf.out = rowp(FIN, (size_t)kk * m, (size_t)H);
                        gpu::residual_batch(Smb(kk), mr, H, 0, 0, nullptr, nullptr, &rf, 1, eps);
                    }
                    gpu::download(lg_host.data() + (size_t)kk * m * E, aLG, (size_t)mr * E * 4);     // synchronous (also paces P1)
                    cap("logits", kk, aLG, E, E);
                    cap("r", kk, rowp(R, (size_t)kk * m, (size_t)L), L, L);
                    tick(K_ROUTE);
                }
                // host routing: the engine's own function, rows in parallel (thread-safe: thread_local scratch)
                Timer tr;
                const f32* bias = k.rbias && !k.rbias->empty() ? k.rbias->data() : nullptr;
                const int nt = std::max(1, std::min(o.route_threads, Ts / 64));
                std::vector<std::thread> th;
                for (int t = 0; t < nt; t++)
                    th.emplace_back([&, t] {
                        for (int i = t; i < Ts; i += nt)
                            route_topk(lg_host.data() + (size_t)i * E, bias, E, K, c.routed_scale, c.bias_in_score_space, ids_host.data() + (size_t)i * K,
                                       w_host.data() + (size_t)i * K);
                    });
                for (auto& x : th) x.join();
                if (o.fault == 15 && fb)
                    for (size_t i = 0; i < (size_t)Ts * K; i++) w_host[i] = w_host[i] / c.routed_scale;
                if (rq.route_hook)
                    for (int i = 0; i < Ts; i++) {
                        int before[64];
                        memcpy(before, ids_host.data() + (size_t)i * K, (size_t)K * 4);
                        rq.route_hook(b, s0 + i, lg_host.data() + (size_t)i * E, ids_host.data() + (size_t)i * K, w_host.data() + (size_t)i * K);
                        if (memcmp(before, ids_host.data() + (size_t)i * K, (size_t)K * 4)) st->followed++;
                    }
                st->sec_route_host += tr.sec();
                if (rq.on_route) rq.on_route(b, s0, Ts, ids_host.data());
                if (rq.expert_counts)
                    for (size_t i = 0; i < (size_t)Ts * K; i++) rq.expert_counts[(size_t)k.spec.moe_ord * E + (size_t)ids_host[i]]++;
                tick(K_ROUTE);
            };
            // needed set -> reads (issued now, serviced while P2 runs)
            std::vector<int> count;
            int dropped = -1;
            auto issue_reads = [&]() {
                count.assign((size_t)E, 0);
                for (size_t i = 0; i < (size_t)Ts * K; i++) count[(size_t)ids_host[i]]++;
                std::vector<int> need;
                int n_need = 0;
                for (int e = 0; e < E; e++) {
                    if (!count[(size_t)e]) continue;
                    n_need++;
                    if (P.src_ && P.src_->device_record(k.spec.moe_ord, e)) { st->records_resident++; continue; }
                    need.push_back(e);
                }
                st->needed[(size_t)seg * c.n_moe + (size_t)k.spec.moe_ord] = n_need;
                if ((o.fault == 12 || o.fault == 20) && fb) {
                    // drop one needed expert whose slot holds another block's expert (else pexp_run's own "never staged" check fires)
                    for (size_t i = 0; i < need.size() && dropped < 0; i++)
                        if (slot_block[(size_t)need[i]] >= 0) { dropped = need[i]; need.erase(need.begin() + (long long)i); }
                    if (dropped < 0) die("prefill: fault %d: no needed expert of block %d has a previously staged slot", o.fault, b);
                    fprintf(stderr, "prefill: FAULT %d: expert %d of block %d is not staged\n", o.fault, dropped, b);
                }
                cur_moe = k.spec.moe_ord;
                reader->begin(k.spec.moe_ord, need);
                reading = true;
                service();
            };
            auto finish_reads = [&]() {
                Timer tw;
                reader->drain([this](int e, const u8* r) { stage(e, r); }, [this](int e) { return gpu::pexp_stage_done(bank, e); });
                reading = false;
                st->sec_wait_reads += tw.sec();
                tick(K_READS);
                // slot tags: every slot used by this block must hold THIS block's record (else pexp_run would silently
                // compute with the previous MoE block's expert of the same id)
                if (!(o.fault == 12 && fb))
                    for (int e = 0; e < E; e++)
                        if (count[(size_t)e] && !(P.src_ && P.src_->device_record(k.spec.moe_ord, e)) && slot_block[(size_t)e] != k.spec.moe_ord)
                            die("prefill: block %d (MoE %d): slot %d holds the record of MoE block %d, not this block's expert %d (stale slot)", b,
                                k.spec.moe_ord, e, slot_block[(size_t)e], e);
            };

            // ---------------- schedule 1: the job of this (segment, block): withdraw what a read-ahead queued but the
            // routing does not need, add what is needed and not queued (FIFO: in front of any later job)
            double t_line[3] = {0, 0, 0};                     // (verbose only)
            int pend[2] = {0, 0};
            int n_need_ssd = 0;
            auto issue_reads_b = [&]() {
                auto lk = rlock();
                count.assign((size_t)E, 0);
                for (size_t i = 0; i < (size_t)Ts * K; i++) count[(size_t)ids_host[i]]++;
                std::vector<int> need;
                int n_need = 0;
                for (int e = 0; e < E; e++) {
                    if (!count[(size_t)e]) continue;
                    n_need++;
                    if (P.src_ && P.src_->device_record(k.spec.moe_ord, e)) { st->records_resident++; continue; }
                    n_need_ssd++;
                    if (!reader->queued(gjob, e)) need.push_back(e);
                }
                st->needed[(size_t)seg * c.n_moe + (size_t)k.spec.moe_ord] = n_need;
                if (job_queued[(size_t)gjob]) reader->cancel(gjob, [&](int e) { return count[(size_t)e] > 0; });
                if ((o.fault == 12 || o.fault == 20) && fb) {
                    // (schedule 1: with 2 sets of slots the first job of a parity has no previously staged slot: the
                    // fault then waits for a later segment instead of dying)
                    for (size_t i = 0; i < need.size() && dropped < 0; i++)
                        if (slot_job[(size_t)slot_of(gjob, need[i])] >= 0) { dropped = need[i]; need.erase(need.begin() + (long long)i); }
                    if (dropped >= 0) fprintf(stderr, "prefill: FAULT %d: expert %d of block %d (job %d) is not staged\n", o.fault, dropped, b, gjob);
                }
                if (!need.empty()) reader->add(gjob, k.spec.moe_ord, need);
                job_queued[(size_t)gjob] = 1;
                last_frac = (double)n_need / E;
                t_line[0] = t_all.sec(); pend[0] = reader->pending(gjob);
                if (lk) lk.unlock();
                io_kick();
                // the next job's whole-bank read-ahead is queued NOW (behind this job's own records): its completed
                // reads are held until this job's P3 is queued (job_ready), so the SSD keeps reading during P2 / P3 / P4
                maybe_read_ahead(gjob + sets);
                service();
            };
            auto finish_reads_b = [&]() {
                Timer tw;
                gpu::Event eidle = ev[(size_t)((q + (long long)ev.size() - 1) % (long long)ev.size())];   // the last micro-batch queued
                double t_idle0 = -1;
                if (q == 0) t_idle0 = 0;
                if (iot.joinable()) {
                    std::unique_lock<std::mutex> lk(rmu);
                    t_line[1] = t_all.sec(); pend[1] = reader->pending(gjob);
                    while (reader->pending(gjob) > 0) {
                        if (t_idle0 < 0 && gpu::event_done(eidle)) t_idle0 = tw.sec();
                        rcv.wait_for(lk, std::chrono::milliseconds(1));
                    }
                } else while (reader->pending(gjob) > 0) {
                    service();
                    if (reader->pending(gjob) == 0) break;
                    if (t_idle0 < 0 && gpu::event_done(eidle)) t_idle0 = tw.sec();
                    reader->wait_any(1);
                }
                const double w = tw.sec();
                t_line[2] = t_all.sec();
                st->sec_wait_reads += w;
                if (t_idle0 >= 0) st->sec_gpu_idle_reads += w - t_idle0;
                tick(K_READS);
                st->records_unneeded += (u64)std::max(0, job_staged[(size_t)gjob] - n_need_ssd);
                if (!(o.fault == 12 && fb && dropped >= 0))
                    for (int e = 0; e < E; e++)
                        if (count[(size_t)e] && !(P.src_ && P.src_->device_record(k.spec.moe_ord, e)) && slot_job[(size_t)slot_of(gjob, e)] != gjob)
                            die("prefill: block %d (MoE %d, job %d): slot %d holds the record of job %d, not this block's expert %d (stale slot)", b, k.spec.moe_ord, gjob,
                                slot_of(gjob, e), slot_job[(size_t)slot_of(gjob, e)], e);
                if (P.src_ && o.retain_share > 0 && seg == n_seg - 1) P.src_->consumed(k.spec.moe_ord);
            };

            // ---------------- P2: mixer read, mixer, mixer write (+ dense FFN)
            // the last block: a micro-batch of which no row is wanted, nor any before it, computes nothing past its mixer's state ...
            auto tail_mb = [&](int kk) {
                const int end = s0 + kk * m + mb_rows(kk);
                return o.skip_tail && b == nb - 1 && !moe && !o.fault && !rq.capture && !(hpos < rq.n_h && rq.h_rows[hpos] < end) && !(rq.on_hidden && end > rq.hidden_from);
            };
            // ... and when the next one is like it, not even what a GDP state does not need, the queries and the output gate: the
            // next one fills the convolution history anew, and nothing reads what it computes from the old one
            auto state_only = [&](int kk) {
                return b > 0 && k.gdp && kk + 1 < n_mb && tail_mb(kk) && tail_mb(kk + 1) && mb_rows(kk + 1) >= gpu::gdp_dims(k.gdp).conv;
            };
            p2 = [&](int from, int to) {
                std::vector<int> order((size_t)n_mb);
                for (int kk = 0; kk < n_mb; kk++) order[(size_t)kk] = kk;
                if (o.fault == 13 && fb && n_mb >= 2) std::swap(order[0], order[1]);
                bool iq_fault_done = false;
                const bool pk = k.att && o.park && o.park->parked(k.att);
                if (pk) { o.park->load(k.att, p0); service(); }
                for (int i = from; i < to; i++) {
                    const int kk = order[(size_t)i], mr = mb_rows(kk);
                    const int pos = p0 + kk * m;
                    const bool tail = tail_mb(kk), submit = (i - from) % o.submit_mb == o.submit_mb - 1 || i == to - 1;
                    if ((i - from) % o.submit_mb == 0) pace_before();
                    gpu::Read rd;
                    memcpy(rd.r, k.c_mix.r, sizeof rd.r);
                    rd.gain = k.g_mix;
                    rd.out = aX;
                    gpu::residual_batch(Smb(kk), mr, H, 0, 0, nullptr, nullptr, &rd, 1, eps);
                    tick(K_ELTWISE);
                    cap("x", kk, aX, H, H);
                    if (k.spec.mixer == 'M') {
                        const gpu::GdpDims& d = gpu::gdp_dims(k.gdp);
                        const dptr qkvg = aBIG, db = al256(qkvg + (dptr)((size_t)mr * d.qkvg_cols() * 4)), y = al256(db + (dptr)((size_t)mr * d.db_cols() * 4));
                        if (!k.wdb.w && k.wqkvg.rows != d.qkvg_cols() + d.db_cols()) die("prefill: block %d: wdb is absent and wqkvg has %d rows, not %d + %d", b, k.wqkvg.rows, d.qkvg_cols(), d.db_cols());
                        auto inputs = [&](dptr x, dptr yq, int ldq, dptr yd, int ldd, int rows) {
                            prod(k.wqkvg, 0, d.qkvg_cols(), x, H, yq, ldq, rows);
                            if (k.wdb.w) prod(k.wdb, 0, d.db_cols(), x, H, yd, ldd, rows);
                            else prod(k.wqkvg, d.qkvg_cols(), d.db_cols(), x, H, yd, ldd, rows);     // the engine's fuse_db layout: wdb's rows are behind wqkvg's own
                        };
                        const Fold f = b == 0 ? fold[(size_t)kk] : Fold();
                        if (state_only(kk)) {              // columns: queries | keys | values | output gate
                            const int r0 = d.heads * d.dk;
                            prod(k.wqkvg, r0, d.channels() - r0, aX, H, qkvg + (dptr)((size_t)r0 * 4), d.qkvg_cols(), mr);
                            if (k.wdb.w) prod(k.wdb, 0, d.db_cols(), aX, H, db, d.db_cols(), mr);
                            else prod(k.wqkvg, d.qkvg_cols(), d.db_cols(), aX, H, db, d.db_cols(), mr);
                        } else if (f.fresh < 0) inputs(aX, qkvg, d.qkvg_cols(), db, d.db_cols(), mr);
                        else {
                            if (f.fresh) {
                                const dptr tab = rowp(R, (size_t)f.at, (size_t)fold_w);
                                gpu::gather_rows(aX, H, FI + (dptr)((size_t)f.gat * 4), f.fresh, aXS, H, H);
                                inputs(aXS, tab, fold_w, tab + (dptr)((size_t)d.qkvg_cols() * 4), fold_w, f.fresh);
                            }
                            const dptr slot = FI + (dptr)(((size_t)T + (size_t)kk * m) * 4);
                            gpu::gather_rows(R, fold_w, slot, mr, qkvg, d.qkvg_cols(), d.qkvg_cols());
                            gpu::gather_rows(R + (dptr)((size_t)d.qkvg_cols() * 4), fold_w, slot, mr, db, d.db_cols(), d.db_cols());
                        }
                        tick(K_DENSE);
                        gpu::gdp_prefill(k.gdp, qkvg, db, y, mr);
                        tick(K_GDP);
                        cap("y", kk, y, d.out_cols(), d.out_cols());
                        if (tail) { if (submit) pace_after(); continue; }
                        prod(k.wo, y, aU, mr);
                        tick(K_DENSE);
                    } else {
                        const gpu::AttDims& d = gpu::attn_dims(k.att);
                        const dptr qkv = aBIG, ikw = al256(qkv + (dptr)((size_t)mr * d.qkv_cols() * 4)), iq = al256(ikw + (dptr)((size_t)mr * d.ikw_cols() * 4)),
                                   oo = al256(iq + (dptr)((size_t)mr * d.iq_cols() * 4));
                        prod(k.wqkv, aX, qkv, mr);
                        prod(k.idx_wkw, aX, ikw, mr);
                        cap("ikw", kk, ikw, d.ikw_cols(), d.ikw_cols());
                        const bool sparse = pos + mr > c.idx_topk;
                        tick(K_DENSE);
                        if (sparse) {
                            gpu::layernorm(aX, gpu::attn_qn_w(k.att), gpu::attn_qn_b(k.att), aXN, mr, H, c.idx_eps);
                            tick(K_ATTN);
                            prod(k.idx_wq, aXN, iq, mr);
                            tick(K_DENSE);
                            if (o.fault == 8 && fb && !iq_fault_done) { gpu::fill8(iq, 0, (size_t)mr * d.iq_cols() * 4); iq_fault_done = true; }
                        }
                        if (gpu::attn_len(k.att) != pos) die("prefill: block %d: attention core holds %d rows, micro-batch starts at %d", b, gpu::attn_len(k.att), pos);
                        if (SEL && sparse) { gpu::fill8(SEL, 0xFF, (size_t)mr * c.idx_topk * 4); gpu::attnb_dbg_capture_sel(SEL); }
                        dptr SC = 0;
                        const int sc_stride = pos + mr;
                        if (rq.on_scores && sparse) {
                            SC = gpu::alloc((size_t)mr * sc_stride * 4);       // validation only: not counted in the plan
                            gpu::fill8(SC, 0xFF, (size_t)mr * sc_stride * 4);
                            gpu::attnb_dbg_capture_scores(SC, sc_stride);
                        }
                        gpu::attn_prefill(k.att, qkv, ikw, sparse ? iq : 0, oo, mr, pos);
                        if (SC) {
                            gpu::attnb_dbg_capture_scores(0, 0);
                            std::vector<f32> sc((size_t)mr * sc_stride);
                            gpu::download(sc.data(), SC, sc.size() * 4);
                            gpu::release(SC);
                            rq.on_scores(b, s0 + kk * m, mr, sc.data(), sc_stride);
                        }
                        if (SEL && sparse) {
                            gpu::attnb_dbg_capture_sel(0);
                            std::vector<i32> sel((size_t)mr * c.idx_topk);
                            gpu::download(sel.data(), SEL, sel.size() * 4);
                            rq.on_select(b, s0 + kk * m, mr, sel.data());
                        }
                        tick(K_ATTN);
                        cap("o", kk, oo, d.out_cols(), d.out_cols());
                        if (tail) { if (submit) pace_after(); continue; }
                        prod(k.wo, oo, aU, mr);
                        tick(K_DENSE);
                    }
                    cap("u", kk, aU, H, H);
                    if (k.spec.ffn == 0) {
                        gpu::residual_batch(Smb(kk), mr, H, aU, 0, k.c_mix.w, k.c_mix.rho, nullptr, 0, eps);
                        tick(K_ELTWISE);
                        cap("S", kk, Smb(kk), 3 * H, 3 * H);
                    } else if (k.spec.ffn == '-') {
                        gpu::Read rf;
                        memcpy(rf.r, k.c_ffn.r, sizeof rf.r);
                        rf.gain = k.g_ffn;
                        rf.out = aF;
                        gpu::residual_batch(Smb(kk), mr, H, aU, 0, k.c_mix.w, k.c_mix.rho, &rf, 1, eps);
                        tick(K_ELTWISE);
                        cap("f", kk, aF, H, H);
                        ffn(k.w1, k.w2, aF, aBIG, aU2, mr);
                        tick(K_DENSE);
                        cap("u2", kk, aU2, H, H);
                        gpu::residual_batch(Smb(kk), mr, H, aU2, 0, k.c_ffn.w, k.c_ffn.rho, nullptr, 0, eps);
                        tick(K_ELTWISE);
                        cap("S", kk, Smb(kk), 3 * H, 3 * H);
                    } else {
                        gpu::residual_batch(Smb(kk), mr, H, aU, 0, k.c_mix.w, k.c_mix.rho, nullptr, 0, eps);
                        tick(K_ELTWISE);
                    }
                    if (submit) pace_after();
                }
                if (pk) { o.park->store(k.att, p0, Ts); gpu::flush(); service(); }
            };
            // ---------------- P3: routed experts, chunks of C tokens (chunks partition the tokens: rank-order sums)
            auto p3 = [&]() {
                std::vector<int> nvec((size_t)C, K);
                for (int t0 = 0; t0 < Ts; t0 += C) {
                    const int tc = std::min(C, Ts - t0);
                    gpu::PexpRouting pr = gpu::pexp_route(E, K, tc, nvec.data(), ids_host.data() + (size_t)t0 * K, w_host.data() + (size_t)t0 * K);
                    std::vector<gpu::PexpGroup> g;
                    for (int e = 0; e < E; e++) {
                        if (!pr.count(e)) continue;
                        const dptr rec = P.src_ ? P.src_->device_record(k.spec.moe_ord, e) : 0;     // looked up now, never cached
                        g.push_back(rec ? pr.group(e, -1, rec) : pr.group(e, gjob >= 0 ? slot_of(gjob, e) : e));
                        g.back().rec_cols = rec && P.src_->device_cols(k.spec.moe_ord, e);
                    }
                    gpu::pexp_run(bank, rowp(R, (size_t)t0, (size_t)L), rowp(Z, (size_t)t0, (size_t)L), tc, g.data(), (int)g.size(), c.act_clamp, false);
                    gpu::flush();
                    tick(K_EXPERTS);          // per chunk: Stats::max_kind then bounds one pexp_run, not a whole block
                    if (gjob >= 0) service();
                }
                // schedule 1: every run reading the slots of job gjob is queued: the job that reuses them may be staged now
                if (gjob >= 0) {
                    { const auto lk = rlock(); p3_queued[(size_t)gjob] = 1; }
                    io_kick();
                    maybe_read_ahead(gjob + sets);
                    service();
                }
            };
            // ---------------- P4: FFN read (after the mixer write), shared expert, latent norm, up, ONE write
            auto p4 = [&]() {
                for (int kk = 0; kk < n_mb; kk++) {
                    const int mr = mb_rows(kk);
                    if (kk % o.submit_mb == 0) pace_before();
                    dptr fin = aF;
                    if (o.fault == 11 && fb) fin = rowp(FIN, (size_t)kk * m, (size_t)H);
                    else {
                        gpu::Read rf;
                        memcpy(rf.r, k.c_ffn.r, sizeof rf.r);
                        rf.gain = k.g_ffn;
                        rf.out = aF;
                        gpu::residual_batch(Smb(kk), mr, H, 0, 0, nullptr, nullptr, &rf, 1, eps);
                    }
                    tick(K_ELTWISE);
                    cap("f", kk, fin, H, H);
                    ffn(k.sw1, k.sw2, fin, aBIG, aU2, mr);
                    tick(K_DENSE);
                    const dptr z = rowp(Z, (size_t)kk * m, (size_t)L);
                    cap("z", kk, z, L, L);
                    gpu::rmsnorm_batch(z, k.lnorm, aZN, mr, L, eps);
                    tick(K_ELTWISE);
                    prod(k.up, aZN, aRT, mr);
                    tick(K_DENSE);
                    cap("routed", kk, aRT, H, H);
                    cap("shared", kk, aU2, H, H);
                    gpu::residual_batch(Smb(kk), mr, H, aRT, aU2, k.c_ffn.w, k.c_ffn.rho, nullptr, 0, eps);
                    tick(K_ELTWISE);
                    cap("S", kk, Smb(kk), 3 * H, 3 * H);
                    if (kk % o.submit_mb == o.submit_mb - 1 || kk == n_mb - 1) pace_after();
                }
            };

            if (!moe) {
                p2(0, n_mb);
            } else if (o.fault == 6 && fb) {        // routing from the post-mixer streams (the layer-major ordering bug)
                p2(0, n_mb);
                if (o.schedule >= 1) { p1b(); issue_reads_b(); finish_reads_b(); }
                else { p1(); issue_reads(); finish_reads(); }
                p3();
                p4();
            } else if (o.schedule >= 1) {
                p1b();
                issue_reads_b();
                p2(mixed, n_mb);
                finish_reads_b();
                p3();
                p4();
            } else {
                p1();
                issue_reads();
                p2(0, n_mb);
                finish_reads();
                p3();
                p4();
            }
            note_mem();
            if (o.verbose && moe)
                fprintf(stderr, "  segment %d block %2d %c%c: %d experts needed; routed at %.3f s with %d records pending, products of the mixer queued at %.3f s with %d, reads done at %.3f s, block queued at %.3f s\n",
                        seg, b, k.spec.mixer, k.spec.ffn, st->needed[(size_t)seg * c.n_moe + (size_t)k.spec.moe_ord], t_line[0], pend[0], t_line[1], pend[1], t_line[2], t_all.sec());
        }
        if (stop) break;
        // ---------------- final read of the wanted rows
        for (int kk = 0; kk < n_mb; kk++) {
            const int r0 = kk * m, mr = mb_rows(kk);
            const int lo = s0 + r0, hi = s0 + r0 + mr;
            const bool want = hpos < rq.n_h && rq.h_rows[hpos] < hi;
            const bool give = rq.on_hidden && hi > rq.hidden_from;
            if (!want && !rq.capture && !give) continue;
            gpu::Read rh;
            memcpy(rh.r, M.r_out, sizeof rh.r);
            rh.gain = M.g_out;
            rh.out = aHH;
            gpu::residual_batch(rowp(S, (size_t)r0, 3 * (size_t)H), mr, H, 0, 0, nullptr, nullptr, &rh, 1, eps);
            if (rq.capture) { gpu::sync(); rq.capture("h", -1, lo, mr, aHH, H, H); }
            if (give) {
                Request::Hidden q;
                q.t0 = lo; q.n = mr; q.h = aHH; q.rows = m; q.pin = emb_pin;
                q.a[0] = aX; q.a[1] = aXS; q.a[2] = aU; q.a[3] = aF;
                q.big = aBIG; q.big_floats = big_floats;
                rq.on_hidden(q);
            }
            if (want) {
                hh_host.resize((size_t)mr * H);
                gpu::download(hh_host.data(), aHH, (size_t)mr * H * 4);
                while (hpos < rq.n_h && rq.h_rows[hpos] < hi) {
                    memcpy(rq.h_out + (size_t)hpos * H, hh_host.data() + (size_t)(rq.h_rows[hpos] - lo) * H, (size_t)H * 4);
                    hpos++;
                }
            }
        }
        tick(K_ELTWISE);
        if (o.schedule >= 1) gpu::sync();             // per-segment timing (one sync per segment)
        {
            Stats::Seg sg;
            sg.pos0 = p0; sg.n = Ts; sg.sec = t_seg.sec(); sg.sec_wait = st->sec_wait_reads - wait0;
            sg.bytes = io_bytes() - bytes0;
            note_mem();
            sg.vram_peak = st->vram_peak;
            st->vram_peak = std::max(st->vram_peak, peak_before);
            st->seg.push_back(sg);
        }
        if (rq.on_segment) {
            Timer tc;
            gpu::sync();
            rq.on_segment(p0 + Ts);
            st->sec_callbacks += tc.sec();
        }
        if (o.verbose) fprintf(stderr, "prefill: segment %d done (%d tokens), %.2f s\n", seg, Ts, t_all.sec());
    }
    gpu::sync();
    note_mem();
    // ---- teardown: every buffer of the module is given back (also the bricks' scratch)
    io_stop();
    if (reader) {
        if (o.schedule >= 1) {
            while (!reader->service_jobs([this](int j, int e, const u8* r) { stage_b(j, e, r); }, [this](int j, int e) { return gpu::pexp_stage_done(bank, slot_of(j, e)); }))
                reader->wait_any(2);     // (nothing should be queued: every job was drained before its P3)
            reader->quiesce_jobs([this](int j, int e) { return gpu::pexp_stage_done(bank, slot_of(j, e)); });
        } else
            reader->quiesce([this](int e) { return gpu::pexp_stage_done(bank, e); });
        const IoStats& is = reader->stats();
        st->bytes_read = is.bytes;
        st->records_read = is.records;
        st->read_requests = is.requests;
        st->sec_io_busy = is.sec_busy;
        st->sec_io_inflight = is.sec_inflight;
        st->sec_io_first_last = is.sec_first_last;
        st->records_cancelled = is.cancelled;
        st->records_host = is.host_records;
        st->sec_host = is.sec_host;
        if (o.verbose)
            fprintf(stderr, "prefill: reader: %llu requests of %.1f records, %.1f ms each; %.2f s with a request in flight (%.2f GB/s), first to last %.2f s; %llu host runs, %.1f ms each; "
                            "%llu records withdrawn, %llu read for nothing\n", (unsigned long long)is.requests, (double)is.records / std::max<u64>(is.requests, 1),
                    1e3 * is.sec_busy / std::max<u64>(is.requests, 1), is.sec_inflight, is.bytes / 1e9 / std::max(1e-9, is.sec_inflight), is.sec_first_last,
                    (unsigned long long)is.host_runs, 1e3 * is.sec_host / std::max<u64>(is.host_runs, 1), (unsigned long long)is.cancelled, (unsigned long long)st->records_unneeded);
        if (o.verbose && o.retain_share > 0)
            fprintf(stderr, "prefill: %llu records offered to the source to keep, %llu more with every buffer for that taken\n", (unsigned long long)is.kept,
                    (unsigned long long)is.not_kept);
        delete reader;
        reader = nullptr;
    }
    for (int i = 0; i < 2; i++) {
        if (lgp[i]) { gpu::free_pinned(lgp[i]); lgp[i] = nullptr; }
        if (evp[i]) { gpu::event_destroy(evp[i]); evp[i] = {}; }
    }
    if (rank_h) { gpu::free_pinned(rank_h); gpu::event_destroy(rank_ev); }
    if (bank) { gpu::pexp_free(bank); bank = nullptr; }
    for (auto& e : ev) gpu::event_destroy(e);
    ev.clear();
    gpu::free_pinned(emb_pin);
    gpu::gemm_mv_scratch(0, 0);
    gpu::gemm_mv_weights(0, 0);
    gpu::mix11_forget(mixbuf);
    free_all();
    gpu::gdp_prefill_release_scratch();
    gpu::attnb_release_scratch();
    st->sec_total = t_all.sec();
    if (stop) st->sec_cancel = t_cancel.sec();
}

} // namespace nc::prefill
