// tier.cpp — see tier.h.
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00      // FILE_STORAGE_INFO (Windows 8+)
#endif
#define NOMINMAX
#include "tier.h"
#include "scan.h"
#include "topics.h"

#include <windows.h>
#include <algorithm>
#include <atomic>
#include <memory>
#include <mutex>
#include <set>
#include <thread>
#include <type_traits>

#include "../cpu/compact.h"
#include "../cpu/compact_avx512.h"
#include "../expfile/expfile.h"
#include "../expfile/expfile2.h"
#include "../load/json.h"      // widen_path

#include <immintrin.h>

namespace nc {

namespace {

constexpr u64 SECTOR = 4096;                 // alignment unit of every unbuffered read (multiple of the logical sector)
constexpr ULONG_PTR KEY_QUIT = 0x51554954;
constexpr ULONG_PTR KEY_START = 0x53545254;  // posted packet: "start the read of this request" (speculative reads)
constexpr ULONG_PTR KEY_PROMO = 0x50524F4D;  // posted packet: conversion work of an asynchronous promotion (Promo)
constexpr ULONG_PTR KEY_VAC = 0x56414341;    // posted packet: shrink_vram of a compact arena, one record into its slot (VacJob)
constexpr u8 T_LOADING = 3;                  // internal tier state: SSD read in flight for the pending step
constexpr u8 T_PREFETCH = 4;                 // internal tier state: RAM slot reserved, speculative read in flight
constexpr u8 T_DEMOTING = 5;                 // internal tier state: displaced from VRAM by promote_async, its record is
                                             // being copied back (async download + conversion) into its RAM slot
constexpr u8 T_FILLING = 6;                  // internal tier state: an SSD expert being read for a free VRAM slot
                                             // (refill_vram); routed meanwhile it is an ordinary miss and the fill is dropped
constexpr u8 PF_FRESH = 1;                   // ram_pf: prefetched, not used yet, protected from eviction
constexpr u8 PF_STALE = 2;                   // ram_pf: prefetched, not used at its target step; evictable like any resident

enum ReqKind : int { K_RAM = 0, K_RAW = 1, K_FILL = 2,      // K_FILL : canonical bytes read into a Promo's bufA
                     K_XRAW = 3 };                          // read_bench_file: a record read from the expert file, as is
constexpr ULONG_PTR KEY_IO = 1;              // completion key of every read handle (shards and the expert file)
constexpr int MAX_SPLIT = 16;                // TierOptions::miss_split upper bound

i64 qpc() { LARGE_INTEGER c; QueryPerformanceCounter(&c); return c.QuadPart; }
double qpc_freq() { static const double f = [] { LARGE_INTEGER q; QueryPerformanceFrequency(&q); return (double)q.QuadPart; }(); return f; }
double ticks_ms(i64 dt) { return (double)dt * 1e3 / qpc_freq(); }

std::wstring widen(const std::string& s) { return widen_path(s); }

// Every read is issued as 1..MAX_SPLIT pieces; the completion port hands back the piece, and the I/O thread that
// receives the LAST piece of a request processes it (io_complete). A piece's OVERLAPPED is its first member.
struct Req;
struct Piece {
    OVERLAPPED ov;
    Req* q = nullptr;
};

struct Req {
    OVERLAPPED ov;          // first member: KEY_START packets (speculative reads started by an I/O thread)
    int g = -1;             // global expert id
    int kind = K_RAM;       // K_RAM: the I/O thread converts into the arena slot; K_RAW: canonical bytes stay in staging
    int slot = -1;          // RAM slot (K_RAM) / caller-defined (K_RAW)
    int user = -1;          // caller-defined index (pending miss, load target, bench item)
    bool nt = false;        // conversion with streaming stores
    u8* stage = nullptr;    // page-aligned staging buffer (owned by the request)
    u32 skew = 0;           // offset of the record inside staging
    u32 len = 0;            // bytes requested
    i64 t0 = 0, t1 = 0, t2 = 0;   // issued, completion received, converted
    size_t bad = 0;         // scale bytes 255 reported by to_record
    Req* next = nullptr;    // done list
    bool real = false;      // counted in Impl::real_infl while in flight (set before the read starts)
    // ---- prefetch, engine thread only
    bool eng_spec = false;  // speculative and not (yet) routed: collect() finalises it
    bool back = false;      // eng_spec: a read of read_back (nobody predicted it)
    bool expired = false;   // its target ordinal was routed without it while the read was in flight
    bool adopted = false;   // routed while the read was in flight (a pending load of the step)
    int rank = 0;           // position in the prediction it came from
    i64 t_adopt = 0;
    void* promo = nullptr;  // K_FILL: the Promo whose bufA receives the record
    // ---- source, pieces
    bool xf = false;        // read from the expert file (record layout); false: from the shard (canonical bytes)
    bool x2 = false;        // read from the compact file (a compact record of xlen bytes; xf is false then)
    u32 xlen = 0;           // x2: the record's length (its table entry)
    u64 off = 0;            // offset of the read in its file (sector-aligned)
    u8* dst = nullptr;      // where the bytes land: the staging buffer, or (K_RAM from the file) the arena slot itself
    u8* canon = nullptr;    // K_RAW / K_XRAW once complete: the canonical bytes (resp. the record)
    u8* cbuf = nullptr;     // K_RAW from the file: the buffer from_record writes into (load_initial)
    int nparts = 1;         // pieces of the read (TierOptions::miss_split for a miss that is alone)
    bool alone = false;     // a miss issued when nothing else was in flight (statistics)
    int inject = 0;         // tests: TierOptions::debug_xf_fail_mode applied to this read
    LONG left = 0, got = 0, err = 0;   // pieces outstanding, bytes received, first error (Interlocked*)
    Piece part[MAX_SPLIT];
};

// One asynchronous promotion (tier.h "promote_async"). Engine-thread fields except `done` / `bad`, which the I/O thread
// that runs the posted work writes before it releases `done`.
enum PromoState : int { PR_FREE = 0, PR_PREP = 1, PR_ISSUED = 2, PR_CONVERT = 3,
                        PR_COPY = 4 };      // promote_stream: P is on its way into slot vs and still a RAM resident
struct Promo {
    OVERLAPPED ov;          // first member: posted to the completion port with KEY_PROMO
    int state = PR_FREE;
    int work = 0;           // posted work: 1 = from_record(RAM slot ps -> bufA), 2 = to_record(bufB -> RAM slot ps)
    std::atomic<int> done{0};
    size_t bad = 0;         // scale bytes 255 reported by to_record (work 2)
    int p = -1, ps = -1;    // promoted expert, its RAM slot (then the victim's destination)
    int v = -1, vs = -1;    // victim (-1: free VRAM slot, or dropped to the SSD), VRAM slot written
    bool posted = false;    // work 2 was posted
    u8* bufA = nullptr;     // page-locked, rec + 2 SECTOR bytes, sector-aligned
    u8* up = nullptr;       // canonical record of P inside it (upload source)
    void* memA = nullptr;   // ... its allocation
    u8* bufB = nullptr;     // page-locked: canonical record of V (download destination)
    gpu::Event ev = nullptr;
    bool fill = false;      // refill_vram from the SSD: p is read into bufA (no RAM slot: ps = -1)
};

u64 fnv(u64 h, u64 v) {
    for (int i = 0; i < 8; i++) { h = (h ^ ((v >> (8 * i)) & 0xFF)) * 0x100000001B3ull; }
    return h;
}

struct UsageHeader {
    char magic[8];           // "NCUSAGE1"
    u32 version;             // 1: totals only; 2 : totals, then u64 conversation counts per expert, then u64 conversations
    u32 n_ord;               // MoE ordinals in the file = cfg.n_moe + has_mtp
    u32 n_experts;           // experts per ordinal
    u32 reserved;
    u64 ident;               // checkpoint identity
};

// ------------------------------------------------------------------------------------------------ I/O ring
// The few declarations of the Windows 11 I/O ring interface (ioringapi.h) this file uses; the functions are looked up at
// run time, so the program still starts on systems without them.
struct RingRef { int kind; union { void* p; struct { u32 index, offset; } r; } u; };      // IORING_HANDLE_REF / IORING_BUFFER_REF
struct RingCqe { ULONG_PTR user; HRESULT hr; ULONG_PTR info; };
struct RingCaps { int max_version; u32 max_sq, max_cq; int features; };
struct RingFlags { int required, advisory; };
static_assert(sizeof(RingRef) == 16 && sizeof(RingCqe) == 24, "I/O ring layouts");
struct RingApi {
    HRESULT(WINAPI* caps)(RingCaps*) = nullptr;
    HRESULT(WINAPI* create)(int, RingFlags, u32, u32, void**) = nullptr;
    HRESULT(WINAPI* submit)(void*, u32, u32, u32*) = nullptr;
    HRESULT(WINAPI* close)(void*) = nullptr;
    HRESULT(WINAPI* pop)(void*, RingCqe*) = nullptr;
    HRESULT(WINAPI* set_event)(void*, HANDLE) = nullptr;
    HRESULT(WINAPI* read)(void*, RingRef, RingRef, u32, u64, ULONG_PTR, int) = nullptr;
    HRESULT(WINAPI* reg_files)(void*, u32, const HANDLE*, ULONG_PTR) = nullptr;
    bool ok = false;
    RingApi() {
        HMODULE k = GetModuleHandleW(L"kernelbase.dll");
        if (!k) return;
        auto get = [&](auto& f, const char* n) { f = (std::remove_reference_t<decltype(f)>)(void*)GetProcAddress(k, n); return f != nullptr; };
        ok = get(caps, "QueryIoRingCapabilities") && get(create, "CreateIoRing") && get(submit, "SubmitIoRing") && get(close, "CloseIoRing") &&
             get(pop, "PopIoRingCompletion") && get(set_event, "SetIoRingCompletionEvent") && get(read, "BuildIoRingReadFile") &&
             get(reg_files, "BuildIoRingRegisterFileHandles");
    }
};
const RingApi& ring_api() { static const RingApi a; return a; }

} // namespace

struct Tiers::Impl {
    Checkpoint ck;
    ModelConfig cfg;
    gpu::ExpertSlab* slab = nullptr;
    CpuExperts& cpu;
    TierOptions opt;

    int n_ord = 0, n_exp = 0, n = 0, top_k = 0, latent = 0;
    int rows = 1, row_k = 1, rows_started = -1;      // begin_rows: rows of the step, the row start_rows() started; row_k: ids per row (any ranked step)
    int n_ord_all = 0;                   // ordinals of the checkpoint (usage file)
    size_t rec = 0, stride = 0;

    // ---- tables, indexed by global expert id
    std::vector<ExpertLoc> loc;
    std::vector<u8> tier;
    std::vector<i32> slot;
    std::vector<u64> total;              // [n_ord_all * n_exp]
    std::vector<u64> conv;               // [n_ord_all * n_exp] conversations that routed the expert at least once
    u64 n_conv = 0;                      // conversations counted in conv (including the current one once it routed)
    std::vector<u8> conv_seen;           // [n] the current conversation routed it already
    bool conv_open = false;              // the current conversation has routed something (counted in n_conv)
    std::vector<f32> heat;               // raw decayed counter; true value = heat / inc
    std::vector<f32> use;                // the same without the usage file: starts below 0.5, by placement rank (evict_by_use)
    double inc = 1.0, growth = 1.0;

    // ---- library of past routings (topics.h): what `use` holds besides this conversation's own uses
    std::unique_ptr<topics::Worker> topic;       // null: no library
    std::vector<f32> prior0;                     // by the initial placement
    topics::Prior prior;
    // a conversation is over: nothing routed yet, and with a library (or TierOptions::renew_prior) the prior of the start again
    void prior_restart() {
        std::copy(total.begin(), total.begin() + n, prior.start.begin());
        prior.routed = 0;
        prior.next = 0;
        prior.long_prompt = false;
        if (topic) topic->cancel();
        if (prior0.empty() || !back_any()) return;
        prior.scale = inc;
        prior.put(use, prior0);
    }
    bool back_any() const { return opt.evict_by_use && ((topic && !prior.long_prompt) || opt.renew_prior); }     // read_back: any expert, not only the victims

    // ---- RAM tier
    u8* arena = nullptr;
    size_t arena_bytes = 0;
    int n_ram = 0;
    bool locked = false, ws_changed = false;
    SIZE_T ws_min0 = 0, ws_max0 = 0;
    std::vector<i32> ram_owner;          // expert in the slot (also while it is being loaded), -1 = free
    std::vector<u32> ram_pin;            // == epoch: used by the pending step, not evictable
    std::vector<i32> ram_free;

    // ---- VRAM tier
    int n_vram = 0;
    std::vector<i32> vram_owner, vram_free;

    // ---- I/O
    std::vector<HANDLE> files;
    HANDLE iocp = nullptr, ev = nullptr;
    HANDLE low_xf = nullptr, low_xf2 = nullptr;      // TierOptions::prefetch_low_prio: low-priority handles for speculative reads
    // the I/O ring (TierOptions::miss_ring), engine thread only
    void* ring = nullptr;
    HANDLE ring_xf2 = nullptr;           // the compact file's handle for the ring (not bound to the completion port)
    int ring_out = 0;                    // pieces submitted and not yet popped
    int pf_inflight_built = 1;           // TierOptions::prefetch_inflight at construction
    std::vector<std::thread> threads;
    u8* stage_mem = nullptr;
    size_t stage_one = 0, stage_total = 0;
    std::vector<Req> reqs;
    std::vector<int> req_free;
    int inflight = 0;                    // requests allocated (in flight, or completed and not yet released)
    std::atomic<Req*> done{nullptr};
    Req* ready = nullptr;                // engine thread: completed non-speculative requests not yet handed out
    u8* scratch[2] = {nullptr, nullptr};

    // ---- asynchronous promotions (engine thread)
    std::vector<std::unique_ptr<Promo>> promos;
    int lent_from = -1, lent_refill = 0; // borrow_ram: first slot lent (-1 none); slots refill_ram() may fill
    std::vector<int> lent_g;             // ... the experts that lived there
    std::vector<u8> ram_prot;            // per RAM slot: 1 = holds a promoted expert being prepared (never evicted)
    gpu::Stream pstream = nullptr;       // TierOptions::promote_stream
    gpu::Event pstream_ev = nullptr;
    int promo_busy = 0;                  // RAM slots held by promotions (preparing, or demoting into them)

    // ---- prefetch (engine thread only)
    struct Spec { int g, target, rank; u64 expire; };
    std::vector<Spec> specq;             // predicted experts waiting for a speculative read, most urgent first
    int spec_out = 0;                    // speculative requests allocated = slots reserved by T_PREFETCH experts
    int real_out = 0;                    // misses of the pending step whose read has not been collected yet
    int back_out = 0;                    // reads of read_back in flight (T_PREFETCH experts too, not counted in spec_out)
    std::vector<int> dropped_v;          // the last VRAM experts that promotions made SSD experts, oldest first
    int adopted_out = 0;                 // ... of which prefetch reads the step took over while they were in flight
    // The one speculative request that is prepared while real reads are in flight ("armed"): the I/O thread that
    // receives the completion of the LAST real read starts it at once, before converting (a conversion later would
    // cost the speculative read 0.2 ms of its lead). Whoever exchanges the pointer out owns the request.
    std::atomic<int> real_infl{0};       // real reads in flight (incremented by the issuer, decremented at completion)
    std::atomic<Req*> armed{nullptr};
    std::vector<u8> ram_pf;              // per RAM slot: 0, PF_FRESH or PF_STALE
    std::vector<u8> ram_pf_rank;         // per RAM slot with ram_pf != 0: rank bucket of the prediction
    struct Live { int g; u64 expire; };
    std::vector<Live> pf_live;           // protected: T_PREFETCH (not expired) or RAM with PF_FRESH
    int pf_fresh = 0;                    // slots with PF_FRESH
    u64 nstep = 0;                       // begin() calls since construction
    int last_ord = -1;                   // ordinal of the last begin()
    bool step_missed = false;            // ... which waits, or waited, for a read
    bool pf_any = false;
    std::vector<int> pf_slots, pf_gs;

    // ---- pending step
    bool open = false;                   // begin() was called and finish() not yet
    bool pending = false;                // ... and that step has CPU work (RAM hits or misses) outstanding
    bool loaded = false, usage_ok = false;
    bool began = false;                  // begin() was called at least once (not reset by reset_stats())
    u32 epoch = 0;
    // rank: the position the output goes to (row * k + i with two rows); rank2: a second one, in row 1, or -1 (begin_pair)
    struct Hit { int slot; f32 w; int rank; int rank2 = -1; };
    struct Miss { int g; int slot; f32 w; int rank; int rank2 = -1; };
    int step_k = 0;                          // most experts one step may name: top_k * TierOptions::max_rows
    // begin_pair: the open step has two rows; what row 1 changed in the statistics, until pair_done()
    bool pair = false, pair_undo = false;
    struct Undo { size_t g; f32 heat, use; bool conv_new; };
    std::vector<Undo> undo;
    int pair_steps = 0;                      // begin_pair calls since the last pair_done
    std::vector<Hit> hits;
    std::vector<Miss> miss;
    // TierOptions::warm: the predicted RAM residents of ordinal warm_ord, best first
    std::vector<int> warm_g;
    int warm_ord = -1;
    bool warm_set = false;                                  // the pool has the list
    // the at most k (<= kMaxWarmHint) RAM residents of an ordinal with the highest score[e] not under `least`, best first
    template <class F> void best_in_ram(int moe_ord, const f32* score, int k, f32 least, F f) {
        const size_t g0 = (size_t)moe_ord * (size_t)n_exp;
        f32 v[kMaxWarmHint];
        int id[kMaxWarmHint], m = 0;
        for (int e = 0; e < n_exp; e++) {
            const f32 x = score[e];
            if (!(x >= least) || (m == k && !(x > v[m - 1])) || tier[g0 + (size_t)e] != RAM) continue;
            int i = m < k ? m++ : k - 1;
            for (; i > 0 && x > v[i - 1]; i--) { v[i] = v[i - 1]; id[i] = id[i - 1]; }
            v[i] = x;
            id[i] = e;
        }
        for (int i = 0; i < m; i++) f((int)g0 + id[i]);
    }
    void warm_go() {
        if (warm_g.empty()) return;
        if (warm_set) { cpu.warm_resume(); return; }
        ek::WarmRange a[ek::WarmList::MAX];
        int n_ = 0;
        for (int g : warm_g) {                              // the first matrix and its scales: read whole by every evaluation, and
            if (tier[(size_t)g] != RAM || n_ + 2 > ek::WarmList::MAX) continue;       // front to back (the second one: half of its columns)
            const u8* r = ram_ptr(slot[(size_t)g]);
            if (!cx) { a[n_++] = {r, rec / 2}; continue; }
            u32 w2 = 0, sc = 0, len = 0;                    // cx::Header
            memcpy(&len, r + 8, 4); memcpy(&sc, r + 20, 4); memcpy(&w2, r + 36, 4);
            a[n_++] = {r, w2};
            a[n_++] = {r + sc, len - sc};
        }
        cpu.warm(a, n_);
        warm_set = true;
    }
    std::vector<std::pair<int, int>> dups;  // ranked steps: (position, miss index) of a duplicate of a miss
    bool ranked = false;                     // the pending step was opened by begin_ranked()
    std::vector<f32*> ev_out;
    bool hits_started = false;               // start_y() started the evaluation of `hits` (finish_y joins it)
    const f32* hits_r = nullptr;             // ... with this input and these rows (checked by finish_y)
    const f32* hits_r1 = nullptr;
    f32* hits_y = nullptr;
    std::vector<f32> ones;
    std::vector<const u8*> ev_rec;
    std::vector<f32> ev_w, ztmp;

    u64 ident = 0;
    u32 usage_version = 0;               // version of the usage file read (0: none)
    bool conv_placed = false;            // load_initial ranked by conversations
    struct { std::vector<u64> t, cv; u64 ncv = 0; } base;     // the counts at the last load or save: what this run has added since is written on top of the file
    bool save_warned = false;            // a non-fatal save_usage failure was reported
    Stats st;

    // ---- expert file
    expfile::File xf;                    // open and bound to the completion port when in use
    bool content_done = false;           // ident already includes the content part (computed with the file's identity)
    std::atomic<bool> xf_dead{false};    // a file read failed: every later request reads the shards
    std::atomic<u64> xf_issued{0};       // file reads started (tests: debug_xf_fail_at)
    std::atomic<u64> a_xf_fallbacks{0}, a_xf_verified{0};
    std::atomic<i64> a_xf_verify_ticks{0};
    std::atomic<int> io_infl{0};         // requests whose read is in flight (any kind, any source)
    bool in_load = false;                // load_initial is running (its file reads are counted in load_xf)
    u8* cbuf_mem = nullptr;              // load_initial: one canonical buffer per request (VRAM targets read from the file)
    mutable std::mutex xf_mu;            // xf_status, xf2_status (written by an I/O thread on a failure)
    std::string xf_status;
    std::string xf_path;

    // ---- compact arena (tier.h "COMPACT ARENA")
    expfile2::File xf2;                  // open and bound to the completion port when in use
    bool cx = false;                     // the arena holds compact records (decided at construction)
    std::atomic<bool> xf2_dead{false};   // a compact-file read failed: later requests read the version-1 file or the shards
    std::atomic<u64> xf2_issued{0};      // compact-file reads started (tests: debug_xf2_fail_at)
    std::atomic<u64> a_xf2_fallbacks{0}, a_xf2_checked{0}, a_cx_encodes{0}, a_cx_expands{0};
    std::atomic<i64> a_xf2_check_ticks{0}, a_cx_encode_ticks{0}, a_cx_expand_ticks{0};
    std::string xf2_status;
    std::string xf2_path;
    std::vector<f32> yrows;              // finish() in compact mode: unweighted rows
    // tier.h "keeping the dropped experts"
    std::mutex keep_mu;                  // ram_free, keep_cold and keep_moves inside retain()
    std::vector<u8> keep_want;           // per expert: dropped by shrink_vram since retain_open()
    std::set<std::pair<f32, int>> keep_cold;      // (heat, slot) of the residents released by retain_free
    struct Keep { int g, slot; bool ok; };
    std::vector<Keep> keep_moves;
    // shrink_vram of a compact arena: an expert leaving the VRAM for the RAM is converted on an I/O thread
    struct VacJob {
        OVERLAPPED ov;                   // first member: posted with KEY_VAC
        u8* buf = nullptr;               // its canonical bytes (downloaded by the engine thread)
        int v = -1, rs = -1;             // the expert, its RAM slot
        size_t bad = 0;                  // scale bytes 255 (then it becomes an SSD expert)
        std::atomic<int> done{1};
        bool used = false;               // its tables still have to be set (vac_done)
    };
    std::vector<std::unique_ptr<VacJob>> vjobs;
    size_t vac_next = 0;
    void vac_work(VacJob* j) {           // I/O thread
        j->bad = canonical_to_slot(j->buf, j->v, ram_ptr(j->rs), false);
        j->done.store(1, std::memory_order_release);
    }
    // engine thread: wait for a job and set the tables of its expert
    void vac_done(VacJob* j) {
        for (int i = 0; !j->done.load(std::memory_order_acquire); i++) { if (i < 4096) _mm_pause(); else SwitchToThread(); }
        if (!j->used) return;
        j->used = false;
        if (j->bad && cpu.fast()) {      // the fast kernel cannot hold it: an SSD expert (a later routing dies as for any such expert)
            ram_free.push_back(j->rs);
            tier[(size_t)j->v] = SSD;
            slot[(size_t)j->v] = -1;
            st.vac_to_ssd++;
        } else {
            tier[(size_t)j->v] = RAM;
            slot[(size_t)j->v] = j->rs;
            ram_owner[(size_t)j->rs] = j->v;
            ram_pf[(size_t)j->rs] = 0;
            st.vac_to_ram++;
        }
    }
    VacJob* vac_take() {                 // the next job of a ring of 2 per I/O thread, finished first
        if (vjobs.empty())
            for (int i = 0; i < 2 * opt.io_threads; i++) {
                vjobs.emplace_back(new VacJob);
                vjobs.back()->buf = (u8*)aligned_malloc(rec, 64);
            }
        VacJob* j = vjobs[vac_next++ % vjobs.size()].get();
        vac_done(j);
        return j;
    }

    bool xf2_active() const { return xf2.is_open() && !xf2_dead.load(std::memory_order_acquire); }
    size_t stage_one_bytes() const { return (size_t)(((u64)rec + SECTOR - 1) & ~(SECTOR - 1)) + SECTOR; }     // one staging buffer
    // per-thread scratch of the conversions (I/O threads, the engine thread, the ingestion pass's reader threads)
    struct CxScratch {
        u8* raw = nullptr;
        u8* enc = nullptr;
        ~CxScratch() { if (raw) aligned_free(raw); if (enc) aligned_free(enc); }
    };
    static CxScratch& cx_scratch() {
        thread_local CxScratch s;
        if (!s.raw) {
            s.raw = (u8*)aligned_malloc(cx::RAW_BYTES, 64);
            s.enc = (u8*)aligned_malloc(cx::MAX_BYTES, 64);
            if (!s.raw || !s.enc) die("tier: out of memory for the compact-record conversion buffers");
        }
        return s;
    }
    // a record of the arena -> canonical (checkpoint layout) bytes: from_record, preceded by cx::expand in compact mode.
    // Any thread.
    void slot_to_canonical(const u8* slotrec, u8* canonical) const {
        if (!cx) { cpu.from_record(slotrec, canonical); return; }
        const i64 t0 = qpc();
        cx::to_canonical(slotrec, canonical);
        const_cast<Impl*>(this)->a_cx_expands.fetch_add(1, std::memory_order_relaxed);
        const_cast<Impl*>(this)->a_cx_expand_ticks.fetch_add(qpc() - t0, std::memory_order_relaxed);
    }
    // a compact record read from the compact file (in staging) -> canonical bytes (fills of the VRAM). Any thread.
    void compact_to_canonical(const u8* rec_, u8* canonical) {
        const i64 t0 = qpc();
        cx::to_canonical(rec_, canonical);
        a_cx_expands.fetch_add(1, std::memory_order_relaxed);
        a_cx_expand_ticks.fetch_add(qpc() - t0, std::memory_order_relaxed);
    }
    // a RAW record (ek layout) -> a compact slot. Returns the scale bytes equal to 255 (then nothing is written). A record
    // whose compact form does not fit the slot cannot come from the checkpoint the compact file was built for (the
    // encoder is deterministic and the slot holds the largest record of the file): stop with a precise message rather
    // than write past the slot. Any thread.
    size_t raw_to_slot(const u8* rawrec, int g, u8* slot_mem) {
        CxScratch& s = cx_scratch();
        const i64 t0 = qpc();
        cx::Info info;
        const size_t n_ = cx::encode(rawrec, s.enc, &info);
        if (n_ == 0) return info.n255 > 0 ? (size_t)info.n255 : 1;
        if (n_ > slot_bytes(g))
            die("tier: expert %d: its compact form (%zu bytes) does not fit the compact arena's slot (%zu bytes): the checkpoint is not the one "
                "the compact file was built for; run with --expfile2 off", g, n_, slot_bytes(g));
        cx::avx512::copy_nt(slot_mem, s.enc, n_);            // (a compact arena exists only with the AVX-512 kernel)
        a_cx_encodes.fetch_add(1, std::memory_order_relaxed);
        a_cx_encode_ticks.fetch_add(qpc() - t0, std::memory_order_relaxed);
        return 0;
    }
    // canonical bytes -> a slot of the arena (raw: to_record; compact: to_record + cx::encode). Returns the scale bytes 255.
    size_t canonical_to_slot(const u8* canonical, int g, u8* slot_mem, bool nt) {
        if (!cx) return cpu.to_record(canonical, slot_mem, nt);
        CxScratch& s = cx_scratch();
        const size_t bad = cpu.to_record(canonical, s.raw, false);
        if (bad) return bad;
        return raw_to_slot(s.raw, g, slot_mem);
    }
    // the CPU evaluation of arena records: unweighted canonical rows (finish_y), or the weighted sum (finish)
    void eval_rows(const f32* r, const u8* const* recs, int n_, f32* const* outs) {
        if (cx) cpu.evaluate_each_alt(r, recs, nullptr, cx::alt_kernel(), n_, outs);
        else cpu.evaluate_each(r, recs, n_, outs);
    }
    // the experts of a two-row step: outs[2 i + row], null = the row does not use expert i
    void eval_pair_start(const f32* r0, const f32* r1, const u8* const* recs, int n_, f32* const* outs) {
        cpu.evaluate_pair_start(r0, r1, recs, cx ? cx::alt_kernel() : nullptr, n_, outs);
    }
    // one item of the lists ev_rec / ev_out: its record and where its output row(s) go
    template <class It>
    void ev_push(const It& x, f32* y) {
        const size_t L = (size_t)latent;
        ev_rec.push_back(ram_ptr(x.slot));
        if (!pair) { ev_out.push_back(y + (size_t)x.rank * L); return; }
        f32* o[2] = {nullptr, nullptr};
        o[x.rank / row_k] = y + (size_t)x.rank * L;
        if (x.rank2 >= 0) o[1] = y + (size_t)x.rank2 * L;
        ev_out.push_back(o[0]);
        ev_out.push_back(o[1]);
    }
    // eval_rows in two halves (start_y / finish_y), n_ >= 1
    void eval_rows_start(const f32* r, const u8* const* recs, int n_, f32* const* outs) {
        cpu.evaluate_each_start(r, recs, nullptr, cx ? cx::alt_kernel() : nullptr, n_, outs);
    }
    void eval_weighted(const f32* r, const u8* const* recs, const f32* w, int n_, f32* z) {
        if (!cx) { cpu.evaluate(r, recs, w, n_, z); return; }
        // compact records: unweighted rows, then z = sum w_i y_i in the order of the list (not the raw weighted kernel's
        // summation order; tier.h "COMPACT ARENA")
        const size_t L = (size_t)latent;
        if (yrows.size() < (size_t)n_ * L) yrows.resize((size_t)n_ * L);
        std::vector<f32*> outs((size_t)n_);
        for (int i = 0; i < n_; i++) outs[(size_t)i] = yrows.data() + (size_t)i * L;
        for (size_t o = 0; o < L; o++) z[o] = 0.0f;
        if (n_ == 0) return;
        cpu.evaluate_each_alt(r, recs, nullptr, cx::alt_kernel(), n_, outs.data());
        for (int i = 0; i < n_; i++)
            for (size_t o = 0; o < L; o++) { const f32 p = w[i] * outs[(size_t)i][o]; z[o] = z[o] + p; }
    }

    Impl(const Checkpoint& c, CpuExperts& cp) : ck(c), cfg(c.cfg), cpu(cp) {}
    double bench(int kind, const std::vector<int>& gs, int inflight, std::vector<double>* lat_ms, u64* bytes, u8* dst);   // read_bench*

    // ---- slot sizes of a compact arena (TierOptions::ram_classes). Class 0 is the largest; the slots of a class are
    // contiguous, class 0 first (an arena cut short by pin_memory loses its small slots first). One class: a fixed stride.
    std::vector<size_t> csize;           // bytes per slot of each class, descending
    std::vector<u8> gcls;                // per expert: the smallest class its record fits (empty: one class)
    std::vector<u8> scls;                // per slot
    std::vector<size_t> soff;            // per slot: offset in the arena
    size_t slot_bytes(int g) const { return gcls.empty() ? stride : csize[gcls[(size_t)g]]; }
    bool fits(int g, int s) const { return gcls.empty() || scls[(size_t)s] <= gcls[(size_t)g]; }
    // slots 0 .. this - 1 take expert g's record
    int fit_end(int g) const { return gcls.empty() ? n_ram : (int)(std::upper_bound(scls.begin(), scls.begin() + n_ram, gcls[(size_t)g]) - scls.begin()); }
    size_t slot_end(int s) const { return gcls.empty() ? (size_t)(s + 1) * stride : soff[(size_t)s] + csize[scls[(size_t)s]]; }
    // Chooses the sizes that minimise the mean slot over the experts that will probably live in the arena (those that follow the
    // VRAM's in the order of the usage history, a little more than fit), and as many slots of each as they ask for. The largest
    // class takes the records of every expert, so it keeps enough slots to be evicted from safely. Leaves one class when it
    // cannot gain, or while the history has seen too few experts (one conversation is enough): shares taken from all experts
    // have too few large slots for those in use, and cost 0.15 ms per token instead of saving 0.1.
    void make_classes(int want, size_t budget) {
        if (want <= 1 || !cx || !usage_ok) return;
        std::vector<size_t> sz((size_t)n);
        for (int g = 0; g < n; g++) sz[(size_t)g] = xf2.read_bytes(g);
        std::vector<size_t> pop{*std::max_element(sz.begin(), sz.end())}, v;
        const std::vector<int> o = usage_order();
        const int hi = (int)std::min<i64>(n, (i64)n_vram + n_ram + n_ram * 3ll / 20);
        for (int i = n_vram; i < hi && total[(size_t)o[(size_t)i]]; i++) pop.push_back(sz[(size_t)o[(size_t)i]]);
        if (pop.size() < (size_t)n_ram * 3 / 4) return;
        const double np = (double)pop.size();
        const int least = 8 * step_k + opt.promote_jobs;                       // slots of the largest class
        const double top = (double)(least + 1) / std::max(1, n_ram) * np;      // the same as a part of the population (at least n_ram slots in all)
        std::sort(pop.begin(), pop.end());
        std::vector<double> cum{0.0};                    // cum[j]: experts with one of the j smallest sizes
        for (size_t i = 0; i < pop.size(); i++) {
            if (v.empty() || v.back() != pop[i]) { v.push_back(pop[i]); cum.push_back(cum.back()); }
            cum.back() += 1.0;
        }
        const int m = (int)v.size(), K = std::min(want, m);
        std::vector<std::vector<double>> d((size_t)K + 1, std::vector<double>((size_t)m + 1, 1e300));
        std::vector<std::vector<int>> from((size_t)K + 1, std::vector<int>((size_t)m + 1, 0));
        d[0][0] = 0;
        for (int k = 1; k <= K; k++)
            for (int j = k; j <= m; j++)
                for (int i = k - 1; i < j; i++) {
                    if (k == K && j == m && cum[(size_t)j] - cum[(size_t)i] < top) break;
                    const double x = d[(size_t)k - 1][(size_t)i] + (double)v[(size_t)j - 1] * (cum[(size_t)j] - cum[(size_t)i]);
                    if (x < d[(size_t)k][(size_t)j]) { d[(size_t)k][(size_t)j] = x; from[(size_t)k][(size_t)j] = i; }
                }
        if (d[(size_t)K][(size_t)m] >= 1e300) return;
        std::vector<size_t> cs;
        std::vector<double> share;
        for (int k = K, j = m; k > 0; k--) {
            const int i = from[(size_t)k][(size_t)j];
            cs.push_back(v[(size_t)j - 1]);
            share.push_back((cum[(size_t)j] - cum[(size_t)i]) / np);
            j = i;
        }
        const int total = (int)((double)budget / (d[(size_t)K][(size_t)m] / np));
        std::vector<int> cnt((size_t)K);
        size_t used = 0;
        for (int k = 1; k < K; k++) { cnt[(size_t)k] = (int)(share[(size_t)k] * total); used += (size_t)cnt[(size_t)k] * cs[(size_t)k]; }
        cnt[0] = (int)((budget - used) / cs[0]);
        int sum = 0;
        for (int k : cnt) sum += k;
        if (sum <= n_ram || sum >= n - n_vram || cnt[0] < least) return;
        csize = cs;
        gcls.assign((size_t)n, 0);
        for (int g = 0; g < n; g++)
            for (int k = K - 1; k > 0; k--) if (sz[(size_t)g] <= cs[(size_t)k]) { gcls[(size_t)g] = (u8)k; break; }
        size_t at = 0;
        for (int k = 0; k < K; k++)
            for (int i = 0; i < cnt[(size_t)k]; i++) { scls.push_back((u8)k); soff.push_back(at); at += cs[(size_t)k]; }
        n_ram = sum;
        arena_bytes = at;
    }
    // a free slot that takes expert g's record, the most recently freed first; -1 = none
    int pop_free(int g) {
        for (size_t i = ram_free.size(); i-- > 0;)
            if (fits(g, ram_free[i])) { const int s = ram_free[i]; ram_free.erase(ram_free.begin() + (std::ptrdiff_t)i); return s; }
        return -1;
    }
    u8* ram_ptr(int s) const { return arena + (gcls.empty() ? (size_t)s * stride : soff[(size_t)s]); }

    // ------------------------------------------------------------------------------------------ I/O
    void worker() {
        for (;;) {
            DWORD bytes = 0;
            ULONG_PTR key = 0;
            OVERLAPPED* pov = nullptr;
            const BOOL ok = GetQueuedCompletionStatus(iocp, &bytes, &key, &pov, INFINITE);
            if (!pov) {
                if (!ok) die("tier: GetQueuedCompletionStatus failed (error %lu)", GetLastError());
                if (key == KEY_QUIT) return;
                continue;
            }
            if (key == KEY_START) { start_read((Req*)pov); continue; }     // posted by pump(): issue the read here
            if (key == KEY_PROMO) { promo_work((Promo*)pov); continue; }    // posted by promote_async()
            if (key == KEY_VAC) { vac_work((VacJob*)pov); continue; }       // posted by shrink_vram() (compact arena)
            Req* q = ((Piece*)pov)->q;                                      // KEY_IO: one piece of a read
            if (!ok) { const DWORD e = GetLastError(); InterlockedCompareExchange(&q->err, (LONG)(e ? e : 1), 0); }
            InterlockedExchangeAdd(&q->got, (LONG)bytes);
            if (InterlockedDecrement(&q->left) != 0) continue;              // other pieces outstanding
            io_complete(q);
        }
    }
    // Any thread, once every piece of q has completed (or failed to start).
    void io_complete(Req* q) {
        const LONG e = q->err;
        const u64 got = (u64)(u32)q->got;
        if (q->x2) {                                    // the compact file: any failure -> the version-1 file / the shards
            if (e) { xf2_fallback(q, strf("read error %lu", (unsigned long)e)); return; }
            if (got != q->len) { xf2_fallback(q, strf("short read, %llu of %u bytes", (unsigned long long)got, q->len)); return; }
            if (q->inject == 3)                         // tests: 64 bytes spread over the record's code sections
                for (size_t i = 0; i < 64; i++) q->dst[cx::CODES_OFF + (i * (q->xlen - cx::CODES_OFF - 64) / 64 + (size_t)q->g * 7919u) % (q->xlen - cx::CODES_OFF - 64)] ^= 0x10;
            else if (q->inject == 4) q->dst[0] ^= 0x01;      // tests: the record's magic
            q->t1 = qpc();
            // the record must be what its table entry describes and structurally sound before the kernel follows its
            // offsets (always: 3 us); its checksum too with expfile2_verify
            std::string why;
            bool good;
            if (opt.expfile2_verify) good = xf2.check(q->g, q->dst, &why);
            else {
                good = cx::validate(q->dst, q->xlen, &why);
                cx::Header h;
                memcpy(&h, q->dst, sizeof h);
                if (good && (h.total_bytes != q->xlen || h.n_live != xf2.entry(q->g).n_live)) { good = false; why = "the record's header disagrees with its table entry"; }
            }
            a_xf2_check_ticks.fetch_add(qpc() - q->t1, std::memory_order_relaxed);
            a_xf2_checked.fetch_add(1, std::memory_order_relaxed);
            if (!good) { xf2_fallback(q, "record check failed: " + why); return; }
        } else if (!q->xf) {
            const ExpertLoc& L = loc[(size_t)q->g];
            if (e) die("tier: SSD read of expert %d failed (shard %d, offset %llu, error %lu)", q->g, L.shard, (unsigned long long)L.offset, (unsigned long)e);
            if (got < (u64)q->skew + rec)       // a read reaching past the end of the shard is short but complete (4 Nano experts)
                die("tier: short SSD read of expert %d (shard %d, offset %llu): got %llu bytes, need %llu", q->g, L.shard,
                    (unsigned long long)L.offset, (unsigned long long)got, (unsigned long long)(q->skew + rec));
        } else {
            if (e) { xf_fallback(q, strf("read error %lu", (unsigned long)e)); return; }
            if (got != q->len) { xf_fallback(q, strf("short read, %llu of %u bytes", (unsigned long long)got, q->len)); return; }
            if (q->inject == 3)                         // tests: a corrupt record (64 bytes spread over it)
                for (size_t i = 0; i < 64; i++) q->dst[(i * rec / 64 + (size_t)q->g * 7919u) % rec] ^= 0x10;
        }
        if (!q->x2) q->t1 = qpc();                     // x2: set before its check (the check counts as conversion time)
        if (q->xf && opt.expfile_verify) {             // the record against its stored checksum, before anything uses it
            const bool good = xf.check(q->g, q->dst);
            a_xf_verify_ticks.fetch_add(qpc() - q->t1, std::memory_order_relaxed);
            a_xf_verified.fetch_add(1, std::memory_order_relaxed);
            if (!good) { xf_fallback(q, "a record does not match its checksum"); return; }
        }
        io_infl.fetch_sub(1, std::memory_order_acq_rel);
        if (q->real && real_infl.fetch_sub(1, std::memory_order_acq_rel) == 1) {      // the SSD is free: start the armed speculative read
            Req* a = armed.exchange(nullptr, std::memory_order_acq_rel);
            // another I/O thread issues it (ReadFile costs ~50 us): this one goes on converting the read the step waits for
            if (a && !PostQueuedCompletionStatus(iocp, 0, KEY_START, &a->ov)) start_read(a);
        }
        if (q->kind == K_RAM) {
            if (q->x2) q->bad = 0;                      // the compact record is in its slot already
            else if (cx) q->bad = q->xf ? raw_to_slot(q->stage, q->g, ram_ptr(q->slot))      // a fallback read into a compact arena
                                        : canonical_to_slot(q->stage + q->skew, q->g, ram_ptr(q->slot), false);
            else q->bad = q->xf ? 0 : cpu.to_record(q->stage + q->skew, ram_ptr(q->slot), q->nt);   // file: already a record
        } else if (q->kind == K_FILL) {                 // refill_vram: canonical bytes -> the promotion's pinned buffer
            Promo* j = (Promo*)q->promo;
            j->up = j->bufA + q->skew;                  // read in place: the checkpoint's own bytes
            j->done.store(1, std::memory_order_release);
        } else if (q->kind == K_RAW) {
            if (q->x2) { compact_to_canonical(q->stage, q->cbuf); q->canon = q->cbuf; }
            else if (q->xf) { cpu.from_record(q->stage, q->cbuf); q->canon = q->cbuf; }
            else q->canon = q->stage + q->skew;
        } else q->canon = q->stage;                     // K_XRAW: the record as read
        q->t2 = qpc();
        Req* head = done.load(std::memory_order_relaxed);
        do { q->next = head; } while (!done.compare_exchange_weak(head, q, std::memory_order_release, std::memory_order_relaxed));
        SetEvent(ev);
    }
    // Any thread: a read from the expert file failed (error, short read, checksum). The file is not used any more
    // (xf_dead: every later request reads the shards); THIS request is re-issued from its shard, into its staging
    // buffer, and completes like any shard read (its t0 is kept: the time lost counts as read time). Nothing has
    // consumed its bytes: a request is handed to the engine thread only by io_complete's success path.
    void xf_fallback(Req* q, const std::string& why) {
        if (!xf_dead.exchange(true, std::memory_order_acq_rel)) {
            std::lock_guard<std::mutex> lk(xf_mu);
            xf_status = strf("expert file %s: no longer used after a failed read of expert %d (%s); the checkpoint shards are read instead",
                             xf_path.c_str(), q->g, why.c_str());
            if (opt.verbose) fprintf(stderr, "tiers: warning: %s\n", xf_status.c_str());
        }
        a_xf_fallbacks.fetch_add(1, std::memory_order_relaxed);
        if (q->kind == K_XRAW) die("tier: read_bench_file: the expert file failed (%s)", why.c_str());
        set_shard_source(q);
        start_read(q, true);
    }
    // Any thread: a read from the COMPACT file failed (error, short read, structural check, checksum). The compact file
    // is not used any more (xf2_dead); THIS request is re-issued from the version-1 file when it is in use, else from the
    // shard, into its staging buffer; io_complete then converts what it reads (a K_RAM request of a compact arena: the raw
    // record is encoded into the slot). Nothing has consumed its bytes (only io_complete's success path hands a request on).
    void xf2_fallback(Req* q, const std::string& why) {
        if (!xf2_dead.exchange(true, std::memory_order_acq_rel)) {
            std::lock_guard<std::mutex> lk(xf_mu);
            xf2_status = strf("compact file %s: no longer used after a failed read of expert %d (%s); %s are read instead and converted into "
                              "compact records", xf2_path.c_str(), q->g, why.c_str(), xf_active() ? "the version-1 expert file's records" : "the checkpoint shards");
            if (opt.verbose) fprintf(stderr, "tiers: warning: %s\n", xf2_status.c_str());
        }
        a_xf2_fallbacks.fetch_add(1, std::memory_order_relaxed);
        if (xf_active()) set_v1_source(q);
        else set_shard_source(q);
        start_read(q, true);
    }
    void set_v1_source(Req* q) {
        q->x2 = false;
        q->xf = true;
        q->skew = 0;
        q->len = xf.read_bytes();
        q->off = xf.offset_g(q->g);
        q->dst = q->kind == K_RAM && !cx ? ram_ptr(q->slot) : q->stage;     // a raw record lands in its raw arena slot
        q->nparts = 1;
        q->inject = 0;
    }
    void set_shard_source(Req* q) {
        const ExpertLoc& L = loc[(size_t)q->g];
        const u64 a0 = L.offset & ~(SECTOR - 1), a1 = (L.offset + rec + SECTOR - 1) & ~(SECTOR - 1);
        q->xf = false;
        q->x2 = false;
        q->skew = (u32)(L.offset - a0);
        q->len = (u32)(a1 - a0);
        q->off = a0;
        q->dst = q->stage;
        q->nparts = 1;
        q->inject = 0;
    }
    void set_x2_source(Req* q) {
        q->xf = false;
        q->x2 = true;
        q->skew = 0;
        q->xlen = xf2.entry(q->g).length;
        q->len = xf2.read_bytes(q->g);
        q->off = xf2.offset(q->g);
        q->dst = q->kind == K_RAM ? ram_ptr(q->slot) : q->stage;     // a compact record lands in its compact arena slot
        q->nparts = 1;
        q->inject = 0;
    }

    bool xf_active() const { return xf.is_open() && !xf_dead.load(std::memory_order_acquire); }

    // Engine thread: a request with everything prepared for its read (not started). want_xf: this read may come from the
    // expert files (it does when one is in use); false for the reads that must see the checkpoint itself (identity,
    // read_bench) and for the slab fill with expfile_vram off. A read for the arena (K_RAM) takes the compact file first
    // when the arena is compact; a read for the VRAM (K_RAW) the version-1 file first (canonical bytes as before).
    Req* alloc_req(int g, int kind, int slot_, int user, bool nt, bool want_xf = true) {
        if (req_free.empty()) die("tier: internal error: no free read request");
        Req* q = &reqs[(size_t)req_free.back()];
        req_free.pop_back();
        q->g = g; q->kind = kind; q->slot = slot_; q->user = user; q->nt = nt; q->bad = 0; q->next = nullptr;
        q->eng_spec = q->back = q->expired = q->adopted = q->real = false;
        q->rank = 0;
        q->canon = nullptr;
        q->alone = false;
        q->x2 = false;
        const bool x2_first = want_xf && kind == K_RAM && cx && xf2_active();
        const bool x2_later = want_xf && kind == K_RAW && !xf_active() && xf2_active();
        if (x2_first || x2_later) {
            set_x2_source(q);
            if (!in_load) st.xf2_reads++;
        } else if (want_xf && xf_active()) {
            set_v1_source(q);                                       // raw arena: a record lands in its slot, no conversion
            if (!in_load) st.xf_reads++;
        } else {
            if (kind == K_XRAW) die("tier: internal error: a file read without the expert file");
            set_shard_source(q);
        }
        inflight++;
        return q;
    }
    // Sets the pieces of q's read (nparts, left, got, err); returns the bytes per piece.
    static u32 split_pieces(Req* q) {
        const u32 sectors = (u32)((q->len + SECTOR - 1) / SECTOR);
        const int want = std::max(1, std::min(q->nparts, (int)sectors));
        const u32 per = (u32)(((sectors + (u32)want - 1) / (u32)want) * SECTOR);
        q->nparts = (int)((q->len + per - 1) / per);
        q->left = q->nparts;
        q->got = 0;
        q->err = 0;
        return per;
    }

    // ------------------------------------------------------------------------------------------ I/O ring (engine thread)
    // Opens the ring and registers the compact file. false (with *why): the completion port is used.
    bool ring_open(std::string* why) {
        if (ring) return true;
        const RingApi& A = ring_api();
        if (!cx || !xf2.is_open()) { *why = "the compact file is not in use"; return false; }
        if (!A.ok) { *why = "this Windows has no I/O ring"; return false; }
        RingCaps cp{};
        HRESULT hr = A.caps(&cp);
        // features: 1 = emulated in user mode, 2 = completion event
        if (FAILED(hr) || cp.max_version < 1 || (cp.features & 1) || !(cp.features & 2)) {
            *why = strf("I/O ring version %d, features %d", cp.max_version, cp.features);
            return false;
        }
        ring_xf2 = ReOpenFile((HANDLE)xf2.handle(), GENERIC_READ, FILE_SHARE_READ, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED);
        if (ring_xf2 == INVALID_HANDLE_VALUE) { ring_xf2 = nullptr; *why = strf("cannot reopen the compact file (error %lu)", GetLastError()); return false; }
        const u32 sq = std::min<u32>(256, cp.max_sq), cq = std::min<u32>(1024, cp.max_cq);
        hr = A.create(cp.max_version, RingFlags{0, 0}, sq, cq, &ring);
        if (FAILED(hr)) { ring = nullptr; *why = strf("CreateIoRing failed (0x%08lx)", (unsigned long)hr); ring_close(); return false; }
        auto one = [&](HRESULT b) {                     // submits one registration and waits for its result
            u32 n = 0;
            RingCqe c{};
            if (FAILED(b)) return b;
            HRESULT r = A.submit(ring, 1, INFINITE, &n);
            if (FAILED(r)) return r;
            r = A.pop(ring, &c);
            return r == S_OK ? c.hr : (HRESULT)E_FAIL;
        };
        const HANDLE h = ring_xf2;
        hr = one(A.reg_files(ring, 1, &h, 0));
        if (FAILED(hr)) { *why = strf("registering the compact file failed (0x%08lx)", (unsigned long)hr); ring_close(); return false; }
        hr = A.set_event(ring, ev);
        if (FAILED(hr)) { *why = strf("SetIoRingCompletionEvent failed (0x%08lx)", (unsigned long)hr); ring_close(); return false; }
        if (opt.verbose) fprintf(stderr, "tiers: demand reads through an I/O ring (version %d)\n", cp.max_version);
        return true;
    }
    void ring_close() {
        if (ring) ring_api().close(ring);
        ring = nullptr;
        if (ring_xf2) CloseHandle(ring_xf2);
        ring_xf2 = nullptr;
    }
    bool ring_use(const Req* q) const { return opt.miss_ring && ring && q->x2 && q->kind == K_RAM && !opt.debug_xf2_fail_at; }
    // start_real through the ring: the pieces are queued, ring_submit() starts them
    void ring_queue(Req* q) {
        const RingApi& A = ring_api();
        q->real = true;
        real_infl.fetch_add(1, std::memory_order_acq_rel);
        q->t0 = qpc();
        io_infl.fetch_add(1, std::memory_order_acq_rel);
        st.ring_reads++;
        const u32 per = split_pieces(q);
        const int n = q->nparts;
        RingRef f{}, b{};
        f.kind = 1;                                     // registered file 0
        for (int i = 0; i < n; i++) {
            const u32 o = (u32)i * per, l = std::min(per, q->len - o);
            q->part[i].q = q;
            b.u.p = q->dst + o;                         // kind 0: a plain address
            HRESULT hr = A.read(ring, f, b, l, q->off + o, (ULONG_PTR)&q->part[i], 0);
            if (FAILED(hr)) { ring_submit(); hr = A.read(ring, f, b, l, q->off + o, (ULONG_PTR)&q->part[i], 0); }      // the queue was full
            if (SUCCEEDED(hr)) ring_out++;
            else ring_piece(&q->part[i], hr, 0);
        }
    }
    void ring_submit() {
        u32 n = 0;
        const HRESULT hr = ring_api().submit(ring, 0, 0, &n);
        if (FAILED(hr)) die("tiers: SubmitIoRing failed (0x%08lx); run with --miss-io port", (unsigned long)hr);
    }
    void ring_piece(Piece* p, HRESULT hr, u64 bytes) {
        Req* q = p->q;
        if (FAILED(hr)) InterlockedCompareExchange(&q->err, (LONG)(HRESULT_CODE(hr) ? HRESULT_CODE(hr) : 1), 0);
        InterlockedExchangeAdd(&q->got, (LONG)bytes);
        if (InterlockedDecrement(&q->left) == 0) io_complete(q);      // the checks of any other read; a failure re-issues it on the port
    }
    void ring_drain() {
        RingCqe c;
        while (ring_out > 0 && ring_api().pop(ring, &c) == S_OK) {
            ring_out--;
            ring_piece((Piece*)c.user, c.hr, (u64)c.info);
        }
    }
    // Starts the read of a prepared request (engine thread, or an I/O thread for a posted KEY_START packet or a fallback).
    // restart: a fallback re-issue (t0 and the in-flight count are kept).
    void start_read(Req* q, bool restart = false) {
        if (!restart) {
            q->t0 = qpc();
            io_infl.fetch_add(1, std::memory_order_acq_rel);
        }
        HANDLE h = q->x2 ? (HANDLE)xf2.handle() : q->xf ? (HANDLE)xf.handle() : files[(size_t)loc[(size_t)q->g].shard];
        if (q->eng_spec && opt.prefetch_low_prio) {                    // a speculative read: low I/O priority (prefetch_low_prio)
            if (q->x2 && low_xf2) h = low_xf2;
            else if (q->xf && !q->x2 && low_xf) h = low_xf;
        }
        u64 off = q->off;
        if (q->xf && opt.debug_xf_fail_at && xf_issued.fetch_add(1, std::memory_order_relaxed) + 1 == opt.debug_xf_fail_at) {
            q->inject = opt.debug_xf_fail_mode;                         // tests only
            if (q->inject == 1) off = xf.header().file_bytes;          // past the end: an error
            else if (q->inject == 2) off = xf.header().file_bytes - SECTOR;   // straddles the end: a short read
        }
        if (q->x2 && opt.debug_xf2_fail_at && xf2_issued.fetch_add(1, std::memory_order_relaxed) + 1 == opt.debug_xf2_fail_at) {
            q->inject = opt.debug_xf2_fail_mode;                        // tests only
            if (q->inject == 1) off = xf2.header().file_bytes;         // past the end: an error
            else if (q->inject == 2) off = xf2.header().file_bytes - SECTOR;  // straddles the end: a short read
        }
        // pieces of whole sectors (the last one may be shorter)
        const u32 per = split_pieces(q);
        const int n = q->nparts;
        for (int i = 0; i < n; i++) {
            Piece& p = q->part[i];
            const u32 o = (u32)i * per, l = std::min(per, q->len - o);
            memset(&p.ov, 0, sizeof p.ov);
            p.q = q;
            p.ov.Offset = (DWORD)((off + o) & 0xFFFFFFFFull);
            p.ov.OffsetHigh = (DWORD)((off + o) >> 32);
            if (!ReadFile(h, q->dst + o, l, nullptr, &p.ov)) {
                const DWORD e = GetLastError();
                if (e != ERROR_IO_PENDING) {
                    if (!q->xf && !q->x2)
                        die("tier: cannot start the SSD read of expert %d (shard %d, offset %llu, %u bytes): error %lu", q->g,
                            loc[(size_t)q->g].shard, (unsigned long long)(off + o), l, e);
                    // no completion packet comes for this piece: count it as completed with an error
                    InterlockedCompareExchange(&q->err, (LONG)(e ? e : 1), 0);
                    if (InterlockedDecrement(&q->left) == 0) { io_complete(q); return; }
                }
            }
        }
    }
    void start_real(Req* q) {
        q->real = true;
        real_infl.fetch_add(1, std::memory_order_acq_rel);
        start_read(q);
    }
    Req* issue(int g, int kind, int slot_, int user, bool nt, bool want_xf = true) {
        Req* q = alloc_req(g, kind, slot_, user, nt, want_xf);
        start_real(q);
        return q;
    }
    void release(Req* q) {
        q->eng_spec = false;
        req_free.push_back((int)(q - reqs.data()));
        inflight--;
    }

    // ------------------------------------------------------------------------------------------ prefetch (tier.h)
    void pf_live_remove(int g) {
        for (size_t i = 0; i < pf_live.size(); i++)
            if (pf_live[i].g == g) { pf_live[i] = pf_live.back(); pf_live.pop_back(); return; }
    }
    Req* find_spec(int g) {
        for (Req& q : reqs) if (q.eng_spec && q.g == g) return &q;
        die("tier: internal error: no speculative request for expert %d", g);
    }
    static int rank_bucket(int rank) { return std::min(rank, Tiers::Stats::PF_RANKS - 1); }
    // A speculative read has completed and nobody routed the expert meanwhile: it becomes a RAM resident.
    void finalize_spec(Req* q) {
        const int g = q->g, s = q->slot;
        if (q->back) {
            back_out--;
            st.back_reads++;
            const bool bad = q->bad && cpu.fast();
            tier[(size_t)g] = bad ? SSD : RAM;
            slot[(size_t)g] = bad ? -1 : s;
            if (bad) { ram_owner[(size_t)s] = -1; ram_free.push_back(s); }
            release(q);
            return;
        }
        spec_out--;
        st.pf_reads++;
        st.pf_rank_reads[rank_bucket(q->rank)]++;
        st.pf_bytes += q->len;
        st.ms_pf_io += ticks_ms(q->t1 - q->t0);
        if (q->bad && cpu.fast()) {             // the fast kernel cannot evaluate this record: drop it (a real routing dies as before)
            tier[(size_t)g] = SSD;
            slot[(size_t)g] = -1;
            ram_owner[(size_t)s] = -1;
            ram_free.push_back(s);
            if (!q->expired) pf_live_remove(g);
            st.pf_wasted++;
        } else {
            tier[(size_t)g] = RAM;
            slot[(size_t)g] = s;
            ram_pf_rank[(size_t)s] = (u8)rank_bucket(q->rank);
            if (q->expired) ram_pf[(size_t)s] = PF_STALE;
            else { ram_pf[(size_t)s] = PF_FRESH; pf_fresh++; }       // stays in pf_live until its target step
        }
        release(q);
    }
    // Takes everything off the completion stack: speculative completions are finalised here, the others are appended
    // to `ready`.
    void collect() {
        if (ring_out > 0) ring_drain();
        Req* l = done.exchange(nullptr, std::memory_order_acquire);
        while (l) {
            Req* nx = l->next;
            if (l->eng_spec) finalize_spec(l);
            else if (l->kind == K_FILL) { st.fill_reads++; release(l); }      // the Promo is complete (done set by the I/O thread)
            else { l->next = ready; ready = l; }
            l = nx;
        }
    }
    Req* take_ready() {
        collect();
        Req* l = ready;
        ready = nullptr;
        return l;
    }
    // True if request q was armed and its read has NOT started: the caller owns it now. False: it is in flight (or done).
    bool disarm(Req* q) {
        Req* e = q;
        return armed.compare_exchange_strong(e, nullptr, std::memory_order_acq_rel);
    }
    // The prediction for expert g is over (its target ordinal was routed without it, or it is older than one token).
    void expire(int g) {
        if (tier[(size_t)g] == T_PREFETCH) {
            Req* q = find_spec(g);
            if (disarm(q)) {                        // never started: give the slot back
                const int s = q->slot;
                tier[(size_t)g] = SSD;
                slot[(size_t)g] = -1;
                ram_owner[(size_t)s] = -1;
                ram_free.push_back(s);
                spec_out--;
                st.pf_cancelled++;
                release(q);
            } else q->expired = true;               // in flight: becomes a stale resident when the read completes
        } else if (tier[(size_t)g] == RAM && ram_pf[(size_t)slot[(size_t)g]] == PF_FRESH) {
            ram_pf[(size_t)slot[(size_t)g]] = PF_STALE;
            pf_fresh--;
        }
    }
    // Starts queued speculative reads while the rules of tier.h allow it: no real read outstanding, at most
    // prefetch_inflight speculative ones, loading + protected slots < n_ram - step_k. The RAM slot is chosen (and its
    // resident evicted) only now, so a prediction that is cancelled before its read starts costs nothing.
    // While real reads are outstanding ONE request is prepared and armed instead (see `armed`).
    void start_spec(Req* q) {
        // ReadFile on 3.3 MB costs the caller ~50 us (the pages are probed and locked): let an I/O thread do it
        if (!opt.prefetch_offload || !PostQueuedCompletionStatus(iocp, 0, KEY_START, &q->ov)) start_read(q);
    }
    void pump() {
        const bool now = real_out == 0 || !opt.prefetch_yield;
        if (now) {                                  // an armed request that no I/O thread has started: start it here
            Req* a = armed.exchange(nullptr, std::memory_order_acq_rel);
            if (a) start_spec(a);
        }
        while (!specq.empty() && spec_out < opt.prefetch_inflight) {
            if (!now && (!opt.prefetch_arm || armed.load(std::memory_order_acquire))) break;
            const Spec sp = specq.front();
            specq.erase(specq.begin());
            if (tier[(size_t)sp.g] != SSD) { st.pf_cancelled++; continue; }      // defensive: became resident some other way
            if (spec_out + pf_fresh + promo_busy >= n_ram - step_k) { st.pf_dropped++; continue; }
            pf_gs.assign(1, sp.g);
            take_ram_slots(pf_gs, pf_slots, true);
            if (pf_slots.empty()) { st.pf_dropped++; continue; }
            const int s = pf_slots[0];
            Req* q = alloc_req(sp.g, K_RAM, s, -1, opt.miss_streaming);
            q->eng_spec = true;
            q->rank = sp.rank;
            tier[(size_t)sp.g] = T_PREFETCH;
            ram_owner[(size_t)s] = sp.g;
            ram_pf[(size_t)s] = 0;
            spec_out++;
            pf_live.push_back({sp.g, sp.expire});
            if (!now) {
                // armed. Started here only if every real read has completed meanwhile and the step is not waiting for
                // a prefetch read it took over (those are not counted in real_infl); otherwise by the I/O thread
                // that completes the last real read, or by the pump() at the end of finish().
                armed.store(q, std::memory_order_release);
                if (real_infl.load(std::memory_order_acquire) != 0 || adopted_out > 0 || !disarm(q)) break;
            }
            start_spec(q);
        }
    }

    // Blocks until at least one non-speculative request has completed; returns the list (linked by next).
    // idle: Tiers::set_waiting is asked meanwhile
    bool (*waiting)(void*) = nullptr;
    void* waiting_arg = nullptr;
    Req* wait_done(bool idle = false) {
        Req* l = take_ready();
        if (l) return l;
        const i64 t0 = qpc();
        // Spin first: in finish() the engine thread has nothing else to do, a cold 3.3 MB read takes ~0.8 ms and a wake-up
        // through the event costs tens of microseconds. Longer waits (several misses in flight, bulk loading) block.
        const i64 spin = (i64)(qpc_freq() * 2e-3);
        for (;;) {
            for (int i = 0; i < 64 && !done.load(std::memory_order_relaxed); i++) _mm_pause();
            l = take_ready();
            if (l) break;
            if (idle && waiting && waiting(waiting_arg)) idle = false;
            if (qpc() - t0 > spin) WaitForSingleObject(ev, ring_out > 0 ? 20 : INFINITE);      // (the ring signals ev too)
        }
        st.ms_wait += ticks_ms(qpc() - t0);
        return l;
    }

    // ------------------------------------------------------------------------------------------ usage
    // the managed experts, descending total; ties (all of them without a usage file): ascending id, or with TierOptions::interleave
    // interleaved across the ordinals: ascending (e, ordinal). With enough conversations: those that used the expert first, then raw uses
    std::vector<int> usage_order() {
        std::vector<int> o((size_t)n);
        for (int g = 0; g < n; g++) o[(size_t)g] = opt.interleave ? (g % n_ord) * n_exp + g / n_ord : g;
        conv_placed = opt.place_by_conv && n_conv >= (u64)std::max(1, opt.conv_min);
        std::stable_sort(o.begin(), o.end(), [&](int a, int b) {
            if (conv_placed && conv[(size_t)a] != conv[(size_t)b]) return conv[(size_t)a] > conv[(size_t)b];
            return total[(size_t)a] > total[(size_t)b];
        });
        return o;
    }
    void heat_prior() {
        const double tau = opt.half_life_tokens / 0.6931471805599453;
        for (int o = 0; o < n_ord; o++) {
            double sum = 0;
            for (int e = 0; e < n_exp; e++) sum += (double)total[(size_t)o * n_exp + e];
            const double steps = sum / std::max(1, top_k);
            for (int e = 0; e < n_exp; e++) {
                const size_t g = (size_t)o * n_exp + e;
                heat[g] = (f32)((double)total[g] * tau / (steps + tau) * inc);
            }
        }
    }
    // Checkpoint identity, part 2: content. Two checkpoints of the same architecture written by the same tool (another
    // seed, a fine-tune) have identical file sizes, tensor names and offsets, so the layout alone cannot tell them apart.
    // Three whole experts of ordinal 0 (first, middle, last) are read through the unbuffered path and hashed.
    void add_content_identity() {
        const int pick[3] = {0, n_exp / 2, n_exp - 1};
        for (int e : pick) {
            issue(e, K_RAW, -1, 0, false, false);            // always the checkpoint itself
            Req* q = wait_done();
            if (q->next || q->g != e) die("tier: internal error: stray completion while hashing expert %d", e);
            const u8* p = q->canon;
            u64 h = ident;
            size_t i = 0;
            for (; i + 8 <= rec; i += 8) { u64 v; memcpy(&v, p + i, 8); h = (h ^ v) * 0x100000001B3ull; h ^= h >> 29; }
            for (; i < rec; i++) h = (h ^ p[i]) * 0x100000001B3ull;
            ident = fnv(h, (u64)e);
            release(q);
        }
        st.ms_wait = 0;
    }
    struct UsageCounts { std::vector<u64> t, cv; u64 ncv = 0; u32 version = 0; };
    enum UsageFile { U_NONE, U_OK, U_OTHER, U_BUSY };      // no file, read, not for this checkpoint or damaged (*why), it cannot be opened (*why)
    // Another program (a backup, a virus scanner, another nc) may hold the file for a moment: asked again, 20 times in a second.
    UsageFile read_usage(UsageCounts& u, std::string* why_not, int tries = 20) {
        HANDLE h = INVALID_HANDLE_VALUE;
        for (int k = 0; k < tries; k++) {
            if (k) Sleep(50);
            h = CreateFileW(widen(opt.usage_path).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (h != INVALID_HANDLE_VALUE) break;
            const DWORD e = GetLastError();
            if (e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND) return U_NONE;
            *why_not = strf("it cannot be opened (error %lu)", e);
        }
        if (h == INVALID_HANDLE_VALUE) return U_BUSY;
        UsageHeader hd;
        DWORD got = 0;
        const size_t want = total.size() * sizeof(u64);
        std::vector<u64>&t = u.t, &cv = u.cv;
        t.assign(total.size(), 0);
        cv.assign(total.size(), 0);
        u64& ncv = u.ncv;
        const char* why = nullptr;
        LARGE_INTEGER sz;
        if (!GetFileSizeEx(h, &sz)) why = "cannot query the file size";
        else if (!ReadFile(h, &hd, sizeof hd, &got, nullptr) || got != sizeof hd) why = "cannot read the header";
        else if (memcmp(hd.magic, "NCUSAGE1", 8) != 0 || (hd.version != 1 && hd.version != 2)) why = "not a usage file of a known version (1, 2)";
        else if ((u64)sz.QuadPart != sizeof hd + want * (hd.version == 2 ? 2 : 1) + (hd.version == 2 ? 8 : 0)) why = "unexpected file size";
        else if (hd.n_ord != (u32)n_ord_all || hd.n_experts != (u32)n_exp) why = "different number of experts";
        else if (hd.ident != ident) why = "written for a different checkpoint";
        else if (!ReadFile(h, t.data(), (DWORD)want, &got, nullptr) || got != want) why = "cannot read the counts";
        else if (hd.version == 2 && ((!ReadFile(h, cv.data(), (DWORD)want, &got, nullptr) || got != want) ||
                                     (!ReadFile(h, &ncv, 8, &got, nullptr) || got != 8))) why = "cannot read the conversation counts";
        CloseHandle(h);
        u.version = hd.version;
        if (why) *why_not = why;
        return why ? U_OTHER : U_OK;
    }
    void load_usage() {
        if (opt.usage_path.empty()) return;
        UsageCounts u;
        std::string why;
        const UsageFile r = read_usage(u, &why);
        if (r == U_BUSY) {
            fprintf(stderr, "warning: the usage history %s could not be read: %s; this run starts without it and leaves the file alone\n", opt.usage_path.c_str(), why.c_str());
            opt.usage_path.clear();
        }
        if (r == U_OTHER && opt.verbose) fprintf(stderr, "tiers: usage file %s ignored: %s\n", opt.usage_path.c_str(), why.c_str());
        if (r != U_OK) return;
        total.swap(u.t);
        conv.swap(u.cv);
        n_conv = u.ncv;
        base.t = total;
        base.cv = conv;
        base.ncv = n_conv;
        usage_version = u.version;
        usage_ok = true;
        heat_prior();
    }

    // ------------------------------------------------------------------------------------------ memory
    void pin_memory() {
        HANDLE proc = GetCurrentProcess();
        const size_t need = arena_bytes + stage_total;
        if (opt.lock_memory && need) {
            SIZE_T mn = 0, mx = 0;
            if (!opt.debug_no_ws_grow && GetProcessWorkingSetSize(proc, &mn, &mx)) {
                ws_min0 = mn; ws_max0 = mx;
                // The quota is what the system refuses FIRST when physical memory is short (the request is a
                // guarantee of resident pages): a shrink fallback that only covered a VirtualLock failing inside the
                // arena would still end, on a refused quota, in the pageable arena whose every page is touched. With
                // lock_fallback_shrink the request is stepped down (arena part * 7/8, never below step_k records) until the
                // system grants it; VirtualLock then stops at the quota and the pinned prefix becomes the arena (below).
                const size_t floor_bytes = stage_total + std::min(arena_bytes, (size_t)step_k * stride);
                size_t ask = need;
                DWORD qerr = 0;
                for (;;) {
                    const SIZE_T nmn = mn + ask + ((SIZE_T)64 << 20), nmx = std::max<SIZE_T>(mx, nmn + ((SIZE_T)256 << 20));
                    const bool refused = opt.debug_ws_limit && ask > stage_total + opt.debug_ws_limit;      // tests only
                    if (!refused && SetProcessWorkingSetSize(proc, nmn, nmx)) { ws_changed = true; break; }
                    qerr = refused ? ERROR_WORKING_SET_QUOTA : GetLastError();
                    if (!opt.lock_fallback_shrink || ask <= floor_bytes) break;
                    ask = std::max(floor_bytes, stage_total + (ask - stage_total) / 8 * 7);
                }
                if (opt.verbose && !ws_changed) fprintf(stderr, "tiers: warning: SetProcessWorkingSetSize failed (error %lu)\n", qerr);
                else if (opt.verbose && ask < need)
                    fprintf(stderr, "tiers: warning: the system refused a working-set quota for the whole arena (error %lu); %.2f GB granted of %.2f GB\n",
                            qerr, (double)ask / 1073741824.0, (double)need / 1073741824.0);
            }
            // the staging buffers first (small; the reads land there), then the arena
            std::atomic<DWORD> err{0};
            bool stage_locked = false;
            if (stage_total) {
                if (VirtualLock(stage_mem, stage_total)) stage_locked = true;
                else { const DWORD e = GetLastError(); err.store(e ? e : 1); }
            }
            // VirtualLock faults the pages in; do it from several threads (the kernel zeroes ~1.5 GB/s per thread). The chunks
            // are claimed in order and a failure stops every thread, so what is locked is (almost) a prefix of the arena.
            const size_t chunk = (size_t)32 << 20;
            const size_t nchunks = (arena_bytes + chunk - 1) / chunk;
            std::vector<u8> got(nchunks, 0);                  // chunks that were locked (each written by one thread)
            std::atomic<size_t> next{0};
            auto job = [&] {
                for (;;) {
                    const size_t c = next.fetch_add(1);
                    if (c >= nchunks || err.load()) return;
                    const size_t off = c * chunk, len = std::min(chunk, arena_bytes - off);
                    if (opt.debug_lock_limit && off + len > opt.debug_lock_limit) { err.store(ERROR_WORKING_SET_QUOTA); return; }
                    if (!VirtualLock(arena + off, len)) { const DWORD e = GetLastError(); err.store(e ? e : 1); return; }
                    got[c] = 1;
                }
            };
            std::vector<std::thread> th;
            const int nt = (int)std::min<size_t>(8, std::max<size_t>(1, nchunks));
            if (!err.load()) {
                for (int t = 1; t < nt; t++) th.emplace_back(job);
                job();
                for (auto& t : th) t.join();
            }
            // the arena could not be pinned whole: do NOT fall back to touching every page of a pageable
            // arena (that is exactly when the system is short of memory: the path that froze the machine). Keep the pinned
            // prefix as a smaller arena if it holds at least step_k records; otherwise stop with a precise message.
            // ... also when not even the staging buffers could be locked (the quota was refused: stage_locked is
            // false and no arena chunk was tried): the prefix is then empty and the manager stops (that case must not fall
            // through to the pageable fallback below, which touches every page).
            if (err.load() && opt.lock_fallback_shrink) {
                size_t prefix = 0;
                while (stage_locked && prefix < nchunks && got[prefix]) prefix++;
                for (size_t c = prefix; c < nchunks; c++)
                    if (got[c]) { VirtualUnlock(arena + c * chunk, std::min(chunk, arena_bytes - c * chunk)); got[c] = 0; }
                // the threads lock chunks concurrently, so a quota that runs out leaves holes and the prefix can
                // be much shorter than what the system granted (t_tier D3: 10 of 120 records kept before this loop, 50 with
                // it). The chunks beyond the prefix were just given back: lock again IN ORDER until the system refuses.
                while (stage_locked && prefix < nchunks) {
                    const size_t off = prefix * chunk, len = std::min(chunk, arena_bytes - off);
                    if (opt.debug_lock_limit && off + len > opt.debug_lock_limit) break;
                    if (!VirtualLock(arena + off, len)) break;
                    got[prefix++] = 1;
                }
                const size_t pbytes = std::min(arena_bytes, prefix * chunk);
                int n_new = 0;                                   // the slots that end inside the pinned prefix
                while (n_new < n_ram && slot_end(n_new) <= pbytes) n_new++;
                if (n_new < step_k) {
                    for (size_t c = 0; c < prefix; c++) VirtualUnlock(arena + c * chunk, std::min(chunk, arena_bytes - c * chunk));
                    if (stage_locked) VirtualUnlock(stage_mem, stage_total);
                    if (ws_changed) { SetProcessWorkingSetSize(proc, ws_min0, ws_max0); ws_changed = false; }
                    const DWORD e = err.load();
                    if (pbytes == 0)
                        die("tiers: cannot pin the RAM arena: %.2f GB requested and nothing could be locked in physical memory (VirtualLock error %lu: "
                            "not enough free physical memory, or the working-set quota was refused). Free some memory or run with a much smaller "
                            "--ram-gb; --no-lock uses a pageable arena at your own risk", (double)arena_bytes / 1073741824.0, e);
                    die("tiers: cannot pin the RAM arena: %.2f GB requested, only %.2f GB could be locked (VirtualLock error %lu; not enough free "
                        "physical memory). Run with a smaller --ram-gb (at most about %.1f GB now), or --no-lock to use a pageable arena at your own risk",
                        (double)arena_bytes / 1073741824.0, (double)pbytes / 1073741824.0, e, (double)pbytes / 1073741824.0 * 0.9);
                }
                const size_t keep = slot_end(n_new - 1);
                const size_t keep_pages = (keep + 4095) & ~(size_t)4095;
                if (keep_pages < arena_bytes) VirtualFree(arena + keep_pages, arena_bytes - keep_pages, MEM_DECOMMIT);
                if (opt.verbose)
                    fprintf(stderr, "tiers: warning: only %.2f GB of the %.2f GB RAM arena could be pinned (VirtualLock error %lu): the arena is reduced "
                            "to %d records (%.2f GB) instead of %d\n", (double)pbytes / 1073741824.0, (double)arena_bytes / 1073741824.0, err.load(), n_new,
                            (double)keep / 1073741824.0, n_ram);
                st.arena_reduced = (u64)(n_ram - n_new);
                arena_bytes = keep;
                n_ram = n_new;
                locked = true;
                return;
            }
            if (err.load()) {
                if (opt.verbose)
                    fprintf(stderr, "tiers: warning: cannot pin %.2f GB in physical memory (VirtualLock error %lu); the arena stays pageable\n",
                            (double)need / 1073741824.0, err.load());
                // undo exactly what was locked, and give the working-set quota back
                for (size_t c = 0; c < nchunks; c++)
                    if (got[c]) VirtualUnlock(arena + c * chunk, std::min(chunk, arena_bytes - c * chunk));
                if (stage_locked) VirtualUnlock(stage_mem, stage_total);
                if (ws_changed) { SetProcessWorkingSetSize(proc, ws_min0, ws_max0); ws_changed = false; }
            } else locked = true;
        }
        if (!locked) {
            // make the arena resident anyway: a first-touch fault per 4 KB inside a conversion costs more than the conversion
            const size_t chunk = (size_t)32 << 20;
            const size_t nchunks = (arena_bytes + chunk - 1) / chunk;
            std::atomic<size_t> next{0};
            auto job = [&] {
                for (;;) {
                    const size_t c = next.fetch_add(1);
                    if (c >= nchunks) return;
                    const size_t off = c * chunk, len = std::min(chunk, arena_bytes - off);
                    for (size_t p = 0; p < len; p += 4096) arena[off + p] = 0;
                }
            };
            std::vector<std::thread> th;
            const int nt = (int)std::min<size_t>(8, std::max<size_t>(1, nchunks));
            for (int t = 1; t < nt; t++) th.emplace_back(job);
            job();
            for (auto& t : th) t.join();
            for (size_t p = 0; p < stage_total; p += 4096) stage_mem[p] = 0;
        }
    }

    // ------------------------------------------------------------------------------------------ slots
    void renorm() {
        const f32 k = (f32)(1.0 / inc);
        for (auto& h : heat) h *= k;
        for (auto& h : use) h *= k;
        for (auto& h : prior.held) h *= k;
        prior.scale *= k;
        inc = 1.0;
    }
    // m RAM slots for the misses of the pending step (or for a speculative read): free slots first, then the residents
    // with the lowest heat. Never taken: slots of the pending step, slots whose read is in flight, and prefetched
    // experts whose target step has not passed (PF_FRESH). may_fail: return fewer instead of dying.
    // out[i] takes the record of expert gs[i].
    void take_ram_slots(const std::vector<int>& gs, std::vector<int>& out, bool may_fail = false) {
        const int m = (int)gs.size();
        bool scanned = false;
        out.clear();
        if (!gcls.empty()) {
            // several slot sizes: the largest records choose first, each the coldest resident of the slots it fits
            out.assign((size_t)m, -1);
            int found = 0;
            for (int k = 0; k < (int)csize.size(); k++)
                for (int i = 0; i < m; i++) {
                    if (gcls[(size_t)gs[(size_t)i]] != k) continue;
                    int b = pop_free(gs[(size_t)i]);
                    if (b < 0) {
                        if (!scanned) { scan_cold(); scanned = true; }
                        b = coldest_ram(gs[(size_t)i]);
                        if (b >= 0) evict_slot(b);
                    }
                    if (b >= 0) found++;
                    out[(size_t)i] = b;
                }
            if (found < m) {
                if (!may_fail) die("tier: internal error: no evictable RAM slot (%d needed, %d found, arena of %d records in %zu sizes)", m, found, n_ram, csize.size());
                for (int s : out) if (s >= 0) ram_free.push_back(s);
                out.clear();
            }
            return;
        }
        while ((int)out.size() < m && !ram_free.empty()) { out.push_back(ram_free.back()); ram_free.pop_back(); }
        if ((int)out.size() >= m) return;
        scan_cold();
        while ((int)out.size() < m) {
            const int b = coldest_ram(gs[out.size()]);
            if (b < 0) break;
            evict_slot(b);
            out.push_back(b);
        }
        if ((int)out.size() < m && !may_fail)
            die("tier: internal error: no evictable RAM slot (%d needed, %d found, arena of %d records)", m, (int)out.size(), n_ram);
    }
    // the most used experts of the SSD and the least used of the RAM (scan.h), by the measure of the RAM eviction
    tierscan::Scan scan;
    const std::vector<f32>& cold_by() const { return opt.evict_by_use ? use : heat; }
    void scan_cold() { scan.run(cold_by().data(), nullptr, tier.data(), slot.data(), n_ord, n_exp, SSD, RAM); }
    // after scan_cold(): the slot of the least used resident that may leave, among those that take expert g's record; -1: none.
    // Never: slots of the pending step, prefetched experts whose target step has not passed, experts being promoted
    int coldest_ram(int g) const {
        const int r = scan.smallest(fit_end(g), [this](int, int x) { return ram_pin[(size_t)x] != epoch && ram_pf[(size_t)x] != PF_FRESH && !ram_prot[(size_t)x]; });
        return r < 0 ? -1 : slot[(size_t)r];
    }
    void drop_note(int g) {                         // a promotion threw g out of the VRAM (read_back)
        if (dropped_v.size() >= 64) dropped_v.erase(dropped_v.begin());
        dropped_v.push_back(g);
    }
    void evict_slot(int s) {                        // its resident becomes an SSD expert
        const i32 g = ram_owner[(size_t)s];
        tier[(size_t)g] = SSD;
        slot[(size_t)g] = -1;
        ram_owner[(size_t)s] = -1;
        if (ram_pf[(size_t)s] == PF_STALE) { ram_pf[(size_t)s] = 0; st.pf_wasted++; }      // a prefetch nobody used
        st.evictions++;
    }
    void pf_used(int s, u64& counter) {             // first use of the prefetched expert in slot s
        counter++;
        st.pf_rank_used[ram_pf_rank[(size_t)s]]++;
        ram_pf[(size_t)s] = 0;
    }
    void bad_scale(int g, size_t bad) {
        die("tier: expert %d (MoE ordinal %d, expert %d) has %zu MXFP4 scale byte(s) equal to 255 (2^128), which the CPU kernel "
            "cannot represent", g, g / n_exp, g % n_exp, bad);
    }

    // ------------------------------------------------------------------------------------------ asynchronous promotions
    // I/O thread: the work posted for one promotion.
    void promo_work(Promo* j) {
        if (j->work == 1) {
            j->up = j->bufA;
            slot_to_canonical(ram_ptr(j->ps), j->bufA);
        }
        else j->bad = canonical_to_slot(j->bufB, j->v, ram_ptr(j->ps), opt.miss_streaming);
        j->done.store(1, std::memory_order_release);
    }
    void promo_post(Promo* j, int work) {
        j->work = work;
        j->done.store(0, std::memory_order_relaxed);
        j->bad = 0;
        memset(&j->ov, 0, sizeof j->ov);
        if (!PostQueuedCompletionStatus(iocp, 0, KEY_PROMO, &j->ov)) promo_work(j);      // cannot post: do it here
    }
    // spin (with a yield) until the posted work is complete; only for drains and the rare settle in begin()
    static void promo_join(Promo* j) {
        for (int i = 0; !j->done.load(std::memory_order_acquire); i++) {
            if (i < 4096) _mm_pause(); else SwitchToThread();
        }
    }
    Promo* promo_alloc() {
        for (auto& j : promos) if (j->state == PR_FREE) return j.get();
        if ((int)promos.size() >= opt.promote_jobs) return nullptr;
        std::unique_ptr<Promo> j(new Promo);
        j->memA = gpu::alloc_pinned(rec + 3 * SECTOR);
        j->bufA = j->up = (u8*)(((uintptr_t)j->memA + SECTOR - 1) & ~(uintptr_t)(SECTOR - 1));
        j->bufB = nullptr;                    // allocated by the first promotion of this job that keeps its victim
        j->ev = gpu::event_create(false, false);
        promos.push_back(std::move(j));
        return promos.back().get();
    }
    // the hottest experts of the RAM and the coldest of the VRAM (scan.h)
    void scan_heat() { scan.run(heat.data(), benefit.empty() ? nullptr : benefit.data(), tier.data(), slot.data(), n_ord, n_exp, RAM, VRAM); }
    // Tiers::gate_wait. One expert of the RAM takes the pool about 34 us; an average over some 30 steps
    std::vector<f32> gate_ema;               // per ordinal: what one RAM expert less would have saved, us; < 0: never reported
    std::vector<f32> benefit;                // the factors of this promote_async (empty: by heat alone)
    void set_benefit() {
        benefit.clear();
        if (!opt.promote_benefit) return;
        f32 sum = 0;
        int m = 0;
        for (f32 x : gate_ema) if (x >= 0) { sum += x; m++; }
        if (!m) return;
        benefit.assign((size_t)n_ord, 1.0f);
        for (int o = 0; o < n_ord; o++)
            if (gate_ema[(size_t)o] >= 0) benefit[(size_t)o] = std::clamp((gate_ema[(size_t)o] + 2.0f) / (sum / (f32)m + 2.0f), 0.4f, 2.5f);
    }
    // the heat above which an expert may take the place of one with heat vh. Factors above 1 let more experts pass: a wider margin
    // keeps the number of promotions
    f32 promote_above(f32 vh) const { return opt.promote_ratio * vh + opt.promote_margin * (benefit.empty() ? 1.0f : 1.15f) * (f32)inc; }
    // after scan_heat(): the coldest VRAM resident (slot), -1 if every managed slot is empty
    int coldest_vram(f32* heat_out) const {
        const int g = scan.smallest(n_vram, [](int, int) { return true; });
        *heat_out = g < 0 ? 0.0f : scan.key(g);
        return g < 0 ? -1 : slot[(size_t)g];
    }
    // P leaves its RAM slot ps for the VRAM: prefetch bookkeeping as in rebalance()
    void promo_leave_ram(int p, int ps) {
        if (!ram_pf[(size_t)ps]) return;
        if (ram_pf[(size_t)ps] == PF_FRESH) { pf_fresh--; pf_live_remove(p); }
        pf_used(ps, st.pf_used_later);
    }
    // the victim's record is in its RAM slot: an ordinary resident (or, if the fast kernel cannot hold it, an SSD expert)
    void promo_demoted(Promo* j) {
        const int v = j->v, s = j->ps;
        if (j->bad && cpu.fast()) {               // as shrink_vram: a later routing dies as for any such expert
            tier[(size_t)v] = SSD;
            slot[(size_t)v] = -1;
            ram_owner[(size_t)s] = -1;
            ram_free.push_back(s);
        } else {
            tier[(size_t)v] = RAM;
            slot[(size_t)v] = s;
            ram_pf[(size_t)s] = 0;
        }
        promo_busy--;
        j->state = PR_FREE;
    }
    // Moves issued / converting promotions forward. block: wait for them (drain, settle).
    bool hold_promoted = false;              // Tiers::hold_promoted
    std::vector<int> unturned;               // slots filled on the promotion stream: their second matrix is not by columns yet
    // turns them, when there are at least `least`, and those written on the default stream (gpu::slab_turn); false: nothing queued
    bool turn_filled(int least) {
        int n = 0;
        if ((int)unturned.size() >= least) {
            size_t k = 0;                                 // (without an owner: given up, or the next copy into it is on its way)
            for (int s : unturned) if (s < n_vram && vram_owner[(size_t)s] >= 0) unturned[k++] = s;
            gpu::slab_turn(slab, unturned.data(), (int)k);
            n = (int)k;
            unturned.clear();
        }
        return gpu::slab_turn(slab, least) + n > 0;
    }
    // swap: also those held back (Tiers::swap_promoted)
    void promo_poll(bool block, bool swap = false) {
        for (auto& jp : promos) {
            Promo* j = jp.get();
            if (j->state == PR_COPY && hold_promoted && !block && !swap) continue;
            if (j->state == PR_COPY) {                    // promote_stream: P moves in once its copy is seen complete
                if (block) gpu::event_wait(j->ev);
                else if (!gpu::event_done(j->ev)) continue;
                const int p = j->p, ps = j->ps;
                promo_leave_ram(p, ps);
                ram_prot[(size_t)ps] = 0;
                ram_pf[(size_t)ps] = 0;
                ram_owner[(size_t)ps] = -1;
                ram_free.push_back(ps);
                promo_busy--;
                tier[(size_t)p] = VRAM; slot[(size_t)p] = j->vs; vram_owner[(size_t)j->vs] = p;
                unturned.push_back(j->vs);
                j->state = PR_FREE;
                continue;
            }
            if (j->state == PR_ISSUED) {
                if (block) gpu::event_wait(j->ev);
                else if (!gpu::event_done(j->ev)) continue;
                if (j->v < 0) { j->state = PR_FREE; continue; }      // nothing comes back: the buffers are free again
                j->state = PR_CONVERT;
                j->posted = true;
                promo_post(j, 2);
            }
            if (j->state == PR_CONVERT) {
                if (block) promo_join(j);
                else if (!j->done.load(std::memory_order_acquire)) continue;
                promo_demoted(j);
            }
        }
    }
    // begin() routes an expert that is still demoting: finish its way into RAM now (it is the coldest VRAM expert of an
    // earlier token, so this is rare)
    void promo_settle(int g) {
        const i64 t0 = qpc();
        for (auto& jp : promos) {
            Promo* j = jp.get();
            if ((j->state != PR_ISSUED && j->state != PR_CONVERT) || j->v != g) continue;
            if (j->state == PR_ISSUED) {
                gpu::event_wait(j->ev);            // the copies were queued between earlier tokens: long complete
                j->bad = canonical_to_slot(j->bufB, j->v, ram_ptr(j->ps), false);     // here: it is evaluated right after
                j->state = PR_CONVERT;
                j->done.store(1, std::memory_order_release);
            } else promo_join(j);
            promo_demoted(j);
            st.promo_settled++;
            st.ms_promo_settle += ticks_ms(qpc() - t0);
            return;
        }
        die("tier: internal error: expert %d is demoting but no promotion holds it", g);
    }
    void promo_cancel(Promo* j) {
        if (j->fill) {                                        // an SSD fill holds no RAM slot
            if (tier[(size_t)j->p] == T_FILLING) tier[(size_t)j->p] = SSD;
            j->fill = false;
            j->state = PR_FREE;
            st.fill_cancelled++;
            return;
        }
        ram_prot[(size_t)j->ps] = 0;
        promo_busy--;
        j->state = PR_FREE;
        st.promo_cancelled++;
    }
    // one routed use of global expert g by the current conversation (placement statistic)
    void conv_use(size_t g) {
        if (!conv_open) { conv_open = true; n_conv++; }
        if (!conv_seen[g]) { conv_seen[g] = 1; conv[g]++; }
    }
};

// ====================================================================================================================
Tiers::Tiers(const Checkpoint& ck, gpu::ExpertSlab* slab, CpuExperts& cpu, const TierOptions& opt) : im(new Impl(ck, cpu)) {
    Impl& I = *im;
    I.opt = opt;
    I.slab = slab;
    const ModelConfig& c = I.cfg;
    I.n_exp = c.n_experts;
    I.top_k = c.top_k;
    if (opt.max_rows < 1 || opt.max_rows > 8) die("Tiers: max_rows = %d (1 .. 8)", opt.max_rows);
    I.step_k = I.top_k * opt.max_rows;
    I.latent = c.latent;
    I.n_ord_all = c.n_moe + (c.has_mtp ? 1 : 0);
    I.n_ord = opt.n_moe > 0 ? opt.n_moe : c.n_moe;
    if (I.n_ord < 1 || I.n_ord > I.n_ord_all) die("Tiers: n_moe = %d out of range [1, %d]", I.n_ord, I.n_ord_all);
    if (I.n_exp < 1 || I.top_k < 1) die("Tiers: the model has no routed experts");
    I.n = I.n_ord * I.n_exp;
    I.gate_ema.assign((size_t)I.n_ord, -1.0f);
    I.rec = expert_bytes(c);
    if (cpu.record_bytes() != I.rec || cpu.latent() != c.latent || cpu.hidden() != c.exp_hidden)
        die("Tiers: the CpuExperts object was built for other dimensions (record %zu bytes, checkpoint %zu)", cpu.record_bytes(), I.rec);
    I.stride = (I.rec + 63) & ~(size_t)63;
    if (opt.io_threads < 1 || opt.io_threads > 64) die("Tiers: io_threads = %d out of range [1, 64]", opt.io_threads);
    if (opt.load_inflight < 1 || opt.load_inflight > 256) die("Tiers: load_inflight = %d out of range [1, 256]", opt.load_inflight);
    if (!(opt.half_life_tokens > 0)) die("Tiers: half_life_tokens must be > 0");
    if (opt.prefetch_inflight < 1 || opt.prefetch_inflight > 8) die("Tiers: prefetch_inflight = %d out of range [1, 8]", opt.prefetch_inflight);
    if (opt.prefetch_queue < 1 || opt.prefetch_queue > 256) die("Tiers: prefetch_queue = %d out of range [1, 256]", opt.prefetch_queue);
    if (opt.miss_split < 1 || opt.miss_split > MAX_SPLIT) die("Tiers: miss_split = %d out of range [1, %d]", opt.miss_split, MAX_SPLIT);
    if (opt.expfile_spot < 0 || opt.expfile_spot > 1000) die("Tiers: expfile_spot = %d out of range [0, 1000]", opt.expfile_spot);

    // ---- VRAM tier
    I.n_vram = slab ? opt.vram_slots : 0;
    if (opt.vram_slots < 0) die("Tiers: vram_slots = %d", opt.vram_slots);
    if (I.n_vram > 0) {
        if (gpu::slab_record_bytes(slab) != I.rec) die("Tiers: the slab holds records of %zu bytes, the checkpoint has %zu", gpu::slab_record_bytes(slab), I.rec);
        if (I.n_vram > gpu::slab_slots(slab)) die("Tiers: vram_slots = %d exceeds the slab (%d slots)", I.n_vram, gpu::slab_slots(slab));
        if (gpu::slab_top_k(slab) < I.top_k) die("Tiers: the slab was created for top_k = %d, the model routes %d", gpu::slab_top_k(slab), I.top_k);
    }
    I.vram_owner.assign((size_t)I.n_vram, -1);
    for (int s = I.n_vram - 1; s >= 0; s--) I.vram_free.push_back(s);

    // ---- expert locations + checkpoint identity
    I.loc.reserve((size_t)I.n);
    u64 id = 0xCBF29CE484222325ull;
    id = fnv(id, (u64)ck.n_shards());
    for (int s = 0; s < ck.n_shards(); s++) id = fnv(id, ck.shard_size(s));
    id = fnv(id, (u64)c.n_experts); id = fnv(id, (u64)c.latent); id = fnv(id, (u64)c.exp_hidden); id = fnv(id, (u64)I.n_ord_all);
    for (int o = 0; o < I.n_ord; o++) {
        std::vector<ExpertLoc> l = expert_locs(ck, o);
        if ((int)l.size() != I.n_exp) die("Tiers: expert_locs returned %zu entries, expected %d", l.size(), I.n_exp);
        for (const ExpertLoc& x : l) {
            if (x.shard < 0 || x.shard >= ck.n_shards() || x.offset + I.rec > ck.shard_size(x.shard))
                die("Tiers: expert byte range outside its shard (shard %d, offset %llu)", x.shard, (unsigned long long)x.offset);
            if (o == 0) { id = fnv(id, (u64)x.shard); id = fnv(id, x.offset); }
            I.loc.push_back(x);
        }
    }
    I.ident = id;

    // ---- the expert-record file (docs/EXPFILE.md). Opened before the arena: with the file the arena stride is the
    // record rounded up to a sector, so that a record is read straight into its slot (Nano: 3,342,336 = 816 sectors, the
    // same stride as without). Never fatal: any refusal leaves the file closed and the shards are read as before.
    if (!opt.expfile_path.empty()) {
        I.xf_path = opt.expfile_path;
        std::string why;
        Timer xt;
        // the identity WITH its content part (three experts of ordinal 0, read from the shards), computed by the
        // replica in expfile.cpp; its layout part must be the one computed just above
        const expfile::Identity xi = expfile::checkpoint_identity(ck);
        if (xi.layout != I.ident) why = "internal: the identity replica of expfile.cpp differs from the tier manager's";
        else {
            I.ident = xi.full;
            I.content_done = true;
            expfile::Expect w;
            w.ident = I.ident;
            w.ident_has_content = true;
            w.n_ord = (u32)I.n_ord;
            w.n_experts = (u32)I.n_exp;
            w.latent = (u32)c.latent;
            w.hidden = (u32)c.exp_hidden;
            w.record_bytes = I.rec;
            w.layout_version = expfile::RECORD_LAYOUT_VERSION;
            w.layout_probe = expfile::layout_probe(cpu);
            const u64 seed = opt.expfile_spot_seed ? opt.expfile_spot_seed : (u64)qpc();
            if (I.xf.open(opt.expfile_path, w, &why)) {
                if (I.xf.read_bytes() != ((I.rec + SECTOR - 1) & ~(SECTOR - 1))) why = "internal: unexpected record stride";
                else if (!I.xf.spot_check(opt.expfile_spot, seed, &why)) why = "spot check: " + why;
                if (!why.empty()) I.xf.close();
            }
        }
        if (I.xf.is_open()) {
            I.stride = (size_t)I.xf.read_bytes();
            I.xf_status = strf("expert file %s in use: %llu records (layout v%u, checkpoint identity %016llx), %d records checked (%.1f ms); "
                               "misses are read straight into the RAM arena", opt.expfile_path.c_str(), (unsigned long long)I.xf.header().n_records,
                               I.xf.header().layout_version, (unsigned long long)I.ident, opt.expfile_spot + 2, xt.ms());
        } else
            I.xf_status = strf("expert file %s not used: %s; experts are read from the checkpoint shards", opt.expfile_path.c_str(), why.c_str());
    }
    // ---- the compact file (tier.h "COMPACT ARENA"): opened before the arena, whose stride it decides. Never fatal: any
    // refusal leaves the arena raw, i.e. the engine exactly as without it.
    if (!opt.expfile2_path.empty()) {
        I.xf2_path = opt.expfile2_path;
        std::string why;
        Timer xt;
        size_t slot2 = 0;
        if (!cpu.fast()) why = "compact records need the fast CPU kernel (Nano dimensions, AVX-512 VBMI / VNNI)";
        else if (!cpu.avx512()) why = strf("compact records need the AVX-512 CPU kernel (VBMI / VNNI); this run uses the %s kernel", cpu.kernel_name());
        else if (I.rec != cx::RAW_BYTES) why = "the checkpoint's expert records are not of the compact layout's size";
        else if (opt.expfile2_spot < 0 || opt.expfile2_spot > 1000) die("Tiers: expfile2_spot = %d out of range [0, 1000]", opt.expfile2_spot);
        else {
            if (!I.content_done) {                               // the identity WITH its content part, as for the version-1 file
                const expfile::Identity xi = expfile::checkpoint_identity(ck);
                if (xi.layout != I.ident) why = "internal: the identity replica of expfile.cpp differs from the tier manager's";
                else { I.ident = xi.full; I.content_done = true; }
            }
            if (why.empty()) {
                expfile2::Expect w;
                w.ident = I.ident;
                w.ident_has_content = true;
                w.n_ord = (u32)I.n_ord;
                w.n_experts = (u32)I.n_exp;
                w.latent = (u32)c.latent;
                w.hidden = (u32)c.exp_hidden;
                w.raw_record_bytes = I.rec;
                w.layout_version = cx::LAYOUT_VERSION;
                w.layout_probe = expfile2::compact_probe();
                const u64 seed = opt.expfile_spot_seed ? opt.expfile_spot_seed : (u64)qpc();
                if (I.xf2.open(opt.expfile2_path, w, &why)) {
                    for (int g = 0; g < I.n; g++) slot2 = std::max<size_t>(slot2, I.xf2.read_bytes(g));     // the managed ordinals' largest
                    FILE_STORAGE_INFO si;
                    if (!I.xf2.spot_check(opt.expfile2_spot, seed, &why)) why = "spot check: " + why;
                    else if (GetFileInformationByHandleEx((HANDLE)I.xf2.handle(), FileStorageInfo, &si, sizeof si) &&
                             (si.LogicalBytesPerSector == 0 || SECTOR % si.LogicalBytesPerSector != 0))
                        why = strf("its volume has %lu-byte logical sectors", si.LogicalBytesPerSector);
                    else if (slot2 == 0 || slot2 % SECTOR || slot2 > I.stage_one_bytes()) why = "internal: unexpected compact record size";
                    if (!why.empty()) I.xf2.close();
                }
            }
        }
        if (I.xf2.is_open()) {
            I.cx = true;
            I.stride = slot2;
            I.xf2_status = strf("compact file %s in use: the RAM arena holds compact records in slots of %zu bytes (raw %zu); %llu records "
                                "(layout v%u), %d checked (%.1f ms)", opt.expfile2_path.c_str(), slot2, I.rec,
                                (unsigned long long)I.xf2.header().n_records, (unsigned)I.xf2.header().layout_version, opt.expfile2_spot + 2, xt.ms());
        } else
            I.xf2_status = strf("compact file %s not used: %s; the RAM arena holds raw records", opt.expfile2_path.c_str(), why.c_str());
    }
    I.tier.assign((size_t)I.n, SSD);
    I.slot.assign((size_t)I.n, -1);
    I.total.assign((size_t)I.n_ord_all * I.n_exp, 0);
    I.conv.assign((size_t)I.n_ord_all * I.n_exp, 0);
    I.conv_seen.assign((size_t)I.n, 0);
    I.heat.assign((size_t)I.n, 0.0f);
    I.use.assign((size_t)I.n, 0.0f);
    I.prior.held.assign((size_t)I.n, 0.0f);
    I.prior.start.assign((size_t)I.n, 0);
    I.growth = std::pow(2.0, 1.0 / (opt.half_life_tokens * (double)I.n_ord));

    // ---- RAM arena
    size_t ram = opt.ram_bytes;
    I.n_ram = (int)std::min<size_t>(ram / I.stride, (size_t)I.n);
    if (I.n_ram < I.step_k)
        die("Tiers: ram_bytes = %zu holds %d record(s) of %zu bytes; at least top_k * rows = %d are required (a step may consist of misses only)",
            opt.ram_bytes, I.n_ram, I.stride, I.step_k);
    I.arena_bytes = (size_t)I.n_ram * I.stride;
    if (opt.ram_classes < 1 || opt.ram_classes > 16) die("Tiers: ram_classes = %d out of range [1, 16]", opt.ram_classes);
    if (opt.promote_jobs < 1 || opt.promote_jobs > 256) die("Tiers: promote_jobs = %d out of range [1, 256]", opt.promote_jobs);
    const bool early = opt.ram_classes > 1 && I.cx;       // make_classes looks at the usage history (the identity is complete: the compact file needed it)
    if (early) I.load_usage();
    for (int tries = 0;; tries++) {
        const int one = I.n_ram;
        I.make_classes(opt.ram_classes, ram);
        if (opt.verbose && !I.gcls.empty()) {
            std::string l;
            for (size_t k = 0; k < I.csize.size(); k++)
                l += strf("%s%d of %zu", k ? ", " : "", (int)std::count(I.scls.begin(), I.scls.end(), (u8)k), I.csize[k]);
            fprintf(stderr, "tiers: RAM arena in %zu slot sizes: %d records instead of %d (%s bytes)\n", I.csize.size(), I.n_ram, one, l.c_str());
        }
        DWORD e = ERROR_COMMITMENT_LIMIT;
        if (!opt.debug_commit_limit || I.arena_bytes <= opt.debug_commit_limit) {
            I.arena = (u8*)VirtualAlloc(nullptr, I.arena_bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
            e = GetLastError();
        }
        if (I.arena) {
            if (tries) fprintf(stderr, "warning: Windows gives this program less memory than there is free RAM: %.1f GB for the experts in RAM instead of %.1f GB, answers are slower. The page file "
                                       "is off or too small: let Windows manage its size, or set at least 16 GB\n", (double)I.arena_bytes / 1073741824.0, (double)opt.ram_bytes / 1073741824.0);
            break;
        }
        // RAM + page file, less what every program has reserved (this one's VRAM counts too), may be less than the free RAM:
        // 4 GB of it are left for the rest of the engine, then an eighth less each time
        MEMORYSTATUSEX ms;
        ms.dwLength = sizeof ms;
        const u64 left = GlobalMemoryStatusEx(&ms) ? ms.ullAvailPageFile : 0, keep = 4ull << 30;
        size_t next = I.arena_bytes / 8 * 7;
        if (!opt.debug_commit_limit && left > keep) next = std::min<size_t>(next, (size_t)(left - keep));
        if ((e != ERROR_COMMITMENT_LIMIT && e != ERROR_NOT_ENOUGH_MEMORY) || next / I.stride < (size_t)I.step_k || (!opt.debug_commit_limit && left <= keep))
            die("Tiers: cannot allocate the RAM arena (%.2f GB, error %lu): Windows can give all programs together only %.1f GB more. Turn the page file on "
                "(at least 16 GB), close programs, or give a smaller --ram-gb", (double)I.arena_bytes / 1073741824.0, e, (double)left / 1073741824.0);
        ram = next;
        I.csize.clear(); I.gcls.clear(); I.scls.clear(); I.soff.clear();
        I.n_ram = (int)(ram / I.stride);
        I.arena_bytes = (size_t)I.n_ram * I.stride;
    }
    I.ram_owner.assign((size_t)I.n_ram, -1);
    I.ram_pin.assign((size_t)I.n_ram, 0);
    I.ram_pf.assign((size_t)I.n_ram, 0);
    I.ram_pf_rank.assign((size_t)I.n_ram, 0);
    I.ram_prot.assign((size_t)I.n_ram, 0);
    for (int s = I.n_ram - 1; s >= 0; s--) I.ram_free.push_back(s);

    // ---- staging buffers + requests (a step may need top_k requests while prefetch_inflight speculative ones are allocated)
    // and as many more for each further row: what is left beyond a step of only misses is what refill_vram may have in flight
    const int nreq = std::max(opt.load_inflight, I.top_k + opt.prefetch_inflight) + (I.step_k - I.top_k);
    I.stage_one = I.stage_one_bytes();      // holds a raw record read from a shard (with its skew), a version-1 or a compact record
    I.stage_total = I.stage_one * (size_t)nreq;
    I.stage_mem = (u8*)VirtualAlloc(nullptr, I.stage_total, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!I.stage_mem) die("Tiers: cannot allocate the staging buffers (%zu bytes, error %lu)", I.stage_total, GetLastError());
    I.reqs.resize((size_t)nreq);
    for (int i = nreq - 1; i >= 0; i--) {
        I.reqs[(size_t)i].stage = I.stage_mem + (size_t)i * I.stage_one;
        I.req_free.push_back(i);
    }
    I.pin_memory();
    if ((int)I.ram_owner.size() != I.n_ram) {              // the arena was reduced to what could be pinned
        I.ram_owner.assign((size_t)I.n_ram, -1);
        I.ram_pin.assign((size_t)I.n_ram, 0);
        I.ram_pf.assign((size_t)I.n_ram, 0);
        I.ram_pf_rank.assign((size_t)I.n_ram, 0);
        I.ram_prot.assign((size_t)I.n_ram, 0);
        I.ram_free.clear();
        for (int s = I.n_ram - 1; s >= 0; s--) I.ram_free.push_back(s);
    }
    I.ztmp.resize((size_t)I.latent);

    // ---- unbuffered handles, completion port, I/O threads
    I.iocp = CreateIoCompletionPort(INVALID_HANDLE_VALUE, nullptr, 0, (DWORD)opt.io_threads);
    if (!I.iocp) die("Tiers: CreateIoCompletionPort failed (error %lu)", GetLastError());
    I.ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!I.ev) die("Tiers: CreateEvent failed (error %lu)", GetLastError());
    for (int s = 0; s < ck.n_shards(); s++) {
        const std::string& path = ck.shard_path(s);
        HANDLE h = CreateFileW(widen(path).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                               FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
        if (h == INVALID_HANDLE_VALUE) die("Tiers: cannot open %s for unbuffered reads (error %lu)", path.c_str(), GetLastError());
        FILE_STORAGE_INFO si;
        if (GetFileInformationByHandleEx(h, FileStorageInfo, &si, sizeof si)) {
            if (si.LogicalBytesPerSector == 0 || SECTOR % si.LogicalBytesPerSector != 0)
                die("Tiers: %s lives on a volume with %lu-byte logical sectors; unbuffered reads are issued in units of %llu bytes", path.c_str(),
                    si.LogicalBytesPerSector, (unsigned long long)SECTOR);
        } else if (opt.verbose) fprintf(stderr, "tiers: warning: cannot query the sector size of %s (error %lu); assuming it divides 4096\n", path.c_str(), GetLastError());
        if (!CreateIoCompletionPort(h, I.iocp, KEY_IO, 0)) die("Tiers: cannot bind %s to the completion port (error %lu)", path.c_str(), GetLastError());
        I.files.push_back(h);
    }
    if (I.xf.is_open()) {                                      // the file's volume: the same rule as for the shards
        FILE_STORAGE_INFO si;
        if (GetFileInformationByHandleEx((HANDLE)I.xf.handle(), FileStorageInfo, &si, sizeof si) &&
            (si.LogicalBytesPerSector == 0 || SECTOR % si.LogicalBytesPerSector != 0)) {
            I.xf_status = strf("expert file %s not used: its volume has %lu-byte logical sectors; experts are read from the checkpoint shards",
                               opt.expfile_path.c_str(), si.LogicalBytesPerSector);
            I.xf.close();
        }
    }
    if (I.xf.is_open() && !CreateIoCompletionPort((HANDLE)I.xf.handle(), I.iocp, KEY_IO, 0)) {
        I.xf_status = strf("expert file %s not used: cannot bind it to the completion port (error %lu); experts are read from the checkpoint "
                           "shards", opt.expfile_path.c_str(), GetLastError());
        I.xf.close();
    }
    if (I.xf2.is_open() && !CreateIoCompletionPort((HANDLE)I.xf2.handle(), I.iocp, KEY_IO, 0)) {
        // the arena is compact already: its records then come from the version-1 file or the shards, encoded on the I/O threads
        I.xf2_status = strf("compact file %s not used: cannot bind it to the completion port (error %lu); the arena's compact records are "
                            "encoded from the version-1 file or the checkpoint shards", opt.expfile2_path.c_str(), GetLastError());
        I.xf2.close();
    }
    I.pf_inflight_built = opt.prefetch_inflight;
    set_prefetch_low_prio(opt.prefetch_low_prio);
    set_miss_ring(opt.miss_ring);
    set_promote_stream(opt.promote_stream);
    if (opt.verbose && !I.xf_status.empty()) fprintf(stderr, "tiers: %s\n", I.xf_status.c_str());
    if (opt.verbose && !I.xf2_status.empty()) fprintf(stderr, "tiers: %s\n", I.xf2_status.c_str());
    for (int t = 0; t < opt.io_threads; t++) I.threads.emplace_back([this] { im->worker(); });

    // ---- usage statistics (needs the I/O path: the identity of the checkpoint includes a content hash)
    if (!opt.usage_path.empty() || !opt.topics_path.empty()) {
        if (!I.content_done) I.add_content_identity();       // else computed with the expert file's identity
        I.content_done = true;
        if (!early) I.load_usage();
    }
    if (!opt.topics_path.empty()) {
        const std::string s = open_topics(opt.topics_path);
        if (!I.topic) fprintf(stderr, "warning: %s\n", s.c_str());
        else if (opt.verbose) fprintf(stderr, "tiers: %s\n", s.c_str());
    }
    std::copy(I.total.begin(), I.total.begin() + I.n, I.prior.start.begin());
}

Tiers::~Tiers() {
    Impl& I = *im;
    I.cpu.warm_quiesce();
    if (!I.promos.empty()) {             // outstanding promotions: their copies / conversions use the buffers freed below
        promote_drain();
        for (auto& j : I.promos) {
            gpu::free_pinned(j->memA);
            gpu::free_pinned(j->bufB);
            gpu::event_destroy(j->ev);
        }
        I.promos.clear();
    }
    I.specq.clear();                     // predictions whose read never started
    if (Req* a = I.armed.exchange(nullptr)) I.release(a);
    while (I.inflight > 0) {             // drain everything in flight, speculative or not
        Req* l = I.done.exchange(nullptr, std::memory_order_acquire);
        if (!l && I.ready) { l = I.ready; I.ready = nullptr; }
        if (!l && I.ring_out > 0) { I.ring_drain(); l = I.done.exchange(nullptr, std::memory_order_acquire); }
        if (!l) { WaitForSingleObject(I.ev, 50); continue; }
        for (Req* q = l; q;) { Req* nx = q->next; I.release(q); q = nx; }
    }
    for (size_t t = 0; t < I.threads.size(); t++) PostQueuedCompletionStatus(I.iocp, 0, KEY_QUIT, nullptr);
    for (auto& t : I.threads) t.join();
    I.ring_close();                      // before the arena it has registered
    if (I.pstream) gpu::stream_destroy(I.pstream);
    if (I.pstream_ev) gpu::event_destroy(I.pstream_ev);
    for (HANDLE h : I.files) CloseHandle(h);
    if (I.low_xf) CloseHandle(I.low_xf);
    if (I.low_xf2) CloseHandle(I.low_xf2);
    if (I.iocp) CloseHandle(I.iocp);
    if (I.ev) CloseHandle(I.ev);
    if (I.arena) VirtualFree(I.arena, 0, MEM_RELEASE);
    if (I.stage_mem) VirtualFree(I.stage_mem, 0, MEM_RELEASE);
    if (I.ws_changed) SetProcessWorkingSetSize(GetCurrentProcess(), I.ws_min0, I.ws_max0);
    for (u8* p : I.scratch) if (p) aligned_free(p);
    for (auto& j : I.vjobs) aligned_free(j->buf);       // every job completed inside shrink_vram
    delete im;
}

// ====================================================================================================================
void Tiers::load_initial() {
    Impl& I = *im;
    if (I.loaded) die("Tiers::load_initial called twice");
    if (I.began || I.pf_any) die("Tiers::load_initial must be called before the first begin() / prefetch()");
    I.loaded = true;

    std::vector<int> order = I.usage_order();
    if (I.topic && !I.n_conv && std::all_of(I.total.begin(), I.total.end(), [](u64 x) { return x == 0; })) {
        // no usage history at all: the experts that the texts of the library use most, on average
        const topics::Model& m = I.topic->model();
        const std::vector<f32> p = m.predict(m.weights(std::vector<u32>((size_t)I.n, 0)));
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return p[(size_t)a] > p[(size_t)b]; });
        if (I.opt.verbose) fprintf(stderr, "tiers: no usage history: initial placement from the library of routings\n");
    }
    I.prior0.resize((size_t)I.n);
    for (int i = 0; i < I.n; i++) I.prior0[(size_t)order[(size_t)i]] = (f32)(0.5 * (1.0 - (double)i / (double)I.n));
    I.prior.scale = I.inc;
    I.prior.put(I.use, I.prior0);
    struct Target { int g, kind, slot; };
    std::vector<Target> tg;
    const int nv = std::min(I.n_vram, I.n);
    int nr = std::min(I.n_ram, I.n - nv);
    for (int i = 0; i < nv; i++) tg.push_back({order[(size_t)i], K_RAW, i});
    I.ram_free.clear();
    for (int s = I.n_ram - 1; s >= 0; s--) I.ram_free.push_back(s);
    if (I.gcls.empty()) {
        for (int i = 0; i < nr; i++) tg.push_back({order[(size_t)(nv + i)], K_RAM, i});
        I.ram_free.resize((size_t)(I.n_ram - nr));
    } else {
        // in rank order, each into the smallest slot size with a free slot that takes it; without one it stays on the SSD
        const int K = (int)I.csize.size();
        std::vector<int> nxt((size_t)K, 0), end((size_t)K, 0);
        for (int s = 0; s < I.n_ram; s++) end[I.scls[(size_t)s]]++;
        for (int k = 0, b = 0; k < K; k++) { nxt[(size_t)k] = b; b += end[(size_t)k]; end[(size_t)k] = b; }
        std::vector<u8> taken((size_t)I.n_ram, 0);
        nr = 0;
        for (int i = nv; i < I.n && nr < I.n_ram; i++) {
            const int g = order[(size_t)i];
            for (int k = I.gcls[(size_t)g]; k >= 0; k--)
                if (nxt[(size_t)k] < end[(size_t)k]) {
                    const int s = nxt[(size_t)k]++;
                    taken[(size_t)s] = 1;
                    tg.push_back({g, K_RAM, s});
                    nr++;
                    break;
                }
        }
        I.ram_free.clear();
        for (int s = I.n_ram - 1; s >= 0; s--) if (!taken[(size_t)s]) I.ram_free.push_back(s);
    }
    // with the expert file, its targets (all RAM targets; the VRAM ones too with expfile_vram) are read in file order
    // (ascending g); shard targets in shard order. Requests alternate between the two lists in proportion to their sizes.
    const bool xf_on = I.xf_active(), xf2_on = I.cx && I.xf2_active();
    // a target read from one of the files (the compact file for the RAM targets of a compact arena, else the version-1 file;
    // the VRAM targets from the version-1 file, else the compact file)
    auto from_xf = [&](const Target& t) { return t.kind == K_RAM ? (xf_on || xf2_on) : (I.opt.expfile_vram && (xf_on || I.xf2_active())); };
    std::sort(tg.begin(), tg.end(), [&](const Target& a, const Target& b) {
        const bool fa = from_xf(a), fb = from_xf(b);
        if (fa != fb) return fa;
        if (fa) return a.g < b.g;
        const ExpertLoc& x = I.loc[(size_t)a.g];
        const ExpertLoc& y = I.loc[(size_t)b.g];
        return x.shard != y.shard ? x.shard < y.shard : x.offset < y.offset;
    });
    {
        size_t nf = 0;
        while (nf < tg.size() && from_xf(tg[nf])) nf++;
        if (nf > 0 && nf < tg.size()) {                      // merge: file and shard reads proceed side by side
            std::vector<Target> m;
            m.reserve(tg.size());
            size_t i = 0, j = nf;
            while (i < nf || j < tg.size()) {
                // take from the list that is behind its share
                if (j >= tg.size() || (i < nf && (double)i * (double)(tg.size() - nf) <= (double)(j - nf) * (double)nf)) m.push_back(tg[i++]);
                else m.push_back(tg[j++]);
            }
            tg.swap(m);
        }
    }
    const bool need_cbuf = (xf_on || I.xf2_active()) && I.opt.expfile_vram && nv > 0;
    if (need_cbuf) {
        I.cbuf_mem = (u8*)VirtualAlloc(nullptr, I.reqs.size() * I.rec, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        if (!I.cbuf_mem) die("Tiers::load_initial: cannot allocate %zu bytes of conversion buffers", I.reqs.size() * I.rec);
    }
    I.in_load = true;
    I.vram_free.clear();
    for (int s = I.n_vram - 1; s >= nv; s--) I.vram_free.push_back(s);

    const int window = std::min(I.opt.load_inflight, (int)I.reqs.size());
    const size_t total = tg.size();
    size_t next = 0, finished = 0;
    u64 bytes = 0;
    const double wait0 = I.st.ms_wait;
    Timer tm;
    double last_print = 0;
    while (finished < total) {
        while (I.inflight < window && next < total) {
            const Target& t = tg[next];
            Req* q = I.alloc_req(t.g, t.kind, t.slot, (int)next, true, t.kind == K_RAM || I.opt.expfile_vram);
            if ((q->xf || q->x2) && q->kind == K_RAW) q->cbuf = I.cbuf_mem + (size_t)(q - I.reqs.data()) * I.rec;
            I.start_real(q);
            next++;
        }
        for (Req* q = I.wait_done(); q;) {
            Req* nx = q->next;
            const int g = q->g;
            if (q->xf) I.st.load_xf++;
            if (q->x2) I.st.load_xf2++;
            if (q->kind == K_RAW) {
                gpu::slab_upload(I.slab, q->slot, q->canon);
                I.tier[(size_t)g] = VRAM;
                I.vram_owner[(size_t)q->slot] = g;
            } else {
                if (q->bad && I.cpu.fast()) I.bad_scale(g, q->bad);
                I.tier[(size_t)g] = RAM;
                I.ram_owner[(size_t)q->slot] = g;
            }
            I.slot[(size_t)g] = q->slot;
            bytes += q->len;
            I.release(q);
            finished++;
            q = nx;
        }
        if (I.opt.verbose && (tm.sec() - last_print > 0.25 || finished == total)) {
            last_print = tm.sec();
            fprintf(stderr, "\rtiers: loading experts %zu/%zu  %.2f GB  %.0f MB/s   ", finished, total, (double)bytes / 1073741824.0,
                    (double)bytes / 1048576.0 / std::max(1e-9, tm.sec()));
            fflush(stderr);
        }
    }
    I.st.ms_load = tm.ms();
    I.st.load_experts = total;
    I.st.load_bytes = bytes;
    I.st.ms_wait = wait0;
    I.in_load = false;
    if (I.slab) gpu::slab_turn(I.slab);
    if (I.cbuf_mem) { VirtualFree(I.cbuf_mem, 0, MEM_RELEASE); I.cbuf_mem = nullptr; }
    if (I.opt.verbose)
        fprintf(stderr, "\rtiers: %d experts in VRAM, %d in RAM (%s%s), %d on SSD; %.2f GB read in %.2f s (%.0f MB/s; %llu from the expert file, %llu from "
                        "the compact file)%s\n", nv, nr, I.locked ? "pinned" : "pageable", I.cx ? ", compact records" : "", I.n - nv - nr,
                (double)bytes / 1073741824.0, tm.sec(), (double)bytes / 1048576.0 / std::max(1e-9, tm.sec()), (unsigned long long)I.st.load_xf,
                (unsigned long long)I.st.load_xf2,
                I.usage_ok ? (I.conv_placed ? strf(", placement from the usage file (v%u) by conversations (%llu recorded), then uses", I.usage_version,
                                                         (unsigned long long)I.n_conv).c_str()
                                                  : strf(", placement from the usage file (v%u) by uses", I.usage_version).c_str()) : "");
}

// ====================================================================================================================
void Tiers::begin(int moe_ord, const int* ids, const f32* weights, int k, std::vector<int>& gpu_slots, std::vector<f32>& gpu_weights) {
    begin_impl(moe_ord, ids, weights, k, gpu_slots, &gpu_weights, nullptr);
}

void Tiers::begin_ranked(int moe_ord, const int* ids, int k, std::vector<int>& gpu_slots, std::vector<int>& gpu_ranks) {
    gpu_ranks.clear();
    im->ones.assign((size_t)std::max(k, 1), 1.0f);
    begin_impl(moe_ord, ids, im->ones.data(), k, gpu_slots, nullptr, &gpu_ranks);
}

int Tiers::max_rows() const { return im->opt.max_rows; }

void Tiers::begin_pair(int moe_ord, const int* ids, int k, std::vector<int>& gpu_slots, std::vector<int>& gpu_ranks) {
    if (im->opt.max_rows < 2) die("Tiers::begin_pair: built for one row (TierOptions::max_rows)");
    if (k < 1) die("Tiers::begin_pair: k = %d", k);
    gpu_ranks.clear();
    im->ones.assign(1, 1.0f);
    begin_impl(moe_ord, ids, im->ones.data(), k, gpu_slots, nullptr, &gpu_ranks, 2);
}

void Tiers::begin_impl(int moe_ord, const int* ids, const f32* weights, int k, std::vector<int>& gpu_slots, std::vector<f32>* gpu_weights_p,
                       std::vector<int>* gpu_ranks, int rows) {
    Impl& I = *im;
    std::vector<f32> wdummy;
    std::vector<f32>& gpu_weights = gpu_weights_p ? *gpu_weights_p : wdummy;
    const i64 t0 = qpc();
    if (I.pending) die("Tiers::begin: the previous step still has CPU work pending (call finish())");
    if (rows == 1 && I.pair_undo) die("Tiers::begin: a two-row token is undecided (pair_done)");
    if (moe_ord < 0 || moe_ord >= I.n_ord) die("Tiers::begin: MoE ordinal %d is not managed (0..%d)", moe_ord, I.n_ord - 1);
    if (k < 0 || k > I.top_k * I.rows) die("Tiers::begin: k = %d out of range [0, %d]", k, I.top_k * I.rows);
    if (k > 0 && (!ids || !weights)) die("Tiers::begin: null ids / weights");
    gpu_slots.clear();
    gpu_weights.clear();
    I.hits.clear();
    I.miss.clear();
    I.dups.clear();
    I.ranked = gpu_ranks != nullptr;
    I.pair = rows == 2;
    I.row_k = k;
    I.collect();                                            // speculative reads that have completed are RAM residents now
    if (I.promo_busy > 0) {                                 // asynchronous promotions: victims on their way back to RAM
        I.promo_poll(false);                                // (one event query per promotion whose copies are queued)
        for (int i = 0; i < rows * k; i++)
            if (ids[i] >= 0 && ids[i] < I.n_exp && I.tier[(size_t)moe_ord * I.n_exp + ids[i]] == T_DEMOTING)
                I.promo_settle(moe_ord * I.n_exp + ids[i]);
    }
    I.nstep++;
    if (++I.epoch == 0) {                                   // wrapped: no stale stamp may look current
        std::fill(I.ram_pin.begin(), I.ram_pin.end(), 0u);
        I.epoch = 1;
    }
    I.inc *= I.growth;
    if (I.inc > 1e12 && !I.pair_undo) I.renorm();
    const f32 finc = (f32)I.inc;
    I.st.steps++;
    if (I.warm_ord == moe_ord)
        for (int g : I.warm_g) {
            bool u = false;
            for (int i = 0; i < rows * k; i++) u |= ids[i] == g % I.n_exp;
            I.st.warm_used += u;
        }
    I.warm_g.clear();
    I.began = true;
    if (rows == 2) { I.pair_undo = true; I.pair_steps++; }
    I.prior.routed += (u64)(rows * k);
    for (int i = 0; i < rows * k; i++) {
        const int e = ids[i];
        if (e < 0 || e >= I.n_exp) die("Tiers::begin: expert id %d out of range [0, %d)", e, I.n_exp);
        const size_t g = (size_t)moe_ord * I.n_exp + e;
        const f32 w = rows == 1 ? weights[i] : 1.0f;
        if (i >= k) I.undo.push_back({g, I.heat[g], I.use[g], I.conv_seen[g] == 0});      // row 1: until pair_done()
        I.total[g]++;
        I.heat[g] += finc;
        I.use[g] += finc;
        I.conv_use(g);
        switch (I.tier[g]) {
        case VRAM:
            gpu_slots.push_back(I.slot[g]);
            gpu_weights.push_back(w);
            if (gpu_ranks) gpu_ranks->push_back(i);
            I.st.hits_vram++;
            break;
        case RAM: {
            const int s = I.slot[g];
            Impl::Hit* both = nullptr;                      // row 0 uses it too: one evaluation for both rows
            if (i >= k && I.ram_pin[(size_t)s] == I.epoch)
                for (Impl::Hit& h : I.hits) if (h.slot == s && h.rank < k && h.rank2 < 0) both = &h;
            if (both) both->rank2 = i;
            else I.hits.push_back({s, w, i});
            I.ram_pin[(size_t)s] = I.epoch;
            I.st.hits_ram++;
            if (I.ram_pf[(size_t)s] == PF_FRESH) {          // predicted, read complete: an ordinary resident from now on
                I.pf_fresh--;
                I.pf_live_remove((int)g);
                I.pf_used(s, I.st.pf_used_ready);
                I.st.row1_loads += rows == 2 && i >= k;
            } else if (I.ram_pf[(size_t)s] == PF_STALE) I.pf_used(s, I.st.pf_used_later);
            break;
        }
        case T_LOADING:                                     // duplicate of a miss of this step: one read, summed weight
            for (size_t mi = 0; mi < I.miss.size(); mi++)
                if (I.miss[mi].g == (int)g) {
                    if (i >= k && I.miss[mi].rank < k && I.miss[mi].rank2 < 0) { I.miss[mi].rank2 = i; break; }
                    if (gpu_ranks) { I.dups.push_back({i, (int)mi}); break; }      // ranked: its own row, copied in finish_y
                    I.miss[mi].w += w;
                }
            I.st.hits_ram++;
            break;
        case T_PREFETCH: {                                  // predicted, read still in flight: the step takes it over
            Req* q = I.find_spec((int)g);
            q->eng_spec = false;                            // collect() now hands it to finish() like a miss
            q->user = (int)I.miss.size();
            if (!q->expired) I.pf_live_remove((int)g);
            q->expired = false;
            if (q->back) I.back_out--; else I.spec_out--;
            I.real_out++;
            I.miss.push_back({(int)g, q->slot, w, i});
            I.st.row1_loads += rows == 2 && i >= k;
            I.tier[g] = T_LOADING;
            I.ram_pin[(size_t)q->slot] = I.epoch;
            if (I.disarm(q)) {                              // prepared but never started: an ordinary miss into its reserved slot
                I.st.misses++;
                I.st.pf_late++;
                I.st.bytes_read += q->len;
                I.start_real(q);
            } else {
                q->adopted = true;
                q->t_adopt = qpc();
                I.adopted_out++;
                I.st.pf_used_inflight++;
                if (q->back) { I.st.back_reads++; I.st.back_inflight++; break; }
                I.st.pf_reads++;
                I.st.pf_rank_reads[Impl::rank_bucket(q->rank)]++;
                I.st.pf_rank_used[Impl::rank_bucket(q->rank)]++;
                I.st.pf_bytes += q->len;
            }
            break;
        }
        default:
            I.miss.push_back({(int)g, -1, w, i});
            I.st.row1_loads += rows == 2 && i >= k;
            I.tier[g] = T_LOADING;
            I.st.misses++;
            break;
        }
    }
    // Predictions for this ordinal are settled now, and predictions older than one token are dropped: queued ones
    // leave the queue (routed -> it is a miss of this step, read below), loaded ones lose their protection.
    for (size_t i = 0; i < I.specq.size();) {
        const Impl::Spec& sp = I.specq[i];
        if (sp.target == moe_ord || I.nstep >= sp.expire) {
            if (I.tier[(size_t)sp.g] == T_LOADING) I.st.pf_late++; else I.st.pf_cancelled++;
            I.specq.erase(I.specq.begin() + (std::ptrdiff_t)i);
        } else i++;
    }
    for (size_t i = 0; i < I.pf_live.size();) {
        const Impl::Live L = I.pf_live[i];
        if (L.g / I.n_exp == moe_ord || I.nstep >= L.expire) {
            I.pf_live[i] = I.pf_live.back();
            I.pf_live.pop_back();
            I.expire(L.g);
        } else i++;
    }
    I.last_ord = moe_ord;
    I.step_missed = !I.miss.empty();
    int n_new = 0;
    for (const Impl::Miss& m : I.miss) n_new += m.slot < 0;
    if (n_new > 0) {
        std::vector<int> slots, gs;
        for (const Impl::Miss& m : I.miss) if (m.slot < 0) gs.push_back(m.g);
        I.take_ram_slots(gs, slots);
        // a miss that is the only one of its step while nothing else is in flight on the SSD ("alone"): statistics,
        // and with miss_split > 1 its read FROM THE EXPERT FILE is issued as that many concurrent pieces
        const bool alone = n_new == 1 && I.io_infl.load(std::memory_order_acquire) == 0;
        I.st.miss_steps++;
        bool ring_used = false;
        size_t j = 0;
        for (size_t i = 0; i < I.miss.size(); i++) {
            Impl::Miss& m = I.miss[i];
            if (m.slot >= 0) continue;                      // taken over from a prefetch: slot and read exist
            m.slot = slots[j++];
            I.ram_owner[(size_t)m.slot] = m.g;
            I.ram_pf[(size_t)m.slot] = 0;
            I.ram_pin[(size_t)m.slot] = I.epoch;
            Req* q = I.alloc_req(m.g, K_RAM, m.slot, (int)i, I.opt.miss_streaming);
            // only a read of the expert FILE is split: the same split of a shard read costs 2.2 ms instead of
            // 0.84 ms per lone miss (tier.h "SPLIT READS"), which made a run without the file 20 % slower
            q->alone = alone;
            if ((alone && (q->xf || q->x2 || I.opt.miss_split_shards)) || (I.opt.miss_split_all && q->x2)) q->nparts = I.opt.miss_split;
            if (I.ring_use(q)) { I.ring_queue(q); ring_used = true; }
            else I.start_real(q);
            I.real_out++;
            I.st.bytes_read += q->len;
        }
        if (ring_used) I.ring_submit();
    }
    I.pump();                                               // no miss in this step: the SSD is free for queued predictions
    I.open = true;
    I.pending = !I.hits.empty() || !I.miss.empty();
    I.st.ms_begin += ticks_ms(qpc() - t0);
}

bool Tiers::has_cpu_work() const { return im->pending; }
int Tiers::pending_misses() const { return im->open ? (int)im->miss.size() : 0; }
u32 Tiers::miss_ranks() const {
    u32 m = 0;
    if (!im->open || !im->ranked) return 0;
    for (const Impl::Miss& x : im->miss) if (x.rank >= 0 && x.rank < 32) m |= 1u << x.rank;
    for (const auto& d : im->dups) if (d.first >= 0 && d.first < 32) m |= 1u << d.first;
    return m;
}

void Tiers::finish(const f32* r, f32* z_cpu) {
    Impl& I = *im;
    const i64 t0 = qpc();
    if (!I.open) die("Tiers::finish without begin()");
    if (I.ranked) die("Tiers::finish: the pending step was opened by begin_ranked(): call finish_y()");
    I.open = false;
    if (!I.hits.empty()) {
        I.ev_rec.clear();
        I.ev_w.clear();
        for (const Impl::Hit& h : I.hits) { I.ev_rec.push_back(I.ram_ptr(h.slot)); I.ev_w.push_back(h.w); }
        const i64 e0 = qpc();
        I.eval_weighted(r, I.ev_rec.data(), I.ev_w.data(), (int)I.ev_rec.size(), z_cpu);
        I.st.ms_eval += ticks_ms(qpc() - e0);
    } else {
        for (int o = 0; o < I.latent; o++) z_cpu[o] = 0.0f;
    }
    size_t remaining = I.miss.size();
    while (remaining) {
        I.ev_rec.clear();
        I.ev_w.clear();
        for (Req* q = I.wait_done(); q;) {
            Req* nx = q->next;
            const Impl::Miss& m = I.miss[(size_t)q->user];
            if (q->kind != K_RAM || q->g != m.g || q->slot != m.slot) die("tier: internal error: stray completion for expert %d", q->g);
            if (q->bad && I.cpu.fast()) I.bad_scale(q->g, q->bad);
            I.tier[(size_t)m.g] = RAM;
            I.slot[(size_t)m.g] = m.slot;
            if (q->adopted) {                               // a prefetch read the step took over while it was in flight
                I.adopted_out--;
                I.st.ms_pf_io += ticks_ms(q->t1 - q->t0);
                I.st.ms_pf_lead += ticks_ms(std::max<i64>(0, q->t_adopt - q->t0));
                I.st.ms_pf_rest += ticks_ms(std::max<i64>(0, q->t1 - q->t_adopt));
            } else {
                I.st.ms_io += ticks_ms(q->t1 - q->t0);
                I.st.ms_convert += ticks_ms(q->t2 - q->t1);
                if (q->alone) {
                    I.st.misses_alone++;
                    I.st.ms_io_alone += ticks_ms(q->t1 - q->t0);
                    if (q->nparts > 1) I.st.split_reads++;
                }
            }
            I.ev_rec.push_back(I.ram_ptr(m.slot));
            I.ev_w.push_back(m.w);
            I.release(q);
            I.real_out--;
            remaining--;
            q = nx;
        }
        if (remaining == 0) I.pump();                       // the SSD is free: queued predictions may be read now
        const i64 e0 = qpc();
        I.eval_weighted(r, I.ev_rec.data(), I.ev_w.data(), (int)I.ev_rec.size(), I.ztmp.data());
        I.st.ms_eval += ticks_ms(qpc() - e0);
        for (int o = 0; o < I.latent; o++) z_cpu[o] += I.ztmp[(size_t)o];
    }
    I.hits.clear();
    I.miss.clear();
    I.pending = false;
    I.st.ms_finish += ticks_ms(qpc() - t0);
}

void Tiers::finish_y(const f32* r, f32* y) { finish_y_(r, nullptr, y); }
void Tiers::finish_pair(const f32* r0, const f32* r1, f32* y) {
    if (!r1) die("Tiers::finish_pair: null input");
    finish_y_(r0, r1, y);
}
void Tiers::start_y(const f32* r, f32* y) { start_y_(r, nullptr, y); }
void Tiers::start_pair(const f32* r0, const f32* r1, f32* y) {
    if (!r1) die("Tiers::start_pair: null input");
    start_y_(r0, r1, y);
}

void Tiers::pair_done(bool keep) {
    Impl& I = *im;
    if (I.pending) die("Tiers::pair_done between begin and finish");
    if (keep) I.inc *= std::pow(I.growth, (double)I.pair_steps);        // row 1 was a token of its own: the decay clock
    else
        for (size_t i = I.undo.size(); i-- > 0;) {
            const Impl::Undo& u = I.undo[i];
            I.total[u.g]--;
            I.heat[u.g] = u.heat;
            I.use[u.g] = u.use;
            if (u.conv_new) { I.conv_seen[u.g] = 0; I.conv[u.g]--; }
        }
    if (!keep) I.prior.routed -= I.undo.size();
    I.undo.clear();
    I.pair_steps = 0;
    I.pair_undo = false;
}

void Tiers::finish_y_(const f32* r, const f32* r1, f32* y) {
    Impl& I = *im;
    const i64 t0 = qpc();
    if (!I.open) die("Tiers::finish_y without begin_ranked()");
    if (!I.ranked) die("Tiers::finish_y: the pending step was opened by begin(), not begin_ranked()");
    if (I.pair != (r1 != nullptr)) die("Tiers::finish_y / finish_pair: the pending step has %d row(s)", I.pair ? 2 : 1);
    I.open = false;
    const size_t L = (size_t)I.latent;
    if (I.hits_started) {                // start_y(): the helpers are already on the RAM residents
        if (r != I.hits_r || r1 != I.hits_r1 || y != I.hits_y) die("Tiers::finish_y: input or rows differ from those given to start_y()");
        I.hits_started = false;
        const i64 e0 = qpc();
        I.cpu.evaluate_each_join();
        I.st.ms_eval += ticks_ms(qpc() - e0);
    } else if (!I.hits.empty()) {
        I.ev_rec.clear();
        I.ev_out.clear();
        for (const Impl::Hit& h : I.hits) I.ev_push(h, y);
        const i64 e0 = qpc();
        if (r1) { I.eval_pair_start(r, r1, I.ev_rec.data(), (int)I.ev_rec.size(), I.ev_out.data()); I.cpu.evaluate_each_join(); }
        else I.eval_rows(r, I.ev_rec.data(), (int)I.ev_rec.size(), I.ev_out.data());
        I.st.ms_eval += ticks_ms(qpc() - e0);
    }
    if (I.opt.debug_miss_delay_ms > 0 && !I.miss.empty()) Sleep((DWORD)I.opt.debug_miss_delay_ms);
    size_t remaining = I.miss.size();
    while (remaining) {
        I.warm_go();                                        // the helpers have nothing to do until a read ends
        I.ev_rec.clear();
        I.ev_out.clear();
        for (Req* q = I.wait_done(true); q;) {
            Req* nx = q->next;
            const Impl::Miss& m = I.miss[(size_t)q->user];
            if (q->kind != K_RAM || q->g != m.g || q->slot != m.slot) die("tier: internal error: stray completion for expert %d", q->g);
            if (q->bad && I.cpu.fast()) I.bad_scale(q->g, q->bad);
            I.tier[(size_t)m.g] = RAM;
            I.slot[(size_t)m.g] = m.slot;
            if (q->adopted) {
                I.adopted_out--;
                I.st.ms_pf_io += ticks_ms(q->t1 - q->t0);
                I.st.ms_pf_lead += ticks_ms(std::max<i64>(0, q->t_adopt - q->t0));
                I.st.ms_pf_rest += ticks_ms(std::max<i64>(0, q->t1 - q->t_adopt));
            } else {
                I.st.ms_io += ticks_ms(q->t1 - q->t0);
                I.st.ms_convert += ticks_ms(q->t2 - q->t1);
                if (q->alone) {
                    I.st.misses_alone++;
                    I.st.ms_io_alone += ticks_ms(q->t1 - q->t0);
                    if (q->nparts > 1) I.st.split_reads++;
                }
            }
            I.ev_push(m, y);
            I.release(q);
            I.real_out--;
            remaining--;
            q = nx;
        }
        if (remaining == 0) I.pump();
        const i64 e0 = qpc();
        // every expert's row is computed on its own (canonical arithmetic): the completion order changes nothing
        if (r1) { I.eval_pair_start(r, r1, I.ev_rec.data(), (int)I.ev_rec.size(), I.ev_out.data()); I.cpu.evaluate_each_join(); }
        else I.eval_rows(r, I.ev_rec.data(), (int)I.ev_rec.size(), I.ev_out.data());
        I.st.ms_eval += ticks_ms(qpc() - e0);
    }
    for (const auto& d : I.dups) {          // (two rows: a duplicate takes the output of its own row)
        const Impl::Miss& m = I.miss[(size_t)d.second];
        memcpy(y + (size_t)d.first * L, y + (size_t)(d.first >= I.row_k && m.rank2 >= 0 ? m.rank2 : m.rank) * L, L * sizeof(f32));
    }
    I.hits.clear();
    I.miss.clear();
    I.dups.clear();
    I.pending = false;
    I.warm_go();
    I.st.ms_finish += ticks_ms(qpc() - t0);
}

void Tiers::start_y_(const f32* r, const f32* r1, f32* y) {
    Impl& I = *im;
    if (I.pair != (r1 != nullptr)) die("Tiers::start_y / start_pair: the pending step has %d row(s)", I.pair ? 2 : 1);
    if (!I.open || !I.ranked) die("Tiers::start_y without begin_ranked()");
    if (I.hits_started) die("Tiers::start_y called twice for one step");
    if (I.hits.empty()) return;
    I.ev_rec.clear();
    I.ev_out.clear();
    for (const Impl::Hit& h : I.hits) I.ev_push(h, y);
    const i64 e0 = qpc();
    if (r1) I.eval_pair_start(r, r1, I.ev_rec.data(), (int)I.ev_rec.size(), I.ev_out.data());
    else I.eval_rows_start(r, I.ev_rec.data(), (int)I.ev_rec.size(), I.ev_out.data());
    I.st.ms_eval += ticks_ms(qpc() - e0);
    I.hits_started = true;
    I.hits_r = r;
    I.hits_r1 = r1;
    I.hits_y = y;
}

// ====================================================================================================================
void Tiers::begin_rows(int moe_ord, const int* ids, int k, int B, std::vector<int>& gpu_slots, std::vector<int>& gpu_ranks) {
    Impl& I = *im;
    if (B < 1 || B > I.opt.max_rows || k < 1 || k > I.top_k) die("Tiers::begin_rows: %d rows of %d ids (at most %d of %d)", B, k, I.opt.max_rows, I.top_k);
    I.rows = B;
    begin_ranked(moe_ord, ids, k * B, gpu_slots, gpu_ranks);
    I.rows = 1;
    I.row_k = k;
    I.rows_started = -1;
}

void Tiers::start_rows(const f32* const* r, int B, f32* y) {
    Impl& I = *im;
    if (!I.open || !I.ranked) die("Tiers::start_rows without begin_rows()");
    const size_t L = (size_t)I.latent;
    for (int b = 0; b < B; b++) {
        I.ev_rec.clear();
        I.ev_out.clear();
        for (const Impl::Hit& h : I.hits)
            if (h.rank / I.row_k == b) { I.ev_rec.push_back(I.ram_ptr(h.slot)); I.ev_out.push_back(y + (size_t)h.rank * L); }
        if (I.ev_rec.empty()) continue;
        const i64 e0 = qpc();
        I.eval_rows_start(r[b], I.ev_rec.data(), (int)I.ev_rec.size(), I.ev_out.data());
        I.st.ms_eval += ticks_ms(qpc() - e0);
        I.rows_started = b;
        return;
    }
}

void Tiers::finish_rows(const f32* const* r, int B, f32* y) {
    Impl& I = *im;
    const i64 t0 = qpc();
    if (!I.open || !I.ranked) die("Tiers::finish_rows without begin_rows()");
    I.open = false;
    const size_t L = (size_t)I.latent;
    i64 e0 = qpc();
    if (I.rows_started >= 0) I.cpu.evaluate_each_join();
    for (int b = 0; b < B; b++) {
        if (b == I.rows_started) continue;
        I.ev_rec.clear();
        I.ev_out.clear();
        for (const Impl::Hit& h : I.hits)
            if (h.rank / I.row_k == b) { I.ev_rec.push_back(I.ram_ptr(h.slot)); I.ev_out.push_back(y + (size_t)h.rank * L); }
        if (!I.ev_rec.empty()) I.eval_rows(r[b], I.ev_rec.data(), (int)I.ev_rec.size(), I.ev_out.data());
    }
    I.rows_started = -1;
    I.st.ms_eval += ticks_ms(qpc() - e0);
    size_t remaining = I.miss.size();
    std::vector<int> landed;                                // misses whose read ended in this round
    while (remaining) {
        landed.clear();
        for (Req* q = I.wait_done(); q;) {
            Req* nx = q->next;
            const Impl::Miss& m = I.miss[(size_t)q->user];
            if (q->kind != K_RAM || q->g != m.g || q->slot != m.slot) die("tier: internal error: stray completion for expert %d", q->g);
            if (q->bad && I.cpu.fast()) I.bad_scale(q->g, q->bad);
            I.tier[(size_t)m.g] = RAM;
            I.slot[(size_t)m.g] = m.slot;
            if (q->adopted) {
                I.adopted_out--;
                I.st.ms_pf_io += ticks_ms(q->t1 - q->t0);
                I.st.ms_pf_lead += ticks_ms(std::max<i64>(0, q->t_adopt - q->t0));
                I.st.ms_pf_rest += ticks_ms(std::max<i64>(0, q->t1 - q->t_adopt));
            } else {
                I.st.ms_io += ticks_ms(q->t1 - q->t0);
                I.st.ms_convert += ticks_ms(q->t2 - q->t1);
                if (q->alone) {
                    I.st.misses_alone++;
                    I.st.ms_io_alone += ticks_ms(q->t1 - q->t0);
                    if (q->nparts > 1) I.st.split_reads++;
                }
            }
            landed.push_back((int)q->user);
            I.release(q);
            I.real_out--;
            remaining--;
            q = nx;
        }
        if (remaining == 0) I.pump();
        e0 = qpc();
        for (int b = 0; b < B; b++) {
            I.ev_rec.clear();
            I.ev_out.clear();
            for (int mi : landed) {
                const Impl::Miss& m = I.miss[(size_t)mi];
                auto add = [&](int rank) {
                    if (rank / I.row_k == b) { I.ev_rec.push_back(I.ram_ptr(m.slot)); I.ev_out.push_back(y + (size_t)rank * L); }
                };
                add(m.rank);
                for (const auto& d : I.dups) if ((int)d.second == mi) add(d.first);
            }
            if (!I.ev_rec.empty()) I.eval_rows(r[b], I.ev_rec.data(), (int)I.ev_rec.size(), I.ev_out.data());
        }
        I.st.ms_eval += ticks_ms(qpc() - e0);
    }
    I.hits.clear();
    I.miss.clear();
    I.dups.clear();
    I.pending = false;
    I.st.ms_finish += ticks_ms(qpc() - t0);
}

// ====================================================================================================================
void Tiers::prefetch(int moe_ord, const int* ids, int n) {
    Impl& I = *im;
    const i64 t0 = qpc();
    if (moe_ord < 0 || moe_ord >= I.n_ord) die("Tiers::prefetch: MoE ordinal %d is not managed (0..%d)", moe_ord, I.n_ord - 1);
    if (n < 0 || (n > 0 && !ids)) die("Tiers::prefetch: n = %d / null ids", n);
    I.pf_any = true;
    I.collect();
    I.st.pf_calls++;
    I.st.pf_ids += (u64)n;
    // a new prediction for this ordinal replaces the queued rest of an older one
    for (size_t i = 0; i < I.specq.size();)
        if (I.specq[i].target == moe_ord) { I.st.pf_cancelled++; I.specq.erase(I.specq.begin() + (std::ptrdiff_t)i); }
        else i++;
    // queue order: the ordinal that is routed next first (distance from the last begin(), cyclic), then predicted rank
    auto dist = [&](int ord) { return ((ord - I.last_ord - 1) % I.n_ord + I.n_ord) % I.n_ord; };
    size_t pos = 0;
    while (pos < I.specq.size() && dist(I.specq[pos].target) <= dist(moe_ord)) pos++;
    const size_t pos0 = pos;
    const bool next = I.opt.warm && dist(moe_ord) == 0;     // the ordinal that is routed next
    if (next) { I.warm_g.clear(); I.warm_ord = moe_ord; I.warm_set = false; }
    for (int i = 0; i < n; i++) {
        const int e = ids[i];
        if (e < 0 || e >= I.n_exp) die("Tiers::prefetch: expert id %d out of range [0, %d)", e, I.n_exp);
        const int g = moe_ord * I.n_exp + e;
        if (next && I.tier[(size_t)g] == RAM && std::find(I.warm_g.begin(), I.warm_g.end(), g) == I.warm_g.end()) { I.warm_g.push_back(g); I.st.warm_ids++; }
        bool dup = false;
        for (size_t j = pos0; j < pos; j++) dup |= I.specq[j].g == g;
        if (I.tier[(size_t)g] != SSD || dup) { I.st.pf_resident++; continue; }      // in VRAM / RAM, loading, or listed twice
        I.specq.insert(I.specq.begin() + (std::ptrdiff_t)pos, Impl::Spec{g, moe_ord, i, I.nstep + (u64)I.n_ord});
        pos++;
        I.st.pf_queued++;
    }
    while ((int)I.specq.size() > I.opt.prefetch_queue) { I.specq.pop_back(); I.st.pf_dropped++; }      // the least urgent ones
    I.pump();
    if (next && !I.pending) I.warm_go();                    // no CPU work in this step: finish_y() will not come
    I.st.ms_prefetch += ticks_ms(qpc() - t0);
}

void Tiers::warm_hint(int moe_ord, const f32* score, int k) {
    Impl& I = *im;
    if (moe_ord < 0 || moe_ord >= I.n_ord) die("Tiers::warm_hint: MoE ordinal %d is not managed (0..%d)", moe_ord, I.n_ord - 1);
    k = std::min(k, kMaxWarmHint);
    if (!I.opt.warm || k < 1) return;
    if (I.warm_ord != moe_ord) I.warm_g.clear();            // what prefetch() listed for this ordinal stays in front
    I.warm_ord = moe_ord;
    I.warm_set = false;
    I.best_in_ram(moe_ord, score, k, -INFINITY, [&](int g) {
        if (std::find(I.warm_g.begin(), I.warm_g.end(), g) == I.warm_g.end()) { I.warm_g.push_back(g); I.st.warm_ids++; }
    });
    if (!I.pending) I.warm_go();
}

void Tiers::warm_renew(int moe_ord, const f32* score, int k, f32 least) {
    Impl& I = *im;
    if (moe_ord < 0 || moe_ord >= I.n_ord) die("Tiers::warm_renew: MoE ordinal %d is not managed (0..%d)", moe_ord, I.n_ord - 1);
    if (!I.opt.warm || k < 1) return;
    I.warm_ord = moe_ord;
    I.warm_g.clear();
    I.warm_set = false;
    I.best_in_ram(moe_ord, score, std::min(k, kMaxWarmHint), least, [&](int g) { I.warm_g.push_back(g); });
    I.st.warm_ids += I.warm_g.size();
    if (I.warm_g.empty()) I.cpu.warm_stop();
    else I.warm_go();
}

void Tiers::warm_stop() { im->cpu.warm_stop(); }
void Tiers::set_waiting(bool (*f)(void*), void* arg) { im->waiting = f; im->waiting_arg = arg; }
void Tiers::hold_promoted(bool on) { im->hold_promoted = on; }
void Tiers::swap_promoted() {
    Impl& I = *im;
    if (!I.hold_promoted) I.unturned.clear();               // their matrix is turned at the first use
    if (!I.hold_promoted || I.pending || !I.slab) return;
    if (I.promo_busy > 0) I.promo_poll(false, true);
    if (I.turn_filled(1)) gpu::flush();
}

void Tiers::prefetch_wait() {
    Impl& I = *im;
    if (I.pending) die("Tiers::prefetch_wait between begin() and finish()");
    for (;;) {
        I.collect();
        I.pump();
        if (I.spec_out == 0 && I.back_out == 0 && I.specq.empty()) return;
        WaitForSingleObject(I.ev, 1);
    }
}

void Tiers::set_prefetch_low_prio(bool on) {
    Impl& I = *im;
    I.opt.prefetch_low_prio = on;
    if (!on || I.low_xf || I.low_xf2) return;
    // a second handle per expert file, with the low I/O priority hint, bound to the same port: speculative reads only
    auto low = [&](void* h0, const char* what) -> HANDLE {
        HANDLE h = ReOpenFile((HANDLE)h0, GENERIC_READ, FILE_SHARE_READ, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED);
        if (h == INVALID_HANDLE_VALUE) { fprintf(stderr, "tiers: --pf-prio low: cannot reopen the %s (error %lu)\n", what, GetLastError()); return nullptr; }
        alignas(8) FILE_IO_PRIORITY_HINT_INFO pi;              // the call fails (error 998) on a structure that is not 8-byte aligned
        pi.PriorityHint = IoPriorityHintLow;
        if (!SetFileInformationByHandle(h, FileIoPriorityHintInfo, &pi, sizeof pi) || !CreateIoCompletionPort(h, I.iocp, KEY_IO, 0)) {
            fprintf(stderr, "tiers: --pf-prio low: cannot set up the %s (error %lu)\n", what, GetLastError());
            CloseHandle(h);
            return nullptr;
        }
        return h;
    };
    if (I.xf.is_open()) I.low_xf = low(I.xf.handle(), "expert file");
    if (I.xf2.is_open()) I.low_xf2 = low(I.xf2.handle(), "compact file");
    if (I.opt.verbose && (I.low_xf || I.low_xf2)) fprintf(stderr, "tiers: speculative reads at low I/O priority\n");
}

void Tiers::set_prefetch_limits(int inflight, int queue) {
    Impl& I = *im;
    if (inflight < 1 || inflight > I.pf_inflight_built || queue < 1)
        die("Tiers::set_prefetch_limits: inflight = %d (1 .. %d), queue = %d (>= 1)", inflight, I.pf_inflight_built, queue);
    I.opt.prefetch_inflight = inflight;
    I.opt.prefetch_queue = queue;
}

void Tiers::set_warm(bool on) { im->opt.warm = on; im->warm_g.clear(); }

void Tiers::set_miss_ring(bool on) {
    Impl& I = *im;
    if (I.inflight != 0) die("Tiers::set_miss_ring with reads in flight");
    I.opt.miss_ring = on;
    std::string why;
    if (on && !I.ring_open(&why)) {
        I.opt.miss_ring = false;
        if (I.opt.verbose) fprintf(stderr, "tiers: demand reads through the completion port: %s\n", why.c_str());
    }
}

void Tiers::set_promote_stream(bool on) {
    Impl& I = *im;
    if (promote_outstanding() > 0) die("Tiers::set_promote_stream: promotions outstanding (call promote_drain() first)");
    I.opt.promote_stream = on && I.slab;
    if (I.opt.promote_stream && !I.pstream) {
        I.pstream = gpu::stream_create(true);
        I.pstream_ev = gpu::event_create(false, false);
    }
}

int Tiers::prefetch_outstanding() const { return im->spec_out + (int)im->specq.size(); }

// ====================================================================================================================
int Tiers::rebalance(int max_moves) {
    Impl& I = *im;
    if (I.pending) die("Tiers::rebalance between begin() and finish()");
    if (!I.slab || I.n_vram == 0 || max_moves <= 0) return 0;
    if (promote_outstanding() > 0) promote_drain();          // the tables below assume no promotion in flight
    const i64 t0 = qpc();
    int moves = 0;
    for (; moves < max_moves; moves++) {
        int ps = -1;
        f32 ph = -1.0f;
        for (int s = 0; s < I.n_ram; s++) {
            const i32 g = I.ram_owner[(size_t)s];
            if (g >= 0 && I.tier[(size_t)g] == RAM && I.heat[(size_t)g] > ph) { ph = I.heat[(size_t)g]; ps = s; }      // not a slot that is being loaded
        }
        if (ps < 0) break;
        const int p = I.ram_owner[(size_t)ps];
        auto leave_ram = [&] {                                    // P leaves its RAM slot: a prefetched, unused P counts as used
            if (!I.ram_pf[(size_t)ps]) return;
            if (I.ram_pf[(size_t)ps] == PF_FRESH) { I.pf_fresh--; I.pf_live_remove(p); }
            I.pf_used(ps, I.st.pf_used_later);
        };
        if (!I.scratch[0]) { I.scratch[0] = (u8*)aligned_malloc(I.rec, 64); I.scratch[1] = (u8*)aligned_malloc(I.rec, 64); }
        if (!I.vram_free.empty()) {
            if (!(ph > 0.0f)) break;                              // never used: nothing to gain
            const int vs = I.vram_free.back();
            I.vram_free.pop_back();
            I.slot_to_canonical(I.ram_ptr(ps), I.scratch[0]);
            gpu::slab_upload(I.slab, vs, I.scratch[0]);
            leave_ram();
            I.tier[(size_t)p] = VRAM; I.slot[(size_t)p] = vs; I.vram_owner[(size_t)vs] = p;
            I.ram_owner[(size_t)ps] = -1;
            I.ram_free.push_back(ps);
        } else {
            int vs = -1;
            f32 vh = 0;
            for (int s = 0; s < I.n_vram; s++) {
                const i32 g = I.vram_owner[(size_t)s];
                if (g >= 0 && (vs < 0 || I.heat[(size_t)g] < vh)) { vh = I.heat[(size_t)g]; vs = s; }
            }
            if (vs < 0) break;
            if (!(ph > I.opt.promote_ratio * vh + I.opt.promote_margin * (f32)I.inc)) break;
            const int v = I.vram_owner[(size_t)vs];
            if (!I.fits(v, ps)) break;                            // (several slot sizes: P's slot is too small for V)
            leave_ram();
            I.slot_to_canonical(I.ram_ptr(ps), I.scratch[0]);                              // P: record -> canonical
            gpu::slab_download(I.slab, vs, I.scratch[1]);          // V: canonical out of VRAM
            gpu::slab_upload(I.slab, vs, I.scratch[0]);
            const size_t bad = I.canonical_to_slot(I.scratch[1], v, I.ram_ptr(ps), false);
            if (bad && I.cpu.fast()) I.bad_scale(v, bad);
            I.tier[(size_t)p] = VRAM; I.slot[(size_t)p] = vs; I.vram_owner[(size_t)vs] = p;
            I.tier[(size_t)v] = RAM; I.slot[(size_t)v] = ps; I.ram_owner[(size_t)ps] = v;
        }
        I.st.promotions++;
    }
    I.st.ms_rebalance += ticks_ms(qpc() - t0);
    return moves;
}

// ====================================================================================================================
void Tiers::gate_wait(int block, int ram_experts, float us) {
    Impl& I = *im;
    if (block < 0 || block >= I.n_ord) die("Tiers::gate_wait: MoE ordinal %d is not managed (0..%d)", block, I.n_ord - 1);
    if (block != I.last_ord || !(us >= 0)) return;
    if (I.step_missed) { I.st.us_gate_ssd += us; return; }
    I.st.us_gate_cpu += us;
    const f32 x = ram_experts > 0 ? std::min((f32)us, 34.0f) : 0.0f;
    f32& e = I.gate_ema[(size_t)block];
    e = e < 0 ? x : e + (x - e) * 0.03f;
}
f32 Tiers::block_benefit(int block) const {
    im->set_benefit();
    return im->benefit.empty() ? 1.0f : im->benefit.at((size_t)block);
}

int Tiers::promote_async(int prepare) {
    Impl& I = *im;
    if (I.pending) die("Tiers::promote_async between begin() and finish()");
    if (prepare < 0) die("Tiers::promote_async: prepare = %d", prepare);
    if (!I.slab) return 0;
    const i64 t0 = qpc();
    I.collect();
    // 1. victims of earlier calls on their way back to RAM
    I.promo_poll(false);
    // 2. issue the prepared promotions, hottest first: victim = the coldest VRAM expert now, hysteresis checked again
    std::vector<Promo*> ready;
    for (auto& j : I.promos)
        if (j->state == PR_PREP) {
            if (j->done.load(std::memory_order_acquire)) ready.push_back(j.get());
            else I.st.promo_late++;
        }
    int issued = 0;
    if (!ready.empty() || prepare > 0) { I.set_benefit(); I.scan_heat(); }
    std::sort(ready.begin(), ready.end(), [&](const Promo* a, const Promo* b) { return I.scan.key(a->p) > I.scan.key(b->p); });
    bool stream_ordered = false;
    for (Promo* j : ready) {
        const int p = j->p, ps = j->ps;
        const f32 ph = I.scan.key(p);
        if (I.n_vram == 0) { I.promo_cancel(j); continue; }                 // the slab was handed over meanwhile
        if (j->fill) {                                                      // refill_vram from the SSD: a free slot only
            if (I.tier[(size_t)p] != T_FILLING || I.vram_free.empty()) { I.promo_cancel(j); continue; }   // routed meanwhile / no slot
            const int vs = I.vram_free.back();
            I.vram_free.pop_back();
            gpu::slab_upload_async(I.slab, vs, j->up);
            gpu::record(j->ev);
            I.tier[(size_t)p] = VRAM; I.slot[(size_t)p] = vs; I.vram_owner[(size_t)vs] = p;
            I.scan.changed(p);
            j->vs = vs;
            j->v = -1;
            j->fill = false;
            j->posted = false;
            j->state = PR_ISSUED;
            I.st.fills++;
            issued++;
            continue;
        }
        int vs = -1, v = -1;
        if (!I.vram_free.empty()) {
            if (!(ph > 0.0f)) { I.promo_cancel(j); continue; }
            vs = I.vram_free.back();
            I.vram_free.pop_back();
        } else {
            f32 vh = 0;
            vs = I.coldest_vram(&vh);
            if (vs < 0 || !(ph > I.promote_above(vh))) { I.promo_cancel(j); continue; }
            v = I.vram_owner[(size_t)vs];
        }
        if (I.opt.promote_stream && !I.opt.demote_keep && I.n_vram + I.n_ram < I.n) {
            // on the promotion stream, behind every kernel queued so far (they may read the victim's slot). Nothing reads
            // slot vs until promo_poll() has seen the copy complete and moved P in; P is evaluated from its RAM slot
            // meanwhile, V is an SSD expert from now on
            if (v >= 0) {
                I.tier[(size_t)v] = SSD; I.slot[(size_t)v] = -1; I.vram_owner[(size_t)vs] = -1;
                I.st.demote_ssd++;
                I.drop_note(v);
                I.scan.changed(v);
            } else I.st.promo_free++;
            if (!stream_ordered) {
                gpu::record(I.pstream_ev);
                gpu::stream_wait(I.pstream, I.pstream_ev);
                stream_ordered = true;
            }
            gpu::StreamScope sc(I.pstream);
            gpu::slab_upload_async(I.slab, vs, j->up);
            gpu::record(j->ev);
            j->vs = vs;
            j->v = -1;
            j->posted = false;
            j->state = PR_COPY;
            I.st.promotions++;
            continue;                                                        // (not in `issued`: submitted with the next kernels)
        }
        I.promo_leave_ram(p, ps);
        I.ram_prot[(size_t)ps] = 0;
        // The victim is kept when asked for, and always when every managed expert can be resident (VRAM + RAM slots >=
        // experts): dropping it would put an expert on the SSD in a configuration that has none (a miss at its next
        // use, with the lookahead switched off because nothing was on the SSD), and P's old RAM slot is free for it.
        const bool keep_v = v >= 0 && (I.opt.demote_keep || I.n_vram + I.n_ram >= I.n) && I.fits(v, ps);
        if (keep_v) {
            if (!j->bufB) j->bufB = (u8*)gpu::alloc_pinned(I.rec);
            gpu::slab_download_async(I.slab, vs, j->bufB);                   // V out first (stream order) ...
        }
        gpu::slab_upload_async(I.slab, vs, j->up);                         // ... then P in
        gpu::record(j->ev);
        I.tier[(size_t)p] = VRAM; I.slot[(size_t)p] = vs; I.vram_owner[(size_t)vs] = p;
        j->vs = vs;
        j->posted = false;
        if (keep_v) {                                                        // V comes back into P's old slot
            j->v = v;
            I.tier[(size_t)v] = T_DEMOTING; I.slot[(size_t)v] = ps; I.ram_owner[(size_t)ps] = v;
            I.ram_pf[(size_t)ps] = 0;
            I.st.demote_ram++;
        } else {                                                             // no victim, or the victim goes to the SSD
            j->v = -1;
            if (v >= 0) { I.tier[(size_t)v] = SSD; I.slot[(size_t)v] = -1; I.st.demote_ssd++; I.drop_note(v); }
            else I.st.promo_free++;
            I.ram_owner[(size_t)ps] = -1;
            I.ram_pf[(size_t)ps] = 0;
            I.ram_free.push_back(ps);
            I.promo_busy--;
        }
        I.scan.changed(p);
        if (v >= 0) I.scan.changed(v);
        j->state = PR_ISSUED;
        I.st.promotions++;
        issued++;
    }
    if (issued) gpu::flush();                                                // submit the copies now (WDDM batches)
    // 3. prepare the next ones: the hottest RAM experts that pass the hysteresis against the coldest VRAM expert, while
    //    a step of only misses still finds its RAM slots (spec_out + pf_fresh + promo_busy < n_ram - step_k)
    if (prepare > 0 && I.n_vram > 0) {
        int n_prep = 0;
        for (auto& j : I.promos) n_prep += j->state == PR_PREP;
        const int n_free_v = (int)I.vram_free.size() - n_prep;
        f32 vh = 0;
        const int vs = n_free_v > 0 ? -1 : I.coldest_vram(&vh);
        if (n_free_v > 0 || vs >= 0) {
            const f32 thr = n_free_v > 0 ? 0.0f : I.promote_above(vh);
            std::vector<std::pair<f32, int>> best;                           // (heat, slot), descending, at most `prepare`
            I.scan.best(prepare, thr, best, [&](int, int s) { return !I.ram_prot[(size_t)s]; });
            for (const auto& b : best) {
                if (I.spec_out + I.pf_fresh + I.promo_busy + 1 > I.n_ram - I.step_k) break;
                Promo* j = I.promo_alloc();
                if (!j) break;
                j->p = I.ram_owner[(size_t)b.second];
                j->ps = b.second;
                j->v = j->vs = -1;
                j->state = PR_PREP;
                I.ram_prot[(size_t)b.second] = 1;
                I.promo_busy++;
                I.st.promo_prepared++;
                I.promo_post(j, 1);
            }
        }
    }
    I.st.ms_promo += ticks_ms(qpc() - t0);
    return issued;
}

// free VRAM slots (after grow_vram, or never filled) are filled with the hottest experts that are not in
// VRAM: RAM residents through the promotion path (from_record on an I/O thread), SSD experts by an unbuffered
// read of the checkpoint shard straight into the job's page-locked buffer (no conversion, no copy); promote_async() issues the uploads of the finished ones
// into the free slots (stream order, no victim). Experts with no heat are not worth a slot.
int Tiers::refill_vram(int max_prepare) {
    Impl& I = *im;
    if (I.pending) die("Tiers::refill_vram between begin() and finish()");
    if (!I.slab || I.n_vram == 0 || max_prepare <= 0) return 0;
    I.collect();
    int n_prep = 0;
    for (auto& j : I.promos) n_prep += j->state == PR_PREP;
    const int n_free = (int)I.vram_free.size() - n_prep;
    if (n_free <= 0) return 0;
    const int want = std::min(n_free, max_prepare);
    std::vector<std::pair<f32, int>> best;                                    // (heat, g), descending, at most `want`
    for (int g = 0; g < I.n; g++) {
        const u8 t = I.tier[(size_t)g];
        if (t == RAM) { if (I.ram_prot[(size_t)I.slot[(size_t)g]]) continue; }
        else if (t != SSD) continue;
        const f32 h = I.heat[(size_t)g];
        if (!(h > 0.0f)) continue;
        if ((int)best.size() == want && !(h > best.back().first)) continue;
        auto it = std::upper_bound(best.begin(), best.end(), std::make_pair(h, g),
                                   [](const std::pair<f32, int>& a, const std::pair<f32, int>& b) { return a.first > b.first; });
        best.insert(it, std::make_pair(h, g));
        if ((int)best.size() > want) best.pop_back();
    }
    int started = 0;
    for (const auto& b : best) started += refill_start(b.second) > 0;
    return started;
}

int Tiers::refill_start(int g) {
    Impl& I = *im;
    if (I.tier[(size_t)g] == RAM) {
        const int s = I.slot[(size_t)g];
        if (I.ram_prot[(size_t)s]) return -1;
        if (I.spec_out + I.pf_fresh + I.promo_busy + 1 > I.n_ram - I.step_k) return 0;
        Promo* j = I.promo_alloc();
        if (!j) return 0;
        j->p = g; j->ps = s; j->v = j->vs = -1; j->fill = false;
        j->state = PR_PREP;
        I.ram_prot[(size_t)s] = 1;
        I.promo_busy++;
        I.st.promo_prepared++;
        I.promo_post(j, 1);
        return 1;
    }
    if (I.tier[(size_t)g] != SSD) return -1;
    if (I.inflight >= (int)I.reqs.size() - I.step_k - I.opt.prefetch_inflight) return 0;      // a step of only misses always finds its requests
    Promo* j = I.promo_alloc();
    if (!j) return 0;
    j->p = g; j->ps = -1; j->v = j->vs = -1; j->fill = true;
    j->state = PR_PREP;
    j->done.store(0, std::memory_order_relaxed);
    I.tier[(size_t)g] = T_FILLING;
    Req* q = I.alloc_req(g, K_FILL, -1, -1, false, false);      // from the shard: canonical bytes, straight into the upload buffer
    q->dst = j->bufA;
    q->promo = j;
    I.st.bytes_read += q->len;
    I.start_read(q);
    return 1;
}

Tiers::RefillPlan Tiers::refill_plan(int max_ssd) const {
    const Impl& I = *im;
    RefillPlan p;
    if (I.pending) die("Tiers::refill_plan between begin() and finish()");
    if (!I.slab || I.n_vram == 0) return p;
    int n_free = (int)I.vram_free.size();
    for (auto& j : I.promos) n_free -= j->state == PR_PREP;
    std::vector<std::pair<f32, int>> c;                                       // (heat, g), hottest first
    for (int g = 0; g < I.n; g++) {
        const u8 t = I.tier[(size_t)g];
        if ((t == SSD || (t == RAM && !I.ram_prot[(size_t)I.slot[(size_t)g]])) && I.heat[(size_t)g] > 0.0f) c.push_back({I.heat[(size_t)g], g});
    }
    std::sort(c.begin(), c.end(), [](const std::pair<f32, int>& a, const std::pair<f32, int>& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
    for (const auto& x : c) {
        if (n_free <= 0) break;
        const bool ssd = I.tier[(size_t)x.second] == SSD;
        if (ssd && max_ssd >= 0 && (int)p.ssd.size() >= max_ssd) continue;
        (ssd ? p.ssd : p.ram).push_back(x.second);
        n_free--;
    }
    return p;
}

int Tiers::refill_step(RefillPlan& p) {
    Impl& I = *im;
    if (I.pending) die("Tiers::refill_step between begin() and finish()");
    I.collect();
    int started = 0;
    for (const auto& [v, k] : {std::pair<const std::vector<int>*, size_t*>{&p.ssd, &p.ssd_next}, {&p.ram, &p.ram_next}})
        while (*k < v->size()) {
            const int r = refill_start((*v)[*k]);
            if (r == 0) break;
            started += r > 0;
            ++*k;
        }
    I.turn_filled(64);                                          // (a slab with W2 by columns: the GPU has nothing else to do now)
    return started;
}
void Tiers::refill_done() { if (im->slab) im->turn_filled(1); }

int Tiers::grow_vram(int n) {
    Impl& I = *im;
    if (!I.slab || n <= I.n_vram) return 0;
    if (n > gpu::slab_slots(I.slab)) die("Tiers::grow_vram: %d slots requested, the slab has %d", n, gpu::slab_slots(I.slab));
    const int before = I.n_vram;
    I.vram_owner.resize((size_t)n, -1);
    std::vector<i32> fresh;
    for (int s = n - 1; s >= before; s--) fresh.push_back(s);
    I.vram_free.insert(I.vram_free.begin(), fresh.begin(), fresh.end());   // the existing free slots are taken first
    I.n_vram = n;
    I.st.grow_calls++;
    I.st.grow_slots += (u64)(n - before);
    return n - before;
}

void Tiers::add_counts(const u32* counts, int tokens, bool conversation) {
    Impl& I = *im;
    if (tokens < 0) die("Tiers::add_counts: tokens = %d", tokens);
    // the decay clock advances as if `tokens` tokens had been routed by begin() (one call per managed ordinal and token)
    I.inc *= std::pow(I.growth, (double)tokens * (double)I.n_ord);
    if (I.inc > 1e12) I.renorm();
    const f32 finc = (f32)I.inc;
    I.prior.routed += (u64)tokens * (u64)(I.top_k * I.n_ord);
    for (int g = 0; g < I.n; g++) {
        const u32 c = counts[g];
        if (!c) continue;
        I.total[(size_t)g] += c;
        I.heat[(size_t)g] += (f32)c * finc;
        I.use[(size_t)g] += (f32)c * finc;
        if (conversation) I.conv_use((size_t)g);      // part of the CURRENT conversation, like begin()
    }
}

void Tiers::set_heat(const f32* heat, const f32* use) {
    Impl& I = *im;
    if (I.pending) die("Tiers::set_heat: inside a pending step");       // (a step without CPU work has no finish(): it stays open)
    if (!use) use = heat;
    for (int g = 0; g < I.n; g++)
        if (!(use[g] >= 0.0f) || !std::isfinite(use[g])) die("Tiers::set_heat: expert %d: use %g (finite and >= 0)", g, (double)use[g]);
    for (int g = 0; g < I.n; g++)
        if (!(heat[g] >= 0.0f) || !std::isfinite(heat[g])) die("Tiers::set_heat: expert %d: heat %g (finite and >= 0)", g, (double)heat[g]);
    I.heat.assign(heat, heat + I.n);
    I.use.assign(use, use + I.n);
    std::fill(I.prior.held.begin(), I.prior.held.end(), 0.0f);
    I.prior.scale = 1.0;
    I.inc = 1.0;
}

void Tiers::conversation_end() {
    Impl& I = *im;
    if (!I.conv_open) return;
    std::fill(I.conv_seen.begin(), I.conv_seen.end(), (u8)0);
    I.conv_open = false;
    I.prior_restart();
}

void Tiers::conversation_abort() {
    Impl& I = *im;
    if (!I.conv_open) return;
    for (size_t g = 0; g < I.conv_seen.size(); g++)
        if (I.conv_seen[g]) { I.conv_seen[g] = 0; I.conv[g]--; }
    I.n_conv--;
    I.conv_open = false;
    I.prior_restart();
}

// ---- library of past routings (topics.h)
u64 Tiers::identity() {
    Impl& I = *im;
    if (!I.content_done) {
        if (I.pending || I.inflight > 0) die("Tiers::identity: reads are in flight");
        I.add_content_identity();
        I.content_done = true;
    }
    return I.ident;
}
std::string Tiers::open_topics(const std::string& path) {
    Impl& I = *im;
    I.topic.reset();
    if (path.empty()) return "library of routings: none";
    std::string why;
    const topics::LibraryPtr l = topics::load(path, I.n_ord, I.n_exp, identity(), &why);
    if (!l) return strf("library of routings %s ignored: %s", path.c_str(), why.c_str());
    I.topic.reset(new topics::Worker(l));
    return strf("library of routings %s in use: %d texts", path.c_str(), l->rows);
}
bool Tiers::topics_active() const { return im->topic != nullptr; }
bool Tiers::long_prompt() const { return im->prior.long_prompt; }
void Tiers::set_renew_prior(bool on) { im->opt.renew_prior = on; }

void Tiers::topic_step(bool ingested) {
    Impl& I = *im;
    const u64 t = I.prior.routed / (u64)(I.top_k * I.n_ord);
    if (ingested && t + 1 >= topics::LONG_PROMPT && !I.prior.long_prompt) {      // (the last token of a prompt is a step of its own)
        I.prior.long_prompt = true;
        if (I.topic) I.topic->cancel();
    }
    if (!I.topic || I.prior.long_prompt || !I.opt.evict_by_use || I.pending || I.pair_undo) return;
    std::vector<f32> p;
    if (I.topic->take(p)) I.prior.put(I.use, p);
    if (!ingested && (I.prior.next >= topics::UPDATES || t < (u64)topics::UPDATE_AT[I.prior.next])) return;
    while (I.prior.next < topics::UPDATES && (u64)topics::UPDATE_AT[I.prior.next] <= t) I.prior.next++;
    if (ingested) I.prior.scale = I.inc;                      // the prompt has faded what the conversation started with
    // the uses of this conversation, and how many earlier ones used each expert
    std::vector<u32> c((size_t)I.n);
    std::vector<f32> history((size_t)I.n);
    for (size_t g = 0; g < (size_t)I.n; g++) {
        c[g] = (u32)std::min<u64>(I.total[g] - I.prior.start[g], 0xFFFFFFFFull);
        history[g] = (f32)(I.conv[g] - I.conv_seen[g]);
    }
    I.topic->post(std::move(c), std::move(history));
}

u64 Tiers::conv_of(int g) const { return im->conv[(size_t)g]; }
u64 Tiers::conversations() const { return im->n_conv; }
const std::string& Tiers::usage_path() const { return im->opt.usage_path; }

int Tiers::read_back(int max_reads) {
    Impl& I = *im;
    if (I.pending) die("Tiers::read_back between begin() and finish()");
    const bool any = I.back_any();
    if (max_reads <= 0 || (I.dropped_v.empty() && !any)) return 0;
    const i64 t0 = qpc();
    I.collect();
    const std::vector<f32>& cold = I.cold_by();
    std::vector<int>& d = I.dropped_v;
    d.erase(std::remove_if(d.begin(), d.end(), [&](int g) { return I.tier[(size_t)g] != SSD; }), d.end());       // back already, or being read
    int started = 0;
    bool scanned = false;
    while ((any || !d.empty()) && I.real_out == 0 && I.back_out < max_reads && I.inflight < (int)I.reqs.size() - I.step_k - I.opt.prefetch_inflight &&
           I.spec_out + I.back_out + I.pf_fresh + I.promo_busy < I.n_ram - I.step_k) {
        if (!scanned) { I.scan_cold(); scanned = true; }
        size_t bi = 0;
        for (size_t i = 1; i < d.size(); i++) if (cold[(size_t)d[i]] > cold[(size_t)d[bi]]) bi = i;
        int g = d.empty() ? -1 : d[bi];
        if (any) {
            g = I.scan.largest(0.0f);                                        // (never one without any use or prior)
            if (g < 0) break;
        }
        int s = I.pop_free(g);
        if (s < 0) {
            s = I.coldest_ram(g);
            const int r = s < 0 ? -1 : I.ram_owner[(size_t)s];
            if (s < 0 || !(cold[(size_t)r] < cold[(size_t)g])) break;
            I.evict_slot(s);
            I.scan.changed(r);
        }
        d.erase(std::remove(d.begin(), d.end(), g), d.end());
        Req* q = I.alloc_req(g, K_RAM, s, -1, I.opt.miss_streaming);
        q->eng_spec = q->back = true;
        I.tier[(size_t)g] = T_PREFETCH;
        I.scan.changed(g);
        I.ram_owner[(size_t)s] = g;
        I.ram_pf[(size_t)s] = 0;
        I.back_out++;
        I.start_spec(q);
        started++;
    }
    I.st.ms_promo += ticks_ms(qpc() - t0);
    return started;
}

void Tiers::promote_drain() {
    Impl& I = *im;
    if (I.promos.empty()) return;
    const i64 t0 = qpc();
    for (auto& j : I.promos)
        if (j->state == PR_PREP) { Impl::promo_join(j.get()); I.promo_cancel(j.get()); }
    I.promo_poll(true);
    I.st.ms_promo += ticks_ms(qpc() - t0);
}

int Tiers::promote_outstanding() const {
    int n = 0;
    for (auto& j : im->promos) n += j->state != PR_FREE;
    return n;
}

// ====================================================================================================================
int Tiers::shrink_vram(int keep, bool drop) {
    Impl& I = *im;
    if (keep < 0) die("Tiers::shrink_vram: keep = %d", keep);
    if (keep >= I.n_vram) return 0;
    if (!I.loaded) die("Tiers::shrink_vram before load_initial()");
    const i64 t0 = qpc();
    I.collect();                                              // completed speculative reads are residents (or freed) now
    for (auto& j : I.promos)                                  // promote_stream: no copy may be on its way into a slot that is released
        if (j->state == PR_COPY) {
            gpu::event_wait(j->ev);
            if (I.pending) {                                  // P may be in use by the pending step: it stays in RAM
                I.vram_free.push_back(j->vs);
                I.promo_cancel(j.get());
            }
        }
    // also those held back until the end of a step (hold_promoted): left as copies, they would move into their slot later, when it is
    // gone (tests/t_tier.cpp V0)
    if (!I.pending) I.promo_poll(false, true);
    if (I.n_vram + I.n_ram >= I.n) drop = false;
    // the experts of the vacated slots, hottest first
    std::vector<std::pair<f32, int>> out;                     // (heat, vram slot)
    for (int s = keep; s < I.n_vram; s++) {
        const i32 g = I.vram_owner[(size_t)s];
        if (g >= 0) out.push_back({I.heat[(size_t)g], s});
    }
    std::sort(out.begin(), out.end(), [](const std::pair<f32, int>& a, const std::pair<f32, int>& b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    });
    // RAM slots they may take: the free ones, then the evictable residents, coldest first (the filter of take_ram_slots;
    // a slot is pinned only while its step has CPU work pending — ram_pin == epoch also holds for every slot before the
    // first begin(), and for the slots of the last step after its finish())
    std::vector<std::pair<f32, int>> cand;
    for (int s = 0; s < I.n_ram && !drop; s++) {
        const i32 g = I.ram_owner[(size_t)s];
        if (g < 0 || (I.pending && I.ram_pin[(size_t)s] == I.epoch) || I.ram_pf[(size_t)s] == PF_FRESH || I.tier[(size_t)g] != RAM ||
            I.ram_prot[(size_t)s])
            continue;
        cand.push_back({I.heat[(size_t)g], s});
    }
    std::sort(cand.begin(), cand.end());
    size_t ci = 0;
    for (const auto& o : out) {
        const int vs = o.second;
        const int v = I.vram_owner[(size_t)vs];
        int rs = drop ? -1 : I.pop_free(v);
        size_t cj = ci;                                                 // the coldest one left whose slot takes V
        if (rs < 0) while (cj < cand.size() && (cand[cj].second < 0 || !I.fits(v, cand[cj].second))) cj++;
        if (rs < 0 && cj < cand.size() && o.first > cand[cj].first) {   // hotter than the coldest evictable resident
            rs = cand[cj].second;
            cand[cj].second = -1;
            while (ci < cand.size() && cand[ci].second < 0) ci++;
            const i32 g = I.ram_owner[(size_t)rs];
            I.tier[(size_t)g] = SSD;
            I.slot[(size_t)g] = -1;
            I.ram_owner[(size_t)rs] = -1;
            if (I.ram_pf[(size_t)rs] == PF_STALE) { I.ram_pf[(size_t)rs] = 0; I.st.pf_wasted++; }
            I.st.vac_evictions++;
        }
        bool to_ram = false;
        if (rs >= 0 && I.cx) {
            // compact arena: the conversion (to_record + cx::encode, ~0.5 ms) runs on the I/O threads while the engine
            // thread downloads the next experts; the tables of an expert are set once its record is in its slot (vac_done)
            Impl::VacJob* j = I.vac_take();
            gpu::slab_download(I.slab, vs, j->buf);              // canonical bytes out of VRAM
            j->v = v;
            j->rs = rs;
            j->used = true;
            j->done.store(0, std::memory_order_relaxed);
            memset(&j->ov, 0, sizeof j->ov);
            if (!PostQueuedCompletionStatus(I.iocp, 0, KEY_VAC, &j->ov)) I.vac_work(j);
            I.vram_owner[(size_t)vs] = -1;
            continue;
        }
        if (rs >= 0) {
            if (!I.scratch[0]) { I.scratch[0] = (u8*)aligned_malloc(I.rec, 64); I.scratch[1] = (u8*)aligned_malloc(I.rec, 64); }
            gpu::slab_download(I.slab, vs, I.scratch[1]);       // canonical bytes out of VRAM
            const size_t bad = I.canonical_to_slot(I.scratch[1], v, I.ram_ptr(rs), false);
            if (bad && I.cpu.fast()) {                       // the fast kernel cannot hold it: it becomes an SSD expert
                I.ram_free.push_back(rs);                    // (a later routing dies as for any such expert)
            } else {
                I.tier[(size_t)v] = RAM;
                I.slot[(size_t)v] = rs;
                I.ram_owner[(size_t)rs] = v;
                I.ram_pf[(size_t)rs] = 0;
                to_ram = true;
            }
        }
        if (!to_ram) {
            I.tier[(size_t)v] = SSD;
            I.slot[(size_t)v] = -1;
        }
        I.vram_owner[(size_t)vs] = -1;
        if (to_ram) I.st.vac_to_ram++; else I.st.vac_to_ssd++;
        if (drop && !I.keep_want.empty()) I.keep_want[(size_t)v] = 1;
    }
    for (auto& j : I.vjobs) I.vac_done(j.get());                // every conversion complete before the slots are released
    I.st.vac_slots += (u64)(I.n_vram - keep);
    I.st.vac_calls++;
    const int n_out = (int)out.size();
    I.vram_free.erase(std::remove_if(I.vram_free.begin(), I.vram_free.end(), [keep](i32 s) { return s >= keep; }), I.vram_free.end());
    I.vram_owner.resize((size_t)keep);
    I.n_vram = keep;
    I.st.ms_vacate += ticks_ms(qpc() - t0);
    return n_out;
}

// ---- keeping the dropped experts (tier.h)
void Tiers::retain_open() {
    Impl& I = *im;
    I.keep_want.assign((size_t)I.n, 0);
    I.keep_cold.clear();
    I.keep_moves.clear();
}
bool Tiers::retain_wanted(int g) const { return g >= 0 && (size_t)g < im->keep_want.size() && im->keep_want[(size_t)g]; }
void Tiers::retain_free(int moe_ord) {
    Impl& I = *im;
    if (I.keep_want.empty() || moe_ord < 0 || moe_ord >= I.n_ord) return;
    std::lock_guard<std::mutex> lk(I.keep_mu);
    for (int g = moe_ord * I.n_exp; g < (moe_ord + 1) * I.n_exp; g++)
        if (I.tier[(size_t)g] == RAM) I.keep_cold.insert({I.heat[(size_t)g], I.slot[(size_t)g]});
}
bool Tiers::retain(int g, const u8* canonical) {
    Impl& I = *im;
    if (!retain_wanted(g)) return false;
    size_t at;
    int s;
    {
        std::lock_guard<std::mutex> lk(I.keep_mu);
        s = I.pop_free(g);
        if (s < 0) {
            auto it = I.keep_cold.begin();
            while (it != I.keep_cold.end() && it->first < I.heat[(size_t)g] && !I.fits(g, it->second)) ++it;
            if (it == I.keep_cold.end() || !(it->first < I.heat[(size_t)g])) return false;
            s = it->second;
            I.keep_cold.erase(it);
        }
        at = I.keep_moves.size();
        I.keep_moves.push_back({g, s, false});
    }
    const bool ok = !(I.canonical_to_slot(canonical, g, I.ram_ptr(s), false) && I.cpu.fast());      // (not held by the fast kernel: it stays on the SSD)
    if (ok && I.cx && I.opt.expfile2_verify && I.xf2.is_open()) {
        std::string why;
        if (!I.xf2.check(g, I.ram_ptr(s), &why)) die("tier: expert %d kept from the ingestion pass differs from its record in the compact file (%s)", g, why.c_str());
    }
    std::lock_guard<std::mutex> lk(I.keep_mu);
    I.keep_moves[at].ok = ok;
    return ok;
}
int Tiers::retain_commit() {
    Impl& I = *im;
    int kept = 0;
    for (const Impl::Keep& k : I.keep_moves) {
        const size_t s = (size_t)k.slot;
        if (I.ram_owner[s] >= 0) {
            I.tier[(size_t)I.ram_owner[s]] = SSD;
            I.slot[(size_t)I.ram_owner[s]] = -1;
            if (I.ram_pf[s] == PF_STALE) I.st.pf_wasted++;
            I.st.vac_evictions++;
        }
        I.ram_pf[s] = 0;
        if (k.ok) {
            I.tier[(size_t)k.g] = RAM;
            I.slot[(size_t)k.g] = k.slot;
            I.ram_owner[s] = k.g;
            kept++;
        } else {
            I.ram_owner[s] = -1;
            I.ram_free.push_back(k.slot);
        }
    }
    I.st.retained += (u64)kept;
    I.keep_moves.clear();
    I.keep_cold.clear();
    I.keep_want.clear();
    return kept;
}

// ====================================================================================================================
bool Tiers::save_usage(bool fatal) {
    Impl& I = *im;
    if (I.opt.usage_path.empty()) return true;
    // a periodic save must not stop a generation: report the failure once and go on
    auto fail = [&](const char* what, const std::string& path, DWORD e) {
        if (fatal) die("Tiers::save_usage: %s %s (error %lu)", what, path.c_str(), e);
        if (I.opt.verbose && !I.save_warned)
            fprintf(stderr, "tiers: warning: the usage file was not saved (%s %s, error %lu); the generation goes on, the file is "
                    "written again at the next save point and at exit\n", what, path.c_str(), e);
        I.save_warned = true;
        return false;
    };
    UsageHeader hd;
    memcpy(hd.magic, "NCUSAGE1", 8);
    hd.version = 2;
    hd.n_ord = (u32)I.n_ord_all;
    hd.n_experts = (u32)I.n_exp;
    hd.reserved = 0;
    hd.ident = I.ident;
    const std::string tmp = I.opt.usage_path + ".tmp";
    const int tries = fatal ? 20 : 4;                      // a generation waits 0.15 s at most
    HANDLE h = INVALID_HANDLE_VALUE;
    for (int k = 0; k < tries && h == INVALID_HANDLE_VALUE; k++) {      // (another nc saves at this moment)
        if (k) Sleep(50);
        h = CreateFileW(widen(tmp).c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE && GetLastError() != ERROR_SHARING_VIOLATION) break;
    }
    if (h == INVALID_HANDLE_VALUE) return fail("cannot create", tmp, GetLastError());
    // while tmp is open nobody else saves: what the file holds now (another nc may have added to it) + what this run has added.
    // No file, or one of another checkpoint: this run's own counts, as they are
    Impl::UsageCounts now;
    std::string why;
    const Impl::UsageFile r = I.read_usage(now, &why, tries);
    if (r == Impl::U_BUSY) {
        CloseHandle(h);
        DeleteFileW(widen(tmp).c_str());
        return fail("cannot read", I.opt.usage_path, ERROR_SHARING_VIOLATION);
    }
    if (r == Impl::U_OK && I.base.t.empty()) { I.base.t.assign(I.total.size(), 0); I.base.cv = I.base.t; }       // written by another nc since this one started
    const bool merge = r == Impl::U_OK;
    std::vector<u64> ot = I.total, oc = I.conv;
    u64 on = I.n_conv;
    if (merge) {
        for (size_t i = 0; i < ot.size(); i++) { ot[i] = now.t[i] + (ot[i] - I.base.t[i]); oc[i] = now.cv[i] + (oc[i] - I.base.cv[i]); }
        on = now.ncv + (on - I.base.ncv);
    }
    DWORD put = 0;
    const DWORD nb = (DWORD)(ot.size() * sizeof(u64));
    if (!WriteFile(h, &hd, sizeof hd, &put, nullptr) || put != sizeof hd || !WriteFile(h, ot.data(), nb, &put, nullptr) || put != nb ||
        !WriteFile(h, oc.data(), nb, &put, nullptr) || put != nb || !WriteFile(h, &on, 8, &put, nullptr) || put != 8) {
        const DWORD e = GetLastError();
        CloseHandle(h);
        return fail("write error in", tmp, e);
    }
    if (!FlushFileBuffers(h)) {
        const DWORD e = GetLastError();
        CloseHandle(h);
        return fail("cannot flush", tmp, e);
    }
    CloseHandle(h);
    if (!MoveFileExW(widen(tmp).c_str(), widen(I.opt.usage_path).c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
        return fail("cannot rename the temporary file to", I.opt.usage_path, GetLastError());
    I.base.t = I.total;
    I.base.cv = I.conv;
    I.base.ncv = I.n_conv;
    return true;
}

bool Tiers::usage_loaded() const { return im->usage_ok; }

Tiers::Stats Tiers::stats() const {
    Stats s = im->st;
    // counted by the I/O threads
    s.xf_fallbacks = im->a_xf_fallbacks.load(std::memory_order_relaxed);
    s.xf_verified = im->a_xf_verified.load(std::memory_order_relaxed);
    s.ms_xf_verify = ticks_ms(im->a_xf_verify_ticks.load(std::memory_order_relaxed));
    s.xf2_fallbacks = im->a_xf2_fallbacks.load(std::memory_order_relaxed);
    s.xf2_checked = im->a_xf2_checked.load(std::memory_order_relaxed);
    s.ms_xf2_check = ticks_ms(im->a_xf2_check_ticks.load(std::memory_order_relaxed));
    s.cx_encodes = im->a_cx_encodes.load(std::memory_order_relaxed);
    s.ms_cx_encode = ticks_ms(im->a_cx_encode_ticks.load(std::memory_order_relaxed));
    s.cx_expands = im->a_cx_expands.load(std::memory_order_relaxed);
    s.ms_cx_expand = ticks_ms(im->a_cx_expand_ticks.load(std::memory_order_relaxed));
    return s;
}
void Tiers::reset_stats() {
    Stats s;
    s.load_experts = im->st.load_experts;
    s.load_bytes = im->st.load_bytes;
    s.load_xf = im->st.load_xf;
    s.load_xf2 = im->st.load_xf2;
    im->a_xf_fallbacks.store(0);
    im->a_xf_verified.store(0);
    im->a_xf_verify_ticks.store(0);
    im->a_xf2_fallbacks.store(0);
    im->a_xf2_checked.store(0);
    im->a_xf2_check_ticks.store(0);
    im->a_cx_encodes.store(0);
    im->a_cx_encode_ticks.store(0);
    im->a_cx_expands.store(0);
    im->a_cx_expand_ticks.store(0);
    s.ms_load = im->st.ms_load;
    s.vac_calls = im->st.vac_calls; s.vac_slots = im->st.vac_slots; s.vac_to_ram = im->st.vac_to_ram; s.vac_to_ssd = im->st.vac_to_ssd;
    s.vac_evictions = im->st.vac_evictions; s.ms_vacate = im->st.ms_vacate; s.retained = im->st.retained;
    s.arena_reduced = im->st.arena_reduced; s.grow_calls = im->st.grow_calls; s.grow_slots = im->st.grow_slots;
    im->st = s;
}

// layer-major ingestion (Engine::ingest through TierProvider)
int Tiers::experts_per_ordinal() const { return im->n_exp; }
double Tiers::half_life_tokens() const { return im->opt.half_life_tokens; }
bool Tiers::ram_resident(int g) const {
    if (g < 0 || g >= im->n) return false;
    return im->tier[(size_t)g] == RAM;           // not demoting / loading / prefetching: its record is complete
}
void Tiers::ram_canonical(int g, u8* dst) const {
    if (g < 0 || g >= im->n || im->tier[(size_t)g] != RAM) die("Tiers::ram_canonical: expert %d is not a complete RAM resident", g);
    im->slot_to_canonical(im->ram_ptr(im->slot[(size_t)g]), dst);
}
u8* Tiers::borrow_ram(size_t bytes) {
    Impl& I = *im;
    if (I.lent_from >= 0) die("Tiers::borrow_ram: a loan is outstanding");
    if (!I.loaded || !quiescent()) die("Tiers::borrow_ram: the tier manager is not quiescent");
    int first = I.n_ram - 1;                                  // slot by slot: they may have several sizes (TierOptions::ram_classes)
    while (first >= 0 && I.slot_end(I.n_ram - 1) - (size_t)(I.ram_ptr(first) - I.arena) < bytes) first--;
    const int k = I.n_ram - first;
    if (bytes == 0 || first < 0 || k > I.n_ram / 2 || first < I.step_k + 2) return nullptr;
    I.lent_g.clear();
    for (int s = first; s < I.n_ram; s++) {
        const i32 g = I.ram_owner[(size_t)s];
        if (g < 0) continue;
        if (I.ram_pf[(size_t)s] == PF_FRESH) { I.pf_fresh--; I.pf_live_remove((int)g); I.st.pf_wasted++; }
        else if (I.ram_pf[(size_t)s] == PF_STALE) I.st.pf_wasted++;
        I.ram_pf[(size_t)s] = 0;
        I.tier[(size_t)g] = SSD;
        I.slot[(size_t)g] = -1;
        I.ram_owner[(size_t)s] = -1;
        I.lent_g.push_back((int)g);
    }
    I.ram_free.erase(std::remove_if(I.ram_free.begin(), I.ram_free.end(), [first](i32 s) { return s >= first; }), I.ram_free.end());
    I.lent_from = first;
    return I.ram_ptr(first);
}
void Tiers::return_ram() {
    Impl& I = *im;
    if (I.lent_from < 0) return;
    std::vector<i32> back;
    for (int s = I.n_ram - 1; s >= I.lent_from; s--) back.push_back(s);
    I.ram_free.insert(I.ram_free.begin(), back.begin(), back.end());         // the other free slots are taken first
    I.lent_refill = I.n_ram - I.lent_from;
    I.lent_from = -1;
}
int Tiers::refill_ram() {
    Impl& I = *im;
    if (I.lent_from >= 0) die("Tiers::refill_ram: the loan has not been returned");
    const int want = std::min(I.lent_refill, (int)I.ram_free.size());
    I.lent_refill = 0;
    if (want <= 0) return 0;
    if (!quiescent()) die("Tiers::refill_ram: the tier manager is not quiescent");
    // the experts that were there (the pass changes nothing else in the RAM tier), then, for those that have gone to the
    // VRAM meanwhile, the hottest others
    std::vector<int> gs;
    std::vector<u8> was((size_t)I.n, 0);
    for (int g : I.lent_g) was[(size_t)g] = 1;
    for (int g = 0; g < I.n; g++) if (I.tier[(size_t)g] == SSD && (was[(size_t)g] || I.heat[(size_t)g] > 0)) gs.push_back(g);
    std::stable_sort(gs.begin(), gs.end(), [&](int a, int b) {
        return was[(size_t)a] != was[(size_t)b] ? was[(size_t)a] > was[(size_t)b] : I.heat[(size_t)a] > I.heat[(size_t)b];
    });
    if ((int)gs.size() > want) gs.resize((size_t)want);
    std::sort(gs.begin(), gs.end());                                          // file order
    I.in_load = true;                                                         // not counted as run statistics
    const double wait0 = I.st.ms_wait;
    const int window = std::min(I.opt.load_inflight, (int)I.reqs.size());
    size_t next = 0, finished = 0;
    while (finished < gs.size()) {
        while (I.inflight < window && next < gs.size()) {
            const int s = I.pop_free(gs[next]);
            if (s >= 0) I.start_real(I.alloc_req(gs[next], K_RAM, s, (int)next, true, true));
            else finished++;                                                  // no free slot of its size: it stays on the SSD
            next++;
        }
        for (Req* q = I.inflight > 0 ? I.wait_done() : nullptr; q;) {
            Req* nx = q->next;
            if (q->bad && I.cpu.fast()) I.bad_scale(q->g, q->bad);
            I.tier[(size_t)q->g] = RAM;
            I.slot[(size_t)q->g] = q->slot;
            I.ram_owner[(size_t)q->slot] = q->g;
            I.ram_pf[(size_t)q->slot] = 0;
            I.release(q);
            finished++;
            q = nx;
        }
    }
    I.st.ms_wait = wait0;
    I.in_load = false;
    return (int)gs.size();
}
bool Tiers::quiescent() const {
    if (im->pending || im->pair_undo || im->spec_out != 0 || im->back_out != 0 || !im->specq.empty()) return false;
    for (auto& j : im->promos) if (j->state != PR_FREE) return false;
    for (int g = 0; g < im->n; g++) {
        const u8 t = im->tier[(size_t)g];
        if (t != SSD && t != RAM && t != VRAM) return false;
    }
    return true;
}

// ====================================================================================================================
// state snapshot (tier.h "state snapshot")
struct Tiers::State {
    const Tiers* owner = nullptr;
    int n = 0, n_ram = 0, n_vram = 0;
    std::vector<u8> tier;
    std::vector<i32> slot;
    std::vector<u64> total, conv;
    u64 n_conv = 0;
    std::vector<u8> conv_seen;
    bool conv_open = false;
    std::vector<f32> heat, use;
    topics::Prior prior;
    double inc = 1.0;
    std::vector<f32> gate_ema;
    std::vector<i32> ram_owner, ram_free;
    std::vector<u32> ram_pin;
    std::vector<i32> vram_owner, vram_free;
    std::vector<u8> ram_pf, ram_pf_rank;
    std::vector<Impl::Live> pf_live;
    int pf_fresh = 0;
    std::vector<int> dropped_v;
    u64 nstep = 0;
    int last_ord = -1;
    bool pf_any = false, began = false;
    u32 epoch = 0;
    bool xf_dead = false, xf2_dead = false;
};

std::shared_ptr<const Tiers::State> Tiers::snapshot() const {
    const Impl& I = *im;
    if (!I.loaded) die("Tiers::snapshot before load_initial()");
    if (!quiescent() || I.inflight != 0 || I.promo_busy != 0)
        die("Tiers::snapshot: the tier manager is not quiescent (call it between tokens, after promote_drain() and prefetch_wait())");
    std::shared_ptr<State> s(new State);
    s->owner = this;
    s->n = I.n; s->n_ram = I.n_ram; s->n_vram = I.n_vram;
    s->tier = I.tier; s->slot = I.slot; s->total = I.total; s->conv = I.conv; s->n_conv = I.n_conv;
    s->conv_seen = I.conv_seen; s->conv_open = I.conv_open; s->heat = I.heat; s->use = I.use; s->inc = I.inc;
    s->prior = I.prior; s->gate_ema = I.gate_ema;
    s->ram_owner = I.ram_owner; s->ram_free = I.ram_free; s->ram_pin = I.ram_pin;
    s->vram_owner = I.vram_owner; s->vram_free = I.vram_free;
    s->ram_pf = I.ram_pf; s->ram_pf_rank = I.ram_pf_rank; s->pf_live = I.pf_live; s->pf_fresh = I.pf_fresh; s->dropped_v = I.dropped_v;
    s->nstep = I.nstep; s->last_ord = I.last_ord; s->pf_any = I.pf_any; s->began = I.began; s->epoch = I.epoch;
    s->xf_dead = I.xf_dead.load(); s->xf2_dead = I.xf2_dead.load();
    return s;
}

bool Tiers::state_equal(const State& s, std::string* why) const {
    const Impl& I = *im;
    auto no = [&](const char* what) { if (why) *why = what; return false; };
    if (s.owner != this) return no("another tier manager");
    if (s.n != I.n || s.n_ram != I.n_ram || s.n_vram != I.n_vram) return no("tier sizes");
    if (s.tier != I.tier) return no("tier of an expert");
    if (s.slot != I.slot) return no("slot of an expert");
    if (s.total != I.total) return no("usage totals");
    if (s.conv != I.conv || s.n_conv != I.n_conv || s.conv_seen != I.conv_seen || s.conv_open != I.conv_open) return no("conversation counts");
    if (s.heat != I.heat || s.use != I.use || s.inc != I.inc) return no("heat");
    if (!(s.prior == I.prior)) return no("prior of the RAM eviction");
    if (s.gate_ema != I.gate_ema) return no("waits at the gates");
    if (s.ram_owner != I.ram_owner || s.ram_free != I.ram_free) return no("RAM slot owners / free list");
    if (s.ram_pin != I.ram_pin || s.epoch != I.epoch) return no("RAM pins / epoch");
    if (s.vram_owner != I.vram_owner || s.vram_free != I.vram_free) return no("VRAM slot owners / free list");
    if (s.ram_pf != I.ram_pf || s.ram_pf_rank != I.ram_pf_rank || s.pf_fresh != I.pf_fresh) return no("prefetch marks");
    if (s.pf_live.size() != I.pf_live.size()) return no("prefetch protections");
    for (size_t i = 0; i < s.pf_live.size(); i++)
        if (s.pf_live[i].g != I.pf_live[i].g || s.pf_live[i].expire != I.pf_live[i].expire) return no("prefetch protections");
    if (s.dropped_v != I.dropped_v) return no("experts thrown out by promotions");
    if (s.nstep != I.nstep || s.last_ord != I.last_ord || s.pf_any != I.pf_any || s.began != I.began) return no("step counters");
    if (s.xf_dead != I.xf_dead.load() || s.xf2_dead != I.xf2_dead.load()) return no("expert file state");
    if (why) why->clear();
    return true;
}

Tiers::RestoreInfo Tiers::restore(const State& s) {
    Impl& I = *im;
    RestoreInfo r;
    const i64 t0 = qpc();
    if (s.owner != this) die("Tiers::restore: the snapshot was taken from another tier manager");
    if (!quiescent() || I.inflight != 0 || I.promo_busy != 0)
        die("Tiers::restore: the tier manager is not quiescent (call it between tokens, after promote_drain() and prefetch_wait())");
    if (I.n_vram != s.n_vram)
        die("Tiers::restore: the VRAM tier has %d slots, the snapshot %d (the slab has not grown back to its size)", I.n_vram, s.n_vram);
    if (I.n_ram != s.n_ram || I.n != s.n) die("Tiers::restore: the RAM tier differs from the snapshot's");
    if (I.xf_dead.load() != s.xf_dead || I.xf2_dead.load() != s.xf2_dead)
        die("Tiers::restore: an expert file was dropped after a failed read since the snapshot; its reads are no longer those of the snapshot");
    // slots whose owner differs: read the snapshot's expert again into place (load_initial's sources and paths)
    struct Target { int g, kind, slot; };
    std::vector<Target> tg;
    for (int v = 0; v < I.n_vram; v++) {
        const i32 g = s.vram_owner[(size_t)v];
        if (g < 0) continue;
        if (I.vram_owner[(size_t)v] == g && I.tier[(size_t)g] == VRAM && I.slot[(size_t)g] == v) continue;
        tg.push_back({g, K_RAW, v});
    }
    for (int q = 0; q < I.n_ram; q++) {
        const i32 g = s.ram_owner[(size_t)q];
        if (g < 0) continue;
        if (I.ram_owner[(size_t)q] == g && I.tier[(size_t)g] == RAM && I.slot[(size_t)g] == q) continue;
        tg.push_back({g, K_RAM, q});
    }
    const bool xf_on = I.xf_active(), xf2_on = I.cx && I.xf2_active();
    auto from_xf = [&](const Target& t) { return t.kind == K_RAM ? (xf_on || xf2_on) : (I.opt.expfile_vram && (xf_on || I.xf2_active())); };
    std::sort(tg.begin(), tg.end(), [&](const Target& a, const Target& b) {
        const bool fa = from_xf(a), fb = from_xf(b);
        if (fa != fb) return fa;
        if (fa) return a.g < b.g;
        const ExpertLoc& x = I.loc[(size_t)a.g];
        const ExpertLoc& y = I.loc[(size_t)b.g];
        return x.shard != y.shard ? x.shard < y.shard : x.offset < y.offset;
    });
    bool need_cbuf = false;
    for (const Target& t : tg) need_cbuf |= t.kind == K_RAW && from_xf(t);
    if (need_cbuf) {
        I.cbuf_mem = (u8*)VirtualAlloc(nullptr, I.reqs.size() * I.rec, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        if (!I.cbuf_mem) die("Tiers::restore: cannot allocate %zu bytes of conversion buffers", I.reqs.size() * I.rec);
    }
    I.in_load = true;                                       // file reads not counted as run statistics
    const double wait0 = I.st.ms_wait;
    const int window = std::min(I.opt.load_inflight, (int)I.reqs.size());
    size_t next = 0, finished = 0;
    while (finished < tg.size()) {
        while (I.inflight < window && next < tg.size()) {
            const Target& t = tg[next];
            Req* q = I.alloc_req(t.g, t.kind, t.slot, (int)next, true, t.kind == K_RAM || I.opt.expfile_vram);
            if ((q->xf || q->x2) && q->kind == K_RAW) q->cbuf = I.cbuf_mem + (size_t)(q - I.reqs.data()) * I.rec;
            I.start_real(q);
            next++;
        }
        for (Req* q = I.wait_done(); q;) {
            Req* nx = q->next;
            if (q->kind == K_RAW) { gpu::slab_upload(I.slab, q->slot, q->canon); r.vram_reads++; }
            else {
                if (q->bad && I.cpu.fast()) I.bad_scale(q->g, q->bad);
                r.ram_reads++;
            }
            r.bytes += q->len;
            I.release(q);
            finished++;
            q = nx;
        }
    }
    I.st.ms_wait = wait0;
    I.in_load = false;
    if (I.slab) gpu::slab_turn(I.slab);
    if (I.cbuf_mem) { VirtualFree(I.cbuf_mem, 0, MEM_RELEASE); I.cbuf_mem = nullptr; }
    // the tables
    I.tier = s.tier; I.slot = s.slot; I.total = s.total; I.conv = s.conv; I.n_conv = s.n_conv;
    I.conv_seen = s.conv_seen; I.conv_open = s.conv_open; I.heat = s.heat; I.use = s.use; I.inc = s.inc;
    I.prior = s.prior; I.gate_ema = s.gate_ema;
    if (I.topic) I.topic->cancel();
    I.ram_owner = s.ram_owner; I.ram_free = s.ram_free; I.ram_pin = s.ram_pin;
    I.vram_owner = s.vram_owner; I.vram_free = s.vram_free;
    I.ram_pf = s.ram_pf; I.ram_pf_rank = s.ram_pf_rank; I.pf_live = s.pf_live; I.pf_fresh = s.pf_fresh; I.dropped_v = s.dropped_v;
    I.nstep = s.nstep; I.last_ord = s.last_ord; I.pf_any = s.pf_any; I.began = s.began; I.epoch = s.epoch;
    std::fill(I.ram_prot.begin(), I.ram_prot.end(), (u8)0);
    r.ms = ticks_ms(qpc() - t0);
    return r;
}

void Tiers::set_promotion_policy(f32 ratio, f32 margin, bool demote_keep) {
    if (!(ratio > 0) || !(margin >= 0)) die("Tiers::set_promotion_policy: ratio = %g (> 0), margin = %g (>= 0)", (double)ratio, (double)margin);
    if (promote_outstanding() > 0) die("Tiers::set_promotion_policy: promotions outstanding (call promote_drain() first)");
    im->opt.promote_ratio = ratio;
    im->opt.promote_margin = margin;
    im->opt.demote_keep = demote_keep;
}
f32 Tiers::promote_ratio() const { return im->opt.promote_ratio; }
f32 Tiers::promote_margin() const { return im->opt.promote_margin; }
bool Tiers::demote_keep() const { return im->opt.demote_keep; }

int Tiers::n_managed() const { return im->n; }
int Tiers::n_ram_slots() const { return im->n_ram; }
int Tiers::n_vram_slots() const { return im->n_vram; }
bool Tiers::memory_locked() const { return im->locked; }
const u8* Tiers::ram_base() const { return im->arena; }
size_t Tiers::ram_stride() const { return im->gcls.empty() ? im->stride : im->arena_bytes / (size_t)im->n_ram; }      // several sizes: the mean
Tiers::Tier Tiers::tier_of(int g) const {
    if (g < 0 || g >= im->n) die("Tiers::tier_of: expert %d out of range", g);
    const u8 t = im->tier[(size_t)g];
    return t == T_LOADING || t == T_PREFETCH || t == T_FILLING ? SSD : t == T_DEMOTING ? RAM : (Tier)t;     // demoting: its RAM slot is held
}
int Tiers::slot_of(int g) const {
    if (g < 0 || g >= im->n) die("Tiers::slot_of: expert %d out of range", g);
    return im->tier[(size_t)g] == T_LOADING || im->tier[(size_t)g] == T_PREFETCH || im->tier[(size_t)g] == T_FILLING ? -1 : im->slot[(size_t)g];
}
u64 Tiers::total_of(int g) const {
    if (g < 0 || g >= im->n) die("Tiers::total_of: expert %d out of range", g);
    return im->total[(size_t)g];
}
f32 Tiers::heat_of(int g) const {
    if (g < 0 || g >= im->n) die("Tiers::heat_of: expert %d out of range", g);
    return (f32)((double)im->heat[(size_t)g] / im->inc);
}
f32 Tiers::use_of(int g) const {
    if (g < 0 || g >= im->n) die("Tiers::use_of: expert %d out of range", g);
    return (f32)((double)im->use[(size_t)g] / im->inc);
}
void Tiers::set_evict_by_use(bool on) { im->opt.evict_by_use = on; }
int Tiers::pending_cpu() const { return im->pending ? (int)(im->hits.size() + im->miss.size()) : 0; }
const ExpertLoc& Tiers::loc_of(int g) const {
    if (g < 0 || g >= im->n) die("Tiers::loc_of: expert %d out of range", g);
    return im->loc[(size_t)g];
}

double Tiers::read_bench(const std::vector<int>& gs, int inflight, std::vector<double>* lat_ms, u64* bytes, u8* dst) {
    return im->bench(K_RAW, gs, inflight, lat_ms, bytes, dst);
}
double Tiers::read_bench_file(const std::vector<int>& gs, int inflight, std::vector<double>* lat_ms, u64* bytes, u8* dst) {
    if (!im->xf_active()) die("Tiers::read_bench_file: the expert file is not in use");
    return im->bench(K_XRAW, gs, inflight, lat_ms, bytes, dst);
}

// kind K_RAW: canonical bytes from the shards; K_XRAW: records from the expert file
double Tiers::Impl::bench(int kind, const std::vector<int>& gs, int inflight, std::vector<double>* lat_ms, u64* bytes, u8* dst) {
    Impl& I = *this;
    if (I.pending) die("Tiers::read_bench between begin() and finish()");
    const int window = std::max(1, std::min(inflight, (int)I.reqs.size()));
    if (lat_ms) lat_ms->assign(gs.size(), 0.0);
    u64 nb = 0;
    size_t next = 0, finished = 0;
    const double wait0 = I.st.ms_wait;
    const i64 t0 = qpc();
    while (finished < gs.size()) {
        while (I.inflight < window && next < gs.size()) {
            const int g = gs[next];
            if (g < 0 || g >= I.n) die("Tiers::read_bench: expert %d out of range", g);
            I.issue(g, kind, -1, (int)next, false, kind == K_XRAW);
            next++;
        }
        for (Req* q = I.wait_done(); q;) {
            Req* nx = q->next;
            if (lat_ms) (*lat_ms)[(size_t)q->user] = ticks_ms(q->t1 - q->t0);
            if (dst) memcpy(dst + (size_t)q->user * I.rec, q->canon, I.rec);
            nb += q->len;
            I.release(q);
            finished++;
            q = nx;
        }
    }
    const double sec = ticks_ms(qpc() - t0) * 1e-3;
    I.st.ms_wait = wait0;
    if (bytes) *bytes = nb;
    return sec;
}

bool Tiers::expfile_active() const { return im->xf_active(); }
bool Tiers::compact_arena() const { return im->cx; }
bool Tiers::expfile2_active() const { return im->xf2_active(); }
std::string Tiers::expfile2_status() const {
    std::lock_guard<std::mutex> lk(im->xf_mu);
    return im->xf2_status;
}
std::string Tiers::expfile_status() const {
    std::lock_guard<std::mutex> lk(im->xf_mu);
    return im->xf_status;
}

} // namespace nc
